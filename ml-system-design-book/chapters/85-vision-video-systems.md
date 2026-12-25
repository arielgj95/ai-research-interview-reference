# Computer vision and video understanding systems

In a parcel depot, a camera hangs over a moving belt. Somewhere on a box there is a small printed cross that means “do not turn over”. The camera delivers thirty pictures per second, the cross is a few dozen pixels wide, and one and a half seconds later the box reaches a flap that must push it to the right or let it pass. A model that recognizes crosses is one part of this task. The larger part is everything around it: how large the cross is in the picture, how the pictures are packed and unpacked, how many of them are examined, how the same box is recognized in the next picture and by the next camera, and whether the answer arrives in time.

These questions return in every system that works with images and video. A shop that searches products by photo, a platform that checks millions of uploaded films, a program that reads invoices and a phone that counts steps on a staircase all have to follow the pixels from the moment of capture to the decision that somebody needs. Money and errors hide along this way. An examination of a whole picture at low resolution is cheap, but the small object disappears. An examination of overlapping parts keeps the object and costs eight times as much. A decision that is right but late is wrong.

This chapter explains all of this from the beginning. We assume that the reader knows what a neural network is, and nothing about cameras or video files. The depot will be our example throughout. We follow a parcel through the camera, the compressed file, the detector, the tracker, the second camera, the damage check, the reading of the label, and the archive. From the depot we look again and again at the large services on the internet, because there the same calculations appear with more zeros. How the networks themselves work is the subject of other chapters: convolutional networks in Chapter 14, detection, segmentation and tracking in Chapter 50, cameras and geometry in Chapter 51. Here we explain as much of them as the system needs.

## A camera over a conveyor belt

### A picture is a table of numbers

A digital picture is a table. Each cell is called a **pixel**, and it contains the brightness at one small spot. A colour picture has three numbers per pixel, for red, green and blue. These three layers are the **channels**. Usually each number is a whole number from 0 (dark) to 255 (bright), so that it fits into one byte.

Our camera has a **resolution** of 1,920 by 1,080 pixels. This means 1,920 columns and 1,080 rows, a format also called *full HD* or *1080p*. One picture without any compression therefore has $1920\cdot1080\cdot3=6.2$ million bytes. In a video, one picture is called a **frame**, and the number of frames per second is the **frame rate**, written *fps*. At 30 fps the camera produces 187 megabytes per second, or 16 terabytes per day. The depot has ten belts with four cameras each. Nobody stores or sends such data in this form. This is why compression, which we will explain in a moment, is part of every vision system.

### How large is the object in the picture?

The first question about any vision task should be: how many pixels does the object cover? The answer follows from similar triangles. Imagine the camera as a small hole. Light from the object goes through the hole and falls on the sensor behind it. An object of width $S$ at distance $Z$ appears with a width of

```math
s=f\thinspace\frac{S}{Z}
```

pixels, where $f$ is the **focal length** measured in pixels. It says how strongly the lens enlarges. Twice as far away means half as large. (Chapter 51 derives this and the rest of the camera model.)

In the depot, the camera hangs $Z=1500$ mm above the belt, and its picture shows 1,920 mm of the belt. So a piece of belt of 1,920 mm covers 1,920 pixels. Insert this in the formula and solve for $f$: $f=1920\cdot1500/1920=1500$ pixels. On the belt one pixel is exactly one millimetre, which makes our calculations pleasant. The printed cross is 24 mm wide and covers 24 pixels. On top of a box that is 400 mm high, the distance to the camera is only 1,100 mm. There the cross covers $1500\cdot24/1100=32.7$ pixels.

The calculation also works backwards, and this is how one chooses a camera. Suppose tests have shown that the detector is reliable only if the cross has at least 16 pixels. Then one pixel may cover at most $24/16=1.5$ mm. A belt section of 1,920 mm needs at least $1920/1.5=1{,}280$ pixels. If a cheap camera has 640, no training in the world will help. One needs a better camera, a different lens, or two cameras.

### Light, exposure and motion blur

A camera collects light for a short time, the **exposure time**. If the object moves during this time, it is smeared over several pixels. This is **motion blur**. Its size is

```math
\text{blur in pixels}=\frac{\text{speed}\cdot\text{exposure time}}{\text{size of a pixel on the object}} .
```

The belt moves at 2 metres per second, that is 2 mm per millisecond. With an exposure of 5 ms the cross is smeared over 10 mm, which are 10 pixels. The bars of a barcode, often thinner than one millimetre, are then gone. With 0.2 ms the blur is 0.4 pixels, which does no harm. But a shorter exposure collects less light, and the picture becomes dark and grainy. The random grain is called **noise**. So one adds a strong lamp. In a depot, a better lamp can improve the result more than a larger network. This is a good thing to say in an interview, because many candidates begin with the network.

Fast motion has one more effect. Many cheap sensors read the picture row by row from top to bottom. The last row is then recorded some milliseconds after the first one, and a fast vertical edge becomes slanted. This is called a **rolling shutter**. A **global shutter** records all rows at the same moment, and it is the usual choice at conveyor belts.

The first program does these calculations. Then it asks how much is lost if the picture is made smaller. It draws a cross of 24 by 24 pixels and, for comparison, a dirty spot with the same total darkness but without the shape. Noise is added. Both are shrunk by averaging, and the best possible linear comparison decides which of the two is the cross.

```python
import numpy as np

# The depot camera: how many bytes, how large is a pixel, how much blur?
WIDTH, HEIGHT, FPS = 1920, 1080, 30
raw = WIDTH * HEIGHT * 3
print(f"one frame {raw / 1e6:.2f} MB, one second {raw * FPS / 1e6:.0f} MB, "
      f"one day {raw * FPS * 86_400 / 1e12:.1f} TB")
for exposure_ms in (5.0, 1.0, 0.2):
    blur_mm = 2000 * exposure_ms / 1000
    # One millimetre on the belt is one pixel.
    print(f"exposure {exposure_ms} ms: smeared over {blur_mm:.1f} pixels")

# A mark in a noisy picture. How well can it be told from empty cardboard?
rng = np.random.default_rng(85)

def shrink(img, k):
    """Average over cells of k x k pixels."""
    h, w = img.shape[0] // k * k, img.shape[1] // k * k
    return img[:h, :w].reshape(h // k, k, w // k, k).mean((1, 3))

def cross(size):
    """A mark: a dark cross, size x size pixels, arms one sixth of the size."""
    m, arm = np.zeros((size, size)), size // 6
    mid = size // 2
    m[mid - arm // 2: mid + arm - arm // 2] = -1
    m[:, mid - arm // 2: mid + arm - arm // 2] = -1
    return m

def square(size):
    """Dirt with the same total darkness as the cross, but another shape."""
    return np.full((size, size), cross(size).mean())

def separation(k, trials=4000, noise=5.0):
    """Best linear test: cross against dirt, after shrinking by k."""
    wins = 0
    for _ in range(trials):
        # The mark lies anywhere relative to the coarse grid.
        dy, dx = rng.integers(0, k, 2)
        clean = []
        for mark in (cross(24), square(24)):
            canvas = np.zeros((48, 48))
            canvas[dy:dy + 24, dx:dx + 24] = mark
            clean.append(shrink(canvas, k))
        template = clean[0] - clean[1]
        score = [(template * (c + shrink(rng.normal(0, noise, (48, 48)), k))).sum()
                 for c in clean]
        wins += score[0] > score[1]
    return wins / trials

for k in (1, 2, 3, 4, 6, 8, 12):
    print(f"24-pixel mark shrunk to {24 // k:2d} pixels: "
          f"cross ranked above dirt in {separation(k):.0%} of the pairs")
```

| Width of the mark after shrinking | 24 | 12 | 8 | 6 | 4 | 3 | 2 |
|---|---|---|---|---|---|---|---|
| Cross ranked above the dirt | 93% | 93% | 90% | 88% | 82% | 76% | 69% |

A value of 50 percent would be guessing. Down to 12 pixels nothing is lost, because the arms of the cross are still visible and averaging removes noise at the same time. Then the shape disappears step by step. At two or three pixels, a cross and a dirty spot are nearly the same grey dot. Notice also what the table does not say. The program knew where the mark was and what it looked like. A real detector knows neither, so it needs more pixels. The limit for a real detector must be measured, by shrinking test pictures and drawing exactly such a curve.

## The vision pipeline and where the cost goes

### The stations of a picture

Nearly every service that receives pictures has the same stations. The picture arrives as a compressed file, for example **JPEG**, PNG, WebP, or HEIC from many phones. It is **decoded**, that is, turned back into the table of numbers. It is resized to the input size of the model and **normalized**: the numbers from 0 to 255 are converted to the range that the model saw in training, for example by subtracting a mean and dividing by a standard deviation for each channel. One or more models run. In the end there is **postprocessing**, where the raw outputs become an answer: scores are compared with thresholds, double boxes are removed, vectors are scaled to length one.

All these steps together are called the **pipeline**. Beginners look only at the model. But each of the other steps can be slower than the model, and each can silently destroy its accuracy. We go through them in order.

### How a JPEG file becomes small

A photo of 3 million pixels has 9 million bytes. As a JPEG file it often has less than one million. Where did the rest go? It is useful to know, because the answer explains why decoding costs time, why it can be done partially, and which details are lost.

*First step: colours.* The three channels red, green and blue resemble each other strongly. Where the box is bright, all three are high. JPEG therefore changes to one channel for brightness and two channels for colour. Our eyes see brightness sharply and colour coarsely. So the two colour channels are often stored with only half as many columns and rows. For four pixels there remain four brightness values and one value for each colour channel, six numbers instead of twelve. Half of the data is gone before the real compression begins. (This scheme is called *4:2:0*.)

*Second step: sums and differences.* Neighbouring pixels are nearly equal. Take only two of them, with the values 100 and 104. Instead of the two values we can store

```math
a=\frac{100+104}{\sqrt2}=144.25,\qquad d=\frac{100-104}{\sqrt2}=-2.83 .
```

Nothing is lost. The sum of the two formulas divided by $\sqrt2$ returns 100, and the difference returns 104. But now one number is large and one is small.

*Third step: rounding.* Divide both by a step, for example 4, and round: $144.25/4\approx36$ and $-2.83/4\approx-1$. Only the whole numbers 36 and $-1$ are stored. The decoder multiplies again and gets 144 and $-4$, and from these $(144-4)/\sqrt2=99.0$ and $(144+4)/\sqrt2=104.7$. This is wrong by one grey level, which nobody sees. Apart from the coarser colours of the first step, this is the only place where information is lost, and the step size is what the user controls with the “quality” of a JPEG.

*Fourth step: short codes.* After rounding, most of the small numbers are zero. Frequent values get short codes, rare ones long codes, and long rows of zeros are stored as “from here on only zeros”.

The real method takes not 2 pixels, but blocks of 8 by 8. Instead of one sum and one difference there are 64 patterns, from constant over slow waves to fast waves. This transformation is the **discrete cosine transform**, or DCT. The number that belongs to the pattern with $u$ half-waves vertically and $v$ horizontally says how strongly this wave is present in the block. Fast waves are fine detail. They are divided by larger steps, because we see them less.

The pattern with $u=v=0$ is constant, with the value $1/8$ at all 64 places. (The sum of the 64 squares must be 1, just as $\sqrt2$ did this for two pixels: $64\cdot(1/8)^2=1$.) Its number is therefore the sum of the 64 pixels divided by 8, and since the sum is 64 times the mean, it is

```math
\text{first number of a block}=\frac{64\cdot\text{mean}}{8}=8\cdot\text{mean}.
```

This little formula is the key to a trick. If we want the picture only at one eighth of its size, one pixel per block, we need only the first number of each block. All waves can stay untouched. Decoders use this and similar shortcuts and offer sizes such as 1/2, 1/4 and 1/8 directly.

The program contains these steps for one grey picture. It does not write a real file, but it estimates the size from the frequencies of the numbers.

```python
import numpy as np

# A small JPEG for one grey picture: transform, round, count, transform back.
PLACE = np.arange(8)
DCT = np.sqrt(2 / 8) * np.cos(np.pi * (2 * PLACE[None, :] + 1) * PLACE[:, None] / 16)
DCT[0] = np.sqrt(1 / 8)
assert np.allclose(DCT @ DCT.T, np.eye(8))

def cells(img):
    h, w = img.shape
    return img.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3)

def picture(c):
    a, b = c.shape[:2]
    return c.transpose(0, 2, 1, 3).reshape(a * 8, b * 8)

def encode(img, q):
    """Steps grow with the frequency: fine detail is stored more coarsely."""
    step = q * (1 + PLACE[:, None] + PLACE[None, :])
    return np.round(DCT @ (cells(img) - 128) @ DCT.T / step).astype(int), step

def decode(code, step):
    return np.clip(picture(DCT.T @ (code * step) @ DCT) + 128, 0, 255)

def bits(code):
    """Entropy of the numbers at each of the 64 places, an estimate of the file size."""
    total = 0.0
    for col in code.reshape(-1, 64).T:
        p = np.unique(col, return_counts=True)[1] / len(col)
        total -= len(col) * (p * np.log2(p)).sum()
    return total

# The picture: a grey belt, a brown box with soft light, printed bars, grain.
rng = np.random.default_rng(2)
yy, xx = np.mgrid[0:256, 0:256]
photo = np.full((256, 256), 70.0)
photo[40:216, 40:216] = (150 + 0.15 * xx)[40:216, 40:216]
photo[100:140, 80:176] -= 90 * ((xx[100:140, 80:176] // 3) % 2)
photo = np.clip(photo + rng.normal(0, 2, photo.shape), 0, 255)

for q in (1, 4, 10, 25):
    code, step = encode(photo, q)
    err = np.sqrt(((decode(code, step) - photo) ** 2).mean())
    print(f"step {q:2d}: {bits(code) / photo.size:.2f} bits per pixel (raw 8), "
          f"{(code != 0).mean():.0%} of the numbers not zero, "
          f"typical error {err:.1f} grey levels")

# Decoding at one eighth: the first number of each block is 8 times its mean.
code, step = encode(photo, 4)
small = code[:, :, 0, 0] * step[0, 0] / 8 + 128
print("largest difference to the true block means:",
      f"{abs(small - cells(photo).mean((2, 3))).max():.2f} grey levels")
```

| Step | Bits per pixel | Numbers that are not zero | Typical error in grey levels |
|---|---|---|---|
| 1 | 0.69 | 14% | 1.7 |
| 4 | 0.18 | 3% | 2.2 |
| 10 | 0.12 | 2% | 3.0 |
| 25 | 0.09 | 2% | 4.8 |

Raw storage would need 8 bits per pixel. With step 4, 97 percent of the numbers are zero and the file is about 44 times smaller. Look also at the first row. With step 1, the file is nearly four times as large as with step 4, although the picture looks the same. What is stored there is mostly the grain of the sensor. Noise cannot be predicted, so it is expensive to store. A dark, noisy camera therefore needs more bandwidth than a well lit one.

The last line of the output confirms the formula: the picture made from the first numbers alone differs from the true block means by at most 0.25 grey levels, which is rounding.

Decoding at a reduced size saves less time than one might hope. On the computer used for this book, the library Pillow needed between 8 and 9 ms for an artificial photo of 3 megapixels in full size and about 5 ms at one eighth. There are 64 times fewer pixels, but the time fell only by about 40 percent, because the short codes of the whole file must be read in any case. The saving is larger in the steps that follow: fewer pixels to convert, copy and shrink. One should measure this instead of calculating with a factor of 64.

### Resize, but correctly

The model expects a fixed input, for example 640 by 640. There are three questions: how to shrink, what to do with the shape, and how to find the way back.

*How to shrink.* The simplest way to halve a row of pixels is to keep every second one. Take the row 0, 200, 0, 200, 0, 200, a fine pattern of black and bright lines. Every second pixel gives 0, 0, 0: a black area. If we begin one place later, we get 200, 200, 200: a bright area. The truth is grey, with a mean of 100. This error is called **aliasing**. A fine pattern pretends to be something coarse that does not exist. The remedy is to average before shrinking, so each new pixel is the mean of the pixels that it replaces. Libraries differ here, even under the same names such as *bilinear*. A study of evaluation methods for generative models (Parmar et al., 2021) found that commonly used implementations use a filter of fixed width when shrinking, and thereby produce aliasing. The numbers measured afterwards changed considerably.

*What to do with the shape.* A picture of 1,920 by 1,080 does not fit into a square. One can squeeze it, but then boxes and letters are distorted. More often one scales it so that the longer side fits, here by $640/1920=1/3$ to 640 by 360, and fills the remaining rows with grey, 140 above and 140 below. This is called **letterboxing**.

*How to find the way back.* The model reports a box around a parcel in *its* coordinates. We must undo the steps in the reverse order. If $p_x$ and $p_y$ are the added borders and $r$ is the scale, then

```math
x_{\text{original}}=\frac{x-p_x}{r},\qquad y_{\text{original}}=\frac{y-p_y}{r}.
```

For a corner at $(200,320)$ we get $x=200\cdot3=600$ and $y=(320-140)\cdot3=540$. If the border is forgotten, the box lies 420 pixels too low. This is a frequent error in new detection services, and it is easy to find: draw the boxes on the original picture and look.

One more trap concerns phones. Many phones store the picture as the sensor sees it, and beside it a note “turn by 90 degrees”, in the so-called **EXIF** data. A viewer obeys the note. A decoder in a server may ignore it. Then the model gets pictures that lie on their side.

### Training and serving must do the same

**Preprocessing consistency** is a common source of silent errors. A model is trained by one team with one library and served by another team with another library. The pictures look the same to a person. For the model they are different. Nothing crashes, and the accuracy falls. The program makes this visible. Four kinds of parcels must be distinguished: the tape is red or blue, and it is plain or has fine print. A small linear model is trained with correct preprocessing. Then the same test photos go through four versions of the preprocessing.

```python
import numpy as np

# Four kinds of tape: red or blue, plain or with fine print.
rng = np.random.default_rng(3)

def parcel_photo(kind):
    """96 x 96 x 3, values 0..255. Odd kinds are blue, kinds 2 and 3 have print."""
    img = np.full((96, 96, 3), (150.0, 115.0, 80.0))
    tape = np.array([(190, 70, 60), (60, 70, 190)][kind % 2], float)
    y0, x0 = rng.integers(8, 30, 2)
    yy, xx = np.mgrid[0:96, 0:96]
    inside = (yy >= y0) & (yy < y0 + 56) & (xx >= x0) & (xx < x0 + 56)
    img[inside] = tape
    if kind >= 2:
        img[inside & ((yy // 5) % 2 == 0)] *= 0.85
    light = rng.uniform(0.8, 1.2)
    return np.clip(img * light + rng.normal(0, 25, img.shape), 0, 255)

def area(img, k=4):
    h, w, c = img.shape
    return img.reshape(h // k, k, w // k, k, c).mean((1, 3))

def nearest(img, k=4):
    return img[::k, ::k]

def features(img, resize=area, bgr=False, scale=255.0):
    x = resize(img)[:, :, ::-1] if bgr else resize(img)
    x = x / scale
    # Mean colour, and how strongly the picture changes down and across.
    down = abs(np.diff(x, axis=0)).mean((0, 1))
    across = abs(np.diff(x, axis=1)).mean((0, 1))
    return np.r_[x.mean((0, 1)), 5 * down, 5 * across, 1.0]

def dataset(count):
    kinds = rng.integers(0, 4, count)
    photos = [parcel_photo(k) for k in kinds]
    return photos, kinds

photos, kinds = dataset(1200)
X = np.array([features(p) for p in photos])
W = np.linalg.solve(X.T @ X + 1e-3 * np.eye(X.shape[1]), X.T @ np.eye(4)[kinds])
test_photos, test_kinds = dataset(1000)

def serve(name, **how):
    out = np.array([features(p, **how) for p in test_photos]) @ W
    print(f"{name:32s} accuracy {(out.argmax(1) == test_kinds).mean():.3f}, "
          f"mean top score {out.max(1).mean():.2f}")

serve("same preprocessing")
serve("every 4th pixel, no averaging", resize=nearest)
serve("blue and red exchanged", bgr=True)
serve("divided by 128 instead of 255", scale=128.0)
```

| Preprocessing when serving | Accuracy | Mean of the highest score |
|---|---|---|
| as in training | 99.9% | 0.94 |
| every fourth pixel instead of averages | 26.6% | 3.62 |
| blue and red exchanged | 23.4% | 1.69 |
| divided by 128 instead of 255 | 80.9% | 1.71 |

(The scores of this linear model should be about 1 for the right class and 0 for the others.) With four classes, 25 percent is guessing. Two of the three mistakes destroy the model completely. The third is more dangerous in practice, because 81 percent may pass as “somewhat worse than hoped”. The exchange of blue and red is a classic: some libraries deliver the channels in the order red, green, blue, others in the order blue, green, red.

What can one do? The preprocessing belongs to the model. Its code and all its numbers (size, method of shrinking, order of channels, mean and deviation) are stored and versioned together with the weights, in the **model bundle** (Chapter 76). A fixed set of some hundred pictures is sent through training code and serving code, and the outputs are compared automatically before every release. This is a **parity test**. The last column of our table shows a further protection. The model's scores looked different in every faulty case. A monitor that watches the distribution of the scores would have reported it on the first day, without a single label.

### What the model costs

Now to the network. How much does one picture cost? We calculate it for a widely used model, the vision transformer ViT-B/16. It cuts a picture of 224 by 224 pixels into squares of 16 by 16. This gives $14\cdot14=196$ squares, and each becomes a vector of $d=768$ numbers, a **token**. One extra token collects the result, so there are $N=197$. The network has $L=12$ identical layers. In each layer, two kinds of work are done.

Each token is multiplied with several matrices. In the attention part there are four matrices of size $d\times d$ (for query, key, value and output), and in the feed-forward part one of $d\times4d$ and one of $4d\times d$. Together this is $4d^2+8d^2=12d^2$ multiplications per token, each followed by an addition.

Each token is compared with each other token. This needs $N^2$ comparisons of $d$ numbers, and then again $N^2d$ operations to collect the values, together $2N^2d$.

So the number of multiply-add operations is

```math
L\thinspace(12Nd^2+2N^2d).
```

With our numbers, the first part is $12\cdot12\cdot197\cdot768^2=1.67\cdot10^{10}$ and the second $12\cdot2\cdot197^2\cdot768=0.07\cdot10^{10}$. The sum is 17.4 billion.

Here we must mention a common mistake. Papers often write “17 billion FLOPs” and mean multiply-adds. The data sheet of an accelerator, however, counts the multiplication and the addition separately. One multiply-add is two **FLOPs**, floating-point operations. In the units of the data sheet, one picture costs $3.5\cdot10^{10}$. Whoever forgets the factor buys half of the machines that are needed.

An accelerator that really sustains $4\cdot10^{14}$ FLOPs per second, which is an assumption for our calculations, processes $4\cdot10^{14}/(3.5\cdot10^{10})\approx11{,}500$ pictures per second in large batches. One billion pictures per day are $10^9/86{,}400\approx11{,}600$ per second. So for a billion pictures a day, a single such accelerator would be nearly enough on average, and perhaps three or four at the busiest hour. This often surprises people. With small encoders, the model is rarely the problem.

### Doubling the side costs more than four times

**Resolution** is the strongest lever for cost and accuracy. If we double the side of the picture, there are four times as many squares. The first part of the formula, which is proportional to $N$, grows by 4. The second is proportional to $N^2$ and grows by 16. For a convolutional network, only the factor 4 appears, because each pixel is compared only with its neighbours.

```python
# What a vision transformer costs, and which stage limits the line.
def vit(side, patch=16, width=768, layers=12):
    """Multiply-accumulate operations of the transformer blocks."""
    tokens = (side // patch) ** 2 + 1
    mix_channels = 12 * tokens * width ** 2
    mix_tokens = 2 * tokens ** 2 * width
    return tokens, layers * (mix_channels + mix_tokens), mix_tokens * layers

base = vit(224)[1]
for side in (224, 448, 896):
    tokens, macs, attention = vit(side)
    print(f"side {side}: {tokens:5d} tokens, {macs / 1e9:6.1f} billion multiply-adds, "
          f"{macs / base:5.1f} times the first, attention {attention / macs:.0%}")

flops = 2 * base
chip = 4e14
print(f"{2 * base:.2e} FLOPs per image, {chip / flops:,.0f} images per second")

def line(stages):
    """Images per second of each stage; the slowest one decides."""
    slowest = min(stages, key=stages.get)
    return slowest, stages[slowest]

for servers in (1, 4, 10):
    stages = {"network": 60_000, "decode": 2_000 * servers, "model": 20_000}
    name, rate = line(stages)
    print(f"{servers:2d} decode servers: {rate:,} per second, limited by {name}, "
          f"accelerator busy {rate / stages['model']:.0%}")
```

| Side | Tokens | Multiply-adds in billions | Compared with 224 | Share of attention |
|---|---|---|---|---|
| 224 | 197 | 17.4 | 1.0 | 4% |
| 448 | 785 | 78.0 | 4.5 | 15% |
| 896 | 3,137 | 447.8 | 25.7 | 41% |

So one chooses the smallest resolution that still contains the information. For the question “is there a dog in this photo?” 224 pixels are usually enough. For reading a label, they are not. Large models for high resolution therefore let the tokens attend only inside small windows in most layers, which returns the factor to about four.

### The slowest station decides

The second half of the program looks at the whole line. If the stations work at the same time, like the people at an assembly line, the slowest one determines the speed. Suppose one server decodes 2,000 pictures per second with its processors, the network brings 60,000, and the accelerator could handle 20,000 with a small model. (These three numbers are assumptions.) With one decoding server, the accelerator waits 90 percent of the time. Only ten decoding servers keep it busy. Buying a second accelerator would change nothing at all.

This is why **decoding** is often the real bottleneck. There are four remedies. Special decoders built into many accelerators can do the work, for JPEG as well as for video. Decoding at a reduced size saves part of it. The pictures can be stored once in a small size, so that later runs need not begin with the large files. And the resizing can move to the accelerator, so that not all pixels go through the processor. To find the bottleneck one does not guess. One measures each station alone, with the others switched off or replaced by dummies, and looks at which one is busy all the time.

## Classification and detection services

### Three kinds of answers

A vision model can answer at three levels of detail. **Classification** gives one answer for the whole picture: “this parcel is damaged” or “this photo shows a red dress”. **Object detection** says what is where. It returns a list of rectangles, called **bounding boxes**, each with a class and a **confidence**, a number between 0 and 1. **Segmentation** answers for every pixel: this pixel belongs to the parcel, that one to the belt. The result is a **mask**, a picture made of yes and no.

More detail costs more: in calculation, and even more in labelling. A click for a class needs a second or two, a box perhaps half a minute, an exact outline several minutes. So one takes the coarsest answer that is sufficient. To let a flap open, a class is enough. To know which of two boxes is damaged, one needs boxes. To measure the area of a stain, or to remove the background from a product photo, one needs masks.

Online platforms run many classifiers over each picture. Some describe the content for search and recommendation, for example the type of product, the colour and the style. Some judge the quality: is the picture blurred, too small, or does it carry a watermark? Others look for violations of the rules, such as nudity, violence, weapons or drugs (Chapter 81).

### One backbone, many heads

Suppose the depot wants to know twelve things about each parcel: damaged, wet, open, wrongly taped, marked as fragile, and so on. With twelve separate networks, each picture is processed twelve times. But the lower layers of all these networks do much the same work. They find edges, corners, textures and parts.

**One backbone, many heads** uses this. A large shared network, the **backbone**, turns the picture into a vector or a grid of vectors, the **embedding**. For each question there is a small **head**, often only one matrix (a *linear probe*) or a tiny network with two layers. If the backbone needs 17.4 billion multiply-adds, a head with one output needs 768. Twelve questions cost practically the same as one. A second advantage concerns people. A team can train a new head on stored embeddings within minutes, without touching the pictures, and without disturbing the other teams.

The disadvantage is that all depend on one thing. If the backbone is changed, all heads must be trained and tested again, because the numbers in the embedding have a new meaning. And some tasks are served badly by a shared embedding. A network with an input of 224 pixels cannot see a crack of 3 millimetres. **Specialized models** therefore remain necessary for small objects, for text in pictures, and for rare categories where almost nothing may be missed.

### Boxes that overlap

How does one say that a reported box fits the true one? The usual measure is **intersection over union**, or IoU. It is the area that both boxes have in common, divided by the area that they cover together. Let one box have the corners $(0,0)$ and $(10,10)$, and the other $(5,5)$ and $(15,15)$. The common part is $5\cdot5=25$. Together they cover $100+100-25=175$. The 25 are subtracted, because otherwise they would be counted twice. So the IoU is $25/175=0.14$. Identical boxes have 1, separate ones 0. Notice how strict the measure is: a box that is moved by a third of its width, $400/3$ pixels for a box of 400, has an IoU of only $0.5$.

Many detectors report the same object several times with slightly different boxes. The usual remedy is **non-maximum suppression**, or NMS. Take the box with the highest confidence and keep it. Remove all boxes of the same class whose IoU with it is above a limit, for example 0.5. Then take the best of the remaining ones, and so on. An example: three boxes with the confidences 0.9, 0.8 and 0.7. The second has an IoU of 0.7 with the first, the third 0.1. The first is kept, the second removed, the third kept. The weakness of NMS is visible here, too. If two parcels really lie so close that their boxes overlap by more than the limit, one of them disappears. Some newer detectors, based on the idea of DETR, are trained so that each object is reported only once, and then no NMS is needed. The authors of RT-DETR (2023) name NMS as a disadvantage for both speed and accuracy in real-time detectors. Chapter 50 explains these detectors.

### From confidence to action

A detector reports “damaged, 0.35”. Should the flap open? This depends on what the errors cost. Let $p$ be the true probability of damage. If we send a good parcel to a person for inspection, it costs $c_{\text{FP}}$ (a **false positive**). If we let a damaged one pass, it costs $c_{\text{FN}}$ (a **false negative**). Opening the flap has the expected cost $(1-p)\thinspace c_{\text{FP}}$, and doing nothing costs $p\thinspace c_{\text{FN}}$. We open it if the first is smaller:

```math
(1-p)\thinspace c_{\text{FP}}< p\thinspace c_{\text{FN}}\quad\Longleftrightarrow\quad p>\frac{c_{\text{FP}}}{c_{\text{FP}}+c_{\text{FN}}} .
```

An inspection may cost 0.50 euros and an undetected damage 20 euros. Then the threshold is $0.5/20.5=0.024$. We should act at a probability of 2.4 percent. People often choose 0.5, because it looks natural. It would be right only if both errors cost the same.

Two warnings belong to this formula. The confidence of a network is not automatically a probability. It must be **calibrated**, which means that among all cases with confidence 0.3, about 30 percent are really damaged (Chapter 11). And the threshold is chosen per class, because a forgotten “fragile” costs something else than a forgotten “dangerous goods”.

### A cheap look first: the cascade

Most parcels are obviously fine. Must all of them be examined by the expensive model? A **cascade** puts a cheap model in front. It sees everything, and passes on only the uncertain or suspicious cases. If the cheap model costs $c_1$, the expensive one $c_2$, and a share $q$ is passed on, each picture costs on average

```math
c_1+q\thinspace c_2 .
```

With $c_1=1$, $c_2=50$ and $q=0.1$ this is $1+5=6$ instead of 50.

The price is paid in recall. A damaged parcel is found only if *both* models say so. If the cheap one keeps 95 percent of the damaged parcels, and the expensive one finds 90 percent of those, the cascade finds $0.95\cdot0.90=85.5$ percent. No second model can bring back what the first one has thrown away. The product of the two rates is only correct if the models make their errors independently. In reality, a picture that is difficult for one is often difficult for the other. The simulation contains such shared difficulty.

```python
import numpy as np

# A cascade: a cheap check sees everything, an expensive one only what is left.
rng = np.random.default_rng(5)
N = 400_000
damaged = rng.random(N) < 0.01
hidden = rng.normal(size=N)
# Both models are partly confused by the same pictures (the shared part).
cheap = 2.0 * damaged + 0.6 * hidden + 0.8 * rng.normal(size=N)
strong = 4.0 * damaged + 0.6 * hidden + 0.8 * rng.normal(size=N)
COST_CHEAP, COST_STRONG = 1.0, 50.0
ALARM = np.quantile(strong[~damaged], 0.998)

def report(name, asked, cost):
    alarm = asked & (strong > ALARM)
    print(f"{name:24s} strong model sees {asked.mean():6.1%}, "
          f"cost per image {cost:5.1f}, damage found {alarm[damaged].mean():.1%}, "
          f"false alarms {alarm[~damaged].mean():.2%}")

report("strong model alone", np.ones(N, bool), COST_STRONG)
for keep in (0.999, 0.99, 0.95, 0.80):
    # Threshold of the cheap model: keep this share of the damaged parcels.
    asked = cheap > np.quantile(cheap[damaged], 1 - keep)
    report(f"cheap keeps {keep:.1%}", asked, COST_CHEAP + asked.mean() * COST_STRONG)
```

| The cheap model keeps | Pictures for the strong model | Cost per picture | Damage found |
|---|---|---|---|
| (no cheap model) | 100% | 50.0 | 87.2% |
| 99.9% of the damaged ones | 89.9% | 45.9 | 87.2% |
| 99% | 62.1% | 32.1 | 86.7% |
| 95% | 37.1% | 19.6 | 83.8% |
| 80% | 13.0% | 7.5 | 72.4% |

With the setting of 95 percent, the product rule would predict $0.95\cdot0.872=82.8$ percent. We get 83.8, because the models share part of their difficulties: some of the parcels lost by the first would also have been lost by the second. The table shows the real decision. Between 100 and 99 percent, one saves a third of the cost and loses half a percentage point. Between 95 and 80 percent, one saves again more than half and loses eleven points. The threshold of the first stage is therefore set by its recall, and never by its accuracy. The idea is old. The system *NoScope* (2017) searched automatically for such cascades for fixed cameras. It combined small models that were specialized on one camera with a test for whether anything had changed since the last picture. It reported 265 to 15,500 times real-time speed, with an accuracy within 1 to 5 percent of the best neural networks of that time. For policy decisions on a platform, the expensive last stage today can be a large multimodal model that reads the text of the rules (Chapter 81).

### Classes that nobody has trained

A normal classifier knows only the classes from its training. Tomorrow, a new kind of forbidden object appears, and there are no labelled examples. **Open-vocabulary** models help here. They compare pictures with text. The best known way comes from CLIP (2021), which was trained on 400 million pairs of pictures and captions from the internet. It has two networks: one turns a picture into a vector, the other a text into a vector of the same length. Matching pairs were pulled together, others pushed apart. How this training works we calculate in the section on visual search.

To classify a picture, one writes a sentence for each class: “a photo of a torn box”, “a photo of an intact box”. One calculates the similarity of the picture to each sentence, and takes the largest. Suppose the similarities are 0.29 and 0.26. The model multiplies them by a fixed number, learned in training, say 100, and applies the softmax function: $e^{29}/(e^{29}+e^{26})=1/(1+e^{-3})=0.95$. So a small difference in similarity becomes a clear answer. This is called **zero-shot** classification, because no example of the task was needed. The same idea exists for boxes. Grounding DINO (2023) and YOLO-World (2024) are detectors that receive the wanted object as a text.

The advantage is speed of reaction: a new category in one minute. The disadvantage is lower and less predictable accuracy on well-defined classes. The authors of RF-DETR (2025) write that open-vocabulary detectors often fail to generalize to real-world data sets with classes that are not typically found in their pre-training. A usual way in practice is therefore to let the open model propose examples, to have people check them, and to train a small special model with these labels. The open model is the teacher and the filter, not the final worker.

### Preserve small objects with overlapping crops

Back to the cross of 24 pixels. The detector takes 640 by 640 pixels. If the whole picture with its width of 1,920 is shrunk to 640, the cross has $24\cdot640/1920=8$ pixels. Suppose tests have shown that the detector is reliable for this mark only from 16 pixels on. Then the cheap way is closed.

The alternative is to leave the picture at full size and to cut it into parts of 640 by 640, so-called **crops** or tiles. Each is examined separately. The danger lies at the borders. If the cross lies exactly on a cut, each neighbour sees only half of it. So the parts must overlap. By how much?

Look at one direction only. The crops have length $C$, and a new one begins every $T$ pixels, with $T< C$. Two neighbours overlap by $C-T$. Claim: every object whose width $w$ is at most $C-T$ lies completely inside at least one crop. Proof: take an object that begins at position $x$. If it ends before the end of the first crop, it is inside. Otherwise it crosses the end of that crop, which lies at $C$. So $x+w>C$, and thus $x>C-w\ge C-(C-T)=T$. The object begins after the start $T$ of the second crop. It ends at $x+w$, and this is before the end $T+C$ of the second crop as long as $x\le T+C-w$. If not, the same argument begins again with the second and the third crop. The very last crop, which ends at the border of the picture, overlaps its neighbour even more, so the argument holds there, too. This guarantee is used separately for the horizontal and the vertical direction.

With $C=640$ and $T=512$ the overlap is 128 pixels, much more than 24. The horizontal starts are 0, 512 and 1,024. The last crop would end at 1,664, so one more is added that ends exactly at the border, with the start $1920-640=1{,}280$. Vertically we get 0 and 440. Together $4\cdot2=8$ crops. The model works eight times as much as for one shrunken picture.

The crops see each object in their own coordinates. An object at $(100,50)$ in the crop that begins at $(512,440)$ lies at $(612,490)$ in the picture. After this shift, the lists of all crops are combined. In the overlaps, the same object appears twice. Here the ordinary NMS has a gap. A large object is cut by a border: one crop sees it completely, its neighbour sees only a half. The IoU of the whole box and its half is only 0.5, and of a third only 0.33. So the fragment survives. It is better to divide the intersection by the area of the *smaller* box. A fragment that lies completely inside the whole box then gets the value 1 and disappears.

```python
import numpy as np

# Overlapping crops: where they start, what they guarantee, how to merge.
def starts(length, crop, step):
    """Regular starts, plus one crop that ends exactly at the border."""
    if length <= crop:
        return [0]
    regular = list(range(0, length - crop, step))
    return regular + [length - crop]

xs, ys = starts(1920, 640, 512), starts(1080, 640, 512)
print("x starts", xs, " y starts", ys, " crops", len(xs) * len(ys))

def whole_in_some_crop(width, length=1920, crop=640, step=512):
    """Is a mark of this width complete in at least one crop, wherever it lies?"""
    s = starts(length, crop, step)
    return all(any(a <= x and x + width <= a + crop for a in s)
               for x in range(length - width + 1))

print("widest mark that is never cut:",
      max(w for w in range(1, 641) if whole_in_some_crop(w)))

def overlap(a, b, by):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(0, w) * max(0, h)
    area = [(r[2] - r[0]) * (r[3] - r[1]) for r in (a, b)]
    return inter / (sum(area) - inter if by == "union" else min(area))

def merge(boxes, by, limit=0.5):
    """Non-maximum suppression; the largest box is taken first."""
    left, kept = sorted(boxes, key=lambda r: -(r[2] - r[0]) * (r[3] - r[1])), []
    while left:
        kept.append(left.pop(0))
        left = [r for r in left if overlap(kept[-1], r, by) < limit]
    return kept

# A crop reports the visible part of an object if at least a third is visible.
rng = np.random.default_rng(6)
for size in (60, 120, 200, 400):
    counts = {"union": [], "smaller": []}
    for _ in range(300):
        x, y = rng.integers(0, 1920 - size), rng.integers(0, 1080 - size)
        found = []
        for a in xs:
            for b in ys:
                box = (max(x, a), max(y, b),
                       min(x + size, a + 640), min(y + size, b + 640))
                w, h = box[2] - box[0], box[3] - box[1]
                if w > 0 and h > 0 and w * h >= size * size / 3:
                    found.append(box)
        for by in counts:
            counts[by].append(len(merge(found, by)))
    print(f"object {size:3d} pixels: boxes per object after merging by "
          f"IoU {np.mean(counts['union']):.2f}, "
          f"by share of the smaller box {np.mean(counts['smaller']):.2f}")
```

| Size of the object | Boxes per object, merged with IoU | Merged with the share of the smaller box |
|---|---|---|
| 60 | 1.03 | 1.00 |
| 120 | 1.13 | 1.00 |
| 200 | 1.26 | 1.00 |
| 400 | 1.61 | 1.05 |

The program tests all positions one after the other and finds that marks up to 129 pixels are never cut. The proof promised 128. The difference comes from the whole numbers: a mark of 129 pixels that begins at pixel 511 just fits into the first crop, and one that begins at 512 into the second. For objects of 400 pixels there remain a few double boxes, namely fragments in different crops of which none contains the whole object. If large objects matter, one adds one run over the shrunken whole picture. It finds the large ones, and the crops find the small ones.

Is the effort worth it? For aerial photos, the authors of the method *SAHI* (Slicing Aided Hyper Inference, 2022) report that slicing raised the average precision of three detectors by 5.1 to 6.8 percent without new training, and by 12.7 to 14.5 percent together with training on slices. For the depot there is a cheaper idea. A first quick run on the shrunken picture finds the parcels, which are large. Then only the crops that contain a parcel are examined at full size. If a parcel covers a fifth of the picture, most of the work disappears. Also remember what the guarantee says and what it does not. It says that the mark is completely contained in some crop. The model may still need more surroundings, or be wrong. So one compares the complete chain, with a separate count for small and large objects and for objects near the seams.

## Following a parcel from picture to picture

### Why single pictures are not enough

The camera sees each parcel in more than twenty successive pictures. A detector that looks at each picture alone reports “one parcel” more than twenty times. How many parcels were there? To answer, the system must know that the box in picture 17 is the same object as the box in picture 16. This is called **tracking**, and the sequence of boxes that belong to one object is a **track**.

Tracks have three uses. One can *count* objects. One can *combine* the evidence: if the cross was seen in 15 of 20 pictures, it is surely there. And one can *order* things in time: the parcel was still intact at 10:03:05 and torn at 10:03:07.

The usual method is **tracking by detection**. In each picture, the detector delivers boxes. Then the boxes are assigned to the existing tracks. What fits is appended. A box without a track begins a new one. A track without a box survives for a short while, because the detector may have missed the object once, and is then closed.

### How many pictures per second does tracking need?

What does “fits” mean? The simplest rule is the IoU between the last box of the track and the new box. Let a parcel have width $w$, and let it move by $s$ pixels between two pictures. The two boxes have the same height, which cancels. In common they have $w-s$, together they cover $w+s$. So

```math
\text{IoU}=\frac{w-s}{w+s} .
```

If we demand at least a value $\theta$, we can solve for $s$. From $w-s\ge\theta(w+s)$ follows $w(1-\theta)\ge s(1+\theta)$, so $s\le w\thinspace(1-\theta)/(1+\theta)$. And since the step is the speed $v$ divided by the frame rate, the smallest frame rate is

```math
\text{fps}\ge\frac{v}{w}\cdot\frac{1+\theta}{1-\theta} .
```

Our belt moves 2,000 pixels per second, and a typical parcel is 400 pixels wide. For $\theta=0.5$ we need $5\cdot3=15$ pictures per second, for $\theta=0.2$ we need $5\cdot1.5=7.5$. Below that, the chain breaks, and worse: the new box may overlap better with the *next* parcel than with its own. This formula is a good answer to the frequent question of how far one can reduce the frame rate.

### Predict before you compare

There is a way to get along with fewer pictures. Parcels do not jump. If one knows where a parcel was and how fast it moves, one can calculate where it must be now, and compare the new box with this **prediction** instead of the old position. On a belt the speed is known. For people or cars it is estimated from the track itself. One keeps an estimate of position and speed, predicts, compares with the new box, and corrects both by a part of the difference. A tiny example in one dimension: the estimate is position 100 and speed 20 per picture. The prediction is 120. The detector says 126. The difference is 6. We trust the measurement by half and add 3 to the position: 123. We also correct the speed by a smaller part, for instance a tenth of 6: 20.6. The **Kalman filter** does the same, and calculates the best shares from the uncertainties of the prediction and of the measurement. (Chapter 155 derives it.) The well-known tracker *SORT* (2016) consists of just this filter and an assignment.

The **assignment** must be solved for all boxes together. Suppose two tracks and two boxes have the IoU values

| | Box 1 | Box 2 |
|---|---|---|
| Track A | 0.60 | 0.55 |
| Track B | 0.50 | 0.05 |

If track A takes its best box first, it gets box 1, and track B must take box 2 with 0.05, a sum of 0.65. If A takes box 2 and B box 1, the sum is $0.55+0.50=1.05$. The second solution is clearly more plausible. The **Hungarian algorithm** finds the assignment with the largest sum without trying all possibilities. In Python it is available as `linear_sum_assignment`.

The program simulates two minutes at the belt. The detector finds each visible parcel with a probability of 92 percent, and its boxes are inaccurate by some pixels. We count all tracks with at least two boxes, at different frame rates, with and without prediction.

```python
import numpy as np
from scipy.optimize import linear_sum_assignment

# Parcels move over the belt at 2,000 pixels per second. Count each one once.
SPEED = 2000.0

def make_belt(seconds, rng):
    """Parcels: moment at which the front enters, width, top, height."""
    parcels, t = [], 0.5
    while t < seconds - 3:
        w = rng.uniform(250, 450)
        parcels.append((t, w, rng.uniform(100, 600), rng.uniform(200, 350)))
        # The next front enters after this parcel plus a small gap.
        t += (w + rng.uniform(60, 400)) / SPEED
    return parcels

def visible(parcels, t):
    """True boxes in the picture at time t, with the number of the parcel."""
    out = []
    for i, (t0, w, y, h) in enumerate(parcels):
        front = SPEED * (t - t0)
        x1, x2 = max(front - w, 0), min(front, 1920)
        if x2 - x1 > 0.5 * w:
            out.append((i, np.array([x1, y, x2, y + h])))
    return out

def iou_table(a, b):
    a, b = np.asarray(a, float)[:, None], np.asarray(b, float)[None]
    wh = np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])
    inter = wh.clip(0).prod(-1)
    area = lambda r: (r[..., 2] - r[..., 0]) * (r[..., 3] - r[..., 1])
    return inter / (area(a) + area(b) - inter)

def count(parcels, fps, predict, rng, seconds, patience=0.25):
    tracks, finished, changes, owner = [], 0, 0, {}
    for t in np.arange(0, seconds, 1 / fps):
        seen = [(i, b + rng.normal(0, 6, 4)) for i, b in visible(parcels, t)
                if rng.random() < 0.92]
        shift = np.array([SPEED / fps, 0, SPEED / fps, 0]) if predict else 0
        for k in tracks:
            k["box"] = k["box"] + shift
        pairs = []
        if tracks and seen:
            table = iou_table([k["box"] for k in tracks], [b for _, b in seen])
            rows, cols = linear_sum_assignment(-table)
            pairs = [(r, c) for r, c in zip(rows, cols) if table[r, c] > 0.2]
        for r, c in pairs:
            i, box = seen[c]
            tracks[r].update(box=box, last=t, hits=tracks[r]["hits"] + 1)
            changes += tracks[r]["parcel"] != i
            tracks[r]["parcel"] = i
        for c in set(range(len(seen))) - {c for _, c in pairs}:
            tracks.append(dict(box=seen[c][1], last=t, hits=1, parcel=seen[c][0]))
        old = [k for k in tracks if t - k["last"] > max(patience, 1.5 / fps)]
        finished += sum(k["hits"] >= 2 for k in old)
        tracks = [k for k in tracks if not any(k is o for o in old)]
    return finished + sum(k["hits"] >= 2 for k in tracks), changes

belt = make_belt(120, np.random.default_rng(7))
print(f"{len(belt)} parcels in 2 minutes")
for fps in (30, 15, 10, 6, 4):
    row = []
    for predict in (False, True):
        c, s = count(belt, fps, predict, np.random.default_rng(8), 120)
        row.append(f"{'with' if predict else 'without'} prediction: "
                   f"count {c:4d}, mixed-up parcels {s:3d}")
    print(f"{fps:2d} frames/s, step {SPEED / fps:4.0f} pixels | " + " | ".join(row))
```

| Pictures per second | Movement between two pictures | Count without prediction | Mixed up | Count with prediction | Mixed up |
|---|---|---|---|---|---|
| 30 | 67 | 429 | 41 | 406 | 0 |
| 15 | 133 | 596 | 243 | 406 | 0 |
| 10 | 200 | 627 | 852 | 406 | 0 |
| 6 | 333 | 543 | 1,091 | 405 | 0 |
| 4 | 500 | 365 | 742 | 403 | 0 |

There were 406 parcels, 3.4 per second. (In ten hours of work, this gives about 120,000 per belt, and 1.2 million for the ten belts of the depot.) Without prediction, the count is 6 percent too high already at 30 pictures per second, and at 10 pictures per second it is wrong by more than half. “Mixed up” counts how often a track jumped from one parcel to another. The most treacherous row is the last one: with 365, the count without prediction looks almost reasonable, but it is an accident. Two errors nearly cancel each other. Never judge a tracker by the total count alone.

With prediction, 6 pictures per second are nearly as good as 30. This is a saving of 80 percent of the detector's work, bought with one addition per track. But the example is friendly: the speed is constant and known. If the belt stops, the prediction runs on without the parcel. So a real system reads the speed from the motor or estimates it from the pictures.

### What else can go wrong

An object can disappear behind another one. This is an **occlusion**. The track must be continued blindly for some time. If the patience is too short, the object gets a new number when it reappears. If it is too long, an old track catches a new object. Boxes with low confidence should not be thrown away too early, because a half-hidden object often has just such a low confidence. The tracker *ByteTrack* (2021) first assigns the confident boxes, and then tries to fit the weak ones to the remaining tracks. According to its authors, this improved nine different trackers. If objects look different, one can compare their appearance in addition, with an embedding for each box. For brown boxes this helps little, for people with different clothes a lot.

Two more uses save work. Between two detections one can let the tracker alone continue, so that the detector runs only on every third picture. And an expensive classifier should run once per *track* on the sharpest picture, not once per picture. If each parcel is visible in 23 pictures, this saves 22 of 23 calls. The measures for trackers (MOTA, IDF1, HOTA) are explained in Chapter 50 with examples by hand.

## Several cameras

### From pixels to millimetres

One camera sees only two metres of the belt. A second one hangs three metres further on. To pass a parcel from one to the other, both must speak a common language. Pixels are useless for this, because pixel 500 means something else in each camera. The common language is a coordinate system on the belt, in millimetres.

If a camera looks straight down, the translation is simple: shift and scale. Usually it is mounted at an angle. Then what is further away appears smaller, and a rectangle on the belt becomes an irregular quadrilateral. For points that lie on one *plane*, there is an exact formula even then:

```math
X=\frac{h_1u+h_2v+h_3}{h_7u+h_8v+h_9},\qquad Y=\frac{h_4u+h_5v+h_6}{h_7u+h_8v+h_9} .
```

Here $(u,v)$ is the pixel and $(X,Y)$ the place on the belt. The nine numbers form a table of 3 by 3, called a **homography**. The denominator does what perspective does: it makes far things smaller. (Chapter 51 derives it.) If all nine numbers are doubled, nothing changes, so there are only eight unknowns. Each known point gives two equations. Four points are enough, for example the painted corners of a rectangle on the belt. If we multiply by the denominator, the equations become linear in the unknown numbers: $h_1u+h_2v+h_3-X(h_7u+h_8v+h_9)=0$. The program solves them in this form. Finding these numbers is called **calibration**. It must be repeated when somebody bumps into the camera, and somebody always does. So a good system looks for the painted marks every day and raises an alarm if they have moved.

The formula holds only for the plane of the belt. The top of a box is higher, and this produces an error that many overlook. Let the camera hang at height $H$, straight above some place, and let a corner of the box have height $h$ and the horizontal distance $d$ from that place. The line of sight through this corner continues down to the belt. By similar triangles, it meets the belt at the distance $d\cdot H/(H-h)$. We believe that the corner is there. The error is

```math
d\thinspace\frac{H}{H-h}-d=d\thinspace\frac{h}{H-h} .
```

With $H=1500$, $h=300$ and $d=500$ mm this is $500\cdot300/1200=125$ mm. This is more than many gaps between parcels. The effect is called **parallax**. One can use the lower edge of the box, measure the height with a second camera or a depth sensor, or mount the camera higher.

### Two clocks

A parcel that leaves camera A at the time $t$ reaches camera B 1.5 seconds later. To match the two lists, the times must be comparable. But each camera has its own clock. At 2 metres per second, a clock error of 10 ms is a position error of 20 mm. That is harmless. An error of 200 ms is 400 mm, a whole parcel.

Clocks do not only have a constant difference, an **offset**. They also run at slightly different speeds. This is the **drift**. With a drift of 20 millionths, two clocks move apart by $20\cdot10^{-6}\cdot86{,}400=1.7$ seconds per day. Computers in a network therefore correct their clocks continuously by exchanging time messages, with protocols such as NTP (typically accurate to some milliseconds) or PTP (much more accurate, with suitable hardware). The best solution is a common electrical signal that triggers all cameras at the same moment. And the time stamp must be set when the picture is *taken*, not when it arrives at the server.

If the clocks cannot be trusted, the data themselves help. The gaps between parcels are irregular, like a barcode. If one shifts the list of camera B by different delays, then at the right delay most parcels of B find a partner in A. The program does this. The two cameras measure the time with an error of 30 ms and the position across the belt with 25 mm.

```python
import numpy as np
from scipy.optimize import linear_sum_assignment

# From pixels to belt coordinates, and from one camera to the next.
def fit_plane(pixels, belt):
    """The 3 x 3 matrix that maps pixels to belt coordinates (4 or more points)."""
    rows = []
    for (u, v), (x, y) in zip(pixels, belt):
        rows.append([u, v, 1, 0, 0, 0, -x * u, -x * v, -x])
        rows.append([0, 0, 0, u, v, 1, -y * u, -y * v, -y])
    return np.linalg.svd(np.array(rows, float))[2][-1].reshape(3, 3)

def to_belt(M, u, v):
    a, b, c = M @ np.array([u, v, 1.0])
    return a / c, b / c

# Four painted corners of a rectangle of 1,000 x 600 mm, seen by a tilted camera.
corners_px = [(400, 300), (1500, 280), (1700, 900), (250, 930)]
corners_mm = [(0, 0), (1000, 0), (1000, 600), (0, 600)]
M = fit_plane(corners_px, corners_mm)
print("corner back on the belt:", np.round(to_belt(M, 1700, 900), 3))
print("picture centre (960, 540) lies at",
      np.round(to_belt(M, 960, 540), 1), "mm")

rng = np.random.default_rng(9)

def handover(clock_error, correct, trials=200, size=30):
    """Camera B sees each parcel 1.5 s after camera A. Match the two lists."""
    good = 0
    for _ in range(trials):
        t_a = np.cumsum(rng.uniform(0.12, 0.45, size))
        y = rng.uniform(100, 900, size)
        t_b = t_a + 1.5 + clock_error + rng.normal(0, 0.03, size)
        y_b = y + rng.normal(0, 25, size)
        lag = 1.5
        if correct:
            # Try many delays; the right one lets most parcels find a partner.
            tries = np.arange(0.9, 2.1, 0.01)
            gap = np.abs(t_b[None, :, None] - t_a[None, None, :] - tries[:, None, None])
            near = (gap < 0.05) & (np.abs(y_b[:, None] - y[None, :]) < 60)
            lag = tries[near.any(2).sum(1).argmax()]
        cost = (((t_b[:, None] - t_a[None, :] - lag) / 0.03) ** 2
                + ((y_b[:, None] - y[None, :]) / 25) ** 2)
        rows, cols = linear_sum_assignment(np.minimum(cost, 50))
        good += (rows == cols).sum()
    return good / trials / size

for error in (0.0, 0.05, 0.2, 0.4):
    print(f"clock error {error * 1000:3.0f} ms: matched correctly "
          f"{handover(error, False):.1%} as it is, "
          f"{handover(error, True):.1%} after estimating the delay")
```

| Clock error | Correctly matched as it is | After estimating the delay |
|---|---|---|
| 0 ms | 100.0% | 100.0% |
| 50 ms | 100.0% | 100.0% |
| 200 ms | 57.9% | 100.0% |
| 400 ms | 28.3% | 100.0% |

At 200 ms, more than 40 percent of the parcels would get the label of a neighbour. Nothing in the output would show it, because each parcel does have a partner. This is why one should always look at the size of the remaining differences, and not only at whether all were matched. The first lines of the output show the calibration: the corner of the rectangle is found again exactly, and the middle of the picture lies at 499 by 281 mm. In the centre of the picture we would perhaps have expected 500 by 300. The difference is the perspective.

### Two witnesses are better than one

If two cameras look at the same parcel from different sides, their evidence can be combined. Suppose 1 percent of the parcels are damaged. Each camera reports 90 percent of the damaged ones and, by mistake, 2 percent of the good ones. A report is therefore $0.90/0.02=45$ times more frequent with a damaged parcel than with a good one. This number is the **likelihood ratio**.

It is easiest to calculate with **odds**, that is, probability divided by counter-probability. Before any report, the odds are $0.01/0.99=0.0101$. One report multiplies them by 45: $0.4545$. As a probability this is $0.4545/1.4545=0.31$. Even after an alarm, the parcel is intact with 69 percent. The second report multiplies by 45 again: $20.45$, or a probability of $0.95$. Two reports are convincing where one was not.

This multiplication requires that the errors of the two cameras are independent. If both are fooled by the same printed crack on the box, the second report says nothing new. Cameras from different sides, or with different light, are therefore worth more than two identical ones side by side. One checks the assumption on data: how often do both raise a false alarm, compared with $0.02\cdot0.02$?

Larger places such as warehouses, shops or road crossings have dozens of cameras with little overlap. There one also uses appearance, that is an embedding of each person or object, together with the possible walking times between the cameras. The task is called **re-identification**. For people it is a sensitive matter. We come to this in the section on privacy.

## Quality control: finding what is rare

### Few faults, many false alarms

The damage check is the typical task of **visual inspection** in industry. Its first difficulty is that faults are rare. A question of this kind is reported from interviews *(Reported: Apple, PracHub, page of 2026, in our wording.)* Of all photos, 5 percent are blurred. A detector finds 90 percent of the blurred ones and wrongly reports 10 percent of the sharp ones. A photo is reported. What is the probability that it is really blurred?

Take 1,000 photos. 50 are blurred, and 45 of them are reported. 950 are sharp, and 95 of them are reported. So there are 140 reports, of which 45 are correct: $45/140=0.32$. Two of three alarms are false, although the detector sounds good. As a formula, with the share $\pi$ of faults, the hit rate $r$ and the false alarm rate $a$:

```math
\text{precision}=\frac{\pi r}{\pi r+(1-\pi)\thinspace a} .
```

For the depot with $\pi=0.01$, $r=0.9$ and $a=0.02$ we get $0.009/(0.009+0.0198)=0.31$. This is the same number as with the odds above, as it must be. If only one parcel in a thousand is damaged, it is $0.0009/(0.0009+0.01998)=0.043$. With the same model, 96 percent of the alarms are now false. People at the belt stop taking them seriously after a day. So one always asks for the share of faults first, and one tests the model on data with the real share, or corrects for it.

In a factory, the two errors have names. A fault that gets through is an **escape**. A good part that is thrown out is **overkill**. The threshold is chosen with the cost formula from above, often with an additional condition, for example “at most 1 percent of the parcels may go to inspection, because there is only one inspector”.

### How many tests prove that it works?

A supplier says: “Our system found all 100 damaged test parcels.” What does this prove? Let the true rate of misses be $m$. The probability of missing none of $n$ is $(1-m)^n$. We ask for which $m$ this would still be as likely as 5 percent. We set $(1-m)^n=0.05$ and take logarithms: $n\ln(1-m)=\ln0.05=-3.0$. For small $m$, $\ln(1-m)\approx-m$. So

```math
m\approx\frac3n .
```

This is the **rule of three**. After 100 successes without a miss, the miss rate may still be 3 percent. To claim “below 0.1 percent” with this confidence, one needs 3,000 damaged parcels without a single miss. At one damaged parcel in a hundred, they are contained in 300,000 parcels. They pass through this depot in a few hours, but somebody has to look at all of them to find the damaged ones without the system's help. Such a calculation shows quickly which promises can be tested at all.

### Learning only from good examples

A new depot has a million pictures of intact parcels and twelve of damaged ones. A classifier cannot learn much from twelve examples, and the next damage will look different anyway. **Anomaly detection** turns the task around: learn what is *normal*, and report everything that is far away from it.

A simple and successful form works with small parts of the picture, the **patches**. Each patch is described by some numbers. In practice these come from a pretrained network, in our program there are four simple ones: the spread of the brightness, the mean change downwards and across, and the difference between the left and the right half. All patches from good pictures form a memory. For a new picture, one measures for each patch the distance to its nearest neighbours in the memory. The largest value is the score of the picture. This is the idea of *PatchCore* (2021), which in addition reduces the memory to a representative selection. On the benchmark MVTec AD its authors reached an AUROC of up to 99.6 percent. (The **AUROC** is the probability that a random faulty picture gets a higher score than a random good one.)

A second form replaces the memory by a bell curve, as in *PaDiM* (2020). One calculates the mean $\mu$ of the normal patches and their covariance matrix $\Sigma$, that is a table of how strongly each pair of numbers varies together. The score is the **Mahalanobis distance**

```math
D^2=(x-\mu)^{\mathsf T}\Sigma^{-1}(x-\mu) .
```

In one dimension this is $(x-\mu)^2/\sigma^2$, the squared number of standard deviations. If the brightness is normally $150\pm5$, then 165 has $D^2=9$. The matrix does this for all directions at once, and also takes into account that two numbers usually rise together. PaDiM fits a separate bell curve for each position of the picture, which is useful if the objects always lie in the same place.

```python
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

# Find damage although only undamaged cardboard was ever shown.
rng = np.random.default_rng(10)

def cardboard(damage=None, size=6):
    """96 x 96 grey picture with ribs, stains and grain; one optional fault."""
    yy, xx = np.mgrid[0:96, 0:96]
    img = 150 + 6 * np.sin(2 * np.pi * (yy + rng.uniform(0, 8)) / 8)
    img = img + 6 * gaussian_filter(rng.normal(size=(96, 96)), 12) * 24
    img = img + rng.normal(0, 4, (96, 96)) + rng.normal(0, 6)
    cy, cx = rng.integers(20, 76, 2)
    if damage == "tear":
        # A dark thin line across the ribs.
        img[cy - size:cy + size, cx - 1:cx + 1] -= 12
    if damage == "dent":
        # No sharp edge: light on one side and shadow on the other.
        d2 = (yy - cy) ** 2 + (xx - cx) ** 2
        img = img + 12 * (xx - cx) / size * np.exp(-d2 / (2 * size ** 2))
    return img

def patches(img, p=8):
    """Four numbers for each 8 x 8 patch, every 4 pixels."""
    cut = lambda x: sliding_window_view(x, (p, p))[::4, ::4].reshape(-1, p, p)
    down = np.abs(np.diff(img, axis=0, append=img[-1:]))
    across = np.abs(np.diff(img, axis=1, append=img[:, -1:]))
    grey = cut(img)
    tilt = grey[:, :, 4:].mean((1, 2)) - grey[:, :, :4].mean((1, 2))
    return np.stack([grey.std((1, 2)), cut(down).mean((1, 2)),
                     cut(across).mean((1, 2)), tilt], axis=1)

bank = np.concatenate([patches(cardboard()) for _ in range(100)])
centre, scale = bank.mean(0), bank.std(0)
tree = cKDTree((bank - centre) / scale)
inverse = np.linalg.inv(np.cov(bank.T))

def scores(img):
    f = patches(img)
    near = tree.query((f - centre) / scale, k=3)[0].mean(1).max()
    gauss = np.einsum("ij,jk,ik->i", f - centre, inverse, f - centre).max()
    whole = abs(img.mean() - 150)
    return near, gauss, whole

good = np.array([scores(cardboard()) for _ in range(200)])
for fault in ("tear", "dent"):
    for size in (4, 8, 12):
        bad = np.array([scores(cardboard(fault, size)) for _ in range(200)])
        auc = [(bad[:, None, j] > good[None, :, j]).mean() for j in range(3)]
        print(f"{fault}, size {size:2d}: nearest normal patch {auc[0]:.3f}, "
              f"bell curve {auc[1]:.3f}, mean brightness {auc[2]:.3f}")
limit = np.sort(good[:, 0])[-3]
print(f"limit {limit:.2f} lets 2 of 200 good parcels stop the belt")
```

| Fault | Size | Nearest normal patch | Bell curve | Mean brightness of the picture |
|---|---|---|---|---|
| thin tear | 4 | 0.977 | 0.977 | 0.48 |
| thin tear | 8 | 1.000 | 0.999 | 0.48 |
| soft dent | 4 | 0.984 | 0.985 | 0.48 |
| soft dent | 8 | 0.865 | 0.875 | 0.50 |
| soft dent | 12 | 0.735 | 0.740 | 0.49 |

Look at three things. The mean brightness of the whole picture finds nothing, because a small fault disappears in it. So one must look locally and take the maximum, not the average. The two methods are equally good here. And the *larger* dent is the more difficult one. It spreads the same difference in brightness over a wider area. Inside a patch of 8 pixels, its soft slope looks like the natural stains of the cardboard. The remedy is to use patches of several sizes. In a network, this means features from several layers.

These benchmark numbers should not be carried over to the depot. The authors of a newer data set, MVTec AD 2 (2025), point out that the old benchmarks are nearly exhausted, with leading models often less than one point apart. On their new pictures, with transparent and overlapping objects, difficult light and very small faults, the best methods stayed below 60 percent on average in a measure for finding the exact region (AU-PRO). They also contain changed light, and this is a common cause of failure in operation. A frozen model does not know the difference between “new” and “broken”.

### Keep the camera honest

Before the model judges the parcel, the system should judge the picture. Is it too dark? Is it blurred? Is there a dirty spot that stays at the same place while the parcels move? For sharpness, a simple measure is sufficient: calculate for each pixel how strongly it differs from the mean of its four neighbours, and take the variance of these values. A sharp picture has many strong differences, a blurred one few. If the value falls slowly over weeks, the lens is getting dirty.

A second habit comes from measurement technology. Every morning, some known parcels run over the belt: two intact ones and two with a known tear. If the system does not give the expected answers, nobody trusts it on that day. The test takes a minute and finds nearly everything: a turned camera, a broken lamp, a wrong model version, a missing calibration.

What happens to the reported parcels? They go to a person. Amazon described such a division in 2023, according to press reports: an imaging station at which articles were already checked for correctness was extended by a check for damage, and suspicious articles went to an employee for a closer look. The decision of this person is at the same time the best source of new labels. But remember that only *reported* parcels are checked in this way. To learn about the misses, one must also send a small random sample of the unreported ones to inspection. If 1 of 500 randomly inspected “good” parcels is damaged, and 100,000 parcels pass per day on one belt without a report, about 200 damaged ones escape every day.

## Visual search and image embeddings

### Finding a thing with a photo

Sometimes a parcel bursts open and its content falls out. The depot collects such things on shelves: gloves, lamps, toys, and each is photographed in front of a grey wall. Later, an owner sends a photo from home: “this is the lamp I sent”. Which of the 100,000 things on the shelves is it?

This is **visual search**: the question is a picture. Shops use it to find a product from a photo, Pinterest to find similar pictures, and search engines to recognize a building or a plant. Google wrote in February 2023 that its tool *Lens* was used more than ten billion times per month.

Comparing pixels does not help. The owner's photo has another light, another angle and a sofa in the background. We need a description that stays the same when the light changes, and that differs when the object differs. So a network, the **encoder**, turns each picture into a vector of, for example, 64 or 256 numbers, the embedding. Similar things should get vectors that point in similar directions. The similarity is measured by the **cosine** of the angle between them. If all vectors are scaled to length one, it is simply the sum of the products of the coordinates. For $(0.6,0.8)$ and $(0.8,0.6)$ it is $0.48+0.48=0.96$, nearly the same direction. For $(0.6,0.8)$ and $(-0.8,0.6)$ it is $-0.48+0.48=0$, a right angle.

The system then has the form that we know from Chapters 78 and 82. All catalogue pictures are embedded in advance and put into an index for nearest neighbours. A question is embedded at the moment when it arrives, and the index returns the closest entries.

### What should “similar” mean?

Here lies the real difficulty. For somebody looking for ideas, a similar lamp is a good answer. For the owner of the lost lamp it is a wrong one. The first is called similarity of *category or style*, the second is **instance-level** similarity: the same thing, photographed differently. General pretrained encoders are good at the first. For the second they must be trained further.

The training uses pairs: a studio photo and a user's photo of the *same* thing. A group of $B$ pairs forms one batch. For each user photo $i$, one calculates the similarity $s_{ij}$ to all $B$ studio photos and asks the model to choose the right one, $j=i$. This is an ordinary classification with $B$ classes. The loss is called **InfoNCE** or *contrastive loss*:

```math
\ell_i=-\ln\frac{e^{s_{ii}/\tau}}{\sum_{j=1}^{B}e^{s_{ij}/\tau}} .
```

The number $\tau$ is the **temperature**. Take three studio photos with the similarities 0.8 (the right one), 0.6 (a similar lamp) and 0.1 (a glove). With $\tau=0.1$, the three powers are $e^8=2981$, $e^6=403$ and $e^1=2.7$. The probability of the right one is $2981/3387=0.88$, and the loss is $-\ln0.88=0.13$. With $\tau=0.5$, the powers are $e^{1.6}=4.95$, $e^{1.2}=3.32$ and $e^{0.2}=1.22$, the probability is only $0.52$ and the loss 0.65. A small temperature sharpens the differences.

What does the training do with each picture? The derivative of the loss tells us. Write $p_j$ for the probability that the model gives to photo $j$. The loss is $-s_{ii}/\tau+\ln\sum_je^{s_{ij}/\tau}$. Differentiating with respect to the similarity of a wrong photo $j$ gives

```math
\frac{\partial\ell_i}{\partial s_{ij}}=\frac1\tau\cdot\frac{e^{s_{ij}/\tau}}{\sum_ke^{s_{ik}/\tau}}=\frac{p_j}{\tau} .
```

A positive derivative means that the similarity is pushed down. In our example with $\tau=0.1$, the similar lamp has $p=403/3387=0.119$ and is pushed with the force 1.19. The glove has $p=0.0008$ and is pushed with 0.008. The training works almost only on the wrong photos that look similar. These are called **hard negatives**. If the batch contains only gloves and lamps, the model quickly learns to distinguish gloves from lamps and then learns nothing more. So one puts similar products into the same batch on purpose, for example by asking the current index for the nearest wrong neighbours. One must take care that these “wrong” ones are not the same product from a second seller. Otherwise the model is punished for being right.

### Cut out the object first

A photo from home contains a room. If the whole photo is embedded, the vector describes the sofa, too. So a detector first finds the objects, the user taps on the right one (or the system takes the largest in the middle), and only this crop is embedded. The program tests both ideas: training on pairs and cropping. Each artificial “thing” is a coloured pattern of 4 by 4 fields. The studio photo shows it in the middle of a bright area, the user photo somewhere in a colourful clutter, in a different size and with a coloured light. 1,000 things that were never seen in training are searched.

```python
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Lost and found: match an owner's snapshot with the studio photo of the item.
torch.manual_seed(0)
torch.set_num_threads(4)
gen = torch.Generator().manual_seed(11)

def items(n):
    """An item is a coloured 4 x 4 pattern; some colours are shared by many."""
    palette = torch.rand(6, 3, generator=gen)
    return palette[torch.randint(0, 6, (n, 4, 4), generator=gen)].permute(0, 3, 1, 2)

def photo(pattern, owner):
    """32 x 32 photo: studio (plain, centred) or owner (clutter, light, shift)."""
    n = len(pattern)
    size = 20 if not owner else int(torch.randint(14, 23, (1,), generator=gen))
    obj = F.interpolate(pattern, size=(size, size), mode="nearest")
    if not owner:
        img = torch.full((n, 3, 32, 32), 0.95)
        y = x = 6
    else:
        clutter = torch.rand(n, 3, 8, 8, generator=gen)
        img = F.interpolate(clutter, size=(32, 32), mode="bilinear")
        light = 0.5 + 0.8 * torch.rand(n, 3, 1, 1, generator=gen)
        obj = obj * light
        y, x = [int(v) for v in torch.randint(0, 33 - size, (2,), generator=gen)]
    img[:, :, y:y + size, x:x + size] = obj
    img = img + 0.03 * torch.randn(img.shape, generator=gen)
    crop = F.interpolate(img[:, :, y:y + size, x:x + size], size=(32, 32),
                         mode="bilinear")
    return img, crop

def network():
    layers, c = [], 3
    for width in (32, 64, 128):
        layers += [nn.Conv2d(c, width, 3, 2, 1), nn.BatchNorm2d(width), nn.ReLU()]
        c = width
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(128 * 16, 64))

def train(which, steps=500, tau=0.1):
    """which = 0: whole photo, 1: cropped to the item. InfoNCE both ways."""
    net = network()
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    for _ in range(steps):
        p = items(64)
        a = F.normalize(net(photo(p, True)[which]), dim=1)
        b = F.normalize(net(photo(p, False)[which]), dim=1)
        table, right = a @ b.T / tau, torch.arange(64)
        loss = (F.cross_entropy(table, right) + F.cross_entropy(table.T, right)) / 2
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()

@torch.no_grad()
def recall(embed, which, n=1000):
    p = items(n)
    parts = [photo(p[i:i + 50], True)[which] for i in range(0, n, 50)]
    q = F.normalize(embed(torch.cat(parts)), dim=1)
    c = F.normalize(embed(photo(p, False)[which]), dim=1)
    s = q @ c.T
    rank = (s > s.diagonal()[:, None]).sum(1)
    return [(rank < k).float().mean().item() for k in (1, 10)]

def colours(x):
    """Mean and spread of the three colours: a general, untrained description."""
    v = torch.cat([x.mean((2, 3)), x.std((2, 3))], 1)
    return v - v.mean(0)

for name, embed, which in [
        ("colour statistics, whole photo", colours, 0),
        ("colour statistics, crop", colours, 1),
        ("trained on pairs, whole photo", train(0), 0),
        ("trained on pairs, crop", train(1), 1)]:
    r1, r10 = recall(embed, which)
    print(f"{name:32s} recall@1 {r1:.3f}  recall@10 {r10:.3f}")
```

| Description | Input | Right thing in first place | Among the first ten |
|---|---|---|---|
| colour statistics, untrained | whole photo | 0.4% | 3.6% |
| colour statistics, untrained | crop | 0.4% | 4.5% |
| trained on pairs | whole photo | 10.1% | 30.0% |
| trained on pairs | crop | 99.9% | 100% |

Neither step alone is enough. Without training, the crop does not help, because the coloured light changes the statistics. With training but without a crop, the small network must find the object *and* describe it, and it does this badly. Both together solve this simple task. (The numbers may differ slightly on another computer.) The measure is **recall at K**: the share of questions for which the right thing is among the first $K$. In reality, one reports it separately for categories and conditions, such as dark photos, unusual angles, clutter, and cheap phone cameras. A good average can hide that gloves are never found.

### Text and pictures together

Models in the style of CLIP put text and pictures into the same space. Then one can search pictures with words (“green lamp with a paper shade”), or combine a photo with a wish: “like this, but in blue”. A simple way is to add the vector of the photo and the vector of the text with weights, and to scale the sum to length one again. For products, the title and the description are a second source of information. A picture shows the shape but not the voltage. So the embedding of a product is often calculated from both.

Companies have described such systems in detail. Pinterest reported in 2019 how several special embeddings were replaced by a single one, trained jointly for several purposes. The common one was better than all the special ones before. Its shopping system *Shop The Look* (2020) combines detection and embeddings. Alibaba described in 2021 how it uses the clicks of its users as a source of labels, and how it bridges the gap between real photos and catalogue pictures.

### Operation: never mix two languages

The vectors of two versions of an encoder cannot be compared. The coordinates have different meanings, as if one half of a library were sorted by author and the other by colour. So every vector in the index carries the version of its encoder, and a question is embedded with exactly this version. For a new version, all catalogue pictures are embedded again and put into a second index beside the old one. Then the questions are switched over, and the old index remains for some days, in case one has to go back.

How expensive is it to embed 500 million pictures again? With the ViT-B/16 from above, an accelerator processes about 11,500 per second. That is 43,600 seconds, about twelve hours on *one* accelerator. Decoding needs more. At 2,000 pictures per second and server, it takes 250,000 seconds or 69 hours of one server. So the pictures should be stored once in a small size, not decoded again and again from the originals. With an encoder that is thirty times larger, one needs fifteen accelerator-days, which is still easy to organize. The storage of the vectors: 256 numbers of one byte each for 500 million pictures are 128 gigabytes. How to search them quickly is explained in Chapter 82.

## Near-duplicate detection

### Copies that are not identical

A customer claims that a parcel arrived damaged and sends a photo. Three weeks later another customer sends the same photo, only a little smaller and brighter. The depot wants to notice this. Platforms have the same problem on a large scale: the same product photo from fifty sellers, films uploaded again without permission, spam pictures in thousands of small variations, and known criminal material that must be recognized at once (Chapter 81). Finding such copies is called **near-duplicate detection**.

For identical files there is a perfect tool, a **cryptographic hash**. It calculates a number of, for example, 256 bits from the bytes of the file. Equal files have equal numbers. But if one saves the picture again with a slightly different quality, every byte changes, and the new number has nothing in common with the old one. This is intended. So we need a different kind of hash, which changes little if the *picture* changes little: a **perceptual hash**.

### A hash by hand

The **difference hash** (dHash) works as follows. Shrink the picture to 9 columns and 8 rows of grey values. In each row compare each value with its right neighbour: 1 if the right one is brighter, otherwise 0. In 8 rows with 8 comparisons, this gives 64 bits.

A tiny version with 2 rows and 3 columns:

| | | |
|---|---|---|
| 50 | 80 | 60 |
| 90 | 40 | 45 |

The comparisons are $80>50$: 1, $60>80$: 0, $40>90$: 0, $45>40$: 1. The hash is 1001. If the whole picture becomes 20 levels brighter, all comparisons stay the same, and the hash, too. If the picture is stored at another size, the averages change only a little, and only comparisons between nearly equal values can flip. The difference between two hashes is counted as the number of places where they differ, the **Hamming distance**. Between 1001 and 1101 it is 1.

The *average hash* compares each small field with the mean of the whole picture instead. Hashes based on the cosine transform keep the signs of the slowest waves that we met in the JPEG section. Meta has published such a method, called *PDQ*, with 256 bits. Its documentation recommends to begin with a distance of at most 31 as a match, and to discard hashes of pictures with too little structure. The second recommendation is important. A white wall has no reliable brighter and darker sides, so its bits are chance.

The weakness is just as clear. If someone cuts off a border, each field contains something else, and nearly all comparisons change. The laboratory at the end shows it: a crop of 10 percent on each side changes 31 of 64 bits, about as many as a completely different picture. Mirroring, turning and large overlays have the same effect.

### False matches at database scale, and sublinear lookup

When are two hashes so close that it cannot be chance? This question must be calculated, because the database is large. Suppose the $b$ bits of two unrelated pictures agreed or differed like coin tosses, each with probability one half and independently. Then the distance is the number of heads in $b$ tosses. It follows the **binomial distribution**:

```math
P(\text{distance}=k)=\binom bk\frac1{2^b} .
```

The sign $\binom bk$ counts in how many ways $k$ of the $b$ places can be chosen. With 4 bits, a distance of at most 1 has the probability $(1+4)/16=0.31$. This is useless. With 64 bits, a distance of at most $\tau=12$ has a probability of only $2.28\cdot10^{-7}$. That sounds safe. But a new picture is compared with *all* $N$ entries, so we expect

```math
N\cdot P(\text{distance}\le\tau)
```

false matches. For a billion entries these are 228 for every single new picture. At $\tau=8$ the probability is $2.8\cdot10^{-10}$, and we expect 0.28.

And reality is worse. Neighbouring bits are not independent. If a row becomes brighter from left to right, several successive comparisons are all 1. With dependent bits, the distance varies more widely, and very small distances become more frequent. The program measures this with 4,000 artificial soft pictures.

```python
import numpy as np
from scipy.stats import binom
from scipy.ndimage import gaussian_filter, zoom
# False matches of 64-bit perceptual hashes. For ideal hashes of unrelated images the Hamming distance is
# Binomial(64, 1/2). dHash bits of real images are correlated, so the distance spreads wider. Synthetic
# "images": smoothed random fields (a crude stand-in for natural images' spatial correlation).
ph_rng = np.random.default_rng(8501)
def ph_dhash(img):
    small = zoom(img, (8 / img.shape[0], 9 / img.shape[1]), order=1)
    return (small[:, 1:] > small[:, :-1]).ravel()
H = np.array([ph_dhash(gaussian_filter(ph_rng.standard_normal((64, 72)), 6)) for _ in range(4_000)])
packed = np.packbits(H, axis=1).view(np.uint64).ravel()      # one 64-bit word per hash
lut = np.array([bin(k).count("1") for k in range(256)], np.uint8)
hist = np.zeros(65)
for a in range(len(packed) - 1):                                 # all 8 million unrelated pairs
    x = (packed[a] ^ packed[a + 1:]).view(np.uint8).reshape(-1, 8)
    hist += np.bincount(lut[x].sum(1, dtype=np.int64), minlength=65)
cdf = np.cumsum(hist) / hist.sum(); k = np.arange(65)
mean = (k * hist).sum() / hist.sum(); sd = np.sqrt(((k - mean)**2 * hist).sum() / hist.sum())
print(f"{int(hist.sum()):,} unrelated pairs: mean Hamming distance {mean:.1f} (ideal 32), sd {sd:.2f} (ideal 4.00)")
for tau in [12, 16, 20]:
    emp = cdf[tau]; ideal = binom.cdf(tau, 64, 0.5)
    print(f"threshold {tau:2d}: false-match rate per comparison {emp:.2e} measured, {ideal:.2e} ideal; "
          f"expected false matches against 10^9 items: {1e9 * emp:,.0f} measured, {1e9 * ideal:,.1f} ideal")
# Multi-index hashing: split the 64 bits into tau + 1 blocks; two hashes within distance tau agree exactly on
# at least one block (pigeonhole), so exact lookups on the blocks find every match.
tau, blocks = 8, 9
db = H[:3_000]; q = H[3_000:3_200].copy()
flip = ph_rng.integers(0, tau + 1, len(q))
for r in range(len(q)):                                         # plant a near-copy of a database item
    q[r] = db[r].copy(); q[r][ph_rng.choice(64, flip[r], replace=False)] ^= True
edges = np.linspace(0, 64, blocks + 1).astype(int)
tables = [{} for _ in range(blocks)]
for k, h in enumerate(db):
    for b in range(blocks):
        tables[b].setdefault(h[edges[b]:edges[b + 1]].tobytes(), []).append(k)
found = cand = 0
for r, h in enumerate(q):
    c = set()
    for b in range(blocks): c.update(tables[b].get(h[edges[b]:edges[b + 1]].tobytes(), []))
    cand += len(c); found += r in c
print(f"multi-index lookup with {blocks} blocks: planted near-copies found {found}/{len(q)}; "
      f"candidates checked per query {cand / len(q):.1f} of {len(db)}")
```

| Threshold $\tau$ | Rate per comparison, measured | Ideal | False matches in a billion, measured | Ideal |
|---|---|---|---|---|
| 12 | $2.53\cdot10^{-5}$ | $2.28\cdot10^{-7}$ | 25,256 | 228 |
| 16 | $7.70\cdot10^{-4}$ | $3.87\cdot10^{-5}$ | 770,443 | 38,665 |
| 20 | $1.03\cdot10^{-2}$ | $1.84\cdot10^{-3}$ | 10,287,697 | 1,844,982 |

The mean distance is 32, exactly as with coins. But the standard deviation is 5.01 instead of 4.00, and at the threshold of 12 there are 111 times as many false matches. (Our pictures are a rough substitute for real photos, so do not carry over the factor itself.) The lesson is: the threshold follows from the *measured* distances between unrelated pictures of one's own collection, multiplied by the size of the collection. And a match is first of all a suspicion, which a second, stronger method confirms.

The second part of the program answers another question. How does one find the close entries without comparing with all billion? The idea is called **multi-index hashing** (Norouzi, Punjani and Fleet, 2012). Cut the $b$ bits into $\tau+1$ blocks. If two hashes differ in at most $\tau$ places, these places can touch at most $\tau$ blocks. At least one block remains untouched, and there the two are *exactly* equal. This is the **pigeonhole principle**: with $\tau$ faults and $\tau+1$ boxes, one box stays empty. So one builds an ordinary table for each block, looks up each block of the new hash exactly, collects the hits, and calculates the full distance only for them. No match is lost.

In the program there are 9 blocks for $\tau=8$, and all 200 hidden copies are found, with 260.9 candidates per question instead of 3,000. Is this plausible? A block has about 7 bits, so 128 possible values. If they were equally frequent, each table would return $3000/128=23$ candidates, and nine tables about 200. The measured number is higher, because with dependent bits some values are more frequent than others.

An expert would ask at this point whether this still works for a billion entries. Not in this form: $10^9/128$ is almost 8 million candidates per table. One needs longer blocks, and then fewer of them. For this the principle is generalized. With $m$ blocks and at most $\tau$ faults, at least one block has at most $\lfloor\tau/m\rfloor$ faults, because otherwise there would be more than $\tau$ in total. (The brackets mean “rounded down”.) With $m=2$ blocks of 32 bits and $\tau=8$, one block has at most 4 faults. So one looks up in each table not only the exact value, but also all values that differ in up to 4 of the 32 places. These are $1+32+496+4{,}960+35{,}960=41{,}449$ look-ups per table. This is much less than a billion comparisons.

### Descriptors that survive a crop

Against crops, frames, overlaid text and mirror images, one uses a trained network again. The training is the same as for visual search, but the pairs are made artificially: a picture and an edited version of it. The model learns which changes do not matter. Such vectors are called **copy-detection descriptors**. In the model *SSCD* (2022), the edits also include combinations of two pictures, and an additional term spreads the vectors of different pictures over the whole space, so that unrelated ones do not come close to each other by accident. On the benchmark DISC2021 its authors report large advantages over earlier methods.

In practice both are used. The hash is tiny and quick, and it catches the many simple copies. The descriptor costs a run of a network and catches the edited ones. The threshold for the descriptor is found in the same way as for the hash, from the measured similarities of unrelated pictures.

One more trap appears when pictures are grouped. If A is similar to B, and B to C, then A need not be similar to C. If one simply connects all pairs above the threshold, long chains form, and thousands of different pictures end up in one group. It is better to compare each picture with one fixed representative of the group.

### When a part of a film was copied

*(Reported: Meta, PracHub, page of 2026, in our wording.)* An uploaded film may contain twenty seconds of a protected film, surrounded by own material. How do we find that? A single vector for the whole film does not help, because the copied part disappears in the average.

Instead, one calculates one vector per second for all films in the library. The uploaded film is treated in the same way. Each of its seconds looks for its nearest neighbours in the library. Now comes the decisive idea. If second 50 of the upload fits second 310 of film 7, and second 51 fits second 311, then both have the same *difference*, 260. Real copies produce many hits with the same film and the same difference. Accidental hits scatter over all films and differences. So each hit gives a vote for the pair (film, difference), and the pair with the most votes wins.

```python
import numpy as np

# Find a short excerpt in a library of films by letting its frames vote.
rng = np.random.default_rng(12)
FILMS, SECONDS, DIM = 100, 300, 64

def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)

def film():
    """One vector per second. Shots last some seconds; frames inside are alike."""
    out = []
    while len(out) < SECONDS:
        shot = rng.normal(size=DIM)
        out += [shot + 0.6 * rng.normal(size=DIM)
                for _ in range(rng.integers(2, 12))]
    return unit(np.array(out[:SECONDS]))

library = np.stack([film() for _ in range(FILMS)])
flat = library.reshape(-1, DIM)
means = unit(library.mean(1))

def votes(query, k=5):
    """Each frame votes for (film, start second) of its k nearest frames."""
    near = np.argpartition(-(query @ flat.T), k, axis=1)[:, :k]
    films, seconds = near // SECONDS, near % SECONDS
    start = seconds - np.arange(len(query))[:, None]
    keys = films * 10_000 + start + 1_000
    values, counts = np.unique(keys, return_counts=True)
    best = values[counts.argmax()]
    return best // 10_000, best % 10_000 - 1_000, counts.max()

def excerpt(noise, copied, foreign):
    """copied seconds from one film, surrounded by foreign material."""
    f, s = rng.integers(FILMS), rng.integers(0, SECONDS - copied)
    before = foreign // 2
    q = np.concatenate([film()[:before], library[f, s:s + copied],
                        film()[:foreign - before]])
    return unit(q + noise * rng.normal(size=q.shape) / np.sqrt(DIM)), f, s - before

for noise, copied, foreign in [(1.0, 20, 0), (1.0, 20, 40), (3.0, 20, 40),
                               (3.0, 60, 40), (5.0, 60, 40)]:
    right = by_mean = 0
    for _ in range(100):
        q, f, start = excerpt(noise, copied, foreign)
        g, s, _ = votes(q)
        right += (g == f) and abs(s - start) <= 1
        by_mean += (means @ q.mean(0)).argmax() == f
    print(f"edit strength {noise:.1f}, {copied} s copied, {foreign:2d} s foreign: "
          f"voting {right / 100:.1%}, one mean vector {by_mean / 100:.1%}")
strays = [votes(film()[:60])[2] for _ in range(100)]
print("votes for unrelated 60 s films: typical", int(np.median(strays)),
      " largest", max(strays))
```

| Strength of the editing | Copied | Foreign material | Voting | One mean vector per film |
|---|---|---|---|---|
| 1 | 20 s | 0 s | 100% | 41% |
| 1 | 20 s | 40 s | 100% | 10% |
| 3 | 20 s | 40 s | 64% | 6% |
| 3 | 60 s | 40 s | 100% | 26% |
| 5 | 60 s | 40 s | 11% | 12% |

Voting finds the film and the right second, even if two thirds of the upload are foreign. A longer copy compensates for stronger editing, because there are more votes. At strength 5, single hits are so rare that voting fails, too. Then only better vectors help. The last line of the output gives the threshold: unrelated films collected typically 2 and at most 5 votes. With six votes or more one can begin to believe in a copy.

If the film was played faster, the differences change slowly instead of staying constant. Then one looks for a sloping line instead of a horizontal one. If several films were cut together, there are several peaks. The sound is treated in the same way, with fingerprints of the audio, and it often survives when the picture was heavily changed. A benchmark for exactly this task, including finding the right place, was published by Meta in 2023 (the *Video Similarity Dataset and Challenge*). As in reality, most of its films contain no copy at all.

## Optical character recognition and document understanding

### From a photo to a line of text

On each parcel there is a label with an address and a number, and some parcels have a customs form. Turning pictures of writing into text is called **optical character recognition**, or OCR. A classical OCR system has three stages. *Text detection* finds the places with writing and draws a box around each line. *Text recognition* turns the picture of one line into characters. *Reading order* decides which line follows which. The last sounds trivial, until a page has two columns, a table and a note in the margin.

Recognition has an interesting difficulty. The network looks at the line from left to right through narrow windows and gives a character for each window. But a wide letter covers several windows and a narrow one perhaps only one. The output for the number 400771 may look like this: `4 4 - 0 - 0 7 - 7 - 1`. The sign `-` means “nothing here” and is called the *blank*. The rule is: first merge equal neighbours, then remove the blanks. This gives 4, 0, 0, 7, 7, 1. Without the blank, two zeros in succession could not be distinguished from one wide zero. This scheme is called **CTC**, *connectionist temporal classification*, and Chapter 52 derives how it is trained and uses it for speech.

### Which number says how good it is?

The **character error rate** counts how many single changes are needed to turn the output into the truth: inserting, deleting or replacing a character. This smallest number is the **edit distance**. It is divided by the length of the truth. If the truth is 400771 and the output 4071, two characters must be inserted, so the rate is $2/6=33$ percent. The *word error rate* does the same with whole words.

For a business process, these rates are misleading. If 2 percent of the characters are wrong and the errors were independent, a number with 13 digits is completely right only with probability $0.98^{13}=0.77$. Almost every fourth parcel would have a wrong number, with an error rate that sounds excellent. So one measures at the level that matters: **field accuracy**, the share of fields that are exactly right, separately for number, date, amount and name.

### Let the numbers check themselves

Many printed numbers contain a **check digit** for just this reason. In the widespread scheme of trade articles with 13 digits, one multiplies the first twelve digits alternately by 1 and 3 and adds up. The last digit is chosen so that the total sum is divisible by 10. For a short example with 4, 0, 7 and the weights 1, 3, 1, the sum is $4+0+7=11$, so the check digit is 9.

What does this catch? If a single digit is read wrongly by the amount $\delta$ (between 1 and 9), the sum changes by $\delta$ or by $3\delta$. Neither is divisible by 10, since 3 and 10 have no common factor. So *every* single error is noticed. If two neighbouring digits $x$ and $y$ are exchanged, the sum changes by $2(x-y)$. This is divisible by 10 if they differ by 5. An exchange of 1 and 6 therefore passes unnoticed. With several errors at once, the sum is right by accident in about one case in ten.

Documents contain similar checks. The sum of the lines of an invoice must be the total. The date of delivery cannot be before the date of the order. The postcode must fit the town. Such rules cost nothing and find errors that no model reports by itself.

### Which results may pass without a person?

The recognizer also gives a **confidence** per field. One can demand that the check digit is right *and* that the confidence is high. Whatever fails goes to a person. The stricter the rule, the fewer errors pass, and the more work remains. The program simulates 200,000 numbers. The quality of print differs strongly from label to label, as in reality.

```python
import numpy as np

# Reading a parcel number: collapse, count errors, check digit, routing.
def collapse(path, blank="-"):
    """CTC: remove repetitions first, then blanks."""
    out = [c for i, c in enumerate(path) if i == 0 or c != path[i - 1]]
    return "".join(c for c in out if c != blank)

def edits(a, b):
    """Smallest number of insertions, deletions and replacements."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(row[j] + 1, new[-1] + 1, row[j - 1] + (x != y)))
        row = new
    return row[-1]

print(collapse("44-0-07-7-1"), collapse("4400771"), edits("4071", "400771"))

WEIGHTS = np.array([1, 3] * 6)

def check_digit(first12):
    return (-(first12 @ WEIGHTS)) % 10

rng = np.random.default_rng(13)
N = 200_000
number = rng.integers(0, 10, (N, 12))
truth = np.c_[number, check_digit(number)]

# Print quality differs from parcel to parcel; bad prints cause many errors.
quality = rng.beta(1.2, 40, N)
wrong = rng.random((N, 13)) < quality[:, None]
read = np.where(wrong, (truth + rng.integers(1, 10, truth.shape)) % 10, truth)
# The reader's confidence follows the quality, but not exactly.
confidence = 1 - np.clip(quality * np.exp(rng.normal(0, 0.5, N)), 0, 1)

correct = (read == truth).all(1)
passes = check_digit(read[:, :12]) == read[:, 12]
print(f"digits wrong {wrong.mean():.2%}, numbers wrong {1 - correct.mean():.1%}")
print(f"wrong numbers that pass the check digit: "
      f"{(passes & ~correct).mean():.2%} of all parcels")
for limit in (0.0, 0.95, 0.97, 0.99):
    for use_check in (False, True):
        accept = (confidence >= limit) & (passes | (not use_check))
        print(f"confidence >= {limit:.2f}, check digit {str(use_check):5s}: "
              f"accepted {accept.mean():.1%}, "
              f"wrong among accepted {(~correct[accept]).mean():.3%}")
```

| Minimum confidence | Check digit | Accepted | Wrong among the accepted |
|---|---|---|---|
| none | no | 100% | 28.3% |
| none | yes | 72.4% | 1.07% |
| 0.95 | no | 79.6% | 21.8% |
| 0.95 | yes | 62.6% | 0.55% |
| 0.97 | yes | 51.8% | 0.30% |
| 0.99 | no | 26.9% | 8.3% |
| 0.99 | yes | 24.7% | 0.06% |

The check digit alone achieves more than the strictest confidence. It is a fact about the number, while the confidence is an opinion of the model about itself. Together they reach an error of 0.06 percent, but then three quarters of the parcels go to a person, which is much too expensive. The right point in this table follows from two prices, that of one minute of work and that of one parcel sent to the wrong place. One prints exactly such a table for each field and lets the business decide. This division between machine and person is called **quality control** with a *human in the loop*.

A better idea is often a second look. The parcel is visible in more than twenty pictures. If one reads the label in three sharp ones and takes the majority for each digit, many errors disappear, as long as they come from noise and not from a torn label.

### From text to meaning

Reading is not yet understanding. **Document understanding** asks: which of the seven numbers on this invoice is the total? The words alone do not say it. The position does: it stands at the bottom right, beside the word “Total”. *LayoutLM* (2020) therefore gives a language model the position of each word on the page, together with visual features. Models without a separate OCR stage go one step further. *Donut* (2021) reads the picture directly and writes the structured result, so that errors of an OCR stage are not passed on.

Today, multimodal language models do the same with a request in words: “Return the sender, the date and the total as JSON.” Smaller specialized models convert complete pages into text with tables and formulas. *olmOCR* (2025) from the Allen Institute uses a model with 7 billion parameters. Its authors give a cost of 176 dollars for a million pages. *PaddleOCR-VL-1.6* (2026) is a further development of a model with 0.9 billion parameters and reaches 96.33 percent on the benchmark OmniDocBench in version 1.6.

Does this mean that the task is solved? On clean printed pages nearly. A benchmark with 500 handwritten documents, *WildHandBench* (2026), shows the other side. The best of 18 models reached 71.85 percent, people 77.09. More important is the *kind* of errors. According to the authors, 63 to 91 percent of the model's errors come from expectations of language instead of what is on the paper. For people it is 49 percent. A model of this kind does not write a strange letter where a stain is. It writes a plausible amount. An ordinary OCR error looks wrong, while such an error looks right. So the checks of the previous section become more important, not less. In addition one asks the model for the *place* on the page from which each value was taken, so that a person or a second program can look there.

### In operation

A frequent problem is not reading but change. A supplier redesigns its invoice, and the total is now at the top. This is **template drift**. One notices it if the share of fields with low confidence or with failed checks is observed separately for each supplier. In the total average, one supplier disappears.

The corrections of the employees are valuable labels. But they come only from the difficult cases that were shown to people. A model that is trained only on these no longer knows what normal documents look like (Chapter 72). So one mixes them with a random sample, and this sample also gives the honest error rate of the accepted documents.

Finally, documents are among the most sensitive data at all: identity cards, bank details, medical bills. So there are strict **privacy** rules (Chapter 97). Only those who need it get access. Pictures are deleted after a fixed time. Logs contain no field values. And before sending a page to an external model, one asks whether this is allowed.

## Video understanding

### How a video file is built

A video is a sequence of pictures, thirty per second in our case. One hour at 30 pictures per second contains 108,000 of them. Raw, our camera produces 187 megabytes per second. The file that arrives at the server has perhaps 5 megabits per second, that is 0.6 megabytes, 300 times less. Each picture alone as a JPEG would not achieve this. The additional saving comes from the fact that the next picture is almost the same.

So a video encoder stores only some pictures completely. These are the **I-frames**, also called **keyframes**. The others are described by their difference from pictures that were already decoded. If an object has moved, a plain difference is large everywhere along its edges and in its texture. Therefore the encoder cuts the new picture into blocks and searches for each block the most similar place in the old picture. It stores a small arrow, the **motion vector** (“this block was seven pixels further left”), and then only the remaining difference, the **residual**. The residual is compressed with a transform and rounding, as in the JPEG section. A picture built in this way from earlier ones is a **P-frame**. A **B-frame** may use earlier and later pictures. The sequence from one I-frame to the next is a **group of pictures**, or GOP.

The program builds this in miniature. A box with a printed pattern moves over a structured belt by seven pixels per picture. It uses the small JPEG functions from above.

```python
import numpy as np

# Why video files are small: store the first picture, then only the changes.
# This uses encode, decode, bits and cells from the small JPEG above.
rng = np.random.default_rng(14)
rough = rng.normal(0, 9, (192, 192))
belt_picture = 80 + np.kron(rng.normal(0, 6, (32, 32)), np.ones((8, 8)))[:192, :192]
box_picture = 150 + 0.5 * rough[:80, :80]
box_picture[30:50, 10:70] -= 60 * ((np.arange(60) // 3) % 2)

def frame(t, step=7):
    """The box moves by 7 pixels per frame; the camera adds fresh noise."""
    img = belt_picture.copy()
    x = 10 + step * t
    img[56:136, x:x + 80] = box_picture
    return np.clip(img + rng.normal(0, 1.0, img.shape), 0, 255)

def predict(old, new, reach):
    """For each 16 x 16 block take the most similar block of the old picture."""
    guess, moved = np.zeros_like(new), {}
    for y in range(0, 192, 16):
        for x in range(0, 192, 16):
            best = None
            for dy in range(-reach, reach + 1):
                for dx in range(-reach, reach + 1):
                    a, b = y + dy, x + dx
                    if 0 <= a <= 176 and 0 <= b <= 176:
                        cand = old[a:a + 16, b:b + 16]
                        err = np.abs(cand - new[y:y + 16, x:x + 16]).sum()
                        # A small price for motion avoids useless vectors.
                        err += 16 * (abs(dy) + abs(dx))
                        if best is None or err < best[0]:
                            best = (err, dy, dx, cand)
            guess[y:y + 16, x:x + 16] = best[3]
            moved[y, x] = best[1:3]
    return guess, moved

frames = [frame(t) for t in range(5)]
Q = 3
code, step = encode(frames[0], Q)
first = decode(code, step)
print(f"complete picture: {bits(code) / 8 / 1000:.1f} kB")
for name, reach in [("difference to the last picture", 0),
                    ("difference after motion search", 8)]:
    last, sizes = first, []
    for new in frames[1:]:
        guess, moved = predict(last, new, reach)
        code, step = encode(new - guess + 128, Q)
        # The decoder adds the stored difference to its own prediction.
        last = guess + picture(DCT.T @ (code * step) @ DCT)
        sizes.append(bits(code) / 8 / 1000)
    err = np.sqrt(((last - frames[-1]) ** 2).mean())
    print(f"{name}: {np.mean(sizes):.1f} kB per picture, "
          f"typical error at the end {err:.1f}")
print("vector found for a block inside the box:", moved[96, 64])
```

| What is stored | Size per picture |
|---|---|
| complete picture | 1.3 kB |
| difference to the last picture, without motion | 1.3 kB |
| motion vectors and residual | 0.6 kB |

The raw picture has 36.9 kB. The plain difference saves nothing here, because the box and its print have moved. With motion search, half remains. The vector found for a block inside the box is $(0,-7)$: look seven pixels further left in the old picture. In our example the camera noise still costs much. Real encoders have many more tools, but the principle is this one. It also tells a system designer something for free: motion vectors and the size of the residual say where something happens in the picture, before any network has run. Some recent work uses exactly this, as we will see.

### Why one wanted frame can cost two hundred

The price of this saving is paid when reading. To show frame 40 of a group, the decoder must first decode the frames 0 to 39, because each is built on the one before. If one jumps to a random place in a group of $G$ frames, one needs between 1 and $G$ frames, on average

```math
\frac{1+2+\dots+G}{G}=\frac{G+1}2 .
```

With $G=250$, a usual length for stored films, this is 125 frames for a single picture. And for regular sampling?

```python
# How many frames must be decoded to get the few that we want?
def share_decoded(group, every):
    """Groups of `group` frames, each frame needs all earlier ones of its group."""
    last_needed = {}
    for i in range(0, group * every, every):
        g = i // group
        last_needed[g] = max(last_needed.get(g, 0), i % group + 1)
    return sum(last_needed.values()) / (group * every)

print("frames per group | 1 frame per s | 1 frame per 5 s | wanted at 1 per s")
for group in (15, 30, 60, 250):
    print(f"{group:16d} | {share_decoded(group, 30):13.1%} | "
          f"{share_decoded(group, 150):15.1%} | {1 / 30:.1%}")
```

| Frames per group | One frame per second | One frame every five seconds |
|---|---|---|
| 15 | 3.3% | 0.7% |
| 30 | 3.3% | 0.7% |
| 60 | 51.7% | 10.7% |
| 250 | 92.4% | 60.4% |

The table shows which part of all frames must be decoded. At 30 frames per second, one frame per second is 3.3 percent. This price is reached only if a group begins exactly at the wanted frames. With long groups, more than 90 percent must be decoded. So whoever plans “we use only every thirtieth picture, this makes everything thirty times cheaper” is right about the network and wrong about the decoder.

What helps? One can take *only the keyframes*, if exact times do not matter. One can decode at a reduced size, or with special hardware. One can set the camera so that it makes an I-frame every second; the files become larger, but every second can be reached directly. Or one can avoid the second decoding. When a film is uploaded to a platform, it is converted into several sizes and formats for playback anyway (**transcoding**, Chapter 71). For this it is decoded once completely. If the analysis takes its pictures at this point, decoding costs nothing extra.

With B-frames there is one more trap. If frame 1 depends on frame 2, then frame 2 must be decoded first. So the file has a different order from the display. For three pictures I0 B1 P2 the file contains I0, P2, B1. Each picture therefore carries two times: one for decoding and one for display. A program that numbers the pictures in the order of the file mixes up time. One uses the display time and never the counter. This also protects against videos with a variable frame rate, which many phones produce.

### Sampling: which pictures do we look at?

Most tasks do not need every picture. There are three ways to choose.

**Sampling** at a fixed distance, for example one frame per second, is the simplest. It is sufficient for the question of what a film is about.

A film with cuts consists of **shots**, that is, pieces recorded without interruption. Within a shot the pictures resemble each other, and at the cut everything changes. **Shot-boundary detection** compares successive pictures, for instance by their colour distribution: how many pixels are dark red, how many light blue, and so on. If the sum of the differences is above a limit, there is a cut. Then one takes one or a few keyframes per shot. For edited films this covers more content with fewer pictures. The laboratory below shows it. Soft transitions, in which one picture slowly turns into another, need trained detectors such as *TransNet V2* (2020). Its authors warn that one hundred percent accuracy is still an unreachable ideal. At the depot, this method is useless: a fixed camera has no cuts.

Tasks that depend on movement need short pieces with many pictures. Whether a person sits down or stands up cannot be seen from one picture per second. So one first searches coarsely and then looks closely at the interesting places.

### What sampling misses, and where deep analysis should go

How much does one miss with sparse sampling? This can be calculated exactly. An event lasts $D$ seconds. We look every $\Delta$ seconds. In each picture that shows the event, the classifier recognizes it with probability $p$, independently of the others. The event begins at a random moment.

First we need the number $K$ of pictures that fall into the event. Take $D=2$ and $\Delta=4$. The event covers half of the distance between two looks. So with probability one half there is one picture inside, otherwise none. With $D=3$ and $\Delta=2$ there is always one, and with probability one half a second one. In general, write $D/\Delta$ as a whole number $k=\lfloor D/\Delta\rfloor$ plus a rest $f$ between 0 and 1. Then $K=k$ with probability $1-f$, and $K=k+1$ with probability $f$.

With $K$ pictures, the event is missed only if all $K$ fail, with probability $(1-p)^K$. Averaging over the two cases gives

```math
P(\text{detect})=1-\Big[(1-f)(1-p)^{k}+f\thinspace(1-p)^{k+1}\Big].
```

By hand for $D=2$, $\Delta=4$, $p=0.7$: here $k=0$ and $f=0.5$, so $1-(0.5\cdot1+0.5\cdot0.3)=0.35$. The program checks the formula with a simulation.

```python
import numpy as np
# Detecting a short event under periodic sampling. An event lasts D seconds at a uniformly random time;
# frames are sampled every Delta seconds; the classifier flags each sampled frame inside the event with
# probability p, independently. The number of sampled frames inside the event is floor(D/Delta) or one more,
# the latter with probability frac(D/Delta), so P(detect) = 1 - E[(1 - p)^K].
fe_rng = np.random.default_rng(8502)
def fe_formula(D, Delta, p):
    k = np.floor(D / Delta); f = D / Delta - k
    return 1 - ((1 - f) * (1 - p)**k + f * (1 - p)**(k + 1))
D, p = 2.0, 0.7
for Delta in [0.5, 1.0, 2.0, 4.0, 8.0]:
    start = fe_rng.uniform(0, Delta, 200_000)                      # event start relative to the sampling grid
    K = np.ceil((start + D) / Delta - 1e-12) - np.ceil(start / Delta - 1e-12)
    det = fe_rng.random(len(K)) > (1 - p) ** K
    print(f"interval {Delta:3.1f} s ({1 / Delta:4.2f} fps): P(detect a 2 s event) simulated {det.mean():.3f}, "
          f"formula {fe_formula(D, Delta, p):.3f}; compute relative to 1 fps {1 / Delta:.2f}x")
```

| Pictures per second | 2 | 1 | 0.5 | 0.25 | 0.125 |
|---|---|---|---|---|---|
| An event of 2 seconds is found | 0.992 | 0.910 | 0.700 | 0.350 | 0.175 |

There are two regions. If the distance between looks is longer than the event, the detection falls in proportion: half as many pictures, half as many finds. If it is shorter, more pictures soon bring almost nothing. From one to two pictures per second the cost doubles for eight percentage points.

The independence is optimistic. If the scene is dark, or something is in the way, the classifier fails in *all* pictures of the event. Then more pictures do not help. An example shows the size of the effect. In half of the events the classifier recognizes every picture, in the other half only 40 percent of them. The average hit rate is again 0.7. With two pictures per event we find $0.5\cdot1+0.5\cdot(1-0.6^2)=0.82$ of the events, and not $1-0.3^2=0.91$. This is always so. The function $1-(1-p)^K$ rises ever more slowly in $p$, so its mean over different $p$ is at most its value at the mean $p$ (Jensen's inequality). The formula with the average hit rate is therefore an upper limit for what denser sampling can achieve.

The second question is where to use the expensive models. On a platform, a few films get most of the views. An error in a film with a million viewers does more harm than one in a film with ten. In the program, the number of views is distributed very unequally: its logarithm follows a bell curve with a standard deviation of 2.5. The deep analysis can treat only a part of all uploads. We compare a random choice, a choice by an early and inaccurate prediction of the views, and perfect foresight.

```python
import numpy as np
# Reach-weighted processing. Eventual views of uploaded videos are log-normal with a heavy tail
# (sigma = 2.5 on the log scale). An expensive deep-analysis pass can process a fraction x of uploads.
# Share of all views that fall on processed videos, when videos are chosen by (a) random selection,
# (b) a noisy early prediction of views (log-scale error sd 1.0), (c) perfect knowledge of views.
rw_rng = np.random.default_rng(8503)
views = np.exp(rw_rng.normal(3.0, 2.5, 1_000_000))
pred = np.log(views) + rw_rng.normal(0, 1.0, len(views))
top_share = np.sort(views)[::-1]
print(f"top 1% of videos receive {top_share[:10_000].sum() / views.sum():.1%} of views")
for x in [0.01, 0.05, 0.20]:
    n = int(x * len(views))
    rand = views[rw_rng.choice(len(views), n, replace=False)].sum() / views.sum()
    noisy = views[np.argsort(-pred)[:n]].sum() / views.sum()
    perfect = top_share[:n].sum() / views.sum()
    print(f"process {x:4.0%} of uploads: share of views covered random {rand:.3f}, predicted reach {noisy:.3f}, perfect {perfect:.3f}")
```

| Analysed | Share of views, random | By prediction | Perfect |
|---|---|---|---|
| 1% | 1.1% | 50.0% | 57.1% |
| 5% | 4.8% | 75.4% | 80.6% |
| 20% | 21.2% | 93.2% | 95.2% |

One percent of the work covers half of all views. And a mediocre prediction is almost as good as perfect knowledge. What the prediction missed, one catches later: if the views of a film rise unexpectedly, it is analysed at that moment.

### Practice with sampling and two clocks

The camera takes pictures at 0, 100 and 200 ms, measured with the same clock as the sound. They arrive at the server at 30, 240 and 225 ms. (The second one was delayed on the way and is overtaken by the third.) At 155 ms there is a bang. Which picture belongs to it?

If we have time and look at the recording later, we compare the times of *capture*. The picture from 200 ms is 45 ms away from the bang, the one from 100 ms is 55 ms away. We take the one from 200 ms. If a decision is needed at 230 ms, we may only use what has *arrived*: the pictures 0 and 200. The picture from 100 ms was taken earlier, but it is not there yet. So both times are recorded for each picture. If one trains a model later with these data, one must use the arrival times to know what would have been available. If sound and picture come from different clocks, one first estimates the conversion and notes how uncertain it is.

A second calculation. A service processes 120 sampled pictures per second. Per picture, decoding takes 2 ms, resizing 1 ms and the model 4 ms, each on its own hardware. The loads are $120\cdot2=240$, $120\cdot1=120$ and $120\cdot4=480$ ms of work per second. All are below 1,000, so one unit of each is sufficient. But the 120 pictures are every third one of 360. If the decoder must process all 360 because of the dependencies between the frames, its load is $360\cdot2=720$ ms. It is now the busiest station, although nothing changed in the other two. Whoever halves the sampling rate now halves the load of the model, but that of the decoder perhaps not at all.

### Models for video

The simplest video model is an image model. Each sampled picture becomes a vector, and the mean of the vectors describes the film. This **pooling** is cheap and works well for topics. But a mean does not know the order. A film of a door that opens and the same film backwards have the same mean. With *attention pooling*, the model learns weights for the pictures, so that the important ones count more.

**Temporal models** see several pictures at once. A 3D convolution slides a small filter not only over width and height, but also over time. A video transformer compares patches from different pictures. If a clip has 8 pictures with 196 patches each, there are 1,568 tokens, and complete attention needs $1568^2\approx2.5$ million comparisons per layer. *TimeSformer* (2021) recommended to divide this: each patch first looks at the same place in the 8 pictures, then at the 196 patches of its own picture. That is $1568\cdot(8+196)\approx0.32$ million, almost eight times fewer.

Pretraining without labels has become usual. *VideoMAE* (2022) hides 90 to 95 percent of the patches of a clip and lets the model restore them. Such high rates work because neighbouring pictures are so similar. *V-JEPA 2* (2025) learned from more than a million hours of video to predict representations of hidden parts, not pixels. Chapter 153 treats these methods.

The picture is often not the best source. **Audio** contains speech, music and noises, and speech recognition (Chapter 86) turns it into text. OCR reads the text in the picture. **Metadata**, such as title and description, say what the uploader wants us to believe. All these streams are combined. In *late fusion* each has its own model, and only the scores or vectors are combined at the end. This is robust if one stream is missing. In *early fusion* one model sees all at once and can notice, for example, that a friendly picture is accompanied by a threatening text.

### Asking a language model about a video

Since about 2023, multimodal language models answer free questions about videos: “When was the box torn?” Such a model receives sampled pictures as tokens, together with their times and perhaps the sound. The limit is the number of tokens. Google's documentation for its Gemini models (read in December 2026) gives one picture per second as the standard for all but the newest models, which choose the pictures themselves, with 258 tokens per picture at higher and 66 at low resolution, and 32 tokens per second for the sound. One hour then contains $3{,}600\cdot258\approx929{,}000$ tokens of pictures, or 238,000 at low resolution, and in both cases 115,000 for the sound. According to this documentation, a context of one million tokens is enough for about one hour at high and three hours at low resolution. The same page warns that fast actions may lose detail at one picture per second.

For long videos there are therefore four ways, which are often combined. *Fewer tokens per picture*, by merging similar patches. *Better chosen pictures*: a small model like CLIP compares the question with all pictures, and only the best go to the large one. *Two steps*: the film is described once, piece by piece, in text with times; questions are answered from these notes, and the pictures are looked at again where necessary. And *agents*: a language model decides itself which section it wants to see next and at how many pictures per second. A work from December 2026, *VideoGeneralist*, reports that an ordinary programming agent, which can put questions about chosen sections to a vision model, matches or exceeds specially built video agents with the same underlying models. Chapter 153 treats long videos and their memory in detail, and Chapter 158 the models.

In a system, two properties of such models matter most. First the cost: they need far more calculation per picture than a detector. So they stand at the end of a cascade or label data for a small model. Second the sensitivity to the wording. A study from October 2026 let a commercial multimodal model watch thermal video for falls of older people. One cautious sentence in the instruction (“a person who goes out of view … is not a fall”) was responsible for many of the misses. Without it, the share of detected falls among the held-out persons rose from 69 to 83 percent, but deliberately lying down was then sometimes reported as a fall. The instruction is therefore part of the model. It gets a version, and each change goes through the same test as new weights.

### From flags to alarms

A classifier gives an answer per picture. The guard at the depot wants one message per event. How do we get from one to the other?

First we calculate what happens without any care. Let the classifier be wrong in 0.2 percent of the empty pictures, which is a good value. At 4 pictures per second, a camera delivers 345,600 pictures per day, and thus 691 false alarms. With 40 cameras these are nearly 28,000. Nobody will look at them.

The remedy is to demand several flags in a short time, for example 2 among the last 4 pictures. For independent errors, the probability of at least $k$ flags among $n$ is again a binomial sum. For $k=2$, $n=4$ and an error rate $a$ the main term is $\binom42a^2=6\cdot0.002^2=2.4\cdot10^{-5}$, about eighty times less than 0.002. A real event of two seconds covers 8 pictures. With a hit rate of 0.7, at least two flags are almost certain.

```python
import numpy as np
from scipy.stats import binom

# From single flags to events: demand k flags among the last n frames.
rng = np.random.default_rng(15)
RATE, DAY = 4, 86_400
P_HIT, P_FALSE = 0.70, 0.002

def alarms(flags, k, n):
    """Starts of alarms: k of the last n frames flagged, once per episode."""
    total = np.convolve(flags, np.ones(n, int))[:len(flags)] >= k
    starts = total & ~np.r_[False, total[:-1]]
    return int(starts.sum())

def false_flags(frames, sticky):
    """Independent mistakes, or mistakes that stay for 8 frames (a shadow)."""
    if not sticky:
        return (rng.random(frames) < P_FALSE).astype(int)
    begin = rng.random(frames) < P_FALSE / 8
    return (np.convolve(begin, np.ones(8, int))[:frames] > 0).astype(int)

DAYS = 20
for k, n in [(1, 1), (2, 4), (3, 6)]:
    # A 2-second event covers 8 frames at 4 per second.
    seen = np.mean([alarms((rng.random(8) < P_HIT).astype(int), k, n) > 0
                    for _ in range(4000)])
    single = binom.sf(k - 1, n, P_FALSE)
    calm = alarms(false_flags(DAYS * DAY * RATE, False), k, n) / DAYS
    sticky = alarms(false_flags(DAYS * DAY * RATE, True), k, n) / DAYS
    print(f"{k} of {n}: event found {seen:.3f}, share of windows {single:.1e}, "
          f"false alarms per day {calm:6.1f} independent, {sticky:5.1f} sticky")
```

| Rule | Event of 2 s found | False alarms per day, independent errors | False alarms per day, errors that persist |
|---|---|---|---|
| 1 of 1 | 1.000 | 700 | 89 |
| 2 of 4 | 0.996 | 4.7 | 86 |
| 3 of 6 | 0.975 | 0.0 | 90 |

The third column looks wonderful, from 700 to 5 to almost zero, with hardly any loss. The last column shows the reality of many installations. There the wrong flags are equally frequent, but they come in groups of eight pictures: a shadow, a reflection, a spider on the lens. The rule then changes nothing. So the independence must be tested. One measures how likely a second false flag is directly after a first one. Against persistent errors only other means help: training with exactly these cases, a second camera, a second look by a stronger model, or a mask for the corner where the reflection always appears.

The quality of such a system is therefore not measured per picture. One counts *events*. An event is found if an alarm falls into its time or close to it. One reports the share of events found, the delay until the alarm, and the false alarms per camera and day.

### Questions about old recordings

“How many parcels fell from the belt last month?” To answer, one could run the detector over all recordings: 40 cameras for 30 days are 28,800 hours. There are smarter ways. When recording, a cheap model notes roughly what is visible, and an expensive one checks the candidates when somebody asks. The system *Focus* (2018) worked in this way. It reported 58 times fewer accelerator cycles than running the expensive model on everything at recording time, and answers 37 times faster than processing all the video at the time of the question.

For averages (“how many parcels per picture?”) even a sample is sufficient, and the cheap model makes it more accurate. Let $E$ be the count of the expensive model and $C$ that of the cheap one. Take the average of the cheap one over *all* pictures, and add the average difference $E-C$ over a small random sample. An example: over all pictures the cheap model counts 2.8 on average. In a sample of 400 pictures, the expensive one counts 0.3 more on average. The estimate is 3.1. The systematic errors of the cheap model disappear, because the sample measures them. The uncertainty is only that of the difference $E-C$, and this varies much less than $E$ itself if the two usually agree. This is called a **control variate**. The system *BlazeIt* (2018) uses it for such questions.

### The economics of a video platform

**Economics.** Now the same on a large scale. We assume a platform that receives 500 hours of video per minute, that is 30,000 hours per hour. (YouTube states on its press page more than 20 million uploaded videos per day.) One picture per second goes through the small encoder with $3.5\cdot10^{10}$ FLOPs. This is $3{,}600\cdot3.5\cdot10^{10}=1.26\cdot10^{14}$ per hour of video, and $30{,}000$ times as much per hour of time, $3.8\cdot10^{18}$. Per second this is $1.05\cdot10^{15}$. With $4\cdot10^{14}$ per accelerator, fewer than three are enough. Even if all models together, with speech recognition, OCR, video transformer and several classifiers, are a hundred times as expensive, we need about 260. For a platform of this size, that is modest.

**Decoding** is often the larger part, as we have seen. And storage grows without limit, while calculation is needed only once. Films that gain viewers get a deeper analysis earlier; the rest get only the cheap one.

**Latency classes.** Not everything is equally urgent. Before or directly after publication, the comparison with known forbidden content must run, together with a quick check for the worst violations. Within minutes there must be tags and vectors, so that a new film can be recommended. Everything else has hours or days: careful analysis, or a new calculation with better models. For live broadcasts there is no “before publication”. The analysis runs along with a limited delay, and pictures are processed as they come.

**Re-processing.** A new model arrives. Must the whole archive be calculated again? Take a billion films of five minutes, 83 million hours. The encoder alone would need $83\cdot10^6\cdot1.26\cdot10^{14}\approx10^{22}$ FLOPs, about 300 days of one accelerator. That is feasible. Decoding is the problem. If one machine decodes 100 times faster than real time (an assumption), it needs 833,000 hours. With 1,000 machines this is 35 days. So one stores the intermediate results. The vectors of all pictures with 768 bytes each need $83\cdot10^6\cdot3600\cdot768\approx2.3\cdot10^{14}$ bytes, 230 terabytes. Then a new head can run over the entire archive without opening a single film. Only a new *backbone* requires the long way. And then one begins with the films that are still being watched. Every stored result carries the version of the model that produced it.

## From the camera to the decision

### A budget for time

Our damage camera hangs three metres before the flap. At 2 metres per second there are 1,500 ms from the moment when the parcel is under the camera until it arrives at the flap. This is the **deadline**. A budget lists where the time goes. The numbers here are assumptions of the kind that one would write on the whiteboard and later replace by measurements.

| Station | Time |
|---|---|
| exposure and reading of the sensor | 15 ms |
| compression in the camera | 30 ms |
| network | 10 ms |
| decoding | 10 ms |
| waiting and model | 25 ms |
| wait for four more pictures, for a safe judgement | 133 ms |
| decision and message to the flap | 5 ms |
| movement of the flap | 200 ms |
| sum | 428 ms |

More than one second remains. This is comfortable, and it changes the design. We can use a larger model, read the label in several pictures, or ask a second model in doubtful cases. In another system, for example a car, the same table would be exceeded, and one would have to save. Notice also which entries are large. The model is not among them. Waiting for further pictures and the mechanics dominate.

The table contains typical times. The parcel that is missed belongs to an untypical one. So one plans with the 99th or the 99.9th **percentile**, that is, the time that is exceeded only in 1 of 100 or 1 of 1,000 cases. The percentiles of the single stations must not simply be added, because the bad moments rarely come together. One measures the whole way: a time stamp at the capture, a second at the flap.

And the message must not say “open now”. It says “open at 10:03:07.250”. The delay of the calculation then no longer matters, as long as it is shorter than the reserve.

### Old pictures are worthless

What happens if the model is sometimes slow? The camera does not wait. It delivers a new picture every 33 ms. If the pictures queue up, each following one becomes older. A guard then sees what happened a minute ago, and all displays are green, because every picture is processed correctly.

The program simulates 60,000 pictures and models with 20, 30 and 40 ms on average, with a hiccup of 150 ms in one of a hundred cases. Each picture needs about 28 ms to reach the model. We measure the **age** of the picture at the moment when its result is ready.

```python
import numpy as np

# 30 pictures per second, and a model that is sometimes slow.
rng = np.random.default_rng(16)
COUNT, PERIOD = 60_000, 1000 / 30
arrival = np.arange(COUNT) * PERIOD + 25 + rng.exponential(3, COUNT)
arrival = np.maximum.accumulate(arrival)
captured = np.arange(COUNT) * PERIOD

def service(mean):
    """Milliseconds per picture; one in a hundred takes 150 ms longer."""
    return rng.normal(mean, 2, COUNT) + 150 * (rng.random(COUNT) < 0.01)

def run(mean, newest):
    work, free, ages, i = service(mean), 0.0, [], 0
    while i < COUNT:
        start = max(free, arrival[i])
        if newest:
            # Skip to the latest picture that has already arrived.
            i = max(i, np.searchsorted(arrival, start, side="right") - 1)
        free = start + work[i]
        ages.append(free - captured[i])
        i += 1
    return np.array(ages)

for mean in (20, 30, 40):
    for newest in (False, True):
        a = run(mean, newest)
        print(f"model {mean} ms, {'newest only' if newest else 'every frame':11s}: "
              f"used {len(a) / COUNT:4.0%}, age median {np.median(a):9,.0f} ms, "
              f"99th percentile {np.quantile(a, 0.99):9,.0f} ms")
```

| Model | Rule | Pictures used | Median age | 99th percentile |
|---|---|---|---|---|
| 20 ms | every picture | 100% | 48 ms | 202 ms |
| 20 ms | newest only | 96% | 48 ms | 86 ms |
| 30 ms | every picture | 100% | 63 ms | 482 ms |
| 30 ms | newest only | 96% | 59 ms | 204 ms |
| 40 ms | every picture | 100% | about 4 minutes | about 8 minutes |
| 40 ms | newest only | 80% | 85 ms | 214 ms |

With 40 ms per picture and a new one every 33 ms, the queue grows without end. If one always takes only the newest picture and discards the rest, the age remains small, and four of five pictures are still used. The rule for live systems is therefore: a waiting line of length one, in which the new replaces the old. For an archive the opposite is right. There nothing may be lost, and delay does not matter. A detail for experts: the rule “newest only” is dangerous if single pictures are important, for instance a label that is readable in only one picture. Then one needs enough reserve instead. (Chapter 156 builds these queues in C++.)

Batches are the next trap. On an accelerator, 8 pictures together are often processed much faster than 8 single ones. But with one camera, a batch of 8 waits for $7\cdot33=233$ ms until it is full. With 40 cameras, a batch of 8 is full after 7 ms. So one forms batches *across cameras*, not across time, and sets a limit such as “at most 8 pictures or 5 ms”.

### Where should the calculation happen?

The 40 cameras send 5 megabits per second each, together 200 megabits per second. Within the building this is no problem. Over an internet connection to a distant data centre, it is expensive and fragile. If the connection fails, the parcels pass unchecked, or the belt must stop. So one calculates near the camera, on a small computer in the hall. This is called **edge computing**. The opposite is the cloud.

| | Near the camera | In the data centre |
|---|---|---|
| Delay | small and even | network in addition, with outliers |
| Connection fails | check continues | no check |
| Data sent | only results and a few pictures | all pictures |
| Hardware | many small devices, badly used at night | shared, well used |
| New versions | must reach every device | one place |
| Private pictures | stay in the building | leave the building |

Usually it is a mixture. In the hall, detector, tracker and flap run. The data centre receives results, some selected pictures for training, and difficult cases that are allowed to take longer.

How much is sent then? If each parcel sends one picture of 100 kilobytes instead of the video, 1.2 million parcels per day need 120 gigabytes. The complete video of all 40 cameras is $40\cdot5\cdot10^6/8\cdot86{,}400=2.16$ terabytes per day. One picture per parcel is 18 times less, and it is even the better one, because it was chosen for sharpness.

One can also lower the bitrate of the video. But this is no free saving. The encoder removes first what people hardly notice, namely fine detail, and a cross of 24 pixels or a printed number is fine detail. So one measures the recall of the detector at several bitrates and takes the lowest that does no harm. Some cameras can send a marked region, here the belt, in better quality than the rest.

### How long to keep it?

Storage is bitrate times time. One camera with 5 megabits per second needs 2.25 gigabytes per hour. All 40 cameras for 30 days need 65 terabytes. This is affordable, but it grows with each camera and each month. So there are usually several levels. The complete video is kept for some days and then deleted automatically. Pictures of reported parcels are kept for months, because customers complain late. The results, that is number, time, place and judgement, are tiny and can stay for years. Short periods also have a legal reason: employees are visible in the pictures.

Deleting must really mean deleting. The copies for training, the crops, the embeddings and the backups belong to it. This is easier if each derived object stores from which recording it was made.

## Data and annotation

### What a label costs

Vision models learn from examples that people have marked. For our calculations we assume 2 seconds for a class, 30 seconds for a box and 3 minutes for an exact outline. Then 10,000 pictures with 5 parcels each need 417 hours for boxes and 2,500 hours for outlines. This is why one thinks first about what is needed.

**Model-assisted labelling** lets a model propose, and a person checks. If looking at a proposal takes $c$ seconds, drawing takes $d$ seconds, and a share $a$ of the proposals is good enough, then the mean time is $c+(1-a)\thinspace d$. It is better than drawing everything if

```math
c+(1-a)\thinspace d< d\quad\Longleftrightarrow\quad a>\frac cd .
```

With $c=3$ and $d=30$, the help is worthwhile from $a=10$ percent. With $a=0.8$ it takes $3+6=9$ seconds instead of 30. Models like *Segment Anything* (2023) and its successors made this standard for outlines. The first one was itself used in such a loop, and more than a billion masks were created. There is a danger: people tend to agree. A box that is slightly wrong is accepted because it is there. So a part of the pictures is labelled without proposals, and the two are compared.

In videos, one need not draw every picture. If the box is drawn in pictures 0 and 10, the ones between can be calculated by interpolation. If the left edge moves from 100 to 170, it is at $100+0.4\cdot70=128$ in picture 4. A person corrects only where it does not fit.

### Which pictures should be labelled?

Random pictures from the depot show almost only intact parcels. Of 1,000 labelled ones, 10 are damaged. **Active learning** therefore chooses pictures on which the model is uncertain, or on which two models disagree. This finds rare cases more quickly. But such a collection no longer shows the real distribution. For *training* this is desired. For the *test* one needs a random sample, or one must correct with weights. An example: all 1,000 suspicious pictures are labelled and 200 are damaged. Of 99,000 unsuspicious ones, 990 are labelled at random and 2 are damaged. Each of these stands for 100. The estimate for the number of damaged ones is $200+2\cdot100=400$, so 0.4 percent. Whoever simply divides $202/1990$ gets 10 percent.

The **guidelines** decide the quality of the labels. Is a crushed corner a damage? From what size? Such borderline cases are shown in the guideline as pictures. Several people label the same picture, and disagreements are decided by an experienced person. From time to time, pictures with a known answer are mixed in, so-called *gold questions* (Chapter 72). If two people agree on boxes only with a mean IoU of 0.8, a model cannot be blamed for reaching no more than that.

**Synthetic data** help with rare cases. One can cut out tears and paste them on intact boxes, or render complete scenes with a graphics program, where the labels come for free. But artificial pictures differ from real ones, and the model may learn this difference. One measures the use only on real pictures. **Self-supervised pretraining** (Chapter 25) and large ready-made encoders such as *DINOv3* (2025) reduce the number of labels needed for a new task. According to its authors, this encoder exceeds specialized methods in many tasks without fine-tuning. For the special conditions of a depot this must be checked.

**Coverage** means that all conditions occur: night and day, wet boxes, all camera types, all countries and, wherever people are visible, all skin tones. Performance often differs between such groups (Chapter 59). A table with the number of pictures per condition shows gaps before the model does.

### The twenty pictures of one parcel

A very frequent mistake with video data is not in the model but in the division into training and test. Each parcel appears in about twenty pictures. If the pictures are divided at random, nearly every parcel is in both parts. The model needs only to recognize the *parcel*, not the *damage*.

```python
import numpy as np

# 80 parcels, 20 pictures of each. Which split tells the truth?
rng = np.random.default_rng(17)
PARCELS, SHOTS, DIM = 80, 20, 30

def experiment(by_parcel):
    label = rng.integers(0, 2, PARCELS)
    look = rng.normal(size=(PARCELS, DIM))
    # Only two of the thirty numbers have to do with the damage.
    look[:, :2] += 1.6 * label[:, None]
    owner = np.repeat(np.arange(PARCELS), SHOTS)
    x = look[owner] + 0.5 * rng.normal(size=(len(owner), DIM))
    y = label[owner]
    if by_parcel:
        test = np.isin(owner, rng.permutation(PARCELS)[:16])
    else:
        test = rng.random(len(owner)) < 0.2
    d = ((x[test][:, None] - x[~test][None]) ** 2).sum(-1)
    nearest = y[~test][np.argsort(d, axis=1)[:, :5]]
    return ((nearest.mean(1) > 0.5) == y[test]).mean()

for by_parcel in (False, True):
    acc = [experiment(by_parcel) for _ in range(30)]
    print(f"split by {'parcel' if by_parcel else 'picture'}: "
          f"accuracy {np.mean(acc):.3f} (between runs {np.std(acc):.3f})")
```

| Division | Accuracy |
|---|---|
| by picture | 100% |
| by parcel | 67% |

In the program, only two of thirty numbers have anything to do with the damage. The rest describe the individual parcel. With the wrong division the result is perfect, and the difference between runs is zero. With the right one it is 67 percent, and it varies between runs with a standard deviation of 7 points. A perfect result in a difficult task is therefore not a reason for joy but for a search. For films, one divides by film, or better by uploader. For cameras, one keeps complete cameras for the test if the model will later run at new places. And copies must be removed before dividing, with the methods for near-duplicates.

## Evaluation

### Average precision by hand

For classification one looks at each class separately: which share of the reported ones is right (*precision*), and which share of the real ones was reported (*recall*), at the threshold that is really used. The overall accuracy hides rare classes. A model that calls every parcel intact is right in 99 percent of the cases.

For detection, the usual measure is **average precision**. First the reported boxes of a class, from *all* pictures, are sorted by confidence. Going through the list, each box is assigned to a true box of the same picture that is still free, if the IoU is at least 0.5. If this succeeds, it is a hit, otherwise a false alarm. After each entry one notes precision and recall.

An example with 2 true boxes and 3 reported ones, in the order false, hit, hit. After the first: precision $0/1$, recall 0. After the second: $1/2$ and $1/2$. After the third: $2/3$ and 1. As one lowers the threshold, recall rises, and precision jumps up and down. One smooths it: at each recall one takes the best precision that is reached there *or later*. Here this is $2/3$ everywhere. The average precision is the area under this staircase: $0.5\cdot2/3+0.5\cdot2/3=0.67$. Exactly this function is a programming task that candidates report. *(Reported: company not named, PracHub, page of 2026, in our wording.)*

```python
import numpy as np

def box_iou(a, b):
    """All pairs of boxes [x1, y1, x2, y2]; empty boxes give 0."""
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (high - low).clip(0).prod(-1)
    area = lambda r: (r[:, 2:] - r[:, :2]).clip(0).prod(1)
    union = area(a)[:, None] + area(b)[None] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)

def detection_ap(boxes, scores, images, true_boxes, true_images, limit=0.5):
    if len(true_boxes) == 0:
        return float("nan")
    if len(boxes) == 0:
        return 0.0
    table = box_iou(boxes, true_boxes)
    same = np.asarray(images)[:, None] == np.asarray(true_images)[None]
    # A pair in different pictures can never match.
    table = np.where(same, table, -1.0)
    hit, free = [], np.ones(len(true_boxes), bool)
    for i in np.argsort(-np.asarray(scores, float), kind="stable"):
        row = np.where(free, table[i], -1.0)
        j = row.argmax()
        hit.append(bool(row[j] >= limit))
        if hit[-1]:
            free[j] = False
    hit = np.cumsum(hit)
    precision = hit / np.arange(1, len(hit) + 1)
    recall = hit / len(true_boxes)
    # Best precision at this place or later.
    best = np.maximum.accumulate(precision[::-1])[::-1]
    return float((np.diff(np.r_[0.0, recall]) * best).sum())

ap = detection_ap([[20, 20, 24, 24], [0, 0, 4, 4], [10, 10, 14, 14]],
                  [0.95, 0.6, 0.4], ["a", "a", "b"],
                  [[0, 0, 4, 4], [10, 10, 14, 14]], ["a", "b"])
print(f"average precision {ap:.4f}")
```

The details decide whether the solution is accepted. The order must be stable for equal confidences. A box may be matched only within its own picture, and each true box only once. Without true boxes, the result is undefined. The running time is proportional to the number of reported times the number of true boxes. For many pictures one groups by picture first. For several classes, one takes the mean over the classes, the **mean average precision** or mAP. The benchmark COCO additionally averages over ten IoU limits from 0.5 to 0.95, which rewards exact boxes.

Average precision summarizes all thresholds. The depot uses only one. So after choosing a model by mAP, one reports recall and false alarms at this one threshold, or the cost.

### Look at the parts

One number for everything hides the reasons. So the test is divided into **slices**: small and large objects, dark and bright, blurred, partly covered, each camera, each country. For face-related systems, results by skin tone, age and sex belong to it, and before that the question whether such a system may be built at all. For moderation, the operational measures are the precision of automatic removals, and the share of views that fall on forbidden content (Chapter 81).

How certain are the numbers? 1,600 test pictures sound like a lot. But if they show 80 parcels with 20 pictures each, and the pictures of one parcel give nearly the same result, they are worth less. With a correlation $\rho$ within groups of size $m$, the effective number is $n/(1+(m-1)\rho)$. For $\rho=0.8$ this is $1600/(1+19\cdot0.8)=99$. So a hundred independent pictures, not 1,600. The interval around the result must be calculated by drawing whole parcels at random, not single pictures.

**Robustness** is tested by damaging the test pictures on purpose: noise, blur, stronger compression, fog, a shifted camera. For opponents who want to deceive the system, one adds the tricks that they really use. Perceptual hashes, for example, turned out to be weak here. Jain and colleagues showed in 2021 that more than 99.9 percent of pictures could be changed so that common hashes no longer recognized them, although the content remained the same for people.

### When a good model becomes bad

*(Reported: Apple, PracHub, page of 2026, in our wording.)* A vision model works worse after its introduction than in the test. How does one find the cause? The order matters: from cheap to expensive.

First one looks at a hundred wrong cases. This takes an hour and often answers the question at once. Second, one sends the production pictures through the training code. If the results differ, it is the preprocessing. Third, one compares the inputs of today with those of the training: brightness, sharpness, size, kind of camera. This finds a changed world. Fourth, one compares the slices: is it bad everywhere, or only at one camera? Fifth, one lets the labels of the test be checked by a second person. Sometimes the model is right and the label wrong. Sixth, one asks whether the test was too easy: copies in both parts, random division of videos, a different share of faults. Only then come a new threshold, more data for the bad slice, or a new model.

## Privacy: people in the picture

Even a camera for parcels sees people. Employees walk through the picture, and names stand on the labels. So the first question is whether these data are needed at all. The camera can be directed so that it shows only the belt. Where this is impossible, faces are blurred before storing.

A well-known example is Google Street View. The system described in 2009 searched for faces and license plates automatically, with a detector that was set to miss as little as possible, and a second stage that removed false alarms. The paper reports that more than 89 percent of the faces and 94 to 96 percent of the plates were blurred sufficiently. This sounds good. Of a million faces, however, up to 110,000 remain visible. So such a system needs a way for people to report what was missed. The preference for the errors is the opposite of many other tasks: a blurred poster is no harm, an overlooked face is. The threshold is set accordingly low.

Does blurring harm the training of models? A study with ImageNet (2021) found that blurring the faces reduced the recognition of the usual objects only slightly, by at most 1.0 percent.

Recognizing *who* somebody is, is a different matter from noticing *that* somebody is there. In the European Union, the AI Act forbids among other things the untargeted collection of facial images from the internet or from surveillance cameras to build recognition databases, systems that infer emotions at work or in education (with exceptions for medical and safety reasons), and, with narrowly defined exceptions, real-time remote biometric identification in public places for law enforcement. Technically there is one more reason for caution. If one face is compared with a database of a million people, and the system confuses two people only once in 100,000 comparisons, each search still gives ten wrong names. This is the same calculation as for the hashes. In interviews, a good answer to “design a system that recognizes robbers” begins here, and not with the network.

## Deployment on servers and devices

### On servers

Accelerators like batches of equal size. But pictures come in all shapes. If a wide picture of $640\times320$ and a tall one of $320\times640$ are put into one batch, both must be filled up to $640\times640$. Then half of the calculation is spent on empty borders. The remedy is **resolution buckets**: a few allowed shapes, and each batch contains only one of them (Chapter 76). The more buckets, the less filling, but the longer one waits until a batch is full. Four to eight are a usual compromise.

The model itself is compiled for the hardware and calculates with fewer digits. With 16-bit numbers there is rarely a loss. With 8 bits, the numbers of a layer are mapped to 256 steps. If all values lie between $-2$ and 2, a step is $4/255=0.016$. If a single outlier lies at 20 and the range must reach from $-20$ to 20, a step is 0.157, ten times coarser, and small differences disappear. So one determines the range with some hundred typical pictures and cuts off extreme values. This is called **calibration** of the quantization. (It has nothing to do with calibrated probabilities or cameras.) The pictures for it must contain the night as well as the day. Chapter 156 calculates this in detail.

An interface for users has two ways *(reported: Datadog, PracHub, page of 2025, in our wording)*. Small pictures are answered directly. Large ones and big collections are placed in a queue. The client gets a number and asks later for the result. The picture itself does not travel through the application servers, but directly into the object storage with a temporary permission. If the same request comes twice, because the client lost the answer, the same result is returned and nothing is calculated twice.

### On devices

On a phone, a camera or a pair of glasses, the picture need not leave the device. This is quick, works without a network and protects private things. But energy and heat are limited. Here one uses small networks such as the MobileNet and EfficientNet families, trained with the answers of a large model (*distillation*) and calculated with 8 bits. Chapter 87 treats this.

Often one divides the work. The small model on the device answers at once and sends only the doubtful cases to the server. This is again a cascade. If 10 percent of the cases are sent, the server has a tenth of the load. And if the network fails, there is still an answer, only a weaker one.

### Research state, 2022–2026

The following statements were compared with the abstracts of the papers in December 2026. They repeat the numbers of the authors. We have not reproduced them.

**One model for finding, outlining and tracking.** *SAM 2* (2024) extended the idea of outlining on request from pictures to videos, with a memory that carries information from earlier pictures along. Its authors report better accuracy in videos with three times fewer interactions than earlier methods, and six times faster work on single pictures than the first model. *SAM 3* (2025) receives a concept, such as “yellow school bus”, or an example picture. It finds, outlines and tracks all matching objects. According to the authors it doubles the accuracy of existing systems in this task. In systems, such models are at first good teachers: they create labels for a small model that runs at the belt.

**Real-time detectors.** Detectors in the style of DETR, without NMS, have caught up with the YOLO family. *RF-DETR* (2025) searches automatically for the best compromise between accuracy and time for a given data set. Its authors describe the largest version as the first real-time detector with more than 60 AP on COCO, to the best of their knowledge.

**Encoders.** *SigLIP 2* and *Perception Encoder* (both 2025) are trained with pictures and text, *DINOv3* by self-supervision, without labels made by people. The second paper has a practical finding: the best features for many tasks do not lie at the output of the network but in a middle layer. For a system with one backbone and many heads, this means that one should try several layers as input for the heads.

**Copies.** We have already met *SSCD* (2022). In 2026, the platform behind *MatchLM2Lite* described how a large multimodal model learns to judge whether one film reproduces another, and passes its knowledge to a small model that is 35 times cheaper. According to the report, the share of views on reproduced films fell by 2.5 percent. A work from December 2026 takes another way. It lets the model write down by which steps a picture was made from another one (cropped, mirrored, and so on), so that the decision can be checked. It also shows for a widely used descriptor that no single threshold gives few false alarms and high recall at the same time.

**The structure of the file as a helper.** Several works from 2026 use what the encoder already knows. *CoTAC* keeps all I-frames, takes many P-frames where much changes and few where nothing happens, and sorts the tokens with the help of motion vectors. *Pylon* arranges the analysis along the keyframes, so that several questions about the same film can share calculations. Another work, *EarlyTom*, does not look into the file. It removes superfluous tokens already inside the vision encoder, and reports a time to the first answer that is up to 2.65 times shorter. The common observation is that not only the language model costs time, but also what comes before it.

**Benchmarks move.** For printed documents, the best results on OmniDocBench are above 96 percent, for handwriting they are around 72. For industrial faults, the old test sets are nearly solved and the new ones are not. *Video-MME* (2024), a collection of 900 videos with 2,700 questions, tests videos from 11 seconds to one hour. Before believing in progress, one should ask for the difficult version of a test, and then test on one's own pictures.

## Worked design: visual product search

*(A question in this direction is reported: Pinterest, search for pins with pictures and text, PracHub, page of 2025, in our wording.)*

*Framing.* A user photographs a thing or uploads a screenshot and wants the same product or similar ones from a catalogue with 100 million products and 500 million pictures. What is success? For the business it is a purchase after a visual search. In the laboratory it is recall@20: is the exact product among the first twenty, if it exists in the catalogue? For similar products, people judge how well the results fit. The answer should appear within about half a second.

*Architecture.* The phone shrinks the picture before sending, which saves more time than any trick on the server. A detector finds the objects. The user sees the proposals, and the most prominent is preselected. The crop goes through an encoder that was trained for instances. Its vector searches the index of catalogue pictures. Filters for availability and region apply during the search, not afterwards, because otherwise few results may remain (Chapter 82). A predicted category is used softly, as an additional score. If it were a hard filter, one wrong category would remove the right product. Then a richer model orders the best few hundred. It sees the visual similarity, the agreement of the categories, whether the title fits the picture, the price, and what other people bought after similar searches. Several pictures of the same product are merged into one result. With a text encoder in the same space, the user can add: “but in blue”.

*Training.* Pairs of a catalogue picture and a user picture of the same product come from reviews and from completed visual searches. Hard negatives are similar products of other brands. A second loss for the category stabilizes the training. Artificial blur, distortion and coloured light imitate phones.

*Size and operation.* The vectors with 256 bytes need 128 gigabytes, distributed over several machines with copies. A few thousand questions per second, each with one detection and one or two embeddings, need a handful of accelerators. New products must be findable after some minutes, so they go into a small extra index first. After a change of the encoder, everything is calculated again: about twelve hours of one accelerator for a small encoder, and more for decoding, as calculated above.

*Evaluation and operation.* Recall is reported by category and by kind of photo. Online, one compares purchases and the share of searches that are repeated or abandoned. The index is compared with an exact search on a sample. The distribution of the incoming photos is watched, because a new phone or a new fashion changes it. And what if nothing fits? If the best similarity is lower than usual for correct matches, one says honestly “similar products” instead of “your product”.

## Worked design: a video understanding pipeline for a video platform

*Framing.* For each uploaded film, the platform wants within minutes: signals for violations of the rules, tags and vectors for search and recommendation, the spoken and the written text, and signals for quality. All of this must be renewed when the models improve. The assumption is 30,000 hours of new material per hour.

*Architecture.* During transcoding (Chapter 71) the film is decoded anyway. From this stream the pipeline takes the shot boundaries, one keyframe per shot, one picture per second and the sound. Then there are three passes.

The *fast pass* compares hashes and descriptors with known forbidden material and lets a small classifier look at keyframes and sound. In severe and certain cases it stops the publication. It must be finished in seconds.

The *standard pass* calculates one vector per picture with the shared encoder, combines them into vectors for shots and for the film, and runs all heads. Speech recognition and OCR deliver text. A fusion model combines everything into tags and vectors of the film.

The *deep pass* is only for films that gain viewers or that the first passes find suspicious. Here are the video transformers and the large multimodal models that read the rules of the platform. They return a judgement, a reason and the time in the film.

All results are stored with the version of the model. The vectors of the single pictures are kept, so that a new head can run without decoding.

*Capacity.* The small encoder needs fewer than three accelerators, as calculated above. With all models of the standard pass, we estimate some hundred, and add a reserve for the evening. The deep pass receives a fixed budget and is ordered by the expected views. The archive is renewed at night and at weekends, and popular films come first.

*Failures.* A damaged file must not block the others: it gets three attempts and then goes to a separate list. If the standard pass is overloaded, the film is published with the results of the fast pass and marked for later. If the fast pass itself fails, one has to decide beforehand whether films wait or are published. For the comparison with known criminal material, waiting is the right answer.

*Monitoring.* Time from the upload to each result, by pass. The share of files that cannot be decoded. The share of films per tag: if “sport” falls by half overnight, a model or a decoder is broken. The precision in random checks by people. The spread of new formats, for example upright films, which old models have never seen.

## Worked design: the parcel depot

Now we put our example together. *(Similar questions are reported: detection of robberies in surveillance video from Capital One, and recognition of license plates at a pickup point from Google, PracHub, pages of 2026 and 2024, in our wording.)*

*Framing.* Ten belts, 1.2 million parcels per day, 1 percent damaged. Wanted: a number for each parcel, a judgement “to inspection” before the flap, and a photo as evidence. An inspection costs 0.50 euros and an overlooked damage 20 euros. Inspection can take at most 3 percent of the parcels.

*Cameras.* Four per belt: from above, from the left, from the right and at an angle from the front. One pixel is one millimetre, the exposure is 0.2 ms with a strong lamp, and all cameras are triggered together. Nobody sees the bottom of the parcel. This belongs into the first minute of the interview, because it limits everything else.

*Way of a picture.* A computer at each belt receives the four streams. A quick detector finds the parcels in the shrunken picture. The tracker with the known speed gives each parcel a number. For each parcel and camera, the sharpest picture is selected. The label is read in up to three pictures. The check digit and the majority decide, and otherwise a second reader follows. The damage model sees the crops in full resolution, with a classifier for known damages and an anomaly score for unknown ones. The four results are combined. The message to the flap contains the time at which the parcel arrives there.

*What does the whole system find?* Here the chain has to be multiplied:

| Condition | Share |
|---|---|
| the damaged side is visible to a camera | 90% |
| the picture is usable | 99% |
| the model recognizes the damage | 92% |
| the message arrives in time and at the right parcel | 99.9% |
| all together | 81.9% |

The supplier of the model speaks truthfully of 92 percent. The depot gets 82. The largest loss is the invisible side, and no training changes this. A fifth camera below a gap between two belts would bring more than any new network. (The shares are assumptions. The method of calculation is what matters.)

*Is it worthwhile?* Each day there are 12,000 damaged parcels. The system finds 9,800. If 2 percent of the good parcels are reported by mistake, these are 23,800 unnecessary inspections. Together 33,600 parcels go to inspection, 2.8 percent, just within the limit. The benefit is $9{,}800\cdot20=196{,}000$ euros, the inspections cost $33{,}600\cdot0.5=16{,}800$. Even with much more cautious assumptions, the calculation is positive. The limit is the number of inspectors, not the money.

*Introduction.* In the first weeks the system only watches, and its judgements are compared with those of the people (*shadow operation*). Then it may use the flap on one belt. Every morning the known test parcels run. One of 500 unreported parcels is inspected at random. If a computer fails, the belt runs on without a judgement, and the display says so.

*What is kept?* Videos for three days, pictures of reported parcels for six months, results for two years. Employees are not evaluated. Faces are cut out or blurred before anything leaves the belt.

## Implementation laboratory

The laboratory implements three building blocks from scratch in their shortest form: IoU with non-maximum suppression and average precision, the difference hash with its strengths and weaknesses, and the comparison of regular sampling with sampling by shots.

In the first part, twenty objects are each found three times with slightly different boxes, and fifteen boxes are pure errors.

```python
import numpy as np
rng = np.random.default_rng(17)

# 1. IoU, non-maximum suppression, and average precision for one class.
def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / (area(a) + area(b) - inter)
def nms(boxes, scores, thr=0.5):
    order = list(np.argsort(-scores)); keep = []
    while order:
        i = order.pop(0); keep.append(i)
        order = [j for j in order if iou(boxes[i], boxes[j]) < thr]
    return keep
def average_precision(dets, scores, gts, thr=0.5):
    order = np.argsort(-scores); matched = set(); tp = []
    for i in order:
        best = max(((iou(dets[i], g), k) for k, g in enumerate(gts) if k not in matched), default=(0, None))
        if best[0] >= thr: matched.add(best[1]); tp.append(1)
        else: tp.append(0)
    tp = np.array(tp); precision = np.cumsum(tp) / np.arange(1, len(tp) + 1); recall = np.cumsum(tp) / len(gts)
    # area under the interpolated precision-recall curve
    ap, prev_r = 0.0, 0.0
    for r_level in np.unique(recall):
        ap += (r_level - prev_r) * precision[recall >= r_level].max(); prev_r = r_level
    return ap
gts = [np.array([x, y, x + 40, y + 40]) for x, y in rng.uniform(0, 400, (20, 2))]
dets, scores = [], []
for g in gts:                                   # each object gets 3 jittered detections
    for _ in range(3):
        dets.append(g + rng.normal(0, 4, 4)); scores.append(rng.uniform(0.5, 1.0))
for _ in range(15):                             # false positives
    x, y = rng.uniform(0, 400, 2); dets.append(np.array([x, y, x + 40, y + 40])); scores.append(rng.uniform(0.3, 0.9))
dets, scores = np.array(dets), np.array(scores)
keep = nms(dets, scores)
print(f"detections {len(dets)} -> {len(keep)} after NMS; AP@0.5 without NMS {average_precision(dets, scores, gts):.3f}, "
      f"with NMS {average_precision(dets[keep], scores[keep], gts):.3f}")
```

The 75 boxes become 34 through NMS, and the average precision rises from 0.82 to 0.96. Why do the double boxes harm? Once an object is matched, every further box on it counts as a false alarm. The precision in the middle of the list falls. This is also why one must say whether a reported mAP was measured before or after the suppression.

In the second part, a picture is changed in five ways, and the hash is compared with that of the original.

```python
# 2. Difference hash (dHash): robustness to resizing, noise, brightness and cropping.
def resize(img, h, w):                          # nearest-neighbour resize, enough for the experiment
    ys = (np.arange(h) * img.shape[0] / h).astype(int); xs = (np.arange(w) * img.shape[1] / w).astype(int)
    return img[ys][:, xs]
def area_resize(img, h, w):                     # average over cells, as image libraries do when shrinking
    ys = np.linspace(0, img.shape[0], h + 1).astype(int); xs = np.linspace(0, img.shape[1], w + 1).astype(int)
    return np.array([[img[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].mean() for j in range(w)] for i in range(h)])
def dhash(img, size=8):
    small = area_resize(img, size, size + 1)
    return (small[:, 1:] > small[:, :-1]).flatten()
def hamming(a, b): return int(np.sum(a != b))
def smooth_image(seed):
    r = np.random.default_rng(seed); img = r.random((16, 16))
    return np.kron(img, np.ones((16, 16))) + 0.05 * r.random((256, 256))   # blocky natural-ish image
base = smooth_image(1)
variants = {"resized to 180x180": resize(base, 180, 180), "Gaussian noise": base + rng.normal(0, 0.05, base.shape),
            "brightness +0.2": base + 0.2, "cropped 10% each side": base[25:-25, 25:-25],
            "different image": smooth_image(2)}
h0 = dhash(base)
for name, img in variants.items():
    print(f"{name:22s}: Hamming distance {hamming(h0, dhash(img)):2d} of 64")
```

| Change | Different bits of 64 |
|---|---|
| other size | 4 |
| noise | 0 |
| brighter | 0 |
| 10% cut off on each side | 31 |
| another picture | 34 |

Size, noise and brightness hardly matter. After a crop, the hash is as wrong as for a foreign picture. No threshold can repair this. It is the reason for trained descriptors.

The third part builds an artificial film of ten minutes with shots of different length. The cuts are found from the colour distribution. Then regular sampling and one picture per shot get the same number of pictures.

```python
# 3. Frame sampling: a 10-minute video of shots of varying length; an event of interest lasts one shot.
fps, seconds = 30, 600
lengths = rng.integers(2, 40, 60); bounds = np.cumsum(np.r_[0, lengths])
bounds = bounds[bounds < seconds]; shots = list(zip(bounds[:-1], bounds[1:]))
hist = np.concatenate([np.full((int(e - s) * fps, 8), rng.random(8)) for s, e in shots]) + 0.02 * rng.random(((bounds[-1]) * fps, 8))
diff = np.abs(np.diff(hist, axis=0)).sum(1)
detected = np.where(diff > 0.5)[0] + 1                         # shot boundaries from histogram differences
print(f"true shot boundaries {len(shots) - 1}, detected {len(detected)}")
budget = len(shots)                                            # same number of frames for both strategies
uniform = np.linspace(0, len(hist) - 1, budget).astype(int)
starts = np.r_[0, detected]; ends = np.r_[detected, len(hist)]
shot_aware = ((starts + ends) // 2).astype(int)
def shots_covered(frames):
    return len({int(np.searchsorted(bounds * fps, f, side="right")) for f in frames})
print(f"with {budget} frames: uniform sampling covers {shots_covered(uniform)} shots, "
      f"one keyframe per detected shot covers {shots_covered(shot_aware)} of {len(shots)}")
```

All 28 cuts are found. With 29 pictures, one per shot covers all 29 shots. Regular sampling covers only 23 and misses the short ones. In a short shot, however, a forbidden scene of two seconds can hide. The artificial film is friendly: the cuts are hard and the colours change strongly. Real films with soft transitions are more difficult.

## Interview questions with model answers

**“How would you build ‘search by photo’ for a store?”** I first ask whether the same product is wanted or a similar one. Then: a detector cuts the object out of the photo. An encoder turns the crop into a vector. It was trained with pairs of catalogue and customer photos of the same product, with similar products as hard negatives. The vector searches an index of all catalogue pictures, with filters for availability. A second model orders the best few hundred by visual similarity, category, text and purchase signals. I measure recall@20 on real customer photos, separately by category and condition.

**“Why is preprocessing a common source of production bugs in vision?”** Because the errors are silent. Another method of shrinking, exchanged colour channels or another scale give pictures that look right to a person, but not to the model. In our example, the accuracy fell from 99.9 to 23 percent through exchanged channels alone. I version the preprocessing with the model, compare training code and serving code on a fixed set of pictures before each release, and watch the distribution of the scores.

**“How do you process every uploaded video affordably?”** I decode only once, together with the transcoding. I take one picture per second or one per shot. A shared encoder calculates one vector per picture, and many small heads use it. Expensive models see only films that are suspicious or gain viewers. The vectors are stored, so that new heads need no decoding. The arithmetic: at 30,000 hours of video per hour, a small encoder needs fewer than three accelerators. Decoding is the larger item.

**“How do you detect re-uploads of known harmful images?”** In two stages. A perceptual hash finds the simple copies, that is, changed size, compression or brightness. It is tiny and very fast. A trained descriptor finds crops, overlays and mirrored versions. I set both thresholds from the measured distances of unrelated pictures, multiplied by the size of the database, because even one false match in ten million comparisons gives a hundred wrong hits per upload at a billion entries. A person confirms before serious consequences follow.

**“How is object detection evaluated?”** Per class, all reported boxes are sorted by confidence and assigned one after the other to a free true box in the same picture, if the IoU is high enough. This gives precision as a function of recall. The area under this curve is the average precision, and the mean over the classes is mAP. COCO also averages over IoU limits from 0.5 to 0.95. In addition I report recall and false alarms at the threshold that is really used, and separately for small objects.

**“5 percent of the photos are blurred. The detector finds 90 percent of them and reports 10 percent of the sharp ones. How probable is it that a reported photo is blurred?”** *(Reported: Apple, PracHub, page of 2026, in our wording.)* Out of 1,000 photos, 45 blurred and 95 sharp ones are reported. So $45/140=32$ percent. If this is too low, a stricter threshold helps, or a second, independent test for the reported ones.

**“Which frame rate does a tracker need?”** I calculate how far an object moves between two pictures. If the overlap of the boxes decides, the IoU for a movement $s$ and a width $w$ is $(w-s)/(w+s)$. For 0.5 the object may move by at most a third of its width. With a prediction of the position, the *deviation* from the prediction must be that small, not the whole movement. In our simulation, 6 pictures per second were then nearly as good as 30.

**“Your live system has an average model time of 25 ms at 30 pictures per second. Why do users see old pictures?”** The average is below 33 ms, but some pictures take longer. In a normal queue, the delay after each hiccup is worked off only slowly, because the reserve is only 8 ms per picture. I keep only the newest picture in the queue, measure the age of the picture at the decision and not the time of the model, and look at the 99th percentile.

**“Why can one wanted frame cost a hundred decoded ones?”** Because most frames store only the difference from others. The decoder has to begin at the last keyframe. In a group of 250 frames, a random access needs 125.5 frames on average. Remedies are shorter groups, only keyframes, special hardware, or the analysis during the transcoding that takes place anyway.

**“How do you count parcels, not detections?”** I assign the boxes of successive pictures to tracks, predict the position from the known speed, solve the assignment for all boxes together, and count a track only after several confirmed boxes, when it crosses a line. I test the counting and the confusions separately, because two errors can cancel each other in the sum.

**“When do you use a large multimodal model instead of a small special one?”** For rare or new questions, for cases that need text and picture together, and to produce labels. For a fixed question on thousands of pictures per second I train a small model, usually with labels that the large one proposed and people checked. The large one is then the last stage for doubtful cases. Its instruction is versioned and tested like a model.

## Hard interview questions with worked answers

**Q1 (domain shift). “A visual search model trained on catalogue photos performs poorly on users' phone photos. What do you do?”** I first check that it is not an error in the pipeline: turned pictures, another way of shrinking, crops of another shape than in training. Then I compare the two worlds. Catalogue photos have a clean background and good light. User photos have clutter, unusual angles, blur and coloured light. The most effective remedy is usually to cut out the object. In our small experiment the same training reached 10 percent without a crop and 99.9 percent with one. Second, I need pairs across the two worlds. They come from reviews with photos, from returns, and from searches that ended with a purchase. I check a sample of them, because people also buy something else than what they photographed. Third, artificial changes imitate phones. The test consists only of real user photos, divided by condition, and with products that did not occur in training. In operation I watch the brightness, sharpness and size of the incoming photos, and the similarity of the best result. If it falls, the world has changed again.

**Q2 (cost). “Product asks to run a new 2-billion-parameter multimodal model on every uploaded video. Estimate and propose.”** Per token, a model needs about two FLOPs per parameter, one multiplication and one addition, thus $4\cdot10^9$. With 256 tokens per picture this is $10^{12}$ per picture. One picture per second gives $3.7\cdot10^{15}$ per hour of video. At 30,000 hours per hour we have $1.1\cdot10^{20}$ FLOPs per hour, or $3.1\cdot10^{16}$ per second. With $4\cdot10^{14}$ effective FLOPs per accelerator, this is 77 accelerators on average, and perhaps 150 with a reserve for the evening. Decoding, the generated text and the archive are not included. This is possible but should be justified. My proposal: the model sees one picture per shot instead of one per second, only for films that a cheap model finds unclear or that gain viewers. With 5 percent of the films and a fifth of the pictures, less than one accelerator remains for the pictures. Its judgements train a small model for the complete stream. And for a limited time I also let it run over a random sample, in order to measure what the full solution would find in addition. If the difference is small, the question is answered.

**Q3 (moderation precision). “An image classifier for nudity removes many legitimate medical and art images. Fix it without losing recall on violations.”** First I look at the errors and divide them: medicine, art, breast-feeding, swimwear, skin-coloured surfaces. Then I ask the policy team what is really allowed, because part of the “errors” may be unclear rules. In the taxonomy, medicine, education and art become classes of their own, and I collect labelled examples for them, as hard negatives. The picture alone is often not enough. The text around it, the kind of account and the community help. For the action I use two thresholds. Above the upper one, removal is automatic. Between the two, a person decides, or a multimodal model that reads the rule. The recall stays the same if the lower threshold is where the old one was. Only the consequence changes: examination instead of removal. I measure the precision of the removals in random samples and the share of successful appeals, and separately for skin tones, because errors in this area are often unequally distributed.

**Q4 (hash matching at scale). “We match uploads against 500 million known-violating images with 64-bit perceptual hashes at a Hamming threshold of 10, and reviewers say most matches are unrelated images. Why?”** Because of the size of the database. For ideal hashes, the probability that two unrelated pictures have a distance of at most 10 is $1.0\cdot10^{-8}$. With 500 million comparisons, each upload expects five wrong matches, even in the ideal case. Real hashes have dependent bits, and in this chapter's experiment this increased the rate by a factor of about a hundred at a similar threshold. In addition there are pictures without structure, such as white areas, whose hashes consist of chance. I measure the distances of unrelated pictures from our own uploads and set the threshold so that fewer than, for example, one in a thousand uploads has a wrong match. That will be clearly below 10. I sort out hashes of pictures with little structure. Longer hashes with 256 bits help, too. A match near the threshold needs a second confirmation by a trained descriptor or a person. A small list of especially severe pictures can have a wider threshold, because a small $N$ allows it.

**Q5 (sampling budget). “To halve video-moderation cost, we plan to sample one frame every four seconds instead of every second. What do we lose?”** Short events. With a hit rate of 0.7 per picture, an event of two seconds is found with 0.91 at one picture per second and with 0.35 at one every four seconds. A scene of one minute is found in both cases. And the saving is probably smaller than planned, because with long groups the decoder must still decode most of the frames in both cases. I would first measure where the costs arise. Then I propose an unequal distribution: one picture per shot plus dense sampling around cuts and suspicious places, sparse sampling in quiet passages, and a full analysis for films with rising views. I compare the plans on a labelled collection of short and long events, weighted by the views.

**Q6 (reported). “Design a system that finds near-duplicate images and videos among billions of items: changed size, crops, other compression, watermarks.”** *(Reported: OpenAI, PracHub, page of 2025, in our wording.)* I ask first what follows from a match: merging, blocking or a hint. This decides which error is worse. Every item gets three descriptions: a cryptographic hash for identical files, a perceptual hash of 256 bits, and a trained descriptor of, for example, 256 bytes. For films there is one description per second or per shot. For ten billion pictures, the descriptors need 2.6 terabytes, which are distributed over some dozens of machines. The question goes through the stages in this order and stops as soon as one is certain. For films, the hits of the single seconds vote for (film, time difference). Thresholds follow from the distance distribution of unrelated items and the size of the database. Then a more exact comparison examines the best hundred candidates, for example by aligning the two pictures. New items must be findable within seconds, so they first go into a small additional index. For the evaluation, I make copies artificially with known edits, collect real edited copies, and add many items without any copy, since this is the usual case. I report the recall at a fixed number of false matches per million uploads, for each kind of edit. Opponents will search for the edit that just passes. Therefore I do not publish thresholds, do not return the distance, and regularly train with the newest tricks.

**Q7 (reported). “Users search billions of video segments, by text or by an example video. Design it.”** *(Reported: Runway, PracHub, page of 2025, in our wording.)* The unit of search is not the film but the segment, a shot or a few seconds. Otherwise the vector averages everything away, and the user would have to look for the place. For each segment, several sampled pictures go through a common encoder for pictures and text, and a small temporal model combines them. Speech and text in the picture are indexed as words, because a name is found better by a word search than by vectors. A question by text searches both indexes, and the lists are merged (Chapter 79). A question by video is divided into segments, too. The best few hundred are ordered by a more expensive model that sees question and segment together. Hits from the same film are grouped, so that ten neighbouring seconds do not fill the page. The arithmetic: 5 billion segments with 512 bytes are 2.6 terabytes, plus links or lists, times two or three copies. The first thing to break at ten times the size is not the search but the calculation of all vectors after a new encoder. So I plan the change from the beginning: versions, two indexes, popular segments first. Forbidden content is removed before the index *and* filtered again at the output. I evaluate with questions whose right segments were marked by people, and online with the share of searches in which something is played for a longer time.

**Q8 (reported). “A captioning model for videos must run with a limited number of GPUs, for the archive and for new uploads. How do you make it fit?”** *(Reported: TikTok, PracHub, page of 2026, in our wording.)* I begin with the input, because it determines most of the cost. For a film of 60 seconds, one picture per second with 256 tokens gives 15,360 tokens. One picture per shot, say 12, with 64 tokens after merging gives 768, twenty times fewer. I measure the loss of quality with questions about small details and short events. Then the memory: a model with 7 billion parameters needs 14 gigabytes at 16 bits and 3.5 at 4 bits. In addition there is the cache for attention, which grows with the number of tokens and the batch. After quantization I compare not only the average but the worst cases, such as text in the picture and rare languages. Third, the operation: picture encoder and text decoder are separated, because one is limited by calculation and the other by memory bandwidth. New uploads have priority, and the archive fills the free time at night. Films are sorted by length into batches. What runs out of memory is repeated once with fewer pictures. Doubtful captions, recognized by low probability or by contradiction with speech and detected objects, go to the larger model. Every caption carries the version of model, instruction and sampling. The usual order of cost reduction is thus: fewer tokens, better batches, fewer bits, a smaller model. The first two cost the least quality.

**Q9 (reported). “Object detection for live video with 30 frames per second, and a 99th percentile below 200 ms. How do you design it?”** *(Reported: Google, PracHub, page of 2026, in our wording.)* I ask from which moment the 200 ms are counted, where the camera is, how large the objects are, and whether every picture must be examined. Then I write a budget: capture 15, compression 30, network 20, decoding 10, model 25, answer 20, together 120 ms in the typical case. 80 ms remain for outliers. The queue has length one, and new pictures replace old ones. In our simulation, a model with 30 ms on average and rare hiccups had a 99th percentile of 482 ms with a normal queue and 204 ms with the newest picture only. This is still slightly too slow. With 20 ms it was 86. So I need a clear reserve, not a model that is just fast enough. I choose a small detector, with the resolution that the smallest object needs, compiled and quantized. Batches are formed over several cameras and wait at most 5 ms. A tracker fills pictures that were left out. If the network is the largest uncertain item, the detector moves to the camera. Before the introduction, the new version runs in the shadow with real streams, and I compare the age of the pictures and the recall per class.

**Q10 (reported). “An API receives user images, 1,000 to 5,000 per second at peak, about 1 MB each, and returns boxes. Synchronous for small ones, asynchronous for large ones. Where are the bottlenecks?”** *(Reported: Datadog, PracHub, page of 2025, in our wording.)* First the numbers. 5,000 pictures of 1 MB are 5 gigabytes per second, 40 gigabits. That is too much to send through the application servers, so clients load directly into the object storage with a temporary permission. A picture of 2 megapixels takes, say, 8 ms of a processor core for decoding. 5,000 per second need 40 cores, and with a reserve about 80. If the detector costs $2\cdot10^{11}$ FLOPs, we need $10^{15}$ per second, about three accelerators, and with reserve and failure of one site about eight. So network and decoding deserve as much attention as the model. The synchronous way has a limit for size and time. It forms batches with at most 5 to 10 ms of waiting. The asynchronous way writes a job into a queue, returns a number, and stores the result. Each request carries a key, so that repetitions are recognized. A file that fails three times goes to a separate list. In overload, the synchronous way refuses early with a clear message, and the asynchronous way waits longer. The number of machines follows the length of the queue and not the load of the processor. Each result contains the version of the model, and coordinates refer to the original picture after considering the EXIF rotation. This last point is easily forgotten.

**Q11 (reported). “Choose the thumbnail for each title. There are 100,000 titles with 5 to 30 candidates each.”** *(Reported: Tubi, PracHub, page of 2026, in our wording.)* The goal is not the click but the click followed by real watching. Otherwise the most lurid picture wins, and people switch off after a minute. Unsuitable pictures are removed first: blurred, closed eyes, revealing the plot, not allowed for children. Then I start without personalization: the best picture per title. For this, one distributes the displays and learns quickly which one works, with a method such as Thompson sampling (Chapter 31). New pictures get a first estimate from their embedding, because a model has learned over all titles which kinds of pictures work. (Netflix reported in 2026 that embeddings of the pictures clearly improved the choice for newly launched titles.) For the judgement of pictures that were rarely shown, the probability of the display must be recorded. If picture A was shown with probability 0.8 and B with 0.2, and 1,000 displays gave 60 successes for A and 20 for B, then the estimates are $60/(1000\cdot0.8)=7.5$ and $20/(1000\cdot0.2)=10$ percent. B is better, although it had fewer successes. Personalization comes second. Whether it is worthwhile is shown only by an experiment with three groups: the old picture, the best one for all, and the personal one. The selection is calculated in advance for each group of users and looked up when the page is built, which takes a few milliseconds. I also watch whether the pictures give a wrong impression of the title, for instance through a person who appears only for ten seconds.

**Q12 (reported). “Design a system that recognizes robberies in surveillance video.”** *(Reported: Capital One, PracHub, page of 2026, in our wording.)* I first question the task. What should happen after an alarm? If the police come, a false alarm is dangerous for innocent people. If an employee looks at the picture, less so. Robberies are extremely rare. Suppose 1,000 branches have one per month in total, and there are 5 cameras each. That is one event in 150,000 camera days. A system with only one false alarm per camera and month gives 5,000 false alarms per real robbery. Nobody can work with that. So I would define the task more narrowly, with observable things that people check quickly: a weapon in the hand, people lying on the floor, a person behind the counter outside of business hours. Each has more examples, also from acted scenes. The model combines a detector for objects, poses and tracks over some seconds. The alarm needs several confirmations and goes to a person with the short clip. As a supplement, a button is simple, cheap and reliable, and I would say this. The system must not learn from appearance, clothing or skin colour who is suspicious. I test the rate of false alarms separately by group and by branch. Recognition of persons is not part of it. Measures are the share of acted and real events found, the time until the alarm, and the false alarms per camera and month.

**Q13 (measurement). “Our damage detector has 99.2 percent accuracy, and the damages arriving at customers have not decreased. Why?”** There are several possibilities, and I would check them in this order. With 1 percent damage, a model that reports nothing already has 99 percent, so accuracy is useless. I ask for recall and precision. Then the division: were pictures of the same parcel in training and test? Then the coverage: are the damages at the bottom of the parcel or do they arise *after* the camera, for example in the truck? No model can find these. Then the consequence: is a reported parcel really removed? In the time stamps one may see that the flap opens too late and pushes out the neighbour. Then the people at the inspection: if 69 percent of the reports are false, they may only glance at them. And finally the measure itself: perhaps customers report more, because the app has made it easier. An experiment helps. For two weeks, one belt works with the system and one without, and the parcels are followed up to the customer.

**Q14 (choice). “Read the numbers on 10 million labels per day. A cheap OCR model has 97 percent field accuracy, a multimodal model 99 percent at fifty times the price. What do you do?”** Not a decision between the two, but a cascade with checks. The cheap model reads everything. The check digit finds about nine of ten wrong numbers by itself, and with single errors all of them. Of the 3 percent wrong ones, that is 300,000 per day, about 270,000 or more are noticed. These go to the large model, together with those of low confidence, perhaps 5 percent of all. The cost per label is $1+0.05\cdot50=3.5$ units instead of 50. If the large model also reads 90 percent of these difficult ones correctly, about 50,000 per day remain for people. The remaining risk are wrong numbers that pass the check digit, at most about 30,000 per day at the assumption of one in ten. A second source reduces them: does this number exist in our system, and does it belong to a parcel expected on this belt? Such a comparison is free and stronger than any model. I would also mention the danger of the large model: it may *invent* a digit so that everything looks plausible. So its answer goes through the same checks.

## Exercises

**Exercise 85.1.** Two boxes $[0,0,10,10]$ and $[5,5,15,15]$ are given by their corners. Calculate their IoU.

*Solution.* The common part is $5\cdot5=25$, the union $100+100-25=175$. The IoU is $25/175\approx0.143$.

**Exercise 85.2.** A platform receives 10 million photos per day with 3 megapixels on average. The model needs 224 by 224 pixels. Why decode at a reduced size, and by how much does the number of decoded pixels fall? Is one eighth enough?

*Solution.* At one eighth of the side length there are 64 times fewer pixels, $3\cdot10^6/64\approx46{,}900$ instead of 3 million. All later steps become cheaper. The decoding itself becomes cheaper by much less, because the codes of the whole file have to be read. But $224\cdot224=50{,}176$. One eighth therefore delivers slightly *fewer* pixels than the model needs, and the picture would have to be enlarged. So one takes one quarter, about 187,500 pixels, and shrinks the rest properly.

**Exercise 85.3.** A video with 30 pictures per second is sampled once per second. The encoder needs $2\cdot10^{10}$ FLOPs per picture. What does an hour of video cost, and what would it cost with all pictures?

*Solution.* $3{,}600\cdot2\cdot10^{10}=7.2\cdot10^{13}$ FLOPs. With all pictures it is 30 times as much, $2.2\cdot10^{15}$.

**Exercise 85.4.** Why does a perceptual hash fail when 10 percent are cut off at each side, and what complements it?

*Solution.* The hash compares coarse fields of the shrunken picture. After the crop, each field contains a different part of the picture, so that the comparisons change. In the laboratory 31 of 64 bits flipped, as with a foreign picture. Trained descriptors that saw crops in training help, or the comparison of many local points.

**Exercise 85.5.** Into how many blocks must a 64-bit hash be split for multi-index hashing with the threshold 5, if each block is looked up exactly, and why?

*Solution.* Into six. At most five different bits touch at most five blocks. At least one block is therefore identical, and the exact look-up finds the match.

**Exercise 85.6.** An event lasts 3 seconds, every 2 seconds one picture is taken, and the hit rate per picture is 0.6. With which probability is the event found? What changes if the errors in all pictures of an event are the same?

*Solution.* $D/\Delta=1.5$, so there are one or two pictures, each with probability one half. $1-(0.5\cdot0.4+0.5\cdot0.4^2)=0.72$. If the classifier fails either in all pictures of the event or in none, the second picture brings nothing, and it remains 0.6.

### More practice, from easy to hard

**Exercise 85.7 (easy).** A camera has 3,840 by 2,160 pixels and 25 pictures per second. How many megabytes per second does it produce without compression? By which factor is a stream of 15 megabits per second smaller?

*Solution.* $3840\cdot2160\cdot3=24.9$ million bytes per picture and 622 megabytes per second. The stream has $15/8=1.875$ megabytes per second. The factor is about 332.

**Exercise 85.8 (easy).** A camera shows 4 metres of a street with 1,920 pixels. A letter on a license plate is 50 mm wide. How many pixels does it cover? How many are left if the picture is shrunk to a width of 640?

*Solution.* One pixel covers $4000/1920=2.08$ mm, so the letter has 24 pixels. After shrinking to one third it has 8.

**Exercise 85.9 (easy).** A car moves at 50 km/h across the picture, and one pixel covers 2 mm. How long may the exposure be at most, if the blur is to stay below 2 pixels?

*Solution.* 50 km/h are 13.9 metres per second, that is 13.9 mm per millisecond. 2 pixels are 4 mm. So at most $4/13.9=0.29$ ms.

**Exercise 85.10 (easy).** A picture with $1600\times900$ pixels is letterboxed to $640\times640$. Calculate scale and borders. Where in the original does the point $(320,320)$ of the model lie?

*Solution.* $r=640/1600=0.4$, so $640\times360$, with 140 above and below. The point lies at $x=320/0.4=800$ and $y=(320-140)/0.4=450$, exactly in the centre, as it should.

**Exercise 85.11 (easy).** Three boxes of one class have the confidences 0.9, 0.85 and 0.6. The IoU between the first and the second is 0.55, between the second and the third 0.6, and between the first and the third 0.3. What remains after NMS with the limit 0.5?

*Solution.* The first is kept. The second is removed because of 0.55. The third is compared only with boxes that were *kept*, thus with the first: 0.3 is below the limit. The first and the third remain, although the third overlaps strongly with the second.

**Exercise 85.12 (easy).** An unnecessary inspection costs 2 euros, an overlooked fault 48 euros. From which probability on should one inspect?

*Solution.* $2/(2+48)=0.04$. From 4 percent on.

**Exercise 85.13 (easy).** A cheap model costs 2 units and passes on 15 percent. The expensive one costs 80. What is the mean cost? What is the recall if the models find 98 and 90 percent of the relevant cases independently?

*Solution.* $2+0.15\cdot80=14$ units instead of 80. Recall $0.98\cdot0.90=0.882$.

**Exercise 85.14 (easy).** Calculate the difference hash of the row 10, 30, 20, 20, 90 with 1 for “the right one is brighter”. What happens if all values are doubled? If the row is mirrored?

*Solution.* $30>10$: 1; $20>30$: 0; $20>20$: 0; $90>20$: 1. The hash is 1001. Doubling changes no comparison. Mirrored, the row is 90, 20, 20, 30, 10, with the hash 0010. Three of four bits are different.

**Exercise 85.15 (easy).** Turn the CTC output `7 7 - 7 3 3 - - 3` into text. How large is the character error rate if the truth is 7733?

*Solution.* Merging gives `7 - 7 3 - 3`, and without blanks 7733. The error rate is 0.

**Exercise 85.16 (easy).** Calculate the check digit for the twelve digits 400638133393 with the weights 1, 3, 1, 3 and so on.

*Solution.* The places with weight 1 are 4, 0, 3, 1, 3, 9 with the sum 20. Those with weight 3 are 0, 6, 8, 3, 3, 3 with the sum 23, times 3 is 69. Together 89, so the check digit is 1.

**Exercise 85.17 (easy).** Films have groups of 48 frames at 24 pictures per second. One picture every two seconds is wanted. Which share must be decoded if the wanted pictures are the first of each group? Which share if they lie at place 24 of the group, counted from 0?

*Solution.* In the first case, 1 of 48, about 2 percent. In the second, the frames 0 to 24, so 25 of 48 or 52 percent. A shift of one second makes the reading 25 times more expensive.

**Exercise 85.18 (easy).** A supplier tests 60 faulty parts and finds all. Which miss rate cannot be excluded with 95 percent confidence? How many faultless detections are needed for “below 0.5 percent”?

*Solution.* $3/60=5$ percent. $3/0.005=600$.

**Exercise 85.19 (medium).** Derive how many crops are needed for a picture of width $W$ with crops of length $C$ and overlap $O$. Apply it to $W=3840$, $C=640$, $O=100$.

*Solution.* The first crop covers $C$, each further one adds $C-O$ new pixels. So we need the smallest $n$ with $C+(n-1)(C-O)\ge W$, thus $n=1+\lceil(W-C)/(C-O)\rceil$, where the brackets mean rounding up. Here $(3840-640)/540=5.93$, rounded up to 6, thus 7 crops.

**Exercise 85.20 (medium).** People walk through a picture with 300 pixels per second and are 80 pixels wide. The tracker demands an IoU of 0.3 without prediction. Which frame rate is needed? The prediction reduces the unknown movement to 20 percent. What is needed now?

*Solution.* $\text{fps}\ge\frac{300}{80}\cdot\frac{1.3}{0.7}=3.75\cdot1.857=6.96$, so 7. With prediction, only $0.2\cdot300=60$ pixels per second are uncertain, which gives 1.4 pictures per second. In practice one takes more, because people change direction and hide each other.

**Exercise 85.21 (medium).** A camera hangs 3 metres high. A person of 1.7 m stands at a horizontal distance of 4 m. At which distance does one see the head, if one takes its pixel for a point on the floor?

*Solution.* $4\cdot3/(3-1.7)=9.2$ metres. The error is 5.2 m. So for positions one uses the feet, not the middle of the box.

**Exercise 85.22 (medium).** Two cameras watch for the same damage, which occurs in 0.5 percent of the parcels. Both find 80 percent and report 1 percent of the good ones. How probable is damage after one and after two independent reports?

*Solution.* The prior odds are $0.005/0.995=0.00503$. The likelihood ratio is 80. After one report 0.402, that is 29 percent. After two 32.2, that is 97 percent.

**Exercise 85.23 (medium).** The contrastive loss compares the right picture with the similarity 0.7 and two wrong ones with 0.5 and 0.0, at the temperature 0.1. Calculate the probability of the right one and the forces on the two wrong ones.

*Solution.* $e^7=1097$, $e^5=148.4$, $e^0=1$, sum 1246. The probability is 0.880. The forces are $p_j/\tau$: $0.119/0.1=1.19$ and $0.0008/0.1=0.008$. The similar wrong one counts 148 times as much.

**Exercise 85.24 (medium).** A hash has 32 ideal bits. How many false matches do you expect among 100 million entries for a threshold of 2? Is this usable?

*Solution.* $P=(1+32+496)/2^{32}=1.23\cdot10^{-7}$. Times $10^8$ this is 12.3 per question. Not usable without a second test. With 64 bits and the same threshold, the expected number would be $10^8\cdot(1+64+2016)/2^{64}\approx10^{-8}$.

**Exercise 85.25 (medium).** Prove: with $m$ blocks and at most $\tau$ different bits, there is a block with at most $\lfloor\tau/m\rfloor$ different bits. How many values must be looked up per table for 128 bits, $m=4$ and $\tau=12$?

*Solution.* If every block had at least $\lfloor\tau/m\rfloor+1$ different bits, there would be at least $m(\lfloor\tau/m\rfloor+1)>m\cdot\tau/m=\tau$ in total, a contradiction. Here a block has 32 bits and at most 3 differences: $1+32+496+4960=5{,}489$ values per table.

**Exercise 85.26 (medium).** 1.5 percent of the characters of a text field are wrong, independently. The field has 20 characters. How often is it completely right? Three independent readings are combined by majority for each character. How often now?

*Solution.* $0.985^{20}=0.739$. With three readings, the majority is wrong at most if at least two are wrong: $3\cdot0.015^2\cdot0.985+0.015^3=0.00067$. Then $0.99933^{20}=0.987$. The independence is the critical assumption. If the label is dirty, all three are wrong in the same way.

**Exercise 85.27 (medium).** An event lasts 1.5 seconds, and the hit rate per picture is 0.8. From which sampling rate on is the probability of detection at least 0.95?

*Solution.* With one picture always inside, at most 0.8 is possible, so we need more than one. With $k=1$ and rest $f$: $1-[(1-f)\cdot0.2+f\cdot0.04]=0.8+0.16f\ge0.95$ gives $f\ge0.9375$. So $D/\Delta=1.9375$, that is $\Delta=0.774$ s or 1.29 pictures per second.

**Exercise 85.28 (medium).** A classifier has a false alarm rate of 0.1 percent per picture, with independent errors. It looks at 2 pictures per second. Compare the false alarms per day for “one flag” and “3 of 5”. Use the main term for the second.

*Solution.* There are 172,800 pictures per day, so 173 false alarms with one flag. For 3 of 5: $\binom53\cdot0.001^3=10^{-8}$ per window, together 0.0017 per day, or about one in 580 days. Whoever measures much more in reality has dependent errors.

**Exercise 85.29 (medium).** A camera stream has 4 megabits per second. 200 cameras are stored for 14 days completely, then only 2 percent of the time (events) for a year. How much storage is needed in the long run?

*Solution.* One camera needs $4\cdot10^6/8\cdot86{,}400=43.2$ gigabytes per day. Complete: $200\cdot14\cdot43.2=121$ terabytes. Events: $200\cdot365\cdot43.2\cdot0.02=63$ terabytes. Together about 184, before copies.

**Exercise 85.30 (medium, programming).** Write a function that joins flags with times to events, if the gap between two flags is at most $g$. Then write a function that counts how many true events were found.

*Solution.* One goes through the sorted times and extends the last event or begins a new one. An event counts as found if a report overlaps it, with a small tolerance.

```python
def events(times, longest_gap, shortest=0.0):
    """Join flags (seconds, sorted) to events [begin, end]."""
    out = []
    for t in times:
        if out and t - out[-1][1] <= longest_gap:
            out[-1][1] = t
        else:
            out.append([t, t])
    return [e for e in out if e[1] - e[0] >= shortest]

def found(true_events, reported, slack=1.0):
    """How many true events are touched by a report, allowing some slack?"""
    return sum(any(b <= y + slack and e >= x - slack for b, e in reported)
               for x, y in true_events)

flags = [3.0, 3.5, 4.5, 20.0, 31.0, 31.5, 33.0]
report = events(flags, longest_gap=2.0, shortest=0.5)
print(report, found([(2.5, 5.0), (19.0, 21.0), (40.0, 42.0)], report))
```

The single flag at 20 seconds is dropped, because it is shorter than half a second. So the second true event is missed, although it had been flagged. This is the price of the minimum length.

**Exercise 85.31 (medium).** A test set contains 200 films with 50 pictures each. The correlation of the errors within a film is 0.3. How many independent pictures does it correspond to? The team can label either 50 more pictures per film or 50 pictures from each of 200 new films. What is better?

*Solution.* $10{,}000/(1+49\cdot0.3)=637$. With 100 pictures per film: $20{,}000/(1+99\cdot0.3)=651$, almost nothing gained. With 400 films: $1{,}274$, twice as much for the same work.

**Exercise 85.32 (hard).** Compare the cost of full attention over a clip with $T$ pictures of $P$ patches with attention divided into time and space. For which $T$ is the divided form ten times cheaper, if $P=196$?

*Solution.* Full: $(TP)^2$ comparisons. Divided: $TP(T+P)$. The ratio is $TP/(T+P)$. We set $196T/(196+T)=10$, so $196T=1960+10T$ and $T=10.5$. From 11 pictures on. For very large $T$ the ratio approaches $P$, thus 196.

**Exercise 85.33 (hard).** A cheap model counts parcels per picture with the variance 4, the expensive one has the same variance, and their correlation is 0.95. How large is the variance of the difference? How many expensive pictures does one save by using the cheap model over all pictures and the expensive one only for the correction?

*Solution.* $\mathrm{Var}(E-C)=4+4-2\cdot0.95\cdot\sqrt{4\cdot4}=0.4$. The variance of the mean is $4/n$ without and $0.4/n$ with the cheap model (its own mean over all pictures is practically exact). For the same accuracy, one tenth of the expensive pictures is sufficient. If the difference is multiplied by the best factor, here 0.95, the variance falls to $4(1-0.95^2)=0.39$, which is hardly better.

**Exercise 85.34 (hard).** The first stage of a cascade costs 1, the second 40. At a strict threshold the first stage passes on 10 percent of the pictures and keeps 90 percent of the relevant ones. At a loose one it is 30 percent and 98 percent. The second stage finds 95 percent. There is one relevant picture in 200. How much must a found relevant picture be worth at least for the loose threshold to be better?

*Solution.* Cost per picture: $1+4=5$ and $1+12=13$, a difference of 8 units. Additional finds per picture: $\frac1{200}\cdot0.95\cdot(0.98-0.90)=0.00038$. The value must be at least $8/0.00038=21{,}053$ units. If a run of the second model costs a hundredth of a cent, one unit is a fortieth of this, and the limit is about 5 cents. For damaged parcels the loose threshold is clearly better.

**Exercise 85.35 (hard, programming).** Pictures arrive at given times, and the model always takes the newest one. Write the simulation and show: with constant working time $w$ and a distance $a$ between the pictures, the age at the end is never larger than $w+a$.

*Solution.* When the model becomes free, the newest picture that has arrived is at most $a$ old, because otherwise a newer one would already have arrived. The work takes $w$. So the age is at most $a+w$. If the model must wait for a picture, the age is exactly $w$.

```python
def keep_newest(arrivals, work):
    """Times in ms. Returns (number of the picture, age when finished)."""
    out, free, i = [], 0, 0
    while i < len(arrivals):
        start = max(free, arrivals[i])
        # Jump to the last picture that has already arrived.
        while i + 1 < len(arrivals) and arrivals[i + 1] <= start:
            i += 1
        free = start + work
        out.append((i, free - arrivals[i]))
        i += 1
    return out

print(keep_newest([0, 33, 67, 100, 133], 50))
ages = [a for _, a in keep_newest([33 * i for i in range(10_000)], 80)]
print("oldest result:", max(ages), "ms; the bound is", 80 + 33)
```

**Exercise 85.36 (hard).** A film was played 4 percent faster before it was uploaded. The copied part lasts 100 seconds, with one vector per second. How far does the difference of the times wander? Why does the vote split up, and what can be done?

*Solution.* After $t$ seconds in the copy, the original is at $1.04t$. The difference grows by 0.04 per second, over 100 seconds by 4. The votes are divided over about 5 values, so the highest peak has only about a fifth to a quarter of the hits. One can add up votes in wider classes, for example of 5 seconds, and then determine the exact line through the hits. Or one tries several speeds, for example from 0.9 to 1.1 in steps of 0.02, and votes for each.

**Exercise 85.37 (hard, open).** A museum wants to count its visitors with 20 cameras, without recognizing or storing persons. Sketch the system, its measures and its limits.

*Solution.* The calculation takes place in the camera or in the building. A detector for persons seen from above, a tracker, and a line at each door: count in and out. Only numbers per door and minute are sent, and no picture is stored. A camera above the door avoids hidden persons and faces. For each door, one measures the error against manual counts on several days, separately for groups, prams and children. Small systematic errors add up. If each door misses 1 percent of the people going *out*, then with 5,000 visitors per day there are 50 “people” left in the evening. So the number is set to zero every night, and the difference is used as a measure of quality. The way of single persons through several rooms could be followed only by recognizing them again. This is not part of the task, and one says so.

### Check the small calculations of this chapter

The following program repeats the calculations that were done by hand in the text, in the answers and in the exercises. If one of them were wrong, it would stop with an error.

```python
# The small hand calculations of this chapter.
import math
import numpy as np
from scipy.stats import binom

def near(x, y, tol=6e-3):
    return np.allclose(x, y, atol=tol, rtol=0)

# Camera, blur, compression.
assert 1920 * 1080 * 3 == 6_220_800 and 1920 * 1500 / 1920 == 1500
assert near([1500 * 24 / 1100, 24 / 16, 1920 / 1.5], [32.7, 1.5, 1280], 0.05)
two = np.array([100 + 104, 100 - 104]) / math.sqrt(2)
assert near(two, [144.25, -2.83]) and list(np.round(two / 4)) == [36, -1]
assert near([(144 - 4) / math.sqrt(2), (144 + 4) / math.sqrt(2)], [99.0, 104.65])
assert near([8 / 0.18, 0.69 / 0.18, 1920 * 1080 * 24 * 30 / 5e6], [44, 3.8, 299], 0.6)
assert (200 * 3, (320 - 140) * 3) == (600, 540)
# Cost of the vision transformer.
first, second = 12 * 12 * 197 * 768 ** 2, 12 * 2 * 197 ** 2 * 768
assert near([first / 1e10, second / 1e10, 2 * (first + second) / 1e10],
            [1.67, 0.07, 3.49])
per_picture = 2 * (first + second)
assert near([4e14 / per_picture, 1e9 / 86_400], [11_463, 11_574], 1)
# Boxes, thresholds, cascade, softmax.
assert near([25 / 175, (400 - 400 / 3) / (400 + 400 / 3), 0.5 / 20.5],
            [0.14, 0.5, 0.024])
assert near([1 + 0.1 * 50, 0.95 * 0.9, 0.95 * 0.872, 1 / (1 + math.exp(-3))],
            [6, 0.855, 0.828, 0.95])
# Tracking.
fps = lambda v, w, t: v / w * (1 + t) / (1 - t)
assert near([fps(2000, 400, 0.5), fps(2000, 400, 0.2), fps(300, 80, 0.3),
             fps(60, 80, 0.3)], [15, 7.5, 6.96, 1.39])
assert near([0.6 + 0.05, 0.55 + 0.5, 406 / 120], [0.65, 1.05, 3.38])
# Cameras: parallax, clocks, two witnesses.
assert near([500 * 300 / 1200, 4 * 3 / 1.3, 20e-6 * 86_400], [125, 9.23, 1.73])
def posterior(prior, ratio, reports):
    odds = prior / (1 - prior) * ratio ** reports
    return odds / (1 + odds)
assert near([posterior(0.01, 45, 1), posterior(0.01, 45, 2)], [0.31, 0.95])
assert near([posterior(0.005, 80, 1), posterior(0.005, 80, 2)], [0.29, 0.97])
precision = lambda s, r, a: s * r / (s * r + (1 - s) * a)
assert near([precision(0.05, 0.9, 0.1), precision(0.01, 0.9, 0.02),
             precision(0.001, 0.9, 0.02)], [0.32, 0.3125, 0.043])
assert near([1 - 0.05 ** (1 / 100), 3 / 60, 3 / 0.005], [0.03, 0.05, 600])
assert 100_000 / 500 == 200 and 15 ** 2 / 5 ** 2 == 9
# Visual search.
def contrast(s, tau):
    e = np.exp(np.array(s) / tau)
    return e / e.sum()
p = contrast([0.8, 0.6, 0.1], 0.1)
assert near([p[0], -math.log(p[0]), p[1] / 0.1, p[2] / 0.1], [0.88, 0.13, 1.19, 0.008])
q = contrast([0.8, 0.6, 0.1], 0.5)
assert near([q[0], -math.log(q[0])], [0.52, 0.65])
p = contrast([0.7, 0.5, 0.0], 0.1)
assert near([p[0], p[1] / 0.1, p[2] / 0.1], [0.880, 1.19, 0.008])
hours = 5e8 / (4e14 / per_picture) / 3600
assert near([hours, 30 * hours / 24, 5e8 / 2000 / 3600, 5e8 * 256 / 1e9],
            [12.1, 15.1, 69.4, 128], 0.05)
# Hashes.
assert near([5 / 16, 1e9 * binom.cdf(12, 64, 0.5), 1e9 * binom.cdf(8, 64, 0.5),
             5e8 * binom.cdf(10, 64, 0.5)], [0.31, 228.3, 0.28, 5.0], 0.05)
assert near([3000 / 128, 9 * 3000 / 128], [23.4, 211], 0.1)
look = lambda bits, r: sum(math.comb(bits, i) for i in range(r + 1))
assert look(32, 4) == 41_449 and look(32, 3) == 5_489 and look(32, 2) == 529
assert near([1e8 * 529 / 2 ** 32, 1e8 * look(64, 2) / 2 ** 64], [12.3, 0], 0.05)
# Reading.
assert near([0.98 ** 13, 2 / 6, 0.985 ** 20], [0.77, 0.33, 0.739])
both = 3 * 0.015 ** 2 * 0.985 + 0.015 ** 3
assert near([both, (1 - both) ** 20], [0.00067, 0.987], 6e-4)
digits = [int(c) for c in "400638133393"]
assert (sum(digits[::2]), sum(digits[1::2])) == (20, 23) and -89 % 10 == 1
assert all(d % 10 and 3 * d % 10 for d in range(1, 10))
# Video.
assert near([251 / 2, 1568 ** 2 / 1e6, 1568 * 204 / 1e6], [125.5, 2.46, 0.32])
detect = lambda k, f, p: 1 - ((1 - f) * (1 - p) ** k + f * (1 - p) ** (k + 1))
assert near([detect(0, 0.5, 0.7), detect(1, 0.5, 0.6), detect(1, 0.9375, 0.8)],
            [0.35, 0.72, 0.95])
assert near([0.5 + 0.5 * (1 - 0.6 ** 2), 1 - 0.3 ** 2], [0.82, 0.91])
assert near(0.1 * 0.05 * 10e6, 50_000)
assert (3600 * 258, 3600 * 66, 3600 * 32) == (928_800, 237_600, 115_200)
assert near([345_600 * 0.002, 40 * 691, 6 * 0.002 ** 2 * 1e5], [691, 27_640, 2.4], 0.3)
assert near([172_800 * 1e-3, 172_800 * 10 * 1e-9], [172.8, 0.0017], 1e-3)
hour = 3600 * per_picture
assert near([hour / 1e14, 30_000 * hour / 1e18, 30_000 * hour / 3600 / 4e14],
            [1.26, 3.77, 2.62])
archive = 1e9 * 5 / 60
assert near([archive * hour / 4e14 / 86_400, archive / 100 / 1000 / 24,
             archive * 3600 * 768 / 1e12], [303, 34.7, 230], 0.5)
# Camera to decision, storage.
assert 15 + 30 + 10 + 10 + 25 + 133 + 5 + 200 == 428
assert near([40 * 5e6 / 8 * 86_400 / 1e12, 1.2e6 * 1e5 / 1e9, 2160 / 120,
             30 * 2.16], [2.16, 120, 18, 64.8])
# Labels, evaluation, privacy.
assert near([50_000 * 30 / 3600, 50_000 * 180 / 3600, 3 + 0.2 * 30, 200 + 2 * 100,
             1600 / (1 + 19 * 0.8)], [416.7, 2500, 9, 400, 98.8], 0.1)
assert near([202 / 1990, 1e6 * 0.11, 1e6 / 1e5], [0.10, 110_000, 10])
assert near([4 / 255, 40 / 255], [0.016, 0.157], 5e-4)
# The depot.
chain = 0.90 * 0.99 * 0.92 * 0.999
assert near([chain, 12_000 * chain, 1_188_000 * 0.02], [0.819, 9827, 23_760], 1)
assert near([33_600 / 1.2e6, 9800 * 20, 33_600 * 0.5], [0.028, 196_000, 16_800])
# Hard questions.
tokens = 2 * 2e9 * 256
assert near([tokens / 1e12, tokens * 3600 / 1e15, tokens * 30_000 / 1e16,
             tokens * 30_000 / 4e14], [1.02, 3.69, 3.07, 76.8])
assert near([60 / 800, 20 / 200, 1000 * 5 * 30, 1 + 0.05 * 50],
            [0.075, 0.10, 150_000, 3.5])
assert near([5000 * 0.008, 5000 * 2e11 / 4e14, 60 * 256 / (12 * 64)], [40, 2.5, 20])
assert 15 + 30 + 20 + 10 + 25 + 20 == 120
# Exercises.
assert near([3840 * 2160 * 3 * 25 / 1e6, 622.08 / 1.875], [622.1, 331.8], 0.1)
assert near([50 / (4000 / 1920), 4 / (50 / 3.6)], [24, 0.288])
assert near([2 / 50, 2 + 0.15 * 80, 0.98 * 0.9, 25 / 48], [0.04, 14, 0.882, 0.52])
assert 1 + math.ceil(3200 / 540) == 7
assert near([10_000 / 15.7, 20_000 / 30.7, 20_000 / 15.7], [637, 651, 1274], 1)
assert near([1960 / 186, 4 + 4 - 2 * 0.95 * 4, 4 * (1 - 0.95 ** 2)],
            [10.5, 0.4, 0.39], 0.05)
assert near(8 / (0.95 * 0.08 / 200), 21_053, 1)
assert near([4e6 / 8 * 86_400 / 1e9, 200 * 14 * 0.0432, 200 * 365 * 0.0432 * 0.02],
            [43.2, 121, 63.1], 0.1)
print("all small calculations of this chapter: passed")
```

## Fundamentals and follow-up

### Video frame selection

**Fundamentals.** A stream runs at 30 frames per second. The system analyzes every fifth frame. How many frames per second does it analyze?

**Follow-up.** A short event can appear for two consecutive frames only. Explain the risk of periodic subsampling and design a measurement for an adaptive policy.

### Worked solutions

**Fundamentals.** It analyzes $30/5=6$ frames per second. This says nothing yet about the decoder, which may have to process all 30.

**Follow-up.** The event covers two successive frames, and the system looks at every fifth. Of the five possible positions of the event relative to the grid, only two contain a sampled frame. So three of five events are never seen, no matter how good the model is. An adaptive rule lets a cheap test for change look at every frame, for example with the motion vectors of the video file, and asks for dense analysis around conspicuous places. For the measurement I take recordings in which the events are marked with beginning and end, with different lengths and positions. Both rules get the same amount of calculation, including that of the cheap test. I compare the share of events found, by length, the delay until the first find, and the false alarms per hour. I also include quiet recordings with changing light, because there the cheap test may be triggered all the time.

## Further reading

**Images, compression, preprocessing.** Gaurav Parmar, Richard Zhang and Jun-Yan Zhu, ["On aliased resizing and surprising subtleties in GAN evaluation"](https://arxiv.org/abs/2104.11222) (2021). The [documentation of libjpeg-turbo](https://github.com/libjpeg-turbo/libjpeg-turbo/blob/main/doc/libjpeg.txt) lists the sizes at which a JPEG file can be decoded directly. Alexey Dosovitskiy et al., ["An image is worth 16x16 words"](https://arxiv.org/abs/2010.11929) (2020), the vision transformer whose cost we calculate.

**Detection and small objects.** Tsung-Yi Lin et al., ["Microsoft COCO: common objects in context"](https://arxiv.org/abs/1405.0312) (ECCV 2014), the data set behind the COCO evaluation. Fatih Cagatay Akyon et al., ["Slicing aided hyper inference and fine-tuning for small object detection"](https://arxiv.org/abs/2202.06934) (2022). Yian Zhao et al., ["DETRs beat YOLOs on real-time object detection"](https://arxiv.org/abs/2304.08069) (RT-DETR, 2023). Isaac Robinson et al., ["RF-DETR"](https://arxiv.org/abs/2511.09554) (2025). Shilong Liu et al., ["Grounding DINO"](https://arxiv.org/abs/2303.05499) (2023), and Tianheng Cheng et al., ["YOLO-World"](https://arxiv.org/abs/2401.17270) (2024), for detection from text.

**Tracking and video queries.** Alex Bewley et al., ["Simple online and realtime tracking"](https://arxiv.org/abs/1602.00763) (SORT, 2016). Yifu Zhang et al., ["ByteTrack"](https://arxiv.org/abs/2110.06864) (2021). Jonathon Luiten et al., ["HOTA"](https://arxiv.org/abs/2009.07736) (2020). Daniel Kang et al., ["NoScope"](https://arxiv.org/abs/1703.02529) (2017) and ["BlazeIt"](https://arxiv.org/abs/1805.01046) (2018). Kevin Hsieh et al., ["Focus: querying large video datasets with low latency and low cost"](https://arxiv.org/abs/1801.03493) (2018).

**Quality control.** Karsten Roth et al., ["Towards total recall in industrial anomaly detection"](https://arxiv.org/abs/2106.08265) (PatchCore, 2021). Thomas Defard et al., ["PaDiM"](https://arxiv.org/abs/2011.08785) (2020). Lars Heckler-Kram et al., ["The MVTec AD 2 dataset"](https://arxiv.org/abs/2503.21622) (2025). The use at Amazon is taken from a [report by Retail TouchPoints](https://www.retailtouchpoints.com/topics/data-analytics/ai-machine-learning/wsj-amazon-deploys-ai-to-detect-damaged-goods-in-fulfillment-centers) (June 2023) about an article in the Wall Street Journal, which we did not read.

**Visual search.** Yushi Jing et al., ["Visual search at Pinterest"](https://arxiv.org/abs/1505.07647) (KDD 2015). Andrew Zhai et al., ["Visual discovery at Pinterest"](https://arxiv.org/abs/1702.04680) (WWW 2017), and ["Learning a unified embedding for visual search at Pinterest"](https://arxiv.org/abs/1908.01707) (2019). Raymond Shiau et al., ["Shop The Look"](https://arxiv.org/abs/2006.10866) (2020). Yanhao Zhang et al., ["Visual search at Alibaba"](https://arxiv.org/abs/2102.04674) (2021). Aaron van den Oord et al., ["Representation learning with contrastive predictive coding"](https://arxiv.org/abs/1807.03748) (2018), the origin of the name InfoNCE. Alec Radford et al., ["Learning transferable visual models from natural language supervision"](https://arxiv.org/abs/2103.00020) (CLIP, ICML 2021). Google, [a post on visual search](https://blog.google/products/search/visual-search-ai/) (8 February 2023), for the use of Lens.

**Copies.** Mohammad Norouzi, Ali Punjani and David Fleet, "Fast search in Hamming space with multi-index hashing" (CVPR 2012), and the [longer version](https://arxiv.org/abs/1307.2982). Ed Pizzi et al., ["A self-supervised descriptor for image copy detection"](https://arxiv.org/abs/2202.10261) (SSCD, CVPR 2022). Matthijs Douze et al., ["The 2021 image similarity dataset and challenge"](https://arxiv.org/abs/2106.09672). Ed Pizzi et al., ["The 2023 video similarity dataset and challenge"](https://arxiv.org/abs/2306.09489). Meta, [PDQ](https://github.com/facebook/ThreatExchange/tree/main/pdq), with the recommended thresholds. Shubham Jain et al., ["Adversarial detection avoidance attacks"](https://arxiv.org/abs/2106.09820) (2021). Xiaotian Fan et al., ["MatchLM2Lite"](https://arxiv.org/abs/2606.14786) (2026). Daniil Dorin et al., ["From similarity to evidence"](https://arxiv.org/abs/2612.01604) (2026).

**Documents.** Yiheng Xu et al., ["LayoutLM"](https://arxiv.org/abs/1912.13318) (KDD 2020). Geewook Kim et al., ["OCR-free document understanding transformer"](https://arxiv.org/abs/2111.15664) (Donut, 2021). Fedor Borisyuk et al., ["Rosetta"](https://arxiv.org/abs/1910.05085) (2019), an OCR system at Facebook. Jake Poznanski et al., ["olmOCR"](https://arxiv.org/abs/2502.18443) (2025). Linke Ouyang et al., ["OmniDocBench"](https://arxiv.org/abs/2412.07626) (2024). Zelun Zhang et al., ["PaddleOCR-VL-1.6"](https://arxiv.org/abs/2606.03264) (2026). Jun Zhang et al., ["WildHandBench"](https://arxiv.org/abs/2608.22959) (2026).

**Video.** Sami Abu-El-Haija et al., ["YouTube-8M"](https://arxiv.org/abs/1609.08675) (2016), 8 million videos decoded at one frame per second. Tomáš Souček and Jakub Lokoč, ["TransNet V2"](https://arxiv.org/abs/2008.04838) (2020). Gedas Bertasius, Heng Wang and Lorenzo Torresani, ["Is space-time attention all you need for video understanding?"](https://arxiv.org/abs/2102.05095) (ICML 2021). Zhan Tong et al., ["VideoMAE"](https://arxiv.org/abs/2203.12602) (2022). Mido Assran et al., ["V-JEPA 2"](https://arxiv.org/abs/2506.09985) (2025). Chaoyou Fu et al., ["Video-MME"](https://arxiv.org/abs/2405.21075) (2024). Joseph Fioresi et al., ["VideoGeneralist"](https://arxiv.org/abs/2612.23244) (2026). Marcos Junca and Mauro Junca, ["Asking a multimodal LLM whether someone fell"](https://arxiv.org/abs/2610.29913) (2026). Yinghao Zeng et al., ["CoTAC"](https://arxiv.org/abs/2612.05248), Wenyan Chen et al., ["Pylon"](https://arxiv.org/abs/2612.14823), and Hesong Wang et al., ["EarlyTom"](https://arxiv.org/abs/2605.30010) (all 2026). Google's [documentation on video](https://aistudio.google.com/docs/video-understanding) for the numbers of tokens, and the [press page of YouTube](https://blog.youtube/press/) for the uploads.

**General models.** Alexander Kirillov et al., ["Segment anything"](https://arxiv.org/abs/2304.02643) (2023). Nikhila Ravi et al., ["SAM 2: segment anything in images and videos"](https://arxiv.org/abs/2408.00714) (2024). Nicolas Carion et al., ["SAM 3: segment anything with concepts"](https://arxiv.org/abs/2511.16719) (2025). Michael Tschannen et al., ["SigLIP 2"](https://arxiv.org/abs/2502.14786) (2025). Daniel Bolya et al., ["Perception Encoder"](https://arxiv.org/abs/2504.13181) (2025). Oriane Siméoni et al., ["DINOv3"](https://arxiv.org/abs/2508.10104) (2025). Emma Yanyang Kong et al., ["Multimedia asset personalization via multimodal embeddings at Netflix"](https://arxiv.org/abs/2608.18322) (2026), on the choice of pictures for titles.

**Privacy.** Andrea Frome et al., ["Large-scale privacy protection in Google Street View"](https://research.google/pubs/large-scale-privacy-protection-in-google-street-view/) (ICCV 2009). Kaiyu Yang et al., ["A study of face obfuscation in ImageNet"](https://arxiv.org/abs/2103.06191) (2021). The [text of Article 5 of the AI Act](https://ai-act-service-desk.ec.europa.eu/en/ai-act/article-5) on the pages of the European Commission.

**In this book.** Chapter 14 explains convolutional networks, Chapter 50 detection, segmentation, average precision and the measures of tracking, Chapter 51 cameras and geometry, Chapter 82 vector search, Chapter 153 long videos, Chapter 156 real-time programs, and Chapter 158 multimodal language models.

**What was checked.** The abstracts of all papers that are linked to arXiv were read in December 2026, and the statements in this chapter were compared with them. The complete papers were not read, and none of their results was repeated. A few well-known details of methods go beyond the abstracts, for example the two networks of CLIP, the separate bell curve for each position in PaDiM, and the exact order of the two steps in TimeSformer. The abstract of the Street View paper was read in the database OpenAlex. The documentation of libjpeg-turbo and of PDQ was read in the relevant parts. The pages of Google, YouTube, the European Commission, Retail TouchPoints and PracHub were read as machine-made summaries. The paper by Norouzi and others was checked through the abstract of its longer version. Statements without a source, for example about cameras, clocks and video formats, are common technical knowledge. Numbers that are called assumptions are invented for the calculation.

The questions marked as reported come from PracHub: [blur detector and failures of a vision model](https://prachub.com/interview-questions/analyze-vision-model-failures) (Apple), [near-duplicates](https://prachub.com/interview-questions/design-an-image-video-near-duplicate-detection-system) (OpenAI), [copyright in videos](https://prachub.com/interview-questions/design-video-copyright-matching-across-clips-of-different-lengths) (Meta), [video search](https://prachub.com/interview-questions/design-a-scalable-video-search-system) (Runway), [captions with limited GPUs](https://prachub.com/interview-questions/design-video-captioning-under-compute-limits) (TikTok), [detection in live video](https://prachub.com/concepts/computer-vision-for-google-mle) and [license plates](https://prachub.com/interview-questions/plate-detection-model-for-store-pickup-training-deployment-store-vs-cloud-hosting) (Google), [detection as a service](https://prachub.com/interview-questions/design-an-image-detection-system) (Datadog), [thumbnails](https://prachub.com/interview-questions/ml-system-design-thumbnail-selection-for-a-streaming-catalog) (Tubi), [robberies](https://prachub.com/interview-questions/design-robber-detection-from-surveillance-video) (Capital One), [search for pins](https://prachub.com/interview-questions/design-a-pin-search-engine) (Pinterest), and, without a company, [average precision](https://prachub.com/interview-questions/box-iou-and-detection-average-precision). The page on live video is a study guide by PracHub, so the question may be an example made for practice. The origin of all these questions was not verified. The wording here is ours, and so are the answers. The years are those shown on the pages, which need not be the years of the interviews.

**Primary course material (Appendix E).** [D01: Machine Learning Systems, Volume I: Introduction to Machine Learning Systems](source:D01); [D05: MIT 6.5940 TinyML and Efficient Deep Learning Computing, Fall 2024 slides](source:D05).
