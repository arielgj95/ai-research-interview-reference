# Convolutional networks

Look at a row of pixels with the brightness values $2,2,7,7$. Somewhere in this row the picture changes from dark to bright. To find the place, compare each pixel with its right neighbour: multiply the left value by $-1$, the right value by $1$, and add. The three results are $2-2=0$, $7-2=5$ and $7-7=0$. The large value 5 marks the boundary. The two numbers $(-1,1)$ are a small detector, and the same detector finds the same kind of change wherever it occurs in the row.

A convolutional layer does exactly this in two dimensions, with one difference: nobody chooses the numbers of the detector. They are learned from data. The layer has many small detectors, slides each of them over the whole picture, and passes the results to the next layer, which looks for patterns in them.

This chapter starts from that idea and builds everything needed to use, explain and implement convolutional networks. We first derive the layer, its number of weights and the size of its output. Then we ask what happens when the picture moves, how much of the picture one output can see, and what the calculations cost. After that come the well-known architectures and a complete network written from scratch, trained on real images. The second half contains the theory that interviewers ask for in depth: the backward pass, aliasing, why symmetry forces convolution, and what is known about convolution against attention, up to 2025.

**Two running examples.** For calculations by hand we use the row $2,2,7,7$ and a $4\times4$ picture made of four such rows. For real training we use a small network for handwritten digits of $8\times8$ pixels, with 1,898 weights. We will follow its shapes, count its weights, write its forward and backward pass, and measure what happens when the digits move by a pixel.

## From a dense layer to a convolution

Start with the layer we already know. A dense layer connects every input to every output with its own weight. A colour picture of $224\times224$ pixels has three values per pixel (red, green, blue), together $224\cdot224\cdot3=150{,}528$ numbers. With 1,000 outputs, the first layer alone needs $150{,}528\cdot1000\approx150$ million weights. There is a second problem. To a dense layer, the inputs are just a list. It does not know that pixel 5 and pixel 6 are neighbours. If we shuffled all pixels in the same way in every picture, the layer would learn equally well or badly.

Two restrictions turn the dense layer into a convolution.

**Local connections.** Each output looks only at a small window of the input, for example $3\times3$ pixels in all three colours. This makes sense because the elements of pictures, such as edges, corners and textures, are small and compact.

**Shared weights.** The same window weights are used at every position. A detector for vertical edges that is useful at the top left is useful at the bottom right as well, so there is no reason to learn it twice.

Now count the weights. We call the number of values per pixel the number of **channels**, $C_{\text{in}}$ at the input and $C_{\text{out}}$ at the output. One output channel belongs to one detector, also called a **filter** or **kernel**. A filter of $k\times k$ pixels must cover all input channels, so it has $C_{\text{in}}k^2$ weights, plus one bias (a constant that is added). With $C_{\text{out}}$ filters,

```math
\text{parameters}=C_{\text{out}}\big(C_{\text{in}}k^2+1\big).
```

For three colours, 64 filters and $3\times3$ windows this gives $64\cdot(3\cdot9+1)=1{,}792$, instead of 150 million. The size of the picture does not appear in the formula. The same 1,792 numbers work for a small icon and for a large photograph.

A frequent mistake is to forget the factor $C_{\text{in}}$. A “$`3\times3`$ filter” on a colour picture is really a block of $3\times3\times3=27$ weights.

### What deep-learning libraries call convolution

Let $x_{c,i,j}$ be the input value in channel $c$, row $i$ and column $j$. Let $w_{o,c,u,v}$ be the weight of filter $o$ for channel $c$ at position $(u,v)$ inside the window, and $b_o$ its bias. The layer places the window at a position, multiplies each weight with the pixel under it, and adds everything:

```math
y_{o,i,j}=b_o+\sum_{c=1}^{C_{\text{in}}}\sum_{u=0}^{k-1}\sum_{v=0}^{k-1}w_{o,c,u,v}\thinspace x_{c,\thinspace is+u-p,\thinspace js+v-p}.
```

Two numbers in the index are new. The **stride** $s$ says how many pixels the window moves from one output to the next: with $s=2$ it skips every other position. The **padding** $p$ says how many rows and columns of zeros are placed around the picture. The index $is+u-p$ then reads as follows: output row $i$ starts at row $is$ of the padded picture, $u$ steps down inside the window, and $-p$ converts from the padded picture to the original one. Where the index points outside the picture, the value is zero.

Work this out on the $4\times4$ picture whose rows are all $2,2,7,7$, with the filter whose three rows are all $-1,0,1$. The filter subtracts the left column of the window from the right one. Without padding the window fits at two horizontal positions. At the first, the columns under the filter are $2,2,7$, so each row contributes $7-2=5$, and the three rows together 15. At the second, the columns are $2,7,7$, again $5$ per row and 15 in total. The output is a $2\times2$ picture with 15 everywhere: there is an edge near every position the window can reach.

With one ring of zeros around the picture, the second row of the output is $6,15,15,-21$. The 15s are the same as before. The 6 and the $-21$ are new, and they are not in the picture at all: they mark the “edges” between the picture and the artificial zeros around it. We return to this effect of padding when we discuss whether a network knows where something is.

**A word about the name.** In mathematics, the convolution of two sequences flips one of them: it uses $x_{i-u}$, where the layer above uses $x_{i+u}$. What the layer computes is called **cross-correlation**. For learning this makes no difference, because a flipped filter is learned as easily as an unflipped one. It matters when you copy filters from signal-processing code, and it is a popular trap in coding interviews. The test is simple. Give the filter a single one in its top-left corner. If the output is the top-left part of the picture, nothing was flipped.

### Output size

How many positions does the window have? Besides stride and padding there is one more setting, the **dilation** $d$: the filter's weights are spread so that neighbouring weights are $d$ pixels apart. With $d=1$ the window is compact. With $k=3$ and $d=2$ it touches pixels 0, 2 and 4 and so covers five pixels.

Take one direction with $n$ pixels. After padding there are $n+2p$ positions, numbered $0$ to $n+2p-1$. The first weight of the filter sits at the start position $t$, and the last at $t+d(k-1)$. The last weight must still be inside:

```math
t+d(k-1)\le n+2p-1\quad\Longrightarrow\quad t\le n+2p-d(k-1)-1 .
```

The window starts at $0,s,2s,\ldots$ as long as this holds. The number of multiples of $s$ between 0 and some limit $m$ is $\lfloor m/s\rfloor+1$, where $\lfloor\cdot\rfloor$ rounds down and the $+1$ counts the start at zero. Therefore

```math
n_{\text{out}}=\Big\lfloor\frac{n+2p-d(k-1)-1}{s}\Big\rfloor+1 .
```

Three examples. The $4$-pixel row with $k=3$, no padding and $s=1$ gives $\lfloor(4-2-1)/1\rfloor+1=2$, as we saw. The first layer of a ResNet has $k=7$, $s=2$, $p=3$ and an input of 224: $\lfloor(224+6-6-1)/2\rfloor+1=\lfloor111.5\rfloor+1=112$. With $k=3$, $d=2$, no padding and $n=9$: $\lfloor(9-4-1)/1\rfloor+1=5$.

**Keeping the size.** With stride one, the output is smaller than the input by $d(k-1)-2p$. To keep the size we need $2p=d(k-1)$. For $k=3$, $d=1$ this means $p=1$, and for $k=7$ it means $p=3$. If $d(k-1)$ is odd, for example $k=4$, no whole number $p$ works on both sides, and one must pad one side more than the other. If the padded input is shorter than the filter, $n+2p< d(k-1)+1$, there is no position at all, and a program should report an error instead of returning an empty or negative size.

**Why pad, and why use strides?** Without padding every layer shrinks the picture, so a deep network would run out of pixels, and a pixel in the corner would influence only one output while a central pixel influences nine. Padding repairs both, at the price of the artificial border we saw above. Strides, on the other hand, shrink the picture on purpose. The next layers then have fewer positions to calculate and see a larger part of the picture, but fine details are lost, and a task that needs them, such as drawing the exact outline of an object, must recover them later.

The next program calculates the examples of this section. It also compares the size formula with direct counting. Look at the border values of the padded output and at the last two lines.

```python
import numpy as np
np.set_printoptions(linewidth=120)
def conv2d_plain(image, kernel, stride=1, pad=0, dilation=1):
    """One input channel, one filter. Every loop is written out so that each index can be read."""
    image = np.pad(np.asarray(image, float), pad); k = len(kernel)
    span = dilation * (k - 1) + 1                              # how many pixels the filter covers
    rows = (image.shape[0] - span) // stride + 1; cols = (image.shape[1] - span) // stride + 1
    out = np.zeros((rows, cols))
    for i in range(rows):
        for j in range(cols):
            for u in range(k):
                for v in range(k):
                    out[i, j] += kernel[u][v] * image[i * stride + u * dilation, j * stride + v * dilation]
    return out

row = np.array([2, 2, 7, 7])
print("neighbour differences along the row:", [int(row[i + 1] - row[i]) for i in range(3)])
picture = np.tile(row, (4, 1)); edge = [[-1, 0, 1]] * 3
print("no padding:\n", conv2d_plain(picture, edge)); print("zero padding 1:\n", conv2d_plain(picture, edge, pad=1))
# The output-size formula against direct counting, for thousands of settings.
def size(n, k, s=1, p=0, d=1): return (n + 2 * p - d * (k - 1) - 1) // s + 1
checked = 0
for n in range(1, 16):
    for k in range(1, 6):
        for s in range(1, 5):
            for p in range(4):
                for d in range(1, 4):
                    starts = [t for t in range(0, n + 2 * p, s) if t + d * (k - 1) <= n + 2 * p - 1]
                    if n + 2 * p >= d * (k - 1) + 1: assert len(starts) == size(n, k, s, p, d); checked += 1
print("formula agrees with counting in", checked, "settings; 224 with k=7, s=2, p=3 gives", size(224, 7, 2, 3))
print("dense layer weights", 224 * 224 * 3 * 1000, "| convolution parameters", 64 * (3 * 9 + 1))
```

| Check | Result |
| --- | --- |
| Row $2,2,7,7$ with weights $(-1,1)$ | $0,5,0$ |
| $4\times4$ picture, no padding | 15 at all four positions |
| Second output row with zero padding | $6,15,15,-21$ |
| Size formula against counting | equal in 3,084 settings |
| Weights, dense layer against convolution | 150,528,000 against 1,792 |

### Follow the shapes through a small network

In an interview you may be asked to write down every shape of a network. Let us do it for the digit network of this chapter. Its input is one grey picture of $8\times8$ pixels, shape $1\times8\times8$. The parts that are new here are the **ReLU**, which replaces negative values by zero and changes no shape, and **max pooling**, which divides the picture into $2\times2$ squares and keeps the largest value of each.

| Step | Output shape | Weights |
| --- | --- | --- |
| Input | $1\times8\times8$ | |
| Convolution $3\times3$, padding 1, 8 filters, then ReLU | $8\times8\times8$ | $8(1\cdot9+1)=80$ |
| Max pooling $2\times2$ | $8\times4\times4$ | 0 |
| Convolution $3\times3$, padding 1, 16 filters, then ReLU | $16\times4\times4$ | $16(8\cdot9+1)=1{,}168$ |
| Max pooling $2\times2$ | $16\times2\times2$ | 0 |
| Dense layer from $16\cdot2\cdot2=64$ values to 10 digits | $10$ | $10(64+1)=650$ |

Together the network has $80+1168+650=1{,}898$ weights. Notice the typical pattern: the picture gets smaller and the number of channels grows. The early layers know precisely where something is but only what it is in the simplest sense, a short line for example. The late layers know what it is, but only roughly where.

**Practice.** (a) A layer has 16 input channels, 32 output channels and $5\times5$ filters with bias. How many parameters? (b) An input of 32 pixels goes through $k=4$, $s=2$, $p=1$. What is the output size? (c) Why can the network above not be used directly for pictures of $16\times16$ pixels, although its convolutions could?

**Solutions.** (a) $32\cdot(16\cdot25+1)=12{,}832$. (b) $\lfloor(32+2-3-1)/2\rfloor+1=\lfloor15\rfloor+1=16$, exactly half. (c) The dense layer expects 64 numbers, but from $16\times16$ pixels it would receive $16\cdot4\cdot4=256$. Averaging each channel over all positions before the dense layer removes this limitation, as we will see.

## Equivariance and invariance

What should happen to the output of a layer when the object in the picture moves three pixels to the right? There are two sensible wishes. A map of edges should move three pixels as well. The answer to “is there a cat?” should not change at all. The first property is called **equivariance**, the second **invariance**. Mixing them up is one of the most common mistakes in interviews.

### Translation equivariance

Let us first see it with numbers. Take the row $x=(0,0,1,3,0,0)$ and the filter $w=(1,2)$, so that $y_i=x_i+2x_{i+1}$. To avoid borders, let the row be a ring: after the last value comes the first. The output is $y=(0,2,7,3,0,0)$; for example $y_2=1+2\cdot3=7$. Now move the input by one place, $x'=(0,0,0,1,3,0)$. The output becomes $(0,0,2,7,3,0)$. This is the old output, moved by one place.

In general, write $T_\delta$ for the operation that moves a signal by $\delta$ places, $`(T_\delta x)_i=x_{i-\delta}`$: the value that is now at place $i$ was at place $i-\delta$ before. Apply a filter with stride one to the moved signal:

```math
(w\ast T_\delta x)_i=\sum_uw_u(T_\delta x)_{i+u}=\sum_uw_ux_{i+u-\delta}=(w\ast x)_{i-\delta}=(T_\delta(w\ast x))_i.
```

The first step is the definition of the layer, the second the definition of the movement. In the third we recognize the output of the original signal at place $i-\delta$. So moving first and filtering then gives the same as filtering first and moving then. The reason is that the weight $w_u$ depends only on the distance $u$ from the window's start and not on the absolute place. Weight sharing is therefore what creates the property; that the window is small has nothing to do with it.

A function that acts on each value separately, such as the ReLU, also commutes with movement. Hence a whole stack of stride-one convolutions and such functions is equivariant. The converse holds too: every linear map that is equivariant to movement is a convolution. We prove this later.

**Why real networks are only approximately equivariant.** Three things break the argument. First, strides. A network that keeps every second position is equivariant only to movements by multiples of two; after a movement by one pixel it looks at entirely different values. This is an instance of **aliasing**, which we study in detail below, and Zhang (2019) proposed to blur slightly before skipping positions. Second, padding. The zeros at the border do not move with the picture, so a filter can detect them, and deeper layers can learn “this is near the left edge” from them. Third, pictures end: what moves out of the frame is gone. As a consequence, the measured accuracy of ordinary networks can change when pictures move by a few pixels.

### From equivariance to invariance

A classifier should give the same answer wherever the object is. The standard way to get there is to keep equivariant layers until the end and then to throw the position away in one step. **Global average pooling** replaces each channel by its average over all positions,

```math
\bar y_c=\frac1{HW}\sum_{i,j}y_{c,i,j},
```

where $H$ and $W$ are height and width of the map. An average does not depend on the order of its terms. If the map moves inside its frame, the same numbers are added in another order and $\bar y_c$ does not change. In the example above, both outputs have the average $(2+7+3)/6=2$.

Global average pooling has two more advantages. The dense layer after it sees one number per channel, whatever the size of the picture, so the network accepts all sizes. And it saves weights. For a final map with 2,048 channels of $7\times7$ positions and 1,000 classes, a dense layer on all values needs $7\cdot7\cdot2048\cdot1000\approx100$ million weights, and after averaging only $2048\cdot1000\approx2$ million. The price is that the arrangement is lost: eyes above a mouth and a mouth above eyes give the same averages, unless earlier layers have already recognized the arrangement.

**Local max pooling** gives a weaker invariance. If the largest value moves inside its $2\times2$ square, the output stays the same; if it crosses the border of the square, the output changes.

**Other changes** are not covered. Turning, enlarging or viewing the object from another side produces patterns that the layer has never seen, unless we add something. There are three ways. We can show turned pictures in training (data augmentation). We can build the symmetry into the layer, as group convolutions do, which we derive later. Or we can let the network straighten the picture itself, as spatial transformer networks and deformable convolutions do.

Sometimes invariance is unwanted. If the task is to say *where* something is, or if the sky is always at the top, position is information. One can then add two channels that contain the row and column number of each pixel (CoordConv).

## Receptive fields

### How the field grows

The **receptive field** of an output is the part of the input that can influence it. A value after one $3\times3$ layer sees three pixels in each direction. After a second $3\times3$ layer it sees three values of the first layer, which together cover five pixels. Let us find a rule for any stack.

Two numbers describe the state after layer $l$. The field $r_l$ is the number of input pixels that one value sees, in one direction. The spacing $j_l$ (often called the **jump**) is the distance, in input pixels, between the centres of two neighbouring values. At the input, $r_0=1$ and $j_0=1$. A new layer with filter size $k_l$ reads $k_l$ values of the previous layer. The first of them sees $r_{l-1}$ pixels, and each of the other $k_l-1$ adds $j_{l-1}$ new pixels. With stride $s_l$, neighbouring outputs are $s_l$ times further apart than before:

```math
r_l=r_{l-1}+(k_l-1)\thinspace j_{l-1},\qquad j_l=j_{l-1}s_l .
```

With dilation $d_l$ the values it reads are $d_l$ apart, and the first formula contains $d_l(k_l-1)$ instead of $k_l-1$. Note that the stride of a layer enlarges the field of the *following* layers, not its own.

**Three small filters or one large one?** Three $3\times3$ layers with stride one give $r=1+2+2+2=7$, the same field as one $7\times7$ layer. Compare the weights for $C$ channels at input and output: $3\cdot9C^2=27C^2$ against $49C^2$. The stack has 45 percent fewer weights and three activations instead of one, so it can represent more complicated functions. This was the argument for the VGG networks. It is not a law of nature: we will see why some modern networks have returned to large filters.

If the first of the three layers has stride two, the fields are 3, 7 and 11, because the later layers now step two pixels at a time. For a complete ResNet-50 the rule gives a field of 427 pixels and a spacing of 32. This is larger than the whole input of 224 pixels, so each final value can in principle see everything.

**Dilation** enlarges the field without skipping output positions. Layers with $k=3$ and dilations $1,2,4,8$ add $2,4,8,16$ pixels, so the field is $1+2+4+8+16=31$ after four layers. If the dilation doubles in each layer, the field doubles too, while cost and resolution stay the same. WaveNet uses this for sound and DeepLab for segmentation.

### What is really used

That a pixel *can* influence an output does not mean that it does so noticeably. Luo et al. (2016) measured the size of the derivative of one output with respect to every input pixel. The result looks roughly like a bell: large in the centre, and close to zero at the edge of the theoretical field. The reason is a matter of counting. From the central pixel, thousands of paths lead through the layers to the output. From a corner pixel there is only one. The width of this **effective receptive field** grows only like $\sqrt L$ with the number of layers $L$, not like $L$. We derive the square root later in this chapter. It means that a network can need far more depth or stronger downsampling than the simple rule suggests. This is one motivation for attention and for large filters.

### Causal convolutions for sequences

Convolutions also process sequences, such as sound or time series, with one spatial direction: time. If the network predicts the next value, output $t$ must not see anything later than $t$. The usual symmetric padding violates this. With $k=3$ and one zero on each side, output 20 reads the inputs 19, 20 and 21, and so it already knows the value it should predict. Such a network has an excellent training error and is useless.

A **causal convolution** pads only at the start, with $d(k-1)$ zeros and none at the end. Output $t$ then reads $t,t-d,t-2d,\ldots$ and nothing later. This is the counterpart of the causal mask in attention. With $k=2$ and dilations $1,2,4,\ldots,2^{L-1}$ the field after $L$ layers is

```math
1+\sum_{l=0}^{L-1}2^l=1+(2^L-1)=2^L,
```

so 10 layers see 1,024 past values. During training all outputs are calculated in parallel, which a recurrent network cannot do. In exchange, the memory of the network ends exactly at its field, while a recurrent state could in principle keep something forever.

The next program contains a calculator for receptive fields and a causal layer. It finds the inputs that are really used by asking for which of them the gradient is not zero. This is also the best test for a hidden view into the future in your own code.

```python
import torch, torch.nn.functional as F
def receptive_field(layers):
    """layers: (kernel, stride, dilation). Returns the field r and the spacing j after every layer."""
    r, j, history = 1, 1, []
    for k, s, d in layers:
        r += d * (k - 1) * j; j *= s; history.append((r, j))
    return history
print("three 3x3 layers:", receptive_field([(3, 1, 1)] * 3)); print("same with stride 2 first:", receptive_field([(3, 2, 1), (3, 1, 1), (3, 1, 1)]))
# ResNet-50: stem 7x7/2, max-pool 3x3/2, then stages of 3, 4, 6, 3 blocks; the 3x3 layer of the first block of stages 2-4 has stride 2.
resnet50 = [(7, 2, 1), (3, 2, 1)] + [(3, 2 if (stage > 0 and block == 0) else 1, 1) for stage, n in enumerate((3, 4, 6, 3)) for block in range(n)]
print("ResNet-50 final 3x3 layer: field and spacing", receptive_field(resnet50)[-1])

class CausalConv1d(torch.nn.Conv1d):
    """Output t may use inputs 0..t only: pad d(k-1) zeros on the left and none on the right."""
    def __init__(self, cin, cout, k, dilation=1):
        super().__init__(cin, cout, k, dilation=dilation); self.left = dilation * (k - 1)
    def forward(self, x): return super().forward(F.pad(x, (self.left, 0)))

torch.manual_seed(0)
net = torch.nn.Sequential(*[CausalConv1d(1, 1, 2, dilation=2 ** l) for l in range(4)]).double()
x = torch.randn(1, 1, 32, dtype=torch.float64, requires_grad=True)
net(x)[0, 0, 20].backward()
used = x.grad[0, 0].nonzero().flatten().tolist()
print(f"causal stack with dilations 1, 2, 4, 8: output 20 uses inputs {used[0]}..{used[-1]} ({len(used)} values)")
same = torch.nn.Conv1d(1, 1, 3, padding=1).double(); x2 = x.detach().clone().requires_grad_()
same(x2)[0, 0, 20].backward(); print("ordinary 'same' padding: output 20 uses inputs", x2.grad[0, 0].nonzero().flatten().tolist())
assert len(used) == 16 and used[-1] == 20
```

| Network | Result |
| --- | --- |
| Three $3\times3$ layers, stride 1 | fields 3, 5, 7 |
| The first one with stride 2 | fields 3, 7, 11 |
| ResNet-50, last $3\times3$ layer | field 427, spacing 32 |
| Causal, dilations 1, 2, 4, 8 | output 20 uses inputs 5 to 20, that is $2^4=16$ |
| Ordinary padding, $k=3$ | output 20 uses 19, 20 and 21 |

**Practice.** (a) What is the field after $3\times3$, max pooling $2\times2$ with stride 2, and $3\times3$? (b) How many causal layers with $k=2$ and doubling dilation are needed to see one second of sound at 16,000 values per second?

**Solutions.** (a) Fields: $1+2=3$, then $3+1\cdot1=4$ with spacing 2, then $4+2\cdot2=8$. (b) $2^L\ge16{,}000$ needs $L=14$, because $2^{13}=8{,}192$ and $2^{14}=16{,}384$.

## Cost and efficient variants

### Parameters and FLOPs

How much work is a convolution? Consider one output value. It is the sum of $C_{\text{in}}k^2$ products, so it needs about $C_{\text{in}}k^2$ multiplications and as many additions. We count both, which gives $2C_{\text{in}}k^2$ operations (**FLOPs**, floating-point operations). There are $C_{\text{out}}H_{\text{out}}W_{\text{out}}$ output values, hence

```math
\text{FLOPs}\approx2\thinspace C_{\text{in}}C_{\text{out}}k^2H_{\text{out}}W_{\text{out}}
```

per picture. Papers often count **MACs** instead (multiply and add as one), which is half of this number. Always say which one you mean.

For $256$ input and $256$ output channels, $3\times3$ filters and a map of $56\times56$ positions we get $2\cdot256\cdot256\cdot9\cdot3136=3.7\cdot10^9$ operations, although the layer has only $256\cdot256\cdot9=589{,}824$ weights. Each weight is used $56\cdot56$ times. This explains a typical pattern: the early layers with large maps cause most of the work and need most of the memory for activations, while the late layers with many channels hold most of the weights.

**The $1\times1$ convolution.** With $k=1$ the window is a single pixel. The layer then takes the vector of $C_{\text{in}}$ channel values at each pixel and multiplies it by the same matrix everywhere: $y_{\cdot,i,j}=Wx_{\cdot,i,j}+b$. It mixes channels but no positions. This is exactly what the feed-forward layer of a Transformer does with each token.

A main use is to make the expensive $3\times3$ layer smaller. The **bottleneck** block of ResNet-50 first reduces 256 channels to 64 with a $1\times1$ layer, applies the $3\times3$ filters to the 64 channels, and expands to 256 again. Its weights are

```math
256\cdot64+9\cdot64\cdot64+64\cdot256=16{,}384+36{,}864+16{,}384=69{,}632 ,
```

8.5 times fewer than the 589,824 of one direct $3\times3$ layer at 256 channels, and 17 times fewer than two of them.

### Grouped and depthwise-separable convolutions

In an ordinary convolution every output channel reads all input channels. A **grouped convolution** divides the channels into $g$ groups, and each output reads only its own group. With 4 inputs, 8 outputs and 2 groups, outputs 0 to 3 read inputs 0 and 1, and outputs 4 to 7 read inputs 2 and 3. A filter now has only $C_{\text{in}}/g$ channels, so weights and work fall by the factor $g$. ResNeXt uses 32 groups in this way. The disadvantage is that the groups never learn from each other inside the layer. ShuffleNet therefore exchanges channels between the groups from layer to layer.

The extreme case is the **depthwise convolution**: as many groups as input channels, so that every filter reads a single channel. It looks at space and does not mix channels at all. If each input channel gets several filters, their number is called the **channel multiplier**. With 3 input channels, multiplier 2 and $3\times3$ filters there are 6 outputs and $6\cdot9=54$ weights without bias.

After it, a $1\times1$ layer (called **pointwise** here) mixes the channels. With 4 outputs it needs $6\cdot4=24$ weights. Together these are 78 weights, against $3\cdot4\cdot9=108$ for an ordinary layer from 3 to 4 channels. The pair is a **depthwise-separable convolution**. It splits one hard job, combining space and channels, into two simple ones, and it cannot represent every ordinary convolution.

How large is the saving for the usual case with multiplier 1? For $C$ inputs, the depthwise part costs $Ck^2HW$ multiplications and the pointwise part $CC_{\text{out}}HW$. Divide by the ordinary cost:

```math
\frac{Ck^2HW+C\thinspace C_{\text{out}}HW}{C\thinspace C_{\text{out}}k^2HW}=\frac{1}{C_{\text{out}}}+\frac{1}{k^2}.
```

For $k=3$ and 256 outputs this is $0.004+0.111=0.115$: about one ninth of the work. MobileNet, Xception and EfficientNet are built from such blocks. In MobileNetV2 the block is turned around, an **inverted bottleneck**: a $1\times1$ layer first *expands* the few channels by a factor of six, the depthwise filters work on the many channels, where they are cheap, and a last $1\times1$ layer reduces them again without an activation, since a ReLU on few channels would destroy too much information.

**Fewer operations do not mean proportionally less time.** A depthwise layer does little arithmetic but must still read and write complete maps, so the processor mostly waits for memory. A network with one ninth of the operations may be only two or three times faster, or not faster at all. Decide by measuring the time on the target device (Chapter 46). We calculate the reason below.

**Separable filters** are another kind of splitting. Some $k\times k$ filters are the product of a column and a row. The blur with rows $(1,2,1),(2,4,2),(1,2,1)$, divided by 16, equals the column $(1,2,1)/4$ times the row $(1,2,1)/4$. Then a pass with the column followed by one with the row gives the same result with $2k$ instead of $k^2$ multiplications per output. This is exact only for matrices of rank one. For any other filter, the singular value decomposition gives the best approximation of this kind; for a random $3\times3$ filter in the program below it keeps 70 percent of the sum of squares. Inception v3 instead learns pairs of $7\times1$ and $1\times7$ filters directly.

### Let the network weight its channels

A convolution treats all pictures with the same weights. Sometimes the picture itself tells which channels are important: in a dark photograph, colour channels help little. A **squeeze-and-excitation** block (Hu et al., 2018) lets the network react to this at small cost. It works in three steps. *Squeeze*: average each channel over all positions, which gives one number per channel, $z_c$. *Excite*: send these numbers through a small network with two dense layers, whose last function is a sigmoid, so that the results $a_c$ lie between 0 and 1. *Scale*: multiply each channel by its $a_c$,

```math
a=\mathrm{sigmoid}\big(W_2\thinspace\mathrm{ReLU}(W_1z)\big),\qquad y_{c,i,j}=a_c\thinspace x_{c,i,j}.
```

For 256 channels and a hidden layer of $256/16=16$ units, the block has $(256\cdot16+16)+(16\cdot256+256)=8{,}464$ parameters, about 1.4 percent of a $3\times3$ layer with 256 channels. It is a simple form of attention over channels. EfficientNet and several recent large-kernel networks contain it.

### Transposed convolution and upsampling

Networks that draw a picture or mark every pixel must at some point make maps larger again. A strided convolution with $s=2$ turns 8 positions into about 4. A **transposed convolution** goes the other way: every input value is multiplied by the whole filter, and this small stamp is added into the output at positions that are $s$ apart. For the input $(1,2)$, the filter $(5,7,1)$ and stride 2, the stamps are $(5,7,1)$ at position 0 and $(10,14,2)$ at position 2. Added together: $(5,7,1+10,14,2)=(5,7,11,14,2)$.

Its name comes from the matrix view. A convolution is multiplication by a matrix $K$, and stamping is multiplication by the transposed matrix $K^\top$. This is also what the backward pass of a convolution does. The older name “deconvolution” is misleading, because $K^\top$ does not undo $K$.

In the example, position 2 received two contributions, and its neighbours only one. This unevenness appears as a **checkerboard pattern** in generated pictures. It arises when the filter size is not divisible by the stride. Three remedies are common: choose for example filter size 4 with stride 2; or first enlarge the map by copying or interpolating pixels and then apply an ordinary convolution; or use **pixel shuffle**, which calculates $r^2$ times as many channels at the small size and sorts them into an $r$ times larger map. With $r=2$, the four channels $(1,2,3,4)$ at one pixel become the square with rows $(1,2)$ and $(3,4)$.

### Pooling versus strided convolution

Max pooling keeps the largest value of each window: “was the pattern anywhere here?” Average pooling keeps the mean. Neither has weights. A strided convolution also reduces the map but learns how to summarize, and costs weights and work. Many modern networks use strided convolutions between their stages and global average pooling only at the end.

In the backward pass the two kinds of pooling behave differently. Suppose the window is $(4,9,1,2)$ and the upstream gradient is 8. Max pooling sends everything to the winner, $(0,8,0,0)$, because a small change of the other values does not change the maximum. Average pooling distributes evenly, $(2,2,2,2)$, because each value enters with the factor $1/4$. If two values are equally large, the maximum has no unique derivative, and a library picks one of them by a fixed rule.

### Sample a displaced point between pixels

An ordinary filter always reads the same square grid of points. Curved or bent objects do not fit well into squares. A **deformable convolution** therefore calculates, from the features at each place, a small displacement for every point of the grid. The weights stay shared; only the reading points move.

A displaced point usually lies between pixels, and we need a value there. In one direction, take a point $a$ of the way from $x_i$ to $x_{i+1}$, with $a$ between 0 and 1. **Linear interpolation** gives $(1-a)x_i+ax_{i+1}$: at $a=0$ this is $x_i$, at $a=1$ it is $x_{i+1}$, and between them a straight line. In two directions, let $a$ be the fraction downwards and $b$ the fraction to the right. First interpolate horizontally in the upper and in the lower row, then vertically between the two results. Multiplying out, the four corners get the weights $(1-a)(1-b)$, $(1-a)b$, $a(1-b)$ and $ab$, which add up to 1.

An example: the upper row is $(0,4)$, the lower $(8,12)$. We read a quarter of the way down ($a=1/4$) and halfway across ($b=1/2$). The horizontal results are 2 and 10, and the vertical step gives $\frac34\cdot2+\frac14\cdot10=4$. A filter weight of 3 at this point then contributes 12.

How can the network learn the displacement? The value changes smoothly with it. Differentiate $(1-a)\cdot2+a\cdot10$ with respect to $a$: the result is $10-2=8$. Moving down increases the value, and the gradient tells the network so. The program below confirms the value 4 and the derivatives 8 (down) and 4 (across). At the border of the picture one must still decide what lies outside, for example zeros. With all displacements zero, the ordinary convolution returns.

## Classic architectures

It helps to know not only the names but the one idea that each network added.

**LeNet-5** (LeCun et al., 1998) read handwritten digits and set the pattern that our small network still follows: convolution, downsampling, convolution, downsampling, dense layers. **AlexNet** (Krizhevsky et al., 2012) made it much larger, used ReLU, dropout, data augmentation and training on graphics processors, and won the ImageNet competition by a large margin. **VGG** (2014) showed that simply stacking $3\times3$ layers works well. **GoogLeNet**, also called **Inception** (2014), applied filters of several sizes side by side and kept them affordable with $1\times1$ reductions.

### Residual networks

In theory a deeper network can only be better: the additional layers could copy their input. In practice, a plain network of 56 layers had a *higher training error* than one of 20 (He et al. showed this on the small pictures of CIFAR-10). So the problem was not overfitting but optimization. Copying is hard to learn for a stack of nonlinear layers.

**ResNet** (He et al., 2016) builds the copy in. Instead of learning the complete output, a block learns a correction $F(x)$ that is added to its input:

```math
y=x+F(x),\qquad \frac{\partial y}{\partial x}=I+\frac{\partial F}{\partial x}.
```

If the best block does nothing, its weights only have to go to zero. The derivative shows the second advantage. For a chain of $L$ plain layers, the gradient is a product of $L$ factors; if each is about 0.6, then after 50 layers $0.6^{50}\approx8\cdot10^{-12}$ is left. In the residual chain the identity $I$ guarantees a direct path on which nothing is multiplied away. The program below builds both chains with the same random weights: the gradient at the input is about $10^{-12}$ in the plain one and 21 in the residual one. This enabled networks with 50 to 152 layers and more.

Where a block changes the number of channels or the size of the map, $x$ and $F(x)$ do not fit together. The shortcut then contains a $1\times1$ convolution with the right number of channels and the stride 2 (a **projection shortcut**).

**DenseNet** connects differently: every layer receives the outputs of all previous layers side by side, instead of their sum.

### Efficient and modern designs

**EfficientNet** (Tan and Le, 2019) asked how to spend additional compute. One can add layers (depth), channels (width) or pixels (resolution). The work grows in proportion to depth, but with the square of the width, since both $C_{\text{in}}$ and $C_{\text{out}}$ grow, and with the square of the resolution, since height and width grow. The authors scale all three together with one number $\phi$:

```math
\text{depth}\propto\alpha^\phi,\quad\text{width}\propto\beta^\phi,\quad\text{resolution}\propto\gamma^\phi,\qquad\text{work}\propto(\alpha\beta^2\gamma^2)^\phi .
```

They found $\alpha=1.2$, $\beta=1.1$ and $\gamma=1.15$ by a small search. Since $1.2\cdot1.21\cdot1.3225=1.92\approx2$, each increase of $\phi$ by one roughly doubles the work.

**ConvNeXt** (Liu et al., 2022) started from ResNet-50 and adopted, one after another, the design decisions of vision Transformers. Its block first applies a large $7\times7$ depthwise filter, which mixes positions, then LayerNorm, then a $1\times1$ layer that expands four times, a GELU, and a $1\times1$ layer that reduces again. These two mix channels. The structure is that of a Transformer block, with the depthwise filter in the place of attention. For 96 channels the block has $96\cdot50=4{,}800$ parameters in the depthwise layer, 192 in the normalization and $37{,}248+36{,}960$ in the two others. The network matched the Swin Transformer on ImageNet. A large part of what had been credited to attention had come from the training recipe and the general layout.

The next program contains these blocks in PyTorch, checks the parameter counts of this section, compares the plain and the residual chain, and repeats the pixel shuffle and the interpolation. The version of the ConvNeXt block shown here already includes the normalization of ConvNeXt V2, which adds $2\cdot384=768$ parameters and is explained later.

```python
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(4)
size_of = lambda m: sum(p.numel() for p in m.parameters())
class Bottleneck(nn.Module):
    """ResNet-50 block: 1x1 down, 3x3, 1x1 up, plus the shortcut."""
    def __init__(self, cin, mid, cout, stride=1):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(cin, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.ReLU(), nn.Conv2d(mid, mid, 3, stride, 1, bias=False), nn.BatchNorm2d(mid), nn.ReLU(), nn.Conv2d(mid, cout, 1, bias=False), nn.BatchNorm2d(cout))
        self.short = nn.Identity() if stride == 1 and cin == cout else nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
    def forward(self, x): return F.relu(self.body(x) + self.short(x))
class SqueezeExcite(nn.Module):
    """Average each channel over space, run a small network, and rescale the channels by numbers in (0, 1)."""
    def __init__(self, c, r=16): super().__init__(); self.net = nn.Sequential(nn.Linear(c, c // r), nn.ReLU(), nn.Linear(c // r, c), nn.Sigmoid())
    def forward(self, x): return x * self.net(x.mean((2, 3)))[:, :, None, None]
class InvertedResidual(nn.Module):
    """MobileNetV2 block: 1x1 up, depthwise 3x3, 1x1 down without activation."""
    def __init__(self, c, expand=6):
        super().__init__(); m = c * expand
        self.body = nn.Sequential(nn.Conv2d(c, m, 1, bias=False), nn.BatchNorm2d(m), nn.ReLU6(), nn.Conv2d(m, m, 3, padding=1, groups=m, bias=False), nn.BatchNorm2d(m), nn.ReLU6(), nn.Conv2d(m, c, 1, bias=False), nn.BatchNorm2d(c))
    def forward(self, x): return x + self.body(x)
class GRN(nn.Module):
    """Global response normalisation (ConvNeXt V2), channels last."""
    def __init__(self, c): super().__init__(); self.g = nn.Parameter(torch.zeros(c)); self.b = nn.Parameter(torch.zeros(c))
    def forward(self, x): n = x.norm(dim=(1, 2), keepdim=True); return self.g * (x * n / (n.mean(-1, keepdim=True) + 1e-6)) + self.b + x
class ConvNeXtBlock(nn.Module):
    """Depthwise 7x7, LayerNorm, 1x1 up by four, GELU, GRN, 1x1 down, shortcut."""
    def __init__(self, c): super().__init__(); self.dw = nn.Conv2d(c, c, 7, padding=3, groups=c); self.norm = nn.LayerNorm(c); self.up = nn.Linear(c, 4 * c); self.grn = GRN(4 * c); self.down = nn.Linear(4 * c, c)
    def forward(self, x): y = self.norm(self.dw(x).permute(0, 2, 3, 1)); return x + self.down(self.grn(F.gelu(self.up(y)))).permute(0, 3, 1, 2)
x = torch.randn(2, 256, 14, 14)
conv_weights = lambda m: sum(l.weight.numel() for l in m.modules() if isinstance(l, nn.Conv2d))
print("bottleneck 256-64-256: convolution weights", conv_weights(Bottleneck(256, 64, 256)), "| output", tuple(Bottleneck(256, 64, 256)(x).shape), "| with stride 2 to 512:", tuple(Bottleneck(256, 128, 512, 2)(x).shape))
print("squeeze-excite on 256 channels:", size_of(SqueezeExcite(256)), "parameters"); print("inverted residual, 24 channels:", conv_weights(InvertedResidual(24)), "convolution weights")
print("ConvNeXt block, 96 channels:", size_of(ConvNeXtBlock(96)), "parameters, output", tuple(ConvNeXtBlock(96)(torch.randn(1, 96, 8, 8)).shape))
# A deep plain chain and a deep residual chain: how large is the gradient that reaches the first layer?
def first_gradient(residual, depth=50):
    g = torch.Generator().manual_seed(0); layers = [0.6 * torch.randn(16, 16, generator=g) / 4 for _ in range(depth)]
    h0 = torch.randn(16, generator=g).requires_grad_(); h = h0
    for W in layers: h = h + torch.tanh(W @ h) if residual else torch.tanh(W @ h)
    h.sum().backward(); return h0.grad.norm().item()
print(f"gradient norm at the input after 50 layers: plain {first_gradient(False):.1e}, residual {first_gradient(True):.1e}")
# Pixel shuffle, bilinear sampling and dynamic offsets.
print("pixel shuffle of channels (1,2,3,4) at one pixel:\n", F.pixel_shuffle(torch.tensor([1., 2, 3, 4]).view(1, 4, 1, 1), 2)[0, 0])
patch = torch.tensor([[0., 4.], [8., 12.]]); pos = torch.tensor([0.25, 0.5], requires_grad=True)
r0, c0 = pos.detach().floor().long().tolist(); a, b = pos[0] - r0, pos[1] - c0
value = (1 - a) * ((1 - b) * patch[r0, c0] + b * patch[r0, c0 + 1]) + a * ((1 - b) * patch[r0 + 1, c0] + b * patch[r0 + 1, c0 + 1]); value.backward()
print("bilinear sample", value.item(), "| derivative with respect to (row, column):", pos.grad.tolist())
```

| Block | Counted by the program |
| --- | --- |
| Bottleneck 256–64–256, convolutions | 69,632 |
| Squeeze-and-excitation, 256 channels | 8,464 |
| Inverted residual, 24 channels, expansion 6 | 8,208 |
| ConvNeXt block with response normalization, 96 channels | 79,968 |
| Gradient after 50 layers, plain and residual | $1.3\cdot10^{-12}$ and 21 |

**Practice.** (a) Check the 8,208 weights of the inverted residual block. (b) A layer has 32 inputs, 64 outputs and $3\times3$ filters. Compare the weights for 1, 4 and 32 groups. (c) Why does a residual block need no correction of the gradient when $F$ is badly initialized with very small weights?

**Solutions.** (a) The expansion from 24 to 144 channels needs $24\cdot144=3{,}456$, the depthwise layer $144\cdot9=1{,}296$ and the reduction 3,456; together 8,208. (b) $32\cdot64\cdot9=18{,}432$; divided by 4 this is 4,608, and by 32 it is 576. (c) Then $\partial F/\partial x\approx0$ and the total derivative is close to the identity, so the gradient passes unchanged. In a plain chain the same small weights would remove it.

## Convolution and attention

A **Vision Transformer** (ViT; Dosovitskiy et al., 2021) divides the picture into squares of $16\times16$ pixels, turns every square into a vector, adds a vector for its position, and processes the sequence with an ordinary Transformer. The first step is itself a convolution: filter size 16 and stride 16. A picture of $224\times224$ gives $14\times14=196$ vectors, called tokens.

After that, the two approaches differ in one central point: how a position collects information from others. In a convolution the weights are fixed after training and depend only on the distance. In attention the weights are calculated from the content of this picture, and every position can look at every other from the first layer on.

This has three consequences. The first concerns data. Convolution starts with correct assumptions about pictures, namely that neighbours belong together and that patterns may occur anywhere. A ViT must learn both. Trained only on the 1.3 million pictures of ImageNet, it does worse than a convolutional network unless regularization and augmentation are strong; with much larger pretraining data it catches up or wins.

The second concerns cost. A convolution costs the same per pixel, however large the picture is. Attention compares all pairs. Halving the size of the squares gives four times as many tokens and sixteen times as many pairs. Networks for high resolution therefore restrict attention to local windows (Swin) or shrink the map in stages.

The third concerns flexibility. Tokens of pictures and of text can be processed by the same Transformer, which makes combinations of language and vision natural. From the other side, convolutions with large filters or with weights that depend on the picture have narrowed the distance. Chapter 50 continues this comparison for tasks such as detection.

## Implementing convolution

There are several ways to calculate the same layer. Knowing them explains both the speed of libraries and the usual interview task.

**Direct calculation** loops over output positions, channels and filter positions, as in the first program. It is easy to check and slow in Python.

**im2col** turns the layer into one matrix product. Cut out the patch under the window for every output position and write its $C_{\text{in}}k^2$ values into a column. All columns together form a matrix with $C_{\text{in}}k^2$ rows and $H_{\text{out}}W_{\text{out}}$ columns. Write each filter as a row. The product of the two matrices contains all outputs at once. For the row $(1,2,3)$ and the filter $(5,7)$ the patches are $(1,2)$ and $(2,3)$, and the product gives $5+14=19$ and $10+21=31$. Matrix products (called **GEMM**, general matrix multiplication, in libraries) are the best optimized operation on every processor. The price is memory: with stride one, every pixel is copied into up to $k^2$ columns, nine times for $k=3$. A map of 1.6 MB becomes a matrix of about 14 MB. Libraries for graphics processors therefore collect the patches in small portions while they multiply and never store the large matrix. This is called **implicit GEMM**; NVIDIA's cuDNN and CUTLASS work in this way.

**Fast Fourier transform.** In frequency space a convolution is a simple product of numbers, as we will prove. Transforming, multiplying and transforming back costs about $n\log n$ for $n$ pixels, whatever the size of the filter. This is worth it for large filters and hardly ever for $3\times3$.

**Winograd's algorithms** save multiplications for small filters. For a $2\times2$ piece of the output and $3\times3$ filters they need 16 multiplications instead of $4\cdot9=36$, but more additions and some accuracy. We derive the idea in one dimension below.

### Convolution as a structured matrix

A convolution is linear, so it can be written as a matrix. For three inputs and the filter $(5,7)$:

```math
\begin{pmatrix}y_0\cr y_1\end{pmatrix}=\begin{pmatrix}5&7&0\cr0&5&7\end{pmatrix}\begin{pmatrix}x_0\cr x_1\cr x_2\end{pmatrix}.
```

Every row contains the same weights, moved by one place. Such a matrix with constant diagonals is called a **Toeplitz matrix**; if the rows also wrap around at the end, it is **circulant**. So a convolution is a dense layer in which most weights are zero and the others are repeated.

The matrix also gives us the backward pass for free. For $y=Kx$, the gradient of the loss with respect to $x$ is $K^\top g$, where $g$ holds the gradients with respect to $y$. With $g=(10,20)$ this is $(5\cdot10,\ 7\cdot10+5\cdot20,\ 7\cdot20)=(50,170,140)$. The middle input was used twice and collects both contributions.

The next program checks Winograd's method in one and two dimensions, the calculation by Fourier transform, a separable filter and the matrix above against the direct calculation.

```python
import numpy as np
rng = np.random.default_rng(5)
corr = lambda x, w: np.array([[np.sum(x[i:i + w.shape[0], j:j + w.shape[1]] * w) for j in range(x.shape[1] - w.shape[1] + 1)] for i in range(x.shape[0] - w.shape[0] + 1)])
# 1. Winograd F(2x2, 3x3): transform the 4 x 4 tile and the filter, multiply 16 numbers, transform back.
B = np.array([[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1.]]); G = np.array([[1, 0, 0], [.5, .5, .5], [.5, -.5, .5], [0, 0, 1.]]); A = np.array([[1, 1, 1, 0], [0, 1, -1, -1.]])
tile, w = rng.normal(size=(4, 4)), rng.normal(size=(3, 3)); M = (G @ w @ G.T) * (B @ tile @ B.T)
print("Winograd: multiplications", M.size, "instead of", 4 * 9, "| error", np.abs(A @ M @ A.T - corr(tile, w)).max().round(16))
x1, w1 = np.array([1., 2, 3, 4]), np.array([1., 0, 2]); m = (G @ w1) * (B @ x1); print("one dimension by hand: m =", m, "-> outputs", A @ m)
# 2. FFT convolution: pad both to the full length, multiply the spectra, transform back; flip the filter to get correlation.
img, big = rng.normal(size=(64, 64)), rng.normal(size=(15, 15)); full = 64 + 15 - 1
prod = np.fft.irfft2(np.fft.rfft2(img, (full, full)) * np.fft.rfft2(big[::-1, ::-1], (full, full)), (full, full))[14:64, 14:64]
print("FFT convolution error", f"{np.abs(prod - corr(img, big)).max():.1e}")
# 3. A rank-one filter splits into a column and a row pass; the SVD finds the best split of any filter.
blur = np.outer([1, 2, 1], [1, 2, 1]) / 16; print("rank of the 3x3 blur", np.linalg.matrix_rank(blur), "| two passes give the same result:", np.allclose(corr(corr(img, blur.sum(1)[:, None]), blur.sum(0)[None]), corr(img, blur)))
s = np.linalg.svd(w, compute_uv=False); print(f"random 3x3 filter: best rank-one approximation keeps {s[0] ** 2 / (s ** 2).sum():.0%} of its energy")
# 4. Convolution as a matrix: the forward pass multiplies by K, the input gradient by K transposed.
k1 = np.array([5., 7]); K = np.array([[k1[j - i] if 0 <= j - i < 2 else 0 for j in range(3)] for i in range(2)]); print("matrix\n", K, "\nK x =", K @ [1, 2, 3], "| K^T g =", K.T @ [10, 20])
```

| Method | Check |
| --- | --- |
| Winograd, $2\times2$ outputs of a $3\times3$ filter | 16 multiplications, error below $10^{-15}$ |
| Winograd, one dimension | products $-2,\ 7.5,\ 1.5,\ -4$ give 7 and 10 |
| Fourier transform, $64\times64$ picture, $15\times15$ filter | largest difference $4\cdot10^{-14}$ |
| Column pass and row pass for the blur | same result, matrix rank 1 |
| Best column-times-row version of a random filter | keeps 70 percent of its squares |

### Points that matter in practice

**Memory layout.** The four-dimensional array of activations must be stored as one long line. NCHW stores one complete channel map after the other. NHWC, also called channels-last, stores all channels of a pixel next to each other. The second order fits the way in which the matrix units of modern graphics processors read data, and it is usually faster in mixed-precision training: `model.to(memory_format=torch.channels_last)`.

**Memory for activations.** Training must keep the output of each layer until the backward pass. At high resolution this dominates everything. One output of $256\times56\times56$ numbers takes 3.2 MB in 32-bit precision (FP32); with 256 pictures in a batch that is 0.8 GB for a single layer.

**BatchNorm on several devices.** BatchNorm normalizes with the mean and variance of the batch. If every device sees only two or four pictures, these numbers are very noisy. **Synchronized** BatchNorm calculates them over all devices, at the cost of communication in every such layer.

**Reading data.** Decoding JPEG files and augmenting pictures often takes longer than the calculation on the graphics processor, which then waits. Use several worker processes, or decode on the graphics processor, for example with NVIDIA DALI. Look at its utilization before you optimize the network.

## A complete network from scratch

Now we put everything together: a convolutional network with forward pass, backward pass, gradient check and training, using only NumPy. A complete version of this kind is the best preparation for the common task “implement a convolution”, because it shows where the mistakes hide.

**Forward.** The layer stores, for each of the $k\times k$ filter positions, the picture shifted accordingly: `patches[u, v]` contains the pixel under weight $(u,v)$ for *all* output positions at once. This needs loops only over the nine filter positions and not over the pixels. Then one summation over channels and filter positions gives the output.

**Backward.** Let $g$ be the gradient of the loss with respect to the output. Three rules are needed, and each is one line in the program. The gradient of a weight is the sum, over pictures and positions, of $g$ times the pixel that the weight saw. The gradient of a bias is the sum of $g$. For the input, multiply $g$ by the weights, which gives a small patch of gradients per output position, and add every patch back to the place it was read from. The word *add* is important: a pixel in several windows collects several contributions. The derivation follows in the next part of the chapter.

**Other layers.** ReLU passes the gradient where its input was positive. Max pooling remembers the position of the winner. The dense layer follows the usual rule for $y=Wx+b$. The softmax with cross-entropy has the simple gradient $p-\text{one-hot}(y)$, the predicted probabilities minus one at the correct class.

**Check before training.** The program compares every weight gradient of a tiny network with $(L(w+\epsilon)-L(w-\epsilon))/(2\epsilon)$. This finds wrong indices immediately. An untested backward pass often still learns something, only badly, and such a mistake is hard to find later.

**Training.** We use 1,000 pictures of digits with $8\times8$ pixels, 300 others to watch the progress, and 497 to test at the end. For comparison, a dense network with almost the same number of weights is trained in the same way. Finally the test pictures are moved to the right by one and by two pixels. Think for a moment about what you expect.

```python
import numpy as np
from sklearn.datasets import load_digits
class Conv:
    """Convolution with stride and zero padding. Weights: (out, in, k, k)."""
    def __init__(self, cin, cout, k, stride=1, pad=0, rng=None):
        self.w = rng.normal(size=(cout, cin, k, k)) * np.sqrt(2 / (cin * k * k)); self.b = np.zeros(cout)
        self.k, self.s, self.p = k, stride, pad
    def forward(self, x):
        n, c, h, w = x.shape; k, s, p = self.k, self.s, self.p; self.shape = x.shape
        padded = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))
        self.ho, self.wo = (h + 2 * p - k) // s + 1, (w + 2 * p - k) // s + 1
        # patches[u, v] holds the pixel under filter position (u, v) for every output position at once
        self.patches = np.zeros((n, c, k, k, self.ho, self.wo))
        for u in range(k):
            for v in range(k):
                self.patches[:, :, u, v] = padded[:, :, u:u + s * self.ho:s, v:v + s * self.wo:s][:, :, :self.ho, :self.wo]
        return np.einsum("ncuvij,ocuv->noij", self.patches, self.w, optimize=True) + self.b[:, None, None]
    def backward(self, g):
        self.dw = np.einsum("noij,ncuvij->ocuv", g, self.patches, optimize=True); self.db = g.sum((0, 2, 3))
        n, c, h, w = self.shape; k, s, p = self.k, self.s, self.p
        back = np.einsum("noij,ocuv->ncuvij", g, self.w, optimize=True); dx = np.zeros((n, c, h + 2 * p, w + 2 * p))
        for u in range(k):
            for v in range(k):
                dx[:, :, u:u + s * self.ho:s, v:v + s * self.wo:s] += back[:, :, u, v]       # add, never overwrite
        return dx[:, :, p:p + h, p:p + w]
class ReLU:
    def forward(self, x): self.on = x > 0; return x * self.on
    def backward(self, g): return g * self.on
class MaxPool2:
    """2x2 windows, stride 2. A tie goes to the first maximum in reading order."""
    def forward(self, x):
        n, c, h, w = x.shape; self.shape = x.shape
        win = x.reshape(n, c, h // 2, 2, w // 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(n, c, h // 2, w // 2, 4)
        self.winner = win.argmax(-1); return win.max(-1)
    def backward(self, g):
        n, c, h, w = self.shape; win = np.zeros((*g.shape, 4)); np.put_along_axis(win, self.winner[..., None], g[..., None], -1)
        return win.reshape(n, c, h // 2, w // 2, 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(n, c, h, w)
class Dense:
    def __init__(self, nin, nout, rng): self.w = rng.normal(size=(nout, nin)) * np.sqrt(1 / nin); self.b = np.zeros(nout)
    def forward(self, x): self.shape = x.shape; self.x = x.reshape(len(x), -1); return self.x @ self.w.T + self.b
    def backward(self, g): self.dw = g.T @ self.x; self.db = g.sum(0); return (g @ self.w).reshape(self.shape)
def loss_and_grad(scores, y):
    s = scores - scores.max(1, keepdims=True); p = np.exp(s); p /= p.sum(1, keepdims=True); n = len(y)
    loss = -np.log(p[np.arange(n), y] + 1e-300).mean(); p[np.arange(n), y] -= 1; return loss, p / n
class Net:
    def __init__(self, layers): self.layers = layers
    def forward(self, x):
        for l in self.layers: x = l.forward(x)
        return x
    def backward(self, g):
        for l in reversed(self.layers): g = l.backward(g)
        return g
    def with_weights(self): return [l for l in self.layers if hasattr(l, "w")]

rng = np.random.default_rng(14)
# 1. Gradient check on a tiny network: every weight of both convolutions against a finite difference.
small = Net([Conv(1, 2, 3, 1, 1, rng), ReLU(), MaxPool2(), Conv(2, 3, 3, 2, 1, rng), ReLU(), Dense(3, 4, rng)])
xs, ys = rng.normal(size=(3, 1, 4, 4)), np.array([0, 3, 1])
_, g = loss_and_grad(small.forward(xs), ys); small.backward(g); worst = 0.0
for l in small.with_weights():
    for name in ("w", "b"):
        value, exact = getattr(l, name), getattr(l, "d" + name).copy()
        for i in np.ndindex(value.shape):
            old = value[i]; value[i] = old + 1e-6; up = loss_and_grad(small.forward(xs), ys)[0]
            value[i] = old - 1e-6; down = loss_and_grad(small.forward(xs), ys)[0]; value[i] = old
            worst = max(worst, abs((up - down) / 2e-6 - exact[i]))
print(f"gradient check: largest error {worst:.1e}")
# 2. Train on 8 x 8 images of handwritten digits.
data = load_digits(); order = rng.permutation(len(data.target)); X = data.images[order][:, None] / 16.0; Y = data.target[order]
xtr, ytr, xva, yva, xte, yte = X[:1000], Y[:1000], X[1000:1300], Y[1000:1300], X[1300:], Y[1300:]
def train(net, epochs=15, lr=0.1, momentum=0.9, batch=50):
    vel = [(np.zeros_like(l.w), np.zeros_like(l.b)) for l in net.with_weights()]
    for epoch in range(epochs):
        idx = rng.permutation(len(xtr)); total = 0.0
        for a in range(0, len(idx), batch):
            b = idx[a:a + batch]; loss, g = loss_and_grad(net.forward(xtr[b]), ytr[b]); net.backward(g); total += loss * len(b)
            for l, (vw, vb) in zip(net.with_weights(), vel):
                vw *= momentum; vw -= lr * l.dw; l.w += vw; vb *= momentum; vb -= lr * l.db; l.b += vb
        if epoch in (0, 4, epochs - 1): print(f"  epoch {epoch + 1:2d}: training loss {total / len(idx):.3f}, validation accuracy {accuracy(net, xva, yva):.3f}")
    return net
accuracy = lambda net, x, y: float((net.forward(x).argmax(1) == y).mean())
def shifted(x, s): out = np.zeros_like(x); out[..., s:] = x[..., :x.shape[-1] - s] if s else x; return out
cnn = Net([Conv(1, 8, 3, 1, 1, rng), ReLU(), MaxPool2(), Conv(8, 16, 3, 1, 1, rng), ReLU(), MaxPool2(), Dense(64, 10, rng)])
count = lambda net: sum(l.w.size + l.b.size for l in net.with_weights())
print("shapes:", [cnn.layers[0].forward(xte[:1]).shape[1:]] + [tuple(s) for s in ((8, 4, 4), (16, 4, 4), (16, 2, 2), (10,))], "parameters", count(cnn))
print("convolutional network"); train(cnn)
mlp = Net([Dense(64, 25, rng), ReLU(), Dense(25, 10, rng)]); print("dense network, parameters", count(mlp)); train(mlp)
for s in (0, 1, 2): print(f"test images moved {s} pixels to the right: convolutional {accuracy(cnn, shifted(xte, s), yte):.3f}, dense {accuracy(mlp, shifted(xte, s), yte):.3f}")
```

| | Convolutional network | Dense network |
| --- | --- | --- |
| Parameters | 1,898 | 1,885 |
| Validation accuracy after 1, 5 and 15 rounds | 0.707, 0.960, 0.970 | 0.800, 0.950, 0.963 |
| Test accuracy, original pictures | 0.962 | 0.972 |
| Test accuracy, moved by 1 pixel | 0.588 | 0.451 |
| Test accuracy, moved by 2 pixels | 0.388 | 0.155 |

The result contradicts a simple belief. On the original pictures the dense network is not worse; it is even one point better, a difference of five pictures out of 497, which one run cannot distinguish from chance. These digits are all centred and equally large, so weight sharing has little to offer. The advantage appears when the digits move. But the convolutional network suffers as well, for the reasons given above: it has two pooling steps, and its dense layer at the end connects each class with *particular* positions of the last map. “Uses convolutions” does not mean “does not care about position”.

**Practice.** (a) What happens if the backward pass overwrites instead of adding? (b) Why does the program initialize the filters with the standard deviation $\sqrt{2/(C_{\text{in}}k^2)}$? (c) Change the network so that a movement of the digit matters less.

**Solutions.** (a) Pixels under several windows lose all contributions but the last. The gradients of the last layers remain correct, those of the earlier ones become wrong, and the gradient check fails. (b) Each output adds $C_{\text{in}}k^2$ products. This size keeps the variance of the signals roughly constant from layer to layer when half of them are set to zero by ReLU (Chapter 13). (c) Replace the last map by its average over the positions, or train with randomly moved digits. Both give up a little of the information about position.

## What filters learn, and what CNNs exploit

### From edges to objects

If one draws the filters of the first layer of a network trained on photographs, one sees small striped patterns in different directions, known as **Gabor filters** (a wave multiplied by a bell curve), and blobs of colour. They resemble the preferred patterns of early cells in the visual system of animals. This is not a coincidence: edges are an economical description of natural pictures. Deeper layers react to textures, then to parts such as wheels or eyes, then to whole objects (Zeiler and Fergus, 2014).

High accuracy does not mean that a network looks at what we would look at. Geirhos et al. (2019) showed that networks trained on ImageNet rely strongly on texture: a cat with the skin of an elephant is called an elephant. Networks also use **shortcuts**, properties that happen to be linked with the class in the training data, such as snow behind a wolf or the mark of a particular hospital in an X-ray picture. And tiny, deliberately chosen changes of the pixels can change the answer completely (Chapter 57).

### Where did the network look?

Three tools show what influenced a decision.

**Class activation map (CAM).** Suppose the network ends with global average pooling and one dense layer. The score of class $k$ is $b_k+\sum_cw_{k,c}\bar y_c$. Insert the definition of the average and exchange the two sums:

```math
\text{score}_k=b_k+\sum_cw_{k,c}\frac1{HW}\sum_{i,j}y_{c,i,j}=b_k+\frac1{HW}\sum_{i,j}\underbrace{\sum_cw_{k,c}\thinspace y_{c,i,j}}_{M_k(i,j)} .
```

So the score is exactly the bias plus the average of the map $M_k$, and $M_k(i,j)$ says how much position $(i,j)$ contributes. No approximation is involved.

**Grad-CAM** (Selvaraju et al., 2017) extends this to networks with another ending. It replaces the weights $w_{k,c}$ by the average derivative of the score with respect to channel $c$, and usually keeps only positive values. For a network with global average pooling the derivative of the score with respect to one position of channel $c$ is $w_{k,c}/(HW)$, so Grad-CAM gives the same map up to a constant factor.

**Occlusion.** Hide a small square of the picture and note how much the score falls. Repeat for all squares. This needs no access to the inside of the network. But a grey square is itself an unusual input, so the result also depends on what we hide with.

The next program trains a small network with global average pooling on the digits and checks both statements about the maps exactly. It then finds the most important square by occlusion.

```python
import warnings; warnings.filterwarnings("ignore")
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.datasets import load_digits
torch.manual_seed(6); data = load_digits(); order = np.random.default_rng(6).permutation(1797)
X = torch.tensor(data.images[order] / 16.0, dtype=torch.float32)[:, None]; Y = torch.tensor(data.target[order])
features = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU()); head = nn.Linear(32, 10)
opt = torch.optim.Adam([*features.parameters(), *head.parameters()], 3e-3)
for step in range(600):
    b = torch.randint(0, 1300, (100,)); loss = F.cross_entropy(head(features(X[b]).mean((2, 3))), Y[b]); opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad(): print(f"network with global average pooling: test accuracy {(head(features(X[1300:]).mean((2, 3))).argmax(1) == Y[1300:]).float().mean():.3f}")
image, label = X[1300:1301], int(Y[1300]); A = features(image); A.retain_grad(); score = head(A.mean((2, 3)))[0, label]; score.backward()
cam = torch.einsum("c,cij->ij", head.weight[label], A[0])                         # class activation map: weighted sum of the channel maps
print(f"class score {score.item():.4f} = bias {head.bias[label].item():.4f} + average of the map {cam.mean().item():.4f}")
grad_weights = A.grad[0].mean((1, 2)); gradcam = torch.einsum("c,cij->ij", grad_weights, A[0])
print("Grad-CAM weights times 64 equal the classifier weights:", torch.allclose(grad_weights * 64, head.weight[label], atol=1e-6), "| maps proportional:", torch.allclose(gradcam * 64, cam, atol=1e-5))
with torch.no_grad():                                                              # occlusion: hide 2 x 2 squares and record the drop
    drop = torch.zeros(4, 4)
    for i in range(4):
        for j in range(4):
            hidden = image.clone(); hidden[..., 2 * i:2 * i + 2, 2 * j:2 * j + 2] = 0; drop[i, j] = score - head(features(hidden).mean((2, 3)))[0, label]
print("digit", label, "| largest drop when hiding rows", 2 * int(drop.argmax() // 4), "to", 2 * int(drop.argmax() // 4) + 1, "and columns", 2 * int(drop.argmax() % 4), "to", 2 * int(drop.argmax() % 4) + 1)
# Average the prediction over small shifts (test-time augmentation) and measure sensitivity to shifts.
with torch.no_grad():
    moved = lambda s: head(features(torch.roll(X[1300:], s, -1)).mean((2, 3))); base = moved(0)
    print(f"predictions that change under a 1-pixel shift: {(moved(1).argmax(1) != base.argmax(1)).float().mean():.3f}; accuracy when averaging shifts -1, 0, 1: {((moved(-1).softmax(1) + base.softmax(1) + moved(1).softmax(1)).argmax(1) == Y[1300:]).float().mean():.3f}")
```

The score 1.0348 of the examined digit equals the bias 0.0845 plus the average of the map, 0.9503. The averaged gradients, multiplied by the 64 positions, are the classifier's weights. Two other numbers are worth a look. The accuracy is only 0.851, below the 0.962 of the network with a dense ending. A likely reason is that for centred digits the arrangement of strokes matters, and averaging discards it. But the two networks also differ in their layers and training, so this comparison is a hint and not a proof. And averaging the predictions over three small shifts did not help here; it lowered the accuracy to 0.831. Such an averaging at test time is useful only for changes the network has been trained to handle.

### Data augmentation says what should not matter

Every random change of a training picture that keeps its label is a statement: this difference is irrelevant. Random crops and mirrored pictures are the classic ones. Changes of colour, RandAugment (a random choice from a list of operations), Mixup (a weighted average of two pictures and of their labels) and CutMix (a rectangle of one picture pasted into another) belong to modern recipes. The statement must be true. Turning a satellite picture upside down keeps its label. Turning a 6 upside down makes it a 9.

## Mechanisms in depth: derivations behind the convolution layer

Interview questions about convolution rarely stop at the size formula. Why does a movement by one pixel change the prediction? What exactly are the indices of the backward pass? Where does the checkerboard come from, and how can BatchNorm disappear after training? This part answers each question on an example that is small enough for a calculation by hand.

### Subsampling breaks equivariance: an exact counterexample

Take the signal $x=(1,0,1,0,1,0,\ldots)$ and keep every second value, starting with the first. The result is $1,1,1,\ldots$. Now move the signal by one place: $(0,1,0,1,\ldots)$. Keeping the same positions gives $0,0,0,\ldots$. A tiny movement of the input has changed the output from “everything” to “nothing”.

What went wrong? The signal can be written as an average plus a fast alternation, $x_j=\frac12+\frac12(-1)^j$. The kept positions are $j=2m$, and there $(-1)^{2m}=1$. After keeping every second value, the fast alternation looks exactly like a constant. Moving by one place changes the sign of the alternation, and the apparent constant changes from $+\frac12$ to $-\frac12$. That a fast oscillation masquerades as a slow one after thinning out is called **aliasing**. You know it from films, in which a wheel seems to turn backwards. The fastest oscillation that a grid can still represent is one full cycle in two samples, the **Nyquist frequency**. Keeping every second value halves it, and everything faster is folded onto slower oscillations.

The remedy is to remove the fast part *before* thinning out. Average with the weights $(\frac14,\frac12,\frac14)$. At a 1, whose neighbours are 0, we get $\frac12\cdot1=\frac12$. At a 0, whose neighbours are 1, we get $\frac14+\frac14=\frac12$. Both signals become the constant $\frac12$, and their thinned-out versions agree.

Zhang (2019) placed such a blur before every downsampling step of known networks, and their predictions became clearly more stable under small movements. They do not become exactly invariant. The blur weakens other fast components without removing them, and each ReLU produces new ones.

### The backward pass, index by index

Take one dimension, stride one and no padding. With inputs $x_0,\ldots,x_{n-1}$ and weights $w_0,\ldots,w_{k-1}$ the outputs are

```math
y_i=\sum_{u=0}^{k-1}w_ux_{i+u},\qquad i=0,\ldots,n-k .
```

The later layers have already given us $g_i=\partial L/\partial y_i$, the change of the loss $L$ per change of output $i$. We need the change per weight and per input.

**Weights.** Ask: which outputs contain $w_u$? All of them. In $y_i$ it is multiplied by $x_{i+u}$. By the chain rule we add over all outputs:

```math
\frac{\partial L}{\partial w_u}=\sum_ig_i\thinspace x_{i+u} .
```

This is again a cross-correlation, with $g$ in the role of the filter that slides over $x$.

**Inputs.** Ask: which outputs contain $x_j$? Those with $i+u=j$, that is $i=j-u$. There it is multiplied by $w_u$. Hence

```math
\frac{\partial L}{\partial x_j}=\sum_{u=0}^{k-1}g_{j-u}\thinspace w_u,
```

where $g$ counts as zero outside its range. The minus sign in the index means that this is a true convolution, with flipping. Because $j$ runs over all inputs, the result is longer than $g$: it is the **full** convolution.

Check with $x=(1,2,3)$, $w=(5,7)$ and $g=(10,20)$. The weight gradients are $10\cdot1+20\cdot2=50$ and $10\cdot2+20\cdot3=80$. The input gradients are $g_0w_0=50$, then $g_1w_0+g_0w_1=100+70=170$, then $g_1w_1=140$. The bias, which is added to each output, gets $10+20=30$.

**Stride and dilation.** With stride $s$, output $i$ reads $x_{is+u}$. In the input gradient, the values $g_i$ then belong to places that are $s$ apart. One first writes $s-1$ zeros between them and then continues as before. With dilation $d$ the index is $i+du$, and the weights lie $d$ apart in both formulas. On a whiteboard, start from “which outputs use this value?”, and the indices follow. Then compare with finite differences on a tiny example.

### Add overlapping patches back to the input

For several pictures and channels the same rules become three matrix products. Write every patch that the window sees as one row of a matrix $X_{\mathrm{patch}}$; the row lists all channels and filter positions. If there are $R$ patches in total, the matrix has $R$ rows and $C_{\text{in}}k^2$ columns. Write each filter as one row of $W_{\mathrm{flat}}$, with $C_{\text{out}}$ rows and again $C_{\text{in}}k^2$ columns. Then the outputs form an $R\times C_{\text{out}}$ matrix:

```math
Y=X_{\mathrm{patch}}W_{\mathrm{flat}}^\top+b .
```

This is just a dense layer applied to patches, so its gradients are those of a dense layer. With the incoming gradients $G$ of the same shape as $Y$:

```math
\frac{\partial L}{\partial W_{\mathrm{flat}}}=G^\top X_{\mathrm{patch}},\qquad
\frac{\partial L}{\partial b}=\text{sum of the rows of }G,\qquad
\frac{\partial L}{\partial X_{\mathrm{patch}}}=G\thinspace W_{\mathrm{flat}} .
```

Check the shapes: $(C_{\text{out}}\times R)(R\times C_{\text{in}}k^2)$ has the shape of $W_{\mathrm{flat}}$, and $(R\times C_{\text{out}})(C_{\text{out}}\times C_{\text{in}}k^2)$ that of $X_{\mathrm{patch}}$.

One step remains. The last formula gives a gradient for each *entry of a patch*, but several entries may be copies of the same pixel. The chain rule says that a pixel's gradient is the sum over all its copies. In the example with three inputs the patches are $(1,2)$ and $(2,3)$, and the patch gradients are $10\cdot(5,7)=(50,70)$ and $20\cdot(5,7)=(100,140)$. The input 2 occurs in both patches, so its gradient is $70+100=170$. A program that assigns instead of adding returns 100.

Stride decides how far apart the patches start, and dilation how far apart the entries of one patch lie. With padding, add everything into the enlarged picture and then cut off the border: the zeros there were constants, and nobody needs their gradient.

### Where checkerboard artefacts come from

A transposed convolution places a stamp of $k$ values at every $s$-th position. How many stamps cover a given output position? Take $s=2$. With $k=3$, the stamps cover positions 0–2, 2–4, 4–6 and so on. Position 2 is covered twice, position 3 once, position 4 twice. The counts alternate $1,2,1,2$. With $k=4$ the stamps cover 0–3, 2–5, 4–7, and every position inside is covered exactly twice.

In general the inner positions are covered equally often exactly when $k$ is divisible by $s$. If not, even a completely uniform input with uniform weights gives an output with stripes, and in two dimensions a checkerboard (Odena, Dumoulin and Olah, 2016). Training can learn weights that compensate for this, but traces often remain. Enlarging first by copying pixels and then applying an ordinary convolution treats all positions alike. Pixel shuffle avoids uneven coverage too, but its channels start with independent random weights, and neighbouring pixels come from different channels; a suitable initialization makes them equal at the start.

### Folding BatchNorm into the preceding convolution

During training, BatchNorm normalizes each channel with the mean and variance of the batch. Afterwards it uses fixed stored values: the mean $\mu_o$ and variance $\sigma_o^2$ of output channel $o$, and the learned scale $\gamma_o$ and shift $\beta_o$. A small $\epsilon$ prevents division by zero. The layer then maps $y_o$ to

```math
z_o=\gamma_o\frac{y_o-\mu_o}{\sqrt{\sigma_o^2+\epsilon}}+\beta_o .
```

With fixed numbers this is “multiply by a constant and add a constant”. Insert the convolution $y_o=w_o\ast x+b_o$ and collect what multiplies $x$ and what does not:

```math
z_o=\underbrace{\frac{\gamma_o}{\sqrt{\sigma_o^2+\epsilon}}\thinspace w_o}_{w'_o}\ast x+\underbrace{\frac{\gamma_o(b_o-\mu_o)}{\sqrt{\sigma_o^2+\epsilon}}+\beta_o}_{b'_o} .
```

A single convolution with weights $`w'_o`$ and bias $`b'_o`$ does the work of both layers.

An example with $\epsilon=0$: $w=(1,-1)$, $b=1$, $\mu=3$, $\sigma^2=4$, $\gamma=3$, $\beta=1$. The factor is $3/2$, so $w'=(1.5,-1.5)$ and $b'=1.5\cdot(1-3)+1=-2$. For the input $(4,2)$ the two layers give $y=4-2+1=3$ and $z=3\cdot(3-3)/2+1=1$. The folded layer gives $1.5\cdot4-1.5\cdot2-2=1$.

This **folding** saves one pass through memory per layer and is also useful before quantization, because then the weights that are really used get quantized. It is allowed only with fixed statistics. During training, the output for one picture depends on the other pictures in the batch, and no fixed convolution can reproduce that.

Two mistakes are typical. The first is to fold a model that is still in training mode. Comparing the folded and the original model in evaluation mode on the same inputs finds it. The second is that the stored means and variances are outdated or come from differently prepared pictures. The comparison does *not* find this, since both models use the same wrong values. For this, compare the channel means of real inputs with the stored ones, and measure the accuracy with the preprocessing of the running system.

### Winograd: trading multiplications for additions

Two neighbouring outputs of a filter with three weights are $y_0=x_0w_0+x_1w_1+x_2w_2$ and $y_1=x_1w_0+x_2w_1+x_3w_2$: six multiplications. The two sums share inputs, and one can use this. Winograd's method, written $F(2,3)$ for two outputs and three weights, needs four:

```math
m_1=(x_0-x_2)w_0,\quad m_2=(x_1+x_2)\frac{w_0+w_1+w_2}{2},\quad m_3=(x_2-x_1)\frac{w_0-w_1+w_2}{2},\quad m_4=(x_1-x_3)w_2,
```

```math
y_0=m_1+m_2+m_3,\qquad y_1=m_2-m_3-m_4 .
```

Verify the first. In $m_2+m_3$, the input $x_1$ is multiplied by $\frac{w_0+w_1+w_2}2-\frac{w_0-w_1+w_2}2=w_1$, and $x_2$ by $\frac{w_0+w_1+w_2}2+\frac{w_0-w_1+w_2}2=w_0+w_2$. Adding $m_1=x_0w_0-x_2w_0$ removes the superfluous $x_2w_0$, and $x_0w_0+x_1w_1+x_2w_2$ remains. In numbers, $x=(1,2,3,4)$ and $w=(1,0,2)$ give $m=(-2,\ 7.5,\ 1.5,\ -4)$, so $y_0=7$ and $y_1=7.5-1.5+4=10$. Directly: $1+6=7$ and $2+8=10$.

The combinations of weights are calculated once per filter and then used for the whole picture. Applied to rows and columns, the method needs $4\cdot4=16$ multiplications for a $2\times2$ piece of the output instead of 36, a factor of 2.25. Larger pieces save more multiplications, but the sums and differences then contain larger factors, and rounding errors grow. That is why the method is rarely used with 8-bit numbers. Libraries measure which algorithm is fastest for a given layer (`torch.backends.cudnn.benchmark = True`).

### Why the effective receptive field grows like the square root of depth

Take the simplest possible network: $L$ one-dimensional layers, each of which averages three neighbours with weight $\frac13$, without activation. How strongly does the input at distance $i$ influence the central output?

After one layer the influence is $\frac13$ at the distances $-1,0,1$. After two layers we add all ways to reach a distance in two steps. The distance 2 can be reached in one way ($1+1$), the distance 1 in two ways ($0+1$, $1+0$), the distance 0 in three. The influence is $(1,2,3,2,1)/9$. The centre already dominates.

There is a well-known object behind this. Think of a walker who in each step moves by $-1$, $0$ or $1$ with equal probability. The influence at distance $i$ after $L$ layers is the probability that the walker stands at $i$ after $L$ steps. One step has mean 0 and variance $\frac13(1+0+1)=\frac23$. Variances of independent steps add up, so after $L$ steps the variance is $\frac23L$ and the typical distance is

```math
\sqrt{\tfrac23L} .
```

For two layers, the profile above has variance $(4\cdot1+1\cdot2+0+1\cdot2+4\cdot1)/9=\frac{12}9=\frac43$, as the formula says. For $L=20$ the theoretical field reaches 20 pixels to each side, but the typical distance is only $\sqrt{13.3}=3.7$. By the central limit theorem the profile approaches a bell curve, a Gaussian.

Real networks have learned weights, activations and shortcuts, which change the numbers. Luo et al. (2016) therefore measured them. But the model explains why a deep stack of small filters stays surprisingly local, and why dilation, downsampling, large filters or attention are needed to see far.

### The arithmetic intensity of depthwise convolution

A processor needs time for two things: calculating, and moving data between memory and the calculating units. The ratio of operations to moved bytes, the **arithmetic intensity**, tells which of them limits a layer. Modern graphics processors can perform on the order of a few hundred operations in the time in which they load one byte. A layer far above that is limited by calculation, one far below by memory.

Compare two layers on a map of $56\times56$ with 256 channels in 16-bit numbers (FP16 or BF16, 2 bytes). One map takes $56\cdot56\cdot256\cdot2=1.6$ MB. The ordinary $3\times3$ layer reads one map, writes one, and has $589{,}824\cdot2=1.2$ MB of weights, together 4.4 MB, for 3.7 billion operations (3.7 GFLOPs): about 840 operations per byte. The depthwise layer performs only $2\cdot256\cdot9\cdot3136=14.5$ million operations and still moves two maps: 4.5 operations per byte.

So the depthwise layer spends its time almost entirely on memory traffic, like a simple addition of two maps. Making its arithmetic 256 times smaller does not make it 256 times faster. In a depthwise-separable block the work falls by a factor of eight to nine and the time by much less. Combining the two layers in one step that keeps intermediate results in fast memory helps, and so does choosing architectures by measured time.

### A worked investigation: accuracy changes with test resolution

**Situation.** A classifier was trained on random crops, resized to $224\times224$. In the test it is *better* at $288\times288$ than at 224, and worse at 160. The interviewer asks: why does the resolution matter at all, if a convolutional network accepts every size?

**First explanation: the size of objects.** A random crop often covers only part of the picture and is then enlarged to 224. Suppose a photograph has a side of 500 pixels and contains an object 100 pixels wide. In training, a crop of side 250 is resized to 224, and the object becomes $100\cdot224/250\approx90$ pixels wide. In the usual test, the whole picture is reduced to a side of 256 and the centre is cut out: the object has only $100\cdot256/500\approx51$ pixels. The network was trained on larger objects than it now sees. With a test size of 288, the picture is reduced to about 329, and the object has 66 pixels, closer to the training. Touvron et al. (2019) described this effect and its correction under the name FixRes.

**Second explanation: the averages.** The final map has $7\times7$ positions at 224 pixels, $9\times9$ at 288 and $5\times5$ at 160. The averages over these maps have a different distribution, and so do the inputs of BatchNorm and of the final layer, which were adapted to 224. At 160, in addition, small objects disappear below the size that the first filters can recognize.

**Measure.** Separate the explanations by experiment. Test at several resolutions with crops that keep the objects equally large. Recalculate the BatchNorm statistics at each test resolution and see how much of the difference disappears. Plot the accuracy against the size of the objects.

**Answer.** A convolutional network *accepts* every resolution but is not indifferent to it. Train at the resolution of the later use, or continue training briefly at that resolution, at least the last layer and the BatchNorm statistics.

### Executable convolution checks

The next program checks the derivations of this part: the counterexample and its repair by blurring, both gradient formulas against finite differences, the number of stamps per position for $k=3$ and $k=4$, the folded BatchNorm, Winograd's four products, and the width of the profile after 20 layers. All but the last line are silent comparisons that would stop the program if they failed.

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

The program prints the largest error of the input gradient, about $10^{-10}$, and the width 3.651 for 20 layers, equal to $\sqrt{40/3}$. The width applies to the averaging model of the text, not to a trained network.

## Why linearity and translation equivariance force convolution

We showed that convolution is equivariant to movement. The converse is more surprising: among all linear maps, *only* convolutions are. The proof is short and will help us with rotations below.

Work with signals of length $n$ on a ring, and let $T$ move a signal by one place, $`(Tx)_i=x_{i-1}`$. Let $L$ be any linear map that commutes with it, $LT=TL$. A signal is a sum of single impulses, $x=\sum_jx_je_j$, where $e_j$ is 1 at place $j$ and 0 elsewhere. By linearity it is enough to know what $L$ does with impulses.

Let $w=Le_0$ be the answer to the impulse at place 0. The impulse at place $j$ is the first one moved $j$ times, $e_j=T^je_0$. Now use that $L$ commutes with moving:

```math
Le_j=LT^je_0=T^jLe_0=T^jw .
```

The answer to an impulse at $j$ is the same pattern $w$, moved by $j$. Adding up,

```math
(Lx)_i=\sum_jx_j(T^jw)_i=\sum_jx_jw_{i-j},
```

which is a circular convolution. For $n=3$, the matrix of $L$ looks like this; each column is the previous one, moved down by one:

```math
L=\begin{pmatrix}w_0&w_2&w_1\cr w_1&w_0&w_2\cr w_2&w_1&w_0\end{pmatrix}.
```

A general matrix has $n^2$ free numbers, this one only $n$. So the symmetry alone forces the sharing of weights. That the window is small is a second, separate assumption, which reduces the $n$ numbers to $k$.

### The Fourier view and aliasing

Some signals are not changed by $T$ except for a factor. These are the pure oscillations $`f_k=(e^{2\pi\mathrm ikj/n})_j`$ with frequency $k$: moving a wave by one place only changes its phase, $Tf_k=e^{-2\pi\mathrm ik/n}f_k$. In the language of linear algebra, they are eigenvectors of $T$. Since a circular convolution is a sum of powers of $T$, $L=\sum_jw_jT^j$, they are eigenvectors of every convolution as well, with the eigenvalue

```math
\hat w_k=\sum_jw_je^{-2\pi\mathrm ikj/n},
```

the **discrete Fourier transform** (DFT) of the filter. In words: a convolution cannot create new frequencies. It multiplies each frequency that is present by a number, $`\widehat{w\ast x}_k=\hat w_k\hat x_k`$. This is the **convolution theorem**. It explains the fast algorithm for large filters, and it allows us to describe a filter by what it does to slow and fast variations. The blur $(\frac14,\frac12,\frac14)$, for example, multiplies a constant by $\frac14+\frac12+\frac14=1$ and the fastest alternation $1,-1,1,\ldots$ by $-\frac14+\frac12-\frac14=0$.

**Aliasing exactly.** Now keep every second value, $y_m=x_{2m}$, of a signal with even length $n$. We want the DFT of $y$. A trick makes it easy. Set the odd places to zero without removing them: $z_j=\frac12\big(1+(-1)^j\big)x_j$, since the bracket is 2 at even places and 0 at odd ones. The alternation can be written as an oscillation, $(-1)^j=e^{2\pi\mathrm i(n/2)j/n}$, and multiplying a signal by an oscillation moves its spectrum. So

```math
\hat z_k=\tfrac12\big(\hat x_k+\hat x_{k+n/2}\big),
```

with indices counted on the ring of length $n$. In the sum for $\hat z_k$ only the terms $j=2m$ are left, with the factors $e^{-2\pi\mathrm ik(2m)/n}=e^{-2\pi\mathrm ikm/(n/2)}$. These are precisely the factors of a DFT of length $n/2$, so

```math
\hat y_k=\tfrac12\big(\hat x_k+\hat x_{k+n/2}\big),\qquad k=0,\ldots,n/2-1 .
```

After thinning out, the frequencies $k$ and $k+n/2$ have been added together and can no longer be told apart.

Check with $n=4$ and $x=(1,0,1,0)$. Its DFT is $(2,0,2,0)$. The formula gives $\hat y=\frac12(2+2,\ 0+0)=(2,0)$, and indeed $y=(1,1)$ has the DFT $(2,0)$. For the moved signal $(0,1,0,1)$ the DFT is $(2,0,-2,0)$, the formula gives $(0,0)$, and $y=(0,0)$. This is our counterexample again: the constant part and the fast alternation are added, once with plus and once with minus. A blur before thinning out removes $\hat x_{k+n/2}$, and the disturbance is gone.

The laboratory below solves $LT=TL$ as a system of equations for $n=8$. It finds exactly eight independent solutions, checks the eigenvalues, and confirms the aliasing formula up to rounding.

## Group-equivariant convolutions

Movement is not the only symmetry of pictures. A satellite photograph, a tissue sample or a picture from a telescope has no natural “up”. An ordinary filter that detects a horizontal line does not react to the same line turned by $90^\circ$, so the network must learn both separately, from more data. **Group-equivariant networks** (Cohen and Welling, 2016) build the additional symmetry into the layer.

### Lifting and group convolution

A **group** is a set of transformations that can be combined and undone. We take all movements together with rotations by $0^\circ$, $90^\circ$, $180^\circ$ and $270^\circ$. This group is called $p4$. One of its elements $g=(t,r)$ means: rotate by $r\cdot90^\circ$, then move by $t$.

**First layer, called lifting.** Apply every filter in all four orientations. A filter with the rows $(1,2),(3,4)$ is used also as $(2,4),(1,3)$, then as $(4,3),(2,1)$ and $(3,1),(4,2)$. The result has four maps per filter, one for each orientation:

```math
(f\star\psi)(t,r)=\sum_xf(x)\thinspace\psi\big(R_r^{-1}(x-t)\big),
```

where $f$ is the picture, $\psi$ the filter and $R_r$ the rotation. The formula says: place the filter, turned by $r$, at position $t$. The four copies share their weights, so no parameters are added.

What happens if the picture is turned by $90^\circ$? A line that excited the first copy now excites the second. The maps are turned like the picture, *and* they exchange places in a circle.

**Later layers** receive maps with the additional index “orientation” and must respect this exchange. They sum over positions and orientations:

```math
(F\star\phi)(g)=\sum_{h\in p4}F(h)\thinspace\phi(g^{-1}h).
```

In practice this means: to calculate the output for orientation $r$, turn the filter's pixels by $r$ and also shift its orientation index by $r$ in the circle.

**Why it is equivariant.** Let the input be transformed by a group element $u$, $F'(h)=F(u^{-1}h)$. Insert this and rename the summation variable $h'=u^{-1}h$, that is $h=uh'$. As $h$ runs over the whole group, so does $h'$:

```math
(F'\star\phi)(g)=\sum_hF(u^{-1}h)\phi(g^{-1}h)=\sum_{h'}F(h')\phi\big((u^{-1}g)^{-1}h'\big)=(F\star\phi)(u^{-1}g).
```

This is the original output, transformed by the same $u$. The argument is word for word the one for movements; only “difference of positions” has been replaced by “$`g^{-1}h`$”. Averaging or taking the maximum over all positions and orientations at the end gives a completely invariant result. The laboratory confirms both statements with an error of about $10^{-14}$.

**Costs.** There are four times as many maps, and eight times with reflections. For the same memory one can afford fewer different filters. Whether the exact symmetry is worth this must be compared with an ordinary network that is trained with rotated pictures and may use the same compute.

**Other angles.** Rotations by arbitrary angles cannot be listed one by one. **Steerable** networks (Cohen and Welling, 2017; Weiler and Cesa, 2019) build filters from a fixed set of patterns whose rotated versions can be calculated from each other. Kondor and Trivedi (2018) proved the general counterpart of our theorem: under natural conditions, for compact groups, a linear layer is equivariant if and only if it is a convolution over the group in this generalized sense. Once the symmetry is fixed, there is no other linear choice. Chapter 49 continues with graphs and with rotations in space.

## Why convolution is sample-efficient: a separation theorem

“Convolutional networks have the right assumptions built in.” This common answer is correct but leaves a question open. A dense network is more general: with suitable weights it can imitate every convolutional network. Why does training not simply find these weights?

Li, Zhang and Arora (2021) located the reason in the **training algorithm**. Consider a dense network whose first layer has weights $W$ drawn independently from a normal distribution. Now apply the same rotation $Q$ to all inputs, in training and test. In the space of pixel values this mixes all pixels wildly, and a picture becomes noise for our eyes. The first layer calculates $W(Qx)=(WQ)x$. But $WQ$ has exactly the same distribution as $W$, since the normal distribution looks alike from all directions. A gradient step keeps this relation: the update of $W$ is an outer product $\delta x^\top$, which for the rotated input becomes $\delta x^\top Q^\top$. So the network learns the rotated problem exactly as well as the original one. The algorithm is said to be **orthogonally equivariant**, after the orthogonal matrices that describe rotations and reflections.

It follows that this algorithm *cannot* take advantage of the arrangement of the pixels, because it would work equally well if the arrangement were destroyed. A method that treats all rotated versions of a problem alike must have enough data for all of them. The authors constructed a natural classification problem with $d$ inputs for which every such algorithm needs on the order of $d^2$ examples, written $\Omega(d^2)$, while a convolutional network needs a constant number, $O(1)$. For optimizers such as Adam, which treat each coordinate separately, the symmetry is smaller (exchanges and changes of sign) and the bounds are different. Weight sharing and small windows break the symmetry: they tell the algorithm which inputs are neighbours.

The laboratory shows the effect on a small task. Somewhere in a noisy signal of length 64 a pattern of five values may be hidden, and the network must say whether it is there. Look at how the two networks profit from more data.

| Training examples | Convolution and global maximum | Dense network |
| --- | --- | --- |
| 50 | 0.929 | 0.501 |
| 200 | 0.937 | 0.532 |
| 1,000 | 0.947 | 0.620 |

With 50 examples the convolutional network is nearly as good as with 1,000. The dense one guesses. It would have to see the pattern at each of about 60 positions. This is an illustration with one pair of networks and one setting, not a proof of the rates in the theorem. Compare it also with our digits, where both networks were equally good: there the objects did not move.

## Structural re-parameterisation and large kernels

### Train with branches, infer with one convolution

Shortcuts and parallel branches make training easier, but at the time of use they cost memory and time, because intermediate results must be kept. **RepVGG** (Ding et al., 2021) uses them only during training. Each block adds three branches: a $3\times3$ convolution, a $1\times1$ convolution, and the unchanged input, each followed by its own BatchNorm.

After training, the statistics of BatchNorm are fixed and every branch is “linear plus constant”. Sums of such maps are again of this form, so the three branches can be merged into one $3\times3$ layer. Fold each BatchNorm into its branch, as shown before. Then write each branch as a $3\times3$ filter:

```math
\text{the }1\times1\text{ filter with weight }a:\ \begin{pmatrix}0&0&0\cr0&a&0\cr0&0&0\end{pmatrix},\qquad
\text{the identity}:\ \begin{pmatrix}0&0&0\cr0&1&0\cr0&0&0\end{pmatrix}.
```

For several channels, the identity has the 1 only in the filter of output $o$ for input channel $c=o$. Finally, add the three filters and the three biases. The deployed network is a plain chain of $3\times3$ layers and ReLUs. The authors report more than 80 percent accuracy on ImageNet and 83 percent higher speed than ResNet-50 on their graphics processor. In the laboratory, the merged layer and the three branches differ by at most about $10^{-6}$ in 32-bit numbers.

### Large filters return

We derived that the used field of a stack of small filters grows only like the square root of its depth. A single large filter reaches far at once. With depthwise layers it is also affordable: a $31\times31$ depthwise filter has 961 weights per channel, while one $3\times3$ filter of an ordinary layer with 256 inputs has 2,304.

**RepLKNet** (Ding et al., 2022) used depthwise filters up to $31\times31$. During training a small filter runs in parallel and is merged later, which makes the optimization easier. **UniRepLKNet** (Ding et al., 2024) summarized rules for such networks: use a few large filters for the field, small ones for detailed patterns, and depth for abstraction. It adds several dilated small filters in parallel during training. A dilated $3\times3$ filter is nothing but a larger filter with zeros between its weights, so these branches can be merged too. The authors also applied the network to sound, video, point clouds and time series.

**OverLoCK** (Lou and Yu, CVPR 2025) lets the filters depend on the picture. A small part of the network first forms a rough overview of the whole scene. This overview then guides the detailed part, whose filter weights are mixed from the global information. The authors report 84.2 percent on ImageNet for their smallest model, more than the larger ConvNeXt-B with about a third of its operations and weights. These numbers are those of the authors.

### When channels fall silent

**ConvNeXt V2** (Woo et al., 2023) trained ConvNeXt to fill in hidden parts of pictures. The authors noticed that many channels became nearly silent or always active and carried no information; they call this **feature collapse**. Their **global response normalization** makes channels compete. For each channel $c$, calculate the size $\Vert X_c\Vert$ of its map (the square root of the sum of squares), and divide by the average size over all channels:

```math
N_c=\frac{\Vert X_c\Vert}{\text{average over all channels of }\Vert X_{c'}\Vert},\qquad X_c\leftarrow\gamma_c\thinspace X_c\thinspace N_c+\beta_c+X_c .
```

With two channels of sizes 3 and 1 the average is 2, so $N=(1.5,\ 0.5)$: the strong channel is strengthened and the weak one weakened. The learned $\gamma$ and $\beta$ start at zero, so in the beginning the layer does nothing. Our block with 79,968 parameters contains this layer.

## Convolutional networks versus vision transformers at scale

Are convolutional networks out of date once there is enough data? For classification this has been tested directly.

**The same compute for both.** Smith et al. (2023) trained NFNets, residual networks that work without normalization layers (Chapter 13), on JFT-4B, a data set of Google with about four billion labelled pictures, with budgets between 400 and 110,000 core hours of TPU-v4 devices. The loss fell with compute along a straight line on doubly logarithmic axes, just as for language models. After fine-tuning on ImageNet the networks matched published ViTs with comparable budgets, and the largest reached 90.4 percent. This agrees with the experience of ConvNeXt: data, compute and training recipe explain most of the differences.

**Is the mixer important at all?** Yu and Wang (2024) asked the same for state-space models such as Mamba, which process long sequences step by step. Classification of pictures is neither a long nor a step-by-step task. They took a visual Mamba network, removed the state-space part and kept the gated convolutions, and the result, MambaOut, was *better* on ImageNet than the visual Mamba models. For detection and segmentation, where sequences are longer, it did *not* reach the best visual Mamba models, so there the state-space part may be worth its cost.

**What is used in 2024 and 2025.** Three developments show that the choice depends on the purpose. For telephones, **MobileNetV4** (Qin et al., 2024) combines depthwise blocks with a small amount of attention, chosen by measured time on many devices. For general visual features, **DINOv3** (Meta, 2025) trained a ViT with about 7 billion parameters without labels. But Meta then transferred its knowledge to smaller networks, among them four ConvNeXt models with 29 to 198 million parameters, for devices on which convolutions run better. So a convolutional network can profit from a Transformer as its teacher. And in models that combine pictures and language, ViTs dominate, since their output is already a sequence of tokens.

**A good answer in an interview** therefore names the circumstances. Little data, very high resolution or small devices speak for convolution. Long-range relations that depend on the content, very large pretraining, or a combination with text speak for attention. Hybrids are common. And any comparison needs the same training recipe and the same compute for both sides.

## Implementation laboratory

The first laboratory implements the layer in two ways, with loops and with im2col, and compares both with the library. It then checks four statements of the chapter: equivariance with stride one and its failure with stride two, the rule for the receptive field on the first layers of a ResNet, the savings of a depthwise-separable layer, and the input gradient as a transposed convolution.

One detail in the last check deserves attention. With stride two, inputs of size 7 and 8 both give outputs of size 4. Going back, the transposed convolution cannot know which size was meant. The argument `output_padding=1` tells it.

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

| Check | Result |
| --- | --- |
| Loops and im2col against the library | both agree, output $2\times4\times5\times5$ |
| Stride 1, movement by 3 | commutes |
| Stride 2, movement by 1 | output does not stay the same |
| Fields of the six layers | 7, 11, 19, 27, 35, 51 |
| Weights, ordinary and separable, 256 channels | 589,824 and 67,840, ratio 0.1150 |
| Input gradient equals transposed convolution | yes |

### Check asymmetric padding and dilation in the backward pass

Symmetric examples hide mistakes. If height and width, padding on all sides, or stride in both directions are equal, a program that confuses them still gives the right answer. This laboratory therefore makes everything different: a $2\times3$ filter, padding $1,2,1,3$ on the four sides, strides 2 and 1, dilation 2, two pictures, two input and three output channels. It builds the matrix of patches, uses the three matrix products from above, adds the patch gradients back to the pixels, and compares with automatic differentiation of the library.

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

All four arrays agree: the output and the gradients of input, weights and bias.

### Laboratory: equivariance, aliasing, sample efficiency and re-parameterisation

The last laboratory checks the theory part. Part A finds all linear maps that commute with movement and tests the Fourier statements. Part B builds a lifting layer and a $p4$ group convolution and turns the input. Part C is the hidden-pattern task from the section on sample efficiency. Part D merges a RepVGG block. Everything together takes a few seconds on a processor.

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

| Part | What to look for | Result |
| --- | --- | --- |
| A | number of independent equivariant maps for $n=8$ | 8 |
| A | error of the aliasing formula | $2\cdot10^{-16}$ |
| B | turned input against turned and exchanged output maps | error $2\cdot10^{-14}$ |
| C | accuracy with 50 examples, convolution and dense | 0.929 and 0.501 |
| D | merged layer against three branches | difference about $10^{-6}$ |

## Interview questions with model answers

**“Why use convolutions instead of a dense layer for images?”** Two facts about pictures are built in. Patterns are small, so each output needs only a small window. And a pattern may occur anywhere, so the same weights are used at every position. This makes the number of weights independent of the size of the picture: 1,792 instead of 150 million in our example. It also means that a detector learned in one place works in all others, so less data is needed.

**“Compute the output size and parameter count of a layer.”** The size is $\lfloor(n+2p-d(k-1)-1)/s\rfloor+1$ in each direction, and the parameters are $C_{\text{out}}(C_{\text{in}}k^2+1)$ with bias. For 224 pixels, $k=7$, $s=2$, $p=3$ and 3 to 64 channels: 112 pixels and $64(3\cdot49+1)=9{,}472$ parameters. I would add that the picture's size does not change the parameters but does change the work.

**“Is a CNN translation invariant?”** No. The convolution is equivariant: if the input moves, the map moves. Invariance arises only when the positions are averaged at the end. In real networks even the equivariance is approximate, because strides skip positions and padding marks the border.

**“Why do depthwise-separable convolutions save compute, and why might they not be faster?”** They split the job into filtering each channel separately and mixing channels with $1\times1$ filters. The cost falls to the fraction $1/C_{\text{out}}+1/k^2$, about one ninth for $3\times3$. But the depthwise part performs only about 4.5 operations per byte it moves, against about 840 for an ordinary layer in our example. It waits for memory, so the time falls much less than the work.

**“How does the receptive field grow?”** Each layer adds $(k-1)$ times the spacing of its inputs, and the spacing is the product of all earlier strides. So strides and dilation enlarge it quickly. The part that really matters is smaller, concentrated in the centre, and grows roughly like the square root of the depth.

**“ViT versus CNN?”** Attention weights depend on the content and reach the whole picture at once; convolution weights are fixed and local. The convolution therefore needs less data and is cheaper at high resolution. The Transformer profits more from very large pretraining and combines easily with text. With the same training recipe and compute, both reach similar accuracy in classification.

### Questions reported from interviews

The site PracHub collects questions that candidates report. The following tasks were listed there with a company and a round when this edition was prepared in December 2026. Such lists show what is asked, not how often. The answers are ours.

**“Implement the forward pass of a 2D convolution, with stride, padding and an optional bias, without a built-in operator.”** (Listed for Tesla, machine learning engineer, technical screen. A related task listed for NVIDIA, software engineer, asks for a $3\times3$ filter on a $4\times4$ input with NumPy slicing.) A good order is this. First agree on the shapes: input `(batch, channels, height, width)`, weights `(outputs, channels, kh, kw)`. Say that the filter is not flipped. Calculate the output size with the formula and reject a filter that is larger than the padded input. Write the loop over positions, cut out one patch, and calculate all pictures and filters at once with one sum. Then test: compare with a library, use a filter with a single one in the corner to detect flipping, and give height and width different sizes. The following solution also handles dilation and groups, which are common follow-up questions.

```python
import numpy as np, torch, torch.nn.functional as F
def conv2d(x, w, b=None, stride=1, pad=0, dilation=1, groups=1):
    """x: (batch, channels, height, width); w: (outputs, channels / groups, kh, kw). Two loops, everything else vectorised."""
    n, c, h, width = x.shape; o, cg, kh, kw = w.shape
    if c % groups or o % groups or cg != c // groups: raise ValueError(f"cannot split {c} inputs and {o} outputs into {groups} groups with filters of depth {cg}")
    sh, sw = dilation * (kh - 1) + 1, dilation * (kw - 1) + 1; ho, wo = (h + 2 * pad - sh) // stride + 1, (width + 2 * pad - sw) // stride + 1
    if h + 2 * pad < sh or width + 2 * pad < sw: raise ValueError("the filter is larger than the padded input")
    x = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad))); y = np.zeros((n, o, ho, wo)); og = o // groups
    for i in range(ho):
        for j in range(wo):
            patch = x[:, :, i * stride:i * stride + sh:dilation, j * stride:j * stride + sw:dilation]
            for g in range(groups):
                y[:, g * og:(g + 1) * og, i, j] = np.einsum("nckl,ockl->no", patch[:, g * cg:(g + 1) * cg], w[g * og:(g + 1) * og])
    return y if b is None else y + b[:, None, None]

rng = np.random.default_rng(7); tested = 0
for stride in (1, 2, 3):
    for pad in (0, 1, 2):
        for dilation in (1, 2):
            for groups in (1, 2, 4):
                x, w, b = rng.normal(size=(2, 4, 9, 8)), rng.normal(size=(8, 4 // groups, 3, 2)), rng.normal(size=8)
                ref = F.conv2d(torch.tensor(x), torch.tensor(w), torch.tensor(b), stride, pad, dilation, groups).numpy()
                assert np.allclose(conv2d(x, w, b, stride, pad, dilation, groups), ref); tested += 1
x = rng.normal(size=(1, 4, 6, 6)); w = rng.normal(size=(4, 2, 3, 3)); y = conv2d(x, w, groups=2); x[:, :2] += 1; z = conv2d(x, w, groups=2)
print(tested, "settings agree with the library; changing the first group's input changes outputs", [int(c) for c in range(4) if not np.allclose(y[:, c], z[:, c])])
ramp = np.arange(16.0).reshape(1, 1, 4, 4); probe = np.zeros((1, 1, 3, 3)); probe[0, 0, 0, 0] = 1
print("flip test: a filter with a one in its top-left corner returns\n", conv2d(ramp, probe)[0, 0], "\nwhich is the top-left part of the picture, so the filter is not flipped")
print("parameters of a 4 -> 8 layer with 3 x 2 filters and bias, groups 1, 2, 4:", [8 * (4 // g * 6 + 1) for g in (1, 2, 4)])
```

The function agrees with the library in 54 combinations of settings. Changing the input channels of the first group changes only the outputs 0 and 1 and not 2 and 3, as grouping demands. For speed, remove the two remaining loops: loop over the few filter positions instead, as in the network from scratch, or use im2col. The first uses little additional memory, the second up to $k^2$ copies of the input.

**“Calculate the number of parameters of a Conv2D layer with and without bias.”** (Tesla, machine learning engineer, technical screen.) Without bias $C_{\text{out}}C_{\text{in}}k_hk_w$, with bias $C_{\text{out}}$ more. For 4 to 8 channels and $3\times2$ filters: $8\cdot4\cdot6=192$ and 200. With $g$ groups a filter sees only $C_{\text{in}}/g$ channels, which gives 104 for two groups and 56 for four, bias included. Stride, padding and picture size do not matter.

**“Compare CNNs with fully connected networks. Which data suit which?”** (Amazon, applied scientist, technical screen.) Convolution shares weights and connects locally. This fits data on a grid in which neighbours are related and patterns repeat: pictures, sound, time series. For a table with the columns age, income and city, neighbouring columns have no special relation, and a sliding window makes no sense; there a dense network or a tree method is appropriate. A strong answer adds the measured caveat of this chapter: on centred digits both kinds of network were equally good, and the difference appeared only when the digits moved.

**“Explain shapes, parameters and multiply-accumulate counts of a CNN, its receptive field, and trade-offs such as depthwise-separable layers and the place of normalization.”** (Apple, data scientist, onsite.) Go through the network line by line, as in our table: shape, weights, then work as weights without bias times positions of the output. For the first layer of the digit network this is $72\cdot64=4{,}608$ MACs, for the second $1{,}152\cdot16=18{,}432$, and for the dense layer 640. Normalization usually stands between convolution and activation; then the bias of the convolution is superfluous, because the normalization subtracts the mean and adds its own shift. ResNet variants with normalization and activation *before* the convolution leave the shortcut completely free, which helps very deep networks.

## Hard interview questions with worked answers

Each question names its type in brackets.

**Q1 (math). “How many FLOPs does a convolution layer cost? Compute it for a $`3\times3`$ convolution from 256 to 256 channels on a $`56\times56`$ feature map.”** One output is a sum of $C_{\text{in}}k^2$ products, so it costs $2C_{\text{in}}k^2$ operations. There are $H_{\text{out}}W_{\text{out}}C_{\text{out}}$ outputs. Together $2\cdot56\cdot56\cdot256\cdot256\cdot9=3.7\cdot10^9$ operations per picture.

The layer has only 589,824 weights, so each causes about 6,300 operations: twice the 3,136 positions. That is why the work is concentrated in early layers with large maps, although most weights belong to late layers. A likely follow-up is the memory: the output has $56\cdot56\cdot256$ values, 3.2 MB in 32-bit precision, and 0.8 GB for 256 pictures.

**Q2 (math). “Derive the gradient of a convolution with respect to its input.”** Start from $y_i=\sum_jw_jx_{i+j}$ and ask which outputs use $x_m$: those with $i+j=m$, so $j=m-i$. Therefore $\partial L/\partial x_m=\sum_ig_iw_{m-i}$ with $g_i=\partial L/\partial y_i$. This is a true convolution of $g$ with $w$, with full padding. For the weights, $w_j$ meets $x_{i+j}$ in output $i$, so $\partial L/\partial w_j=\sum_ig_ix_{i+j}$, a cross-correlation.

Each of the two gradients costs as much as the forward pass, so training costs about three times the forward pass. With a stride, the values of $g$ are first spread out with zeros between them, and the input gradient is a transposed convolution. That is not an inverse: it does not recover $x$ from $y$.

**Q3 (depth). “Is a CNN exactly translation-equivariant? Can a CNN know where in the image something is?”** With stride one and a ring-shaped input the convolution commutes exactly with movement; the program below measures an error of 0. Real networks deviate for three reasons.

First, zero padding marks the border. Islam et al. (2020) showed that networks use this and that absolute positions can be read from deeper layers. In our example, moving the picture changes the border columns by up to 1.56. Second, strides and pooling respect only movements by multiples of their step. In the program, a movement by one pixel changes the output of a stride-two layer by 137 percent of its own size, while a movement by two pixels gives exactly the moved output. Third, a classifier averages over positions at the end and should then be invariant, not equivariant. In short: approximately, and less than usually believed.

**Q4 (breadth). “What are $`1\times1`$ convolutions for?”** They multiply the channel vector at each position by the same matrix. So they change the number of channels cheaply and mix channels. Three uses: the bottleneck, which reduces 256 channels to 64 before the $3\times3$ layer and has $69{,}632$ instead of $589{,}824$ weights, a factor of 8.5; the mixing step after depthwise layers; and, together with an activation, a small network that is applied at each position. The feed-forward layer of a Transformer is the same operation on tokens.

**Q5 (math). “Compute the receptive field of three stacked $`3\times3`$ convolutions, then with dilation 1, 2, 4. What is the effective receptive field?”** With stride one every layer adds $d(k-1)$: $1+2+2+2=7$, and with dilation $1+2+4+8=15$. Three small layers have $27C^2$ weights, one $7\times7$ layer has $49C^2$ for the same field.

The effective field is the region whose influence, measured by the gradient, is noticeable. In a model that averages three neighbours per layer, the influence is the distribution of a random walk with variance $\frac23L$, so its width grows like $\sqrt L$ (Luo et al., 2016). Strides and large filters enlarge it more efficiently than additional small layers.

**Q6 (depth). “Why do transposed convolutions produce checkerboard artifacts, and what is the fix?”** They add a stamp of $k$ values at every $s$-th position. If $k$ is not divisible by $s$, neighbouring positions receive different numbers of stamps, for $k=3$ and $s=2$ alternately one and two. Even a uniform input gives an uneven output. Fixes: $k$ divisible by $s$, for example 4 and 2, or first enlarge by copying or interpolation and then convolve. The same unevenness appears in the input gradients of strided convolutions, and therefore in pictures that visualize such gradients.

**Q7 (breadth). “Global average pooling or flattening before the classifier?”** For a map of $7\times7\times2048$ and 1,000 classes, flattening needs $100{,}352{,}000$ weights and averaging $2{,}048{,}000$. Averaging also accepts every input size, reduces the influence of position, and makes class activation maps exact. It loses the arrangement of the parts. This is acceptable when earlier layers have already combined parts into objects, and wrong for finding positions. On our small digits the network with averaging reached 0.851 and the one with flattening 0.962; since they also differed in other respects, this is only a hint.

**Q8 (depth). “ConvNeXt matched Vision Transformers with a pure CNN. Which design choices mattered?”** Liu et al. (2022) changed a ResNet-50 step by step and measured each step at about the same compute. The training recipe alone (longer training, AdamW, Mixup, CutMix, randomly skipped blocks, label smoothing) brought a large part of the gain. Then followed another distribution of blocks over the stages, a first layer that cuts the picture into $4\times4$ squares, depthwise filters with more channels, the inverted bottleneck, $7\times7$ filters, fewer activations and normalizations, LayerNorm, GELU, and separate downsampling layers. The lesson is one of method: compare architectures only with the same recipe and the same compute (Chapter 62).

**Q9 (depth). “How are convolutions actually computed on a GPU?”** Mostly as a matrix product. im2col writes the patches as columns and multiplies them with the filters; the implicit version collects the patches during the calculation and saves the memory. For small filters Winograd's method needs 16 instead of 36 multiplications per $2\times2$ piece of the output, but it is less accurate, which matters with few bits. For large filters the Fourier transform is suitable, whose cost hardly depends on the filter size. Depthwise layers move much data for little arithmetic and are limited by memory. The library measures which method is fastest for the given shape.

**Q10 (stats). “Does test-time augmentation help, and what does it cost?”** One averages the predictions for several versions of a picture, for example mirrored or moved. The average has less variance, similar to a small ensemble. The cost grows in proportion to the number of versions. It helps only if the network has learned to handle these changes. In our laboratory the network had never seen moved digits, and averaging over three positions *lowered* the accuracy from 0.851 to 0.831. The change must also preserve the label: mirroring is harmless for animals and wrong for text or for medical pictures in which left and right matter. For segmentation, undo the change on the output before averaging. And ask whether averaging only hides a weakness.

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

**Q11 (math). “Prove that a linear, shift-equivariant map on periodic signals is a convolution, and say what the Fourier transform does to it.”** Let $T$ be the movement by one place and $w=Le_0$ the answer to an impulse at 0. Since $e_j=T^je_0$ and $LT=TL$, we get $Le_j=T^jw$, and by linearity $`(Lx)_i=\sum_jx_jw_{i-j}`$. The matrix is circulant and has $n$ instead of $n^2$ free numbers. Oscillations are eigenvectors of $T$, hence of every such $L$, with eigenvalue $\hat w_k$. So the convolution multiplies each frequency by one number.

*Follow-up: what does a stride do?* It adds two frequencies together, $\hat y_k=\frac12(\hat x_k+\hat x_{k+n/2})$. After that they cannot be separated, unless a blur has removed the upper one before.

**Q12 (design). “Satellite images have no preferred orientation. How do you build rotation invariance into a CNN, and what does it cost?”** Use the four orientations of every filter in the first layer. In later layers, sum over positions and orientations with correspondingly turned and exchanged filters, and average over both at the end. Turning the picture by $90^\circ$ then only turns the maps and moves the orientation index by one, which we confirmed up to rounding. The activations need four times the memory, eight times with reflections. For other angles use steerable filters. As a baseline, train an ordinary network with randomly turned pictures and the same compute, and test at *all* angles, not only at multiples of $90^\circ$.

**Q13 (depth). “An MLP can represent any CNN. Why does it need so much more data?”** Because of the training algorithm. A dense network that starts from normally distributed weights learns equally well if all inputs are rotated by the same matrix, for its first layer sees no difference. So it cannot exploit that neighbouring pixels are neighbours. Li, Zhang and Arora (2021) constructed a problem in which every such algorithm needs on the order of $d^2$ examples and a convolutional network a constant number. In our experiment with the hidden pattern, 50 examples gave 93 percent for the convolution and 50 percent, chance, for the dense network. The difference is not what the network can represent, but what training finds.

**Q14 (math). “How does RepVGG turn a three-branch block into a single convolution, and when is that valid?”** With fixed statistics every branch is a linear map plus a constant. Fold each BatchNorm, $w'=\gamma w/\sqrt{\sigma^2+\epsilon}$ and $b'=\beta-\gamma\mu/\sqrt{\sigma^2+\epsilon}$ for branches without bias. Put the $1\times1$ weight into the centre of a $3\times3$ filter and write the identity as a 1 in the centre for the own channel. Add filters and biases. It is valid only in evaluation mode and only if no activation lies inside the branches. The laboratory finds a difference of about $10^{-6}$, the rounding of 32-bit numbers.

**Q15 (breadth). “Have Vision Transformers made convolutional networks obsolete?”** Not for classification with equal means. Convolutional networks pretrained on four billion pictures improved with compute as ViTs do and reached 90.4 percent on ImageNet (Smith et al., 2023), and ConvNeXt matched Swin with the same recipe. Convolution keeps its advantages with little data, at high resolution and on small devices; the DINOv3 family of 2025 therefore includes ConvNeXt models that learned from a large ViT. Attention is stronger where distant, content-dependent relations count and where pictures and text share one model. The decision depends on data, resolution and device.

**Q16 (debugging). “Your network gives different predictions for almost identical video frames. The object has moved by one or two pixels. What do you do?”** I would first measure it: move test pictures by 0 to 8 pixels and record how often the predicted class changes. A pattern that repeats with the total stride, for example every 32 pixels, points to aliasing at the strides. Then I would test remedies one at a time: random movements in training, a blur before each downsampling step, and averaging over neighbouring frames at the time of use. The last costs delay and hides the cause. I would report accuracy *and* stability, because a network can be stable and wrong.

**Q17 (debugging). “A convolutional network for time series has a nearly perfect validation error and fails in use.”** I would suspect a view into the future. With symmetric padding, output $t$ contains $x_{t+1}$. The test: calculate the gradient of one output with respect to all inputs and look for nonzero values at later times, or change a future value and see whether the output changes. Then use padding only on the left, $d(k-1)$ zeros. I would also check the division of the data by time and whether the normalization used later values.

**Q18 (math). “Why do residual connections help, although they add no expressive power?”** For $y=x+F(x)$ the derivative is $I+\partial F/\partial x$. Along a chain of $L$ blocks the product of such factors contains the identity path, which does not shrink. In a plain chain with factors around 0.6, only $0.6^{50}\approx10^{-11}$ of the gradient is left after 50 layers; our program measured $10^{-12}$ against 21. In addition, “do nothing” is reached with $F=0$, so additional layers do little harm. It is an improvement of optimization. The original observation was a higher *training* error of deeper plain networks.

**Q19 (design). “You must run a classifier on a telephone in 5 milliseconds. How do you proceed?”** I measure on the real device from the beginning and not in FLOPs. I start with a small existing network built for mobile devices and fine-tune it. Then I use the largest levers: a lower input resolution, since the work falls with its square; fewer channels, also quadratic; 8-bit weights after folding BatchNorm; and learning from a large network as teacher. I look at the time of each layer, because a single unsupported operation that runs on the slow processor can dominate everything. Finally I check accuracy per class and the time when the telephone is warm.

## Exercises

**Exercise 14.1.** An input of $32\times32\times3$ passes through conv($5\times5$, 6 channels, stride 1, no padding), max-pool($2\times2$, stride 2), conv($5\times5$, 16 channels), max-pool($2\times2$). Give each output shape and the convolution parameter counts.

*Solution.* Without padding a $5\times5$ filter removes four pixels: $32-4=28$, so the shape is $28\times28\times6$, with $6(3\cdot25+1)=456$ parameters. Pooling halves it to $14\times14\times6$. The second layer gives $14-4=10$, that is $10\times10\times16$, with $16(6\cdot25+1)=2{,}416$ parameters, and pooling gives $5\times5\times16$. This is the structure of LeNet-5.

**Exercise 14.2.** What is the receptive field after four $3\times3$ convolutions with dilations 1, 2, 4, 8 (stride 1)?

*Solution.* A layer with dilation $d$ adds $d(k-1)=2d$ pixels: $1+2+4+8+16=31$.

**Exercise 14.3.** Show that the FLOP ratio of a depthwise-separable to a standard convolution is $1/C_{\text{out}}+1/k^2$.

*Solution.* Count multiplications for $C$ input channels. The depthwise part calculates $CHW$ values with $k^2$ products each, the pointwise part $C_{\text{out}}HW$ values with $C$ products each. The ordinary layer calculates $C_{\text{out}}HW$ values with $Ck^2$ products each. Dividing $Ck^2HW$ by $CC_{\text{out}}k^2HW$ leaves $1/C_{\text{out}}$, and dividing $CC_{\text{out}}HW$ by it leaves $1/k^2$.

**Exercise 14.4.** A transposed convolution with kernel 3 and stride 2 produces checkerboard artifacts. Explain why and give two fixes.

*Solution.* The stamps cover positions 0–2, 2–4, 4–6, so the even positions inside receive two contributions and the odd ones one. A uniform input then gives stripes. Use kernel size 4 with stride 2, where every inner position receives two contributions, or enlarge by copying pixels and apply an ordinary convolution.

**Exercise 14.5.** Show that a $1\times1$ convolution equals a linear layer applied independently at each spatial position.

*Solution.* With $k=1$ the sums over $u$ and $v$ have a single term, and $y_{o,i,j}=b_o+\sum_cw_{o,c}x_{c,i,j}$. For a fixed position $(i,j)$ this is $y=Wx+b$ with the vector of channel values $x$. The same $W$ and $b$ are used at every position, and no other position appears.

**Exercise 14.6.** Show that the complex exponential $`f_k=(e^{2\pi ikj/n})_j`$ is an eigenvector of the cyclic shift and find its eigenvalue.

*Solution.* The shifted signal at place $j$ has the old value of place $j-1$: $`(Tf_k)_j=e^{2\pi ik(j-1)/n}=e^{-2\pi ik/n}\cdot e^{2\pi ikj/n}`$. The first factor does not depend on $j$, so $Tf_k=e^{-2\pi ik/n}f_k$, and it is the eigenvalue. At $j=0$ the ring matters: place $-1$ is place $n-1$, and $e^{2\pi ik(n-1)/n}=e^{-2\pi ik/n}$ because $e^{2\pi ik}=1$.

**Exercise 14.7.** A signal of length 8 is $x_j=\cos(2\pi\cdot3j/8)$. After subsampling by two, which frequency does it appear at?

*Solution.* The kept values are $x_{2m}=\cos(2\pi\cdot3m/4)$. Since $\cos$ does not change when its argument changes by $2\pi m$ or its sign flips, $\cos(2\pi\cdot3m/4)=\cos(2\pi m-2\pi\cdot3m/4)=\cos(2\pi m/4)$. The signal with three oscillations looks like one with a single oscillation in the whole length. In the values: $1,0,-1,0$ in both cases.

**Exercise 14.8.** A $p4$ G-CNN layer has 64 input and 64 output channels with $3\times3$ filters. How many parameters and how many activations per pixel does it have, compared with an ordinary convolution with the same channel counts?

*Solution.* A filter now covers 64 channels in 4 orientations with 9 pixels: $64\cdot64\cdot4\cdot9=147{,}456$ parameters, four times the $36{,}864$ of the ordinary layer. Each output channel exists in 4 orientations, so there are 256 instead of 64 activations per pixel. With the same memory for activations, one can afford only 16 channels, and then the layer has $16\cdot16\cdot4\cdot9=9{,}216$ parameters, a quarter of the ordinary layer.

**Exercise 14.9.** Write the identity map on 3 channels as a $3\times3$ convolution kernel.

*Solution.* The weight array has the shape $3\times3\times3\times3$. Set $K[o,c,1,1]=1$ for $o=c$ and everything else to 0. With padding 1 and stride 1, output channel $o$ reads only the centre pixel of its own input channel and copies it.

### More practice, from easy to hard

The numbers and solutions are ours.

**Exercise 14.10 (easy).** Apply the filter $(1,0,-1)$ without padding to the row $(3,5,5,1,1)$. What does it react to?

*Solution.* $3-5=-2$, $5-1=4$, $5-1=4$. It compares the left with the right neighbour. A positive value means that the row gets darker to the right, a negative one that it gets brighter, and a constant row gives 0.

**Exercise 14.11 (easy).** A picture has 100 pixels in one direction. Which padding keeps the size with stride one for $k=5$, for $k=3$ with dilation 4, and for $k=2$?

*Solution.* $2p=d(k-1)$. For $k=5$: $p=2$. For $k=3$, $d=4$: $p=4$. For $k=2$ we need $2p=1$, which is impossible with equal padding on both sides; pad one zero on one side only.

**Exercise 14.12 (easy).** A layer has 64 input and 128 output channels with $3\times3$ filters and no bias. How many weights has the ordinary layer, how many the depthwise-separable pair?

*Solution.* $64\cdot128\cdot9=73{,}728$ against $64\cdot9+64\cdot128=8{,}768$. The ratio is 0.119, which equals $1/128+1/9$.

**Exercise 14.13 (easy).** A $2\times2$ max-pooling window contains $3,8,8,1$ and the upstream gradient is 6. Give the backward result for the first-maximum rule, and for average pooling.

*Solution.* The first maximum in reading order receives everything: $(0,6,0,0)$. Average pooling gives $6/4=1.5$ to each.

**Exercise 14.14 (easy).** Why is the bias of a convolution usually switched off when BatchNorm follows?

*Solution.* BatchNorm subtracts the mean of each channel. A bias shifts all values of the channel equally, so it is removed completely. BatchNorm adds its own shift $\beta$ afterwards. The bias would only be a useless parameter.

**Exercise 14.15 (easy).** An input row $(1,2)$ passes through a transposed convolution with the filter $(1,1,1,1)$ and stride 2. Give the output.

*Solution.* The stamps are $(1,1,1,1)$ at 0–3 and $(2,2,2,2)$ at 2–5. The sum is $(1,1,3,3,2,2)$.

**Exercise 14.16 (medium).** Calculate shapes, parameters and MACs of this network for an input of $3\times32\times32$: conv $3\times3$ with 16 filters, padding 1; max pooling 2; conv $3\times3$ with 32 filters, padding 1, stride 2; global average pooling; dense layer to 10 classes.

*Solution.* First layer: $16\times32\times32$, $16(27+1)=448$ parameters, $16\cdot27\cdot1024=442{,}368$ MACs. Pooling: $16\times16\times16$. Second layer: $\lfloor(16+2-2-1)/2\rfloor+1=8$, so $32\times8\times8$, $32(144+1)=4{,}640$ parameters, $32\cdot144\cdot64=294{,}912$ MACs. Averaging: 32 values. Dense layer: $330$ parameters, 320 MACs. Together 5,418 parameters and 737,600 MACs.

**Exercise 14.17 (medium).** Calculate the full forward and backward pass for $x=(1,0,2,1)$, $w=(2,1)$, $b=0$, stride 2, with upstream gradients $g=(1,3)$.

*Solution.* The windows are $(1,0)$ and $(2,1)$: $y=(2,5)$. Weights: $dw_0=1\cdot1+3\cdot2=7$, $dw_1=1\cdot0+3\cdot1=3$. Bias: 4. Inputs: the windows do not overlap, so $dx=(1\cdot2,1\cdot1,3\cdot2,3\cdot1)=(2,1,6,3)$.

**Exercise 14.18 (medium).** Fold BatchNorm with $\gamma=2$, $\beta=-1$, $\mu=4$, $\sigma^2=16$, $\epsilon=0$ into the filter $w=(2,6)$ with $b=2$. Check with $x=(1,1)$.

*Solution.* The factor is $2/4=0.5$, so $w'=(1,3)$ and $b'=0.5(2-4)-1=-2$. Separately: $y=2+6+2=10$, then $0.5(10-4)-1=2$. Folded: $1+3-2=2$.

**Exercise 14.19 (medium).** Give the receptive field and the spacing after the layers $7\times7$ with stride 2, max pooling $3\times3$ with stride 2, $3\times3$, $3\times3$.

*Solution.* $(7,2)$; then $7+2\cdot2=11$ with spacing 4; then $11+2\cdot4=19$; then $19+8=27$, both with spacing 4. These are the first lines of the laboratory's output.

**Exercise 14.20 (medium).** The signal $(1,-1,1,-1)$ on a ring passes through the filter $(\frac12,\frac12)$. Explain the result with frequencies.

*Solution.* Every output is $\frac12-\frac12=0$. The signal consists only of the fastest oscillation $k=n/2$, and the filter multiplies it by $\hat w_{n/2}=\frac12+\frac12(-1)=0$. The averaging of two neighbours is a small low-pass filter.

**Exercise 14.21 (medium).** A layer has 32 channels, $3\times3$ filters and a map of $100\times100$. By which factor does the work change if (a) the resolution is halved in both directions, (b) the channels are doubled at input and output, (c) $5\times5$ filters are used?

*Solution.* (a) $1/4$. (b) 4. (c) $25/9=2.8$. The weights change by the factors 1, 4 and 2.8. Resolution is the only one of the three that changes the work and not the weights.

**Exercise 14.22 (medium, reported idea).** PracHub lists a version of the convolution task in which the picture and the filter are tables in a database, and one SQL query must calculate the output (listed for Tesla and NVIDIA). Write the query for stride one without padding.

*Solution.* A pixel at row $r$ and column $c$ meets the filter weight at $(u,v)$ in the output $(r-u,c-v)$. So combine every pixel with every weight, group by $(r-u,c-v)$, and add the products. Positions at which the filter does not fit completely receive fewer than $k_h\cdot k_w$ products. Keep only the complete groups.

```python
import sqlite3
db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE picture (r INTEGER, c INTEGER, value REAL)"); db.execute("CREATE TABLE filter (u INTEGER, v INTEGER, weight REAL)")
db.executemany("INSERT INTO picture VALUES (?, ?, ?)", [(r, c, v) for r in range(4) for c, v in enumerate((2, 2, 7, 7))])
db.executemany("INSERT INTO filter VALUES (?, ?, ?)", [(u, v, w) for u in range(3) for v, w in enumerate((-1, 0, 1))])
query = """
SELECT p.r - f.u AS out_row, p.c - f.v AS out_col, SUM(p.value * f.weight) AS result
FROM picture AS p CROSS JOIN filter AS f
GROUP BY p.r - f.u, p.c - f.v
HAVING COUNT(*) = (SELECT COUNT(*) FROM filter)
ORDER BY out_row, out_col
"""
for line in db.execute(query): print(line)
```

The result is 15 at all four positions, as in the first section. Two remarks belong to a good answer. The condition on the count assumes that zeros are stored in both tables; if they are left out to save space, one must instead restrict the row and column numbers. And the combination of all pixels with all weights creates $n^2k^2$ rows, which is acceptable for an exercise and not for real pictures.

**Exercise 14.23 (hard).** Show that the maximum over all positions of a convolutional map is invariant to movement on a ring, and that this is lost with stride 2.

*Solution.* The moved input gives the moved map. The maximum of a set of numbers does not depend on their order, so it stays the same. With stride 2 only every second value of the map is kept. For the map $(0,9,0,0)$ the kept values are $(0,0)$ with maximum 0; moved by one, the map is $(0,0,9,0)$, the kept values $(0,9)$ and the maximum 9.

**Exercise 14.24 (hard).** Derive the gradients of a one-dimensional convolution with dilation $d$, $y_i=\sum_uw_ux_{i+du}$, and check with $x=(1,2,3,4)$, $w=(1,10)$, $d=2$, $g=(1,2)$.

*Solution.* Output $i$ uses $w_u$ with $x_{i+du}$: $dw_u=\sum_ig_ix_{i+du}$. Input $j$ is used where $i=j-du$: $dx_j=\sum_ug_{j-du}w_u$. In numbers: $dw_0=1\cdot1+2\cdot2=5$, $dw_1=1\cdot3+2\cdot4=11$. And $dx=(1\cdot1,2\cdot1,1\cdot10,2\cdot10)=(1,2,10,20)$.

**Exercise 14.25 (hard).** In the averaging model with weights $(\frac13,\frac13,\frac13)$, how many layers are needed until the typical distance $\sqrt{2L/3}$ reaches 16 pixels? How many until the theoretical field does? What does one average pooling with $k=2$, $s=2$ change?

*Solution.* $2L/3=256$ gives $L=384$ layers, against 16 for the theoretical distance. After a pooling step with stride 2, the following layers step two pixels at a time. Their contribution to the variance is multiplied by 4, so only about a quarter of the layers is needed.

**Exercise 14.26 (hard).** Write the five-tap filter that results if $(1,2,1)$ is dilated by 2. Then merge it with a parallel ordinary filter $(1,1,1,1,1)$. Which idea of modern networks is this?

*Solution.* $(1,0,2,0,1)$. Added to the parallel filter: $(2,1,3,1,2)$. Because both branches are linear and read the same positions, one filter replaces them exactly. RepVGG and UniRepLKNet train with several branches and merge them for use.

**Exercise 14.27 (hard, programming).** Extend the network from scratch by global average pooling. Give the forward and backward rule and a test.

*Solution.* Forward: $\bar y_{c}=\frac1{HW}\sum_{ij}y_{c,i,j}$, in NumPy `x.mean((2, 3))`. Each position enters with the factor $1/(HW)$, so the backward pass copies $g_c/(HW)$ to every position: `np.broadcast_to(g[:, :, None, None] / (h * w), shape)`. Test it with the same finite-difference check, and test the invariance: if the input map is moved on a ring, the output must be identical.

**Exercise 14.28 (hard, design).** A factory checks metal parts for scratches of 3 pixels in width in pictures of $4000\times3000$ pixels. There are 300 pictures with defects. Which network do you propose, and what do you avoid?

*Solution.* Do not reduce the picture to $224\times224$: the scratch would shrink to about 0.2 pixels and disappear. Cut the picture into overlapping tiles at full resolution, with an overlap larger than the largest defect. Use a pretrained convolutional network with moderate downsampling, for example only by a factor of 8, or combine early and late maps. The defects are small and local, so a small field suffices and few data are enough for a convolution. Train on tiles, with many more tiles without defects, and augment with rotations if the parts have no fixed orientation. Divide training and test data by part or by production day, not by tile, since neighbouring tiles are nearly equal. Decide on the threshold by the cost of a missed scratch against a false alarm, per part and not per tile. If normal parts are plentiful and defects very rare, compare with a method that learns only what normal parts look like.

### Check the small calculations of this chapter

The next program repeats the calculations that we did by hand. If a number in the text were wrong, one of the tests would fail.

```python
# The small hand calculations of this chapter.
import math
import numpy as np
near = lambda x, y, tol=6e-3: np.allclose(x, y, rtol=tol, atol=1e-12)
size = lambda n, k, s=1, p=0, d=1: (n + 2 * p - d * (k - 1) - 1) // s + 1
par = lambda cin, cout, k, bias=1: cout * (cin * k * k + bias)
corr = lambda x, w, s=1, d=1: np.array([sum(w[u] * x[i * s + d * u] for u in range(len(w))) for i in range((len(x) - d * (len(w) - 1) - 1) // s + 1)])
ring = lambda x, w: np.array([sum(w[u] * x[(i + u) % len(x)] for u in range(len(w))) for i in range(len(x))])
def stamp(x, w, s): y = np.zeros(s * (len(x) - 1) + len(w)); [y.__setitem__(slice(i * s, i * s + len(w)), y[i * s:i * s + len(w)] + v * np.array(w)) for i, v in enumerate(x)]; return y
# Sizes and parameters.
assert [size(4, 3), size(224, 7, 2, 3), size(9, 3, 1, 0, 2), size(32, 4, 2, 1), size(16, 3, 2, 1), size(7, 3, 2, 1), size(8, 3, 2, 1)] == [2, 112, 5, 16, 8, 4, 4]
assert [par(3, 64, 3), par(1, 8, 3), par(8, 16, 3), par(16, 32, 5), par(3, 64, 7), par(3, 6, 5), par(6, 16, 5), 80 + 1168 + 650] == [1792, 80, 1168, 12832, 9472, 456, 2416, 1898]
assert [72 * 64, 1152 * 16, 256 * 4 * 4 // 16, 16 * 27 * 1024, 32 * 144 * 64, 448 + 4640 + 330, 442368 + 294912 + 320] == [4608, 18432, 256, 442368, 294912, 5418, 737600]
# Movement, border, averages.
x = np.array([0, 0, 1, 3, 0, 0]); assert list(ring(x, [1, 2])) == [0, 2, 7, 3, 0, 0] and list(ring(np.roll(x, 1), [1, 2])) == [0, 0, 2, 7, 3, 0] and (2 + 7 + 3) / 6 == 2
def field(layers):
    r = j = 1
    for k, s, d in layers: r += d * (k - 1) * j; j *= s
    return r, j
assert field([(3, 1, 1), (2, 2, 1), (3, 1, 1)])[0] == 8 and field([(3, 1, d) for d in (1, 2, 4, 8)])[0] == 31 and field([(3, 1, d) for d in (1, 2, 4)])[0] == 15 and field([(7, 2, 1), (3, 2, 1), (3, 1, 1), (3, 1, 1)]) == (27, 4)
assert 2 ** 13 < 16000 <= 2 ** 14 and field([(2, 1, 2 ** l) for l in range(10)])[0] == 1024
# Cost.
assert near([2 * 256 * 256 * 9 * 56 * 56, 589824 / 69632, 2 * 589824 / 69632, 2 * 56 * 56, 1 / 256 + 1 / 9, 1 - 27 / 49, 73728 / 1e5, 8768 / 73728, 56 * 56 * 256 * 4 / 1e6, 56 * 56 * 256 * 4 * 256 / 1e9], [3.7e9, 8.47, 16.9, 6272, .115, .449, .73728, .1189, 3.21, .82])
assert [6 * 9 + 6 * 4, 3 * 4 * 9, 256 * 16 + 16 + 16 * 256 + 256, 24 * 144 * 2 + 144 * 9, 96 * 50 + 192 + 96 * 384 + 384 + 768 + 384 * 96 + 96] == [78, 108, 8464, 8208, 79968] and near([8464 / 589824], [.0144])
m = 56 * 56 * 256 * 2; assert near([m / 1e6, 2 * 589824 * 3136 / (2 * m + 2 * 589824), 2 * 256 * 9 * 3136 / 1e6, 2 * 256 * 9 * 3136 / (2 * m)], [1.6, 843, 14.45, 4.5], 1e-2) and [32 * 64 * 9, 32 * 64 * 9 // 4, 32 * 64 * 9 // 32, 31 * 31, 9 * 256] == [18432, 4608, 576, 961, 2304]
assert near([1.2 * 1.1 ** 2 * 1.15 ** 2, .6 ** 50], [1.92, 8.1e-12])
# Stamps, interpolation, pooling, folding.
assert list(stamp([1, 2], [5, 7, 1], 2)) == [5, 7, 11, 14, 2] and list(stamp([1, 2], [1, 1, 1, 1], 2)) == [1, 1, 3, 3, 2, 2] and .75 * 2 + .25 * 10 == 4
fold = lambda w, b, mu, var, g, beta: (np.array(w) * g / var ** .5, g * (b - mu) / var ** .5 + beta)
for args, xin, out in ((((1, -1), 1, 3, 4, 3, 1), (4, 2), 1), (((2, 6), 2, 4, 16, 2, -1), (1, 1), 2)):
    w2, b2 = fold(*args); assert w2 @ np.array(xin) + b2 == out
# Backward examples.
def back(x, w, g, s=1, d=1):
    dw, dx = np.zeros(len(w)), np.zeros(len(x))
    for i, gi in enumerate(g):
        for u in range(len(w)): dw[u] += gi * x[i * s + d * u]; dx[i * s + d * u] += gi * w[u]
    return dw.tolist(), dx.tolist()
assert back([1, 2, 3], [5, 7], [10, 20]) == ([50, 80], [50, 170, 140]) and back([1, 0, 2, 1], [2, 1], [1, 3], s=2) == ([7, 3], [2, 1, 6, 3]) and back([1, 2, 3, 4], [1, 10], [1, 2], d=2) == ([5, 11], [1, 2, 10, 20]) and back([0, 0, 0], [2, -1], [3, 5])[1] == [6, 7, -5]
assert list(corr([1, 0, 2, 1], [2, 1], 2)) == [2, 5] and list(corr([3, 5, 5, 1, 1], [1, 0, -1])) == [-2, 4, 4]
# Fourier, random walk, resolution.
assert np.allclose(np.fft.fft([1, 0, 1, 0]), [2, 0, 2, 0]) and np.allclose(np.fft.fft([0, 1, 0, 1]), [2, 0, -2, 0]) and np.allclose(np.cos(2 * np.pi * 3 * np.arange(4) / 4), [1, 0, -1, 0])
assert near([(4 + 2 + 2 + 4) / 9, math.sqrt(40 / 3), math.sqrt(2 * 384 / 3)], [4 / 3, 3.651, 16]) and near([100 * 224 / 250, 100 * 256 / 500, 100 * 288 * 256 / 224 / 500, 3 * 224 / 4000], [89.6, 51.2, 65.8, .168])
assert [64 * 64 * 36, 64 * 64 * 9, 16 * 16 * 36, 7 * 7 * 2048 * 1000, 14 * 14] == [147456, 36864, 9216, 100352000, 196]
print("all small calculations of Chapter 14 agree with the text")
```

## Fundamentals and follow-up

### Convolution shapes and coverage

**Fundamentals.** A valid one-dimensional convolution visits every length-three slice of an input of length five at stride one. How many outputs are there?

**Follow-up.** If an input has length $n$, total padding $p$, kernel length $k$, and positive stride $s$, derive the output length assuming $n+p\ge k$.

### Worked solutions

**Fundamentals.** Three. The slices start at the positions 0, 1 and 2 and end at 2, 3 and 4. A slice that starts at 3 would need position 5, which does not exist.

**Follow-up.** Here $p$ is the padding of both sides together. After padding there are $n+p$ positions. A window that starts at $t$ ends at $t+k-1$, which may be at most $n+p-1$, so $t\le n+p-k$. The starts are $0,s,2s,\ldots$ and the largest allowed multiple is $\lfloor(n+p-k)/s\rfloor$. Together with the start at zero there are $\lfloor(n+p-k)/s\rfloor+1$ outputs. For $n=5$, $p=0$, $k=3$, $s=1$ this gives 3 again.

### Two backward-pass checks

**Overlapping patches.** A one-dimensional convolution with kernel $(2,-1)$, stride one and no padding reads the pairs $(x_0,x_1)$ and $(x_1,x_2)$. The two output gradients are $3$ and $5$. What input gradient should the backward pass return?

**Solution.** Write the outputs down: $y_0=2x_0-x_1$ and $y_1=2x_1-x_2$. The first contributes $3\cdot(2,-1)=(6,-3)$ to $(x_0,x_1)$, the second $5\cdot(2,-1)=(10,-5)$ to $(x_1,x_2)$. The input $x_1$ occurs in both, so its contributions are added: $-3+10=7$. The result is $(6,7,-5)$. A program that writes the second contribution over the first returns 10 in the middle.

**A max-pool tie.** A pooling window sees $(4,4,1)$ and receives upstream gradient $2$. What should backward return?

**Solution.** There is no unique answer. If the first 4 grows slightly, the maximum grows; the same is true of the second; if one of them shrinks slightly, nothing changes. So the function has a kink here. Two rules are common: give everything to the first maximum, $(2,0,0)$, or divide equally, $(1,1,0)$. Both are valid subgradients. A program should state its rule, remember the winner in the forward pass, and have a test that contains a tie.

## Further reading

Current course PDFs (verified 1 November 2026): [MIT Deep Learning (Fall 2026)](source:C02). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

*Understanding Deep Learning*, chapter 10 ([B01](source:B01)), and *Dive into Deep Learning*, chapters on convolutional networks and modern CNNs ([B02](source:B02)), develop this material with figures and code; the MIT 6.7960 lecture on architectures for grids ([B03](source:B03)) gives a symmetry-based view, and *Mathematical Foundations of Geometric Deep Learning* ([B12](source:B12)) generalizes it. Primary sources: LeCun et al. (1998); Krizhevsky, Sutskever, and Hinton (2012); Simonyan and Zisserman (2014); He et al. (2016); Howard et al. (2017) for MobileNets; Tan and Le (2019) for EfficientNet; Liu et al. (2022) for ConvNeXt; Dosovitskiy et al. (2021) for ViT; Luo et al. (2016) on effective receptive fields; Zhang (2019) on aliasing; Odena, Dumoulin, and Olah (2016) on checkerboard artifacts; Lavin and Gray (2016) for Winograd convolution. For the later sections: Cohen and Welling, "Group equivariant convolutional networks" (2016) and "Steerable CNNs" (2017); Weiler and Cesa, "General E(2)-equivariant steerable CNNs" (2019); Kondor and Trivedi, "On the generalization of equivariance and convolution in neural networks to the action of compact groups" (2018); Li, Zhang and Arora, "Why are convolutional nets more sample-efficient than fully-connected nets?" (2021); Ding et al., "RepVGG" (2021) and "Scaling up your kernels to 31x31" (2022); Woo et al., "ConvNeXt V2" (2023); Smith et al., "ConvNets match vision transformers at scale" (2023); Yu and Wang, "MambaOut" (2024).

*Added in December 2026.* Read as abstracts, project pages or search extracts: Ding et al., [UniRepLKNet](https://arxiv.org/abs/2311.15599) (CVPR 2024); Lou and Yu, [OverLoCK](https://arxiv.org/abs/2502.20087) (CVPR 2025); Qin et al., [MobileNetV4](https://arxiv.org/abs/2404.10518) (ECCV 2024); Siméoni et al., [DINOv3](https://arxiv.org/abs/2508.10104) (2025), with the parameter counts of the ConvNeXt models from the model cards. Named as standard references and not read again for this edition: Hu et al., "Squeeze-and-excitation networks" (2018); Sandler et al., "MobileNetV2" (2018); Selvaraju et al., "Grad-CAM" (2017); Islam et al., "How much position information do convolutional neural networks encode?" (2020); Geirhos et al. on texture bias (2019); Touvron et al., "Fixing the train-test resolution discrepancy" (2019). Interview tasks reported by candidates, read on 24 December 2026: PracHub, [convolution forward pass](https://prachub.com/coding-questions/implement-2d-convolution-forward-pass), [vectorized convolution](https://prachub.com/coding-questions/implement-and-vectorize-numpy-conv2d), [convolution by slicing](https://prachub.com/coding-questions/implement-2d-convolution-using-numpy-slicing), [parameter counts](https://prachub.com/interview-questions/compute-conv2d-parameter-counts), [convolutional and dense networks](https://prachub.com/interview-questions/contrast-cnns-and-fully-connected-networks), and [shapes and trade-offs](https://prachub.com/interview-questions/explain-cnn-shapes-params-and-trade-offs).
