# Training memory, mixed precision, accumulation, and checkpointing

A model with ten billion weights needs 20 GB to store them, if each weight takes two bytes. A GPU with 24 GB can hold it. Training the same model on the same GPU fails at once, and it would fail on a GPU with 80 GB too. Where does the other memory go?

Training needs more than the weights. It needs one gradient for every weight, the averages that the optimizer keeps from step to step, and the intermediate results of the forward pass, because the backward pass uses them again. These arrays do not all live at the same time. Some stay for the whole run, some for one step, and some for a millisecond. What must fit into the GPU is the largest sum that occurs at any moment.

This chapter first counts every byte of a network that is small enough for paper. The same count, with larger numbers, then gives the memory of a language model. After that we go through the methods that save memory. Each of them removes one part of the count, and each has a price: more computing time, coarser numbers, or another optimization method. We follow the small network through all of them.

| Part | The question that it answers |
|---|---|
| A training step counted by hand | Which arrays exist at which moment? |
| Model states per parameter | How many bytes does each weight cost, whatever the batch is? |
| Number formats and mixed precision | How can two bytes, or one, or half a byte replace four, and what goes wrong? |
| Activation memory | What does the backward pass need from the forward pass? |
| Accumulation, checkpointing, offloading, reversible networks | How can the part that depends on the batch become smaller? |
| Memory-efficient optimizers | How can the part that depends on the weights become smaller? |
| Temporary and runtime memory | What do the tools report, and why can memory be "free" but unusable? |
| Planning and debugging | How do I estimate a run on paper, and what do I do after an out-of-memory error? |
| Numerics and theory | Why do the recipes work, and when do they fail? |

The chapter needs matrix products and the chain rule (Chapter 2). It repeats what it uses about optimizers (Chapter 5) and floating-point numbers (Chapter 6). Splitting a model over several GPUs is the subject of Chapters 41 and 42.

## A training step counted by hand

### The words

A computer stores numbers in **bytes** of eight bits. The usual format for numbers with a fractional part, called FP32, takes 4 bytes. An array of numbers is called a **tensor**, and its size in bytes is the number of its entries times the bytes per entry.

The **weights** or **parameters** are the numbers that training changes. A **batch** is the group of examples that is processed together. The **forward pass** computes the outputs layer by layer, and the **loss** measures how wrong they are. The **backward pass** goes through the layers in the opposite order and computes the **gradient**: for each weight, how the loss reacts to a small change of it. The **optimizer** then changes the weights. It often keeps running averages of past gradients, and these are the **optimizer states**. The intermediate results of the forward pass are called **activations**. In everyday use, and in this chapter, "activation memory" means only those activations that are kept for the backward pass.

An array is **live** from the moment it is created until nobody needs it any more and its memory can be used again. The **peak memory** is the largest sum of the sizes of all live arrays.

### A network with two layers

Our network takes 4 numbers per example. It has two layers, and each multiplies by a 4 × 4 matrix and then replaces negative numbers by zero (this function is called ReLU):

```math
z_1=h_0W_1,\quad h_1=\mathrm{relu}(z_1),\qquad z_2=h_1W_2,\quad h_2=\mathrm{relu}(z_2).
```

The batch has 2 examples, one per row. So $h_0$, $z_1$, $h_1$, $z_2$ and $h_2$ all have 2 × 4 = 8 entries, which are 32 bytes in FP32. Each weight matrix has 16 entries and 64 bytes. The loss is some function of $h_2$ whose gradient with respect to $h_2$ is easy to compute.

*Before the step.* The weights take 2 · 64 = 128 bytes. The optimizer is Adam, which keeps two averages per weight, so it needs 2 · 128 = 256 bytes. The batch $h_0$ needs 32 bytes. Together these are 416 bytes.

*Forward.* We create $z_1$ and then $h_1$, 32 bytes each. Once $h_1$ exists, $z_1$ is not needed any more, for a reason that comes in a moment. We free it. The second layer does the same. After the forward pass $h_0$, $h_1$ and $h_2$ are live. The total is 480 bytes.

*Why keep an activation?* The backward pass needs $h_1$. Write $d_i$ for the gradient of the loss with respect to $h_i$. The backward rules of one layer are

```math
\frac{\partial L}{\partial z_i}=d_i\odot[h_i>0],\qquad \frac{\partial L}{\partial W_i}=h_{i-1}^\top\frac{\partial L}{\partial z_i},\qquad d_{i-1}=\frac{\partial L}{\partial z_i}W_i^\top.
```

The sign $\odot$ means entry times entry, and $[h_i>0]$ is 1 where the entry is positive and 0 elsewhere. The first rule needs $h_i$, or at least the information which entries were positive. It does not need $z_i$. The second rule needs the *input* of the layer, $h_{i-1}$. The third needs the weights, which are there anyway. So each layer must keep one array, and because the output of one layer is the input of the next, one array per layer is enough.

*Backward.* The gradient $d_2$ takes 32 bytes, and the total is 512. Now $\partial L/\partial z_2$ is created (544 bytes), and after that $d_2$ and $h_2$ are not needed and are freed (480). The gradient of $W_2$ takes 64 bytes and stays until the optimizer has used it (544). Then $d_1$ is created (576) and $\partial L/\partial z_2$ freed (544). The first layer repeats this. If we also compute $d_0$, the gradient with respect to the input, the total reaches 608 bytes. This is the peak. A real library skips $d_0$ when nobody asked for it.

*Update.* All arrays that depend on the batch are gone. The live arrays are weights 128, averages 256, gradients 128, together 512 bytes. The optimizer needs a little working space, here 64 bytes for one matrix at a time. Afterwards the gradients can be freed too.

The first lesson is already visible. The memory rises during the forward pass and falls during the backward pass, but the gradients of the weights fill a part of what is released. The highest point lies near the beginning of the backward pass or, in a small batch like this one, at its end.

### The same count as a program

Doing this by hand for a hundred layers is tedious. The program below keeps a ledger, as in bookkeeping. It holds no numbers of the network at all, only the names and sizes of the live arrays. It can also imitate the methods of saving memory that we will meet: smaller numbers, several small batches one after another, and throwing activations away in order to compute them again.

```python
# A ledger of the live memory during one training step. No tensors are needed.
class Ledger:
    """Adds and removes named arrays and remembers the total after each event."""

    def __init__(self):
        self.live, self.history = {}, []

    def record(self, event):
        fixed = self.live.get("weights", 0) + self.live.get("optimizer", 0)
        grads = sum(v for k, v in self.live.items() if k.startswith("gW"))
        total = sum(self.live.values())
        self.history.append((total, event, fixed, grads, total - fixed - grads))

    def alloc(self, name, size):
        self.live[name] = size
        self.record("+" + name)

    def free(self, *names):
        for name in names:
            del self.live[name]
        self.record("-" + ",".join(names))

    def peak(self):
        """The first event at which the total is largest."""
        return max(self.history, key=lambda entry: entry[0])

def forward_layers(m, first, last, size, keep):
    """Layers first+1 ... last. Layer i makes z_i = h_(i-1) W_i and h_i = relu(z_i)."""
    for i in range(first + 1, last + 1):
        m.alloc(f"z{i}", size)
        m.alloc(f"h{i}", size)
        m.free(f"z{i}")
        # Without keep, the input of layer i is dropped as soon as h_i exists.
        if not keep and i - 1 > first:
            m.free(f"h{i - 1}")

def backward_layers(m, first, last, size, weight):
    """Needs h_first ... h_last and the gradient d_last. Leaves d_first."""
    for i in range(last, first, -1):
        m.alloc(f"dz{i}", size)
        m.free(f"d{i}", f"h{i}")
        if f"gW{i}" not in m.live:
            m.alloc(f"gW{i}", weight)
        m.alloc(f"d{i - 1}", size)
        m.free(f"dz{i}")

def training_step(layers=8, rows=32, width=4, act_bytes=4, weight_bytes=4,
                  state_bytes=8, segment=None, microbatches=1):
    """One step of a chain of layers. Returns the ledger."""
    m = Ledger()
    size = rows // microbatches * width * act_bytes
    m.alloc("weights", layers * width * width * weight_bytes)
    m.alloc("optimizer", layers * width * width * state_bytes)
    for _ in range(microbatches):
        m.alloc("h0", size)
        ends = list(range(0, layers, segment or layers)) + [layers]
        # With segments, only the arrays between two segments survive the forward pass.
        for a, b in zip(ends, ends[1:]):
            forward_layers(m, a, b, size, keep=segment is None)
        m.alloc(f"d{layers}", size)
        for a, b in reversed(list(zip(ends, ends[1:]))):
            if segment is not None and b - a > 1:
                # The end of the segment is known already; the inside is made again.
                forward_layers(m, a, b - 1, size, keep=True)
            backward_layers(m, a, b, size, width * width * weight_bytes)
        m.free("d0", "h0")
    m.alloc("update of one layer", width * width * 4)
    m.free("update of one layer")
    return m

small = training_step(layers=2, rows=2)
for total, event, *parts in small.history:
    print(f"{total:5d} bytes   {event}")
```

It prints the list that we made by hand, with the peak of 608 bytes at the event `+d0`. In the names, `dz2` stands for the gradient with respect to $z_2$ and `gW2` for the gradient of $W_2$.

### From two layers to eight: the picture

For the rest of the chapter the running example has 8 layers and a batch of 32 rows, still with 4 numbers per row. The sizes are easy to remember. One array of activations has 32 · 4 · 4 = 512 bytes. All weights together have 8 · 64 = 512 bytes too, so the gradients need 512 and Adam's averages 1,024.

![Figure 40.1. Live memory during one training step of the network with 8 layers and 32 rows. Left: every activation is kept, the peak is 7,168 bytes at the start of the backward pass. Right: only every second activation is kept and the others are computed again; the peak falls to 5,632 bytes, and the backward pass has small extra hills where the recomputation happens. The part of the weights and of Adam's averages is the same in both.](../diagrams/training-memory-timeline.svg)

Let us check the left peak by hand. Weights and averages are 512 + 1,024 = 1,536 bytes. At the start of the backward pass the nine arrays $h_0$ to $h_8$ are live, and in addition $d_8$ and the gradient with respect to $z_8$. These are 11 arrays of 512 bytes, or 5,632 bytes. The sum is 7,168. No gradient of a weight exists yet at this moment.

Now we send the example through the methods.

```python
# The same step under each method of saving memory (8 layers, 32 rows, width 4).
cases = {
    "plain: FP32, Adam": {},
    "2-byte activations": dict(act_bytes=2),
    "SGD without momentum": dict(state_bytes=0),
    "8-bit Adam states": dict(state_bytes=2),
    "4 microbatches of 8 rows": dict(microbatches=4),
    "checkpoint every layer": dict(segment=1),
    "checkpoint every 2 layers": dict(segment=2),
    "checkpoint every 4 layers": dict(segment=4),
    "2-byte activations, 4 microbatches, every 2": dict(
        act_bytes=2, microbatches=4, segment=2),
}
print("peak  at     weights+optimizer  gradients  batch-dependent")
for name, setting in cases.items():
    total, event, fixed, grads, batch = training_step(**setting).peak()
    print(f"{total:5d} {event:5s} {fixed:12d} {grads:13d} {batch:12d}     {name}")
```

| Method | Weights and averages | Gradients at the peak | Depends on the batch | Peak, bytes |
|---|---|---|---|---|
| Everything in FP32, Adam | 1,536 | 0 | 5,632 | 7,168 |
| Activations with 2 bytes | 1,536 | 0 | 2,816 | 4,352 |
| Optimizer without states (plain SGD) | 512 | 0 | 5,632 | 6,144 |
| Adam's averages with 1 byte each | 768 | 0 | 5,632 | 6,400 |
| Four batches of 8 rows, one after another | 1,536 | 512 | 1,408 | 3,456 |
| Keep every second activation | 1,536 | 0 | 4,096 | 5,632 |
| Keep every fourth activation | 1,536 | 0 | 4,096 | 5,632 |
| 2 bytes, four small batches, every second | 1,536 | 512 | 512 | 2,560 |

Read the table by columns. A smaller optimizer changes only the first column. Smaller batches and recomputation change only the third. No trick for activations can bring the peak below the 2,048 bytes of weights, averages and gradients, and no trick for the optimizer helps when the batch is the problem. Therefore the first question about any memory problem is: *which column is large?*

The second column contains a detail that is often forgotten. With several small batches, the gradients of the first batch are still there when the second one reaches its peak. So the gradients count fully, whereas in the simple step they did not exist yet at the peak.

One row is missing on purpose. "Keep only the input of every single layer" saves nothing in this network: its peak stays at 7,168 bytes. The input of each layer *is* the only array that the layer keeps. In a Transformer a layer keeps more than twenty arrays inside, and there the same method saves most of the memory. Whether a method helps depends on what the layer contains.

### Practice

**Question.** The batch of the running example grows from 32 to 64 rows. What is the new peak?

*Answer.* The part that depends on the batch doubles, from 5,632 to 11,264 bytes. The weights and averages stay at 1,536. The new peak is 12,800 bytes, not twice the old one.

**Question.** You add a few hundred parameters to a model, and the measured memory hardly changes. You add one example to the batch, and it rises clearly. Why?

*Answer.* A few hundred parameters add only some kilobytes of states. One more example adds one row to every saved activation in every layer. For a sequence model, a row is a whole sequence of vectors.

## The decomposition

The hand count had three groups. Real programs have a fourth one, memory that no tensor of the program explains. At a particular time $t$ in a training step, add the live allocations of the four groups. The peak memory is the largest of these totals:

```math
M_{\mathrm{peak}}=\max_t\left(
M_{\mathrm{states}}(t)+M_{\mathrm{activations}}(t)+
M_{\mathrm{temporary}}(t)+M_{\mathrm{runtime}}(t)\right).
```

**Model states** are the parameters, the gradients of the parameters, and the optimizer states. Their size is proportional to the number of parameters, which we call $P$. It depends neither on the batch size nor on the length of the sequences.

**Activations** are the arrays saved in the forward pass for the backward pass. For a Transformer they grow with the number of sequences $b$ that are processed at once, the length $s$ of a sequence, the width $h$ of the vectors, and the number of layers $L$. They depend strongly on how the code is written.

**Temporary memory** lives for a short time: the working space of a matrix product, the gradient that travels backwards, buffers for communication between GPUs, and weights that are fetched from other GPUs for one layer.

**Runtime memory** belongs to the system and not to the model: the program code on the GPU, handles of libraries, the bookkeeping of the memory manager, and holes between arrays that are too small to be used.

Only the first group is a function of $P$ alone. This is why the question "how much memory does a 7B model need for training?" has no complete answer without the batch, the sequence length and the method.

For planning, one can add the peak of each group. This gives an upper estimate, because the separate peaks may occur at different times. In the running example the sum of the separate peaks would be 1,536 + 512 + 5,632 = 7,680 bytes, against the true 7,168.

**Units.** FP32 uses 4 bytes per number. FP16 and BF16 use 2 bytes, FP8 uses 1 byte, and INT4 or FP4 use half a byte when two numbers are packed into one byte. The small formats need some extra bytes for scales, which we count below. TF32 is not a storage format: it is a shorter format inside the matrix units, and the operands in memory remain FP32.

Two kinds of gigabyte are in use. One GB is $10^9$ bytes, and one GiB is $2^{30}$ bytes, which is 7.4% more. Ten billion BF16 parameters occupy $2\times10^{10}$ bytes, that is 20 GB or 18.6 GiB. Vendors usually write GB on the box, while `nvidia-smi` and PyTorch count in MiB and GiB. An "80 GB" A100 has 80 GiB of physical memory, of which somewhat less can be used. When a plan is tight, write down which unit each number has.

## Model states per parameter

### Count the arrays that have the shape of the weights

Everything in this group has the same shape as the weights, or nearly. So it is counted in **bytes per parameter**, and the total follows by one multiplication.

**FP32 with SGD.** Stochastic gradient descent (SGD) subtracts the gradient times a small number. It needs the weight, 4 bytes, and the gradient, 4 bytes, together 8. **SGD with momentum** keeps in addition a running sum of gradients, the velocity, and needs 12. **Adam in FP32** keeps the first moment $m$, an average of the gradients, and the second moment $v$, an average of their squares. Each takes 4 bytes, so the sum is 16 bytes per parameter. A model with 10 billion parameters therefore needs 160 GB before a single activation is stored.

In the running example the weights had 512 bytes, gradients 512 and averages 1,024, together 2,048. With 128 parameters this is again 16 bytes per parameter.

**Mixed precision with a master copy.** The usual recipe goes back to [Micikevicius et al.](https://arxiv.org/abs/1710.03740) (2018). The forward and backward passes work with 2-byte numbers, while the optimizer updates a second copy of the weights in FP32, the **master weights**. The next section explains why this copy is needed. The [ZeRO paper](https://arxiv.org/abs/1910.02054) (Rajbhandari et al., 2020) counts 2 bytes for the 16-bit weights, 2 for the 16-bit gradients, and 12 for the optimizer: 4 for the master weights, 4 for $m$ and 4 for $v$. The sum is again **16 bytes per parameter**, the same as pure FP32 with Adam. Mixed precision saves computing time and activation memory. It does not save memory for the states.

**PyTorch's autocast** arrives at 16 bytes in another way. It keeps the parameters in FP32 and makes 16-bit copies of them when an operation needs them. What stays is FP32 weights, FP32 gradients and FP32 averages, 16 bytes together. The 16-bit copies come on top while the forward pass runs. Some frameworks also collect the gradients of several small batches in FP32 in addition to 16-bit gradients, and reach 18 or 20 bytes. When someone asks "how many bytes per parameter?", first say which recipe you mean.

| Recipe | Weights | Gradients | Optimizer | Bytes/param |
|---|---|---|---|---|
| FP32, SGD | 4 | 4 | 0 | 8 |
| FP32, SGD + momentum | 4 | 4 | 4 | 12 |
| FP32, Adam | 4 | 4 | 8 | 16 |
| Mixed (16-bit weights/grads, FP32 master + Adam) | 2 | 2 | 12 | 16 |
| Autocast (FP32 params, 16-bit compute), Adam | 4 | 4 | 8 | 16 (+ transient 16-bit copies) |
| Mixed with 8-bit Adam | 2 | 2 | 4 + 2 | 10 |
| Mixed, FP32 master, Muon for the matrices | 2 | 2 | 4 + 4 | 12 |
| 16-bit weights without master, 8-bit Adam | 2 | 2 | 2 | 6 |
| Inference, BF16 weights only | 2 | 0 | 0 | 2 |

The row on Muon counts only the weight matrices that Muon updates. It keeps one momentum array and no second moment. Embeddings and small vectors are usually still trained with AdamW.

**Why the master copy and moments stay in FP32.** We take one weight of size 1. BF16 has only 8 significant binary digits, so its next number after 1 is $1+2^{-7}\approx1.0078$. An Adam update of 0.0001 is much smaller than half of this gap, so the sum is rounded back to 1. Nothing changes, and the next thousand updates are lost in the same way. FP32 has a spacing of $2^{-23}\approx1.2\times10^{-7}$ near 1 and keeps them.

For the averages there are two separate reasons. The second moment collects squares of gradients. If a gradient is $10^{-6}$, its square is $10^{-12}$, far below the smallest number of FP16, which is about $6\times10^{-8}$. FP16 fails because of its *range*. BF16 has the range, but in the update $v\leftarrow0.999v+0.001g^2$ each step changes $v$ by about a thousandth of its value. The relative spacing of BF16 is about 0.4 to 0.8%, so such changes are rounded away. BF16 fails because of its *precision*. The word "fails" is a warning and not a theorem: DeepSeek-V3 reports BF16 averages in a successful run, and we will see more examples of small states that work, with some care.

**Two repairs without a master copy.** **Stochastic rounding** rounds up with a probability that is proportional to the distance from the lower neighbour. A step of one hundredth of a gap then moves the weight by a whole gap in one of a hundred cases. On average nothing is lost. **Kahan summation** stores the part that was rounded away in a second small array and adds it to the next update. Both are explained in Chapter 6, and we test the first one below.

**Smaller optimizer states.** 8-bit Adam stores $m$ and $v$ with one byte each and reduces the states from 8 to about 2 bytes per parameter. Adafactor stores for each matrix only one number per row and one per column. Lion keeps only a momentum. A later section shows how each of them works and what can go wrong.

### Is the gradient always there?

The table counts the gradients as if they existed during the whole step. In a simple loop they do not. They grow during the backward pass and can be freed after the update. In PyTorch, `optimizer.zero_grad(set_to_none=True)`, the default since version 2.0, frees them. Then the next forward pass has 4 bytes per parameter more room than the update.

When the activations are large, the peak lies at the start of the backward pass, where the gradients do not exist yet. When they are small, for example with strong recomputation, the peak moves to the end of the backward pass or into the update, and the gradients count fully. With several small batches they always count. This explains why two people can measure 12 and 16 bytes per parameter for the same recipe and both be right.

One can go further and never hold all gradients at once: update each weight matrix as soon as its gradient is finished, and free the gradient. LOMO, which we meet in the section on optimizers, does this. The price is that nothing can be done with the complete gradient, for example dividing by its total norm.

### Quick exercise

A model with 3 billion parameters is trained with BF16 weights and gradients, FP32 master weights and FP32 Adam averages. How large are the states? Which single change saves more: Adam's averages in 8 bits, or dropping the BF16 copy by casting the master weights layer by layer?

*Solution.* The states are 3 · 16 = 48 GB. 8-bit averages save 6 bytes per parameter, or 18 GB. Without the permanent BF16 copy we save 2 bytes per parameter, or 6 GB, and pay with a conversion in each layer.

## Number formats for training

### Three limits of a format

If every number took two bytes instead of four, the arrays would shrink to half, and the matrix units of a GPU would work about twice as fast. If one byte were enough, half of that again. The question is what is lost.

A floating-point number is stored as a sign, a **significand** with a fixed number of binary digits, and an **exponent** that moves the point. For example $5.25=1.3125\times2^2$. The bits of a format are divided between the two. The significand decides how *fine* the numbers are, and the exponent decides how *large and small* they can be. Chapter 6 builds this up from the beginning. Here we need three consequences.

*Rounding.* Between two powers of two, for example between 1 and 2, the numbers of a format are equally spaced. A format with $p$ significant binary digits has the spacing $2^{1-p}$ just above 1. Every result is rounded to a neighbour. In the next interval, from 2 to 4, the spacing is twice as large, so the *relative* error stays about the same everywhere.

*Overflow.* Above the largest number of a format, the result becomes infinity, or it is held at the largest number, which is called **saturation**.

*Underflow.* Below the smallest positive number, the result becomes 0.

The program contains a function that rounds to any of these formats, and prints their limits.

```python
# Rounding to any small floating-point format, on ordinary FP64 numbers.
import numpy as np

# name: precision p (with the leading 1), smallest normal exponent, largest number
FORMATS = {
    "FP32": (24, -126, (2 - 2.0**-23) * 2.0**127),
    "TF32": (11, -126, (2 - 2.0**-10) * 2.0**127),
    "BF16": (8, -126, (2 - 2.0**-7) * 2.0**127),
    "FP16": (11, -14, 65504.0),
    "E5M2": (3, -14, 57344.0),
    "E4M3": (4, -6, 448.0),
    "E2M1": (2, 0, 6.0),
}

def spacing(x, name):
    """The distance between two neighbours of the format near x."""
    p, emin, _ = FORMATS[name]
    exponent = np.floor(np.log2(np.maximum(np.abs(x), 2.0**-140)))
    return 2.0 ** (np.maximum(exponent, emin) - p + 1)

def to_format(x, name, rng=None):
    """Nearest (ties to even), or stochastic if a random generator is given."""
    x = np.asarray(x, dtype=np.float64)
    step = spacing(x, name)
    if rng is None:
        y = np.round(x / step) * step
    else:
        y = np.floor(x / step + rng.random(x.shape)) * step
    top = FORMATS[name][2]
    return np.clip(y, -top, top)

print("format   next to 1   smallest normal   smallest positive   largest")
for name, (p, emin, top) in FORMATS.items():
    print(f"{name:6s} {2.0 ** (1 - p):11.2e} {2.0 ** emin:14.2e} "
          f"{2.0 ** (emin - p + 1):18.2e} {top:14.4g}")

print("\nweight  update   BF16        FP16        FP32")
for w, u in ((1.0, 1e-4), (0.05, 1e-4), (0.05, 1e-5), (0.002, 1e-5)):
    moved = []
    for name in ("BF16", "FP16", "FP32"):
        start = to_format(w, name)
        moved.append((to_format(start + u, name) - start) / u)
    print(f"{w:6} {u:8.0e}   " + "   ".join(f"{m:9.4f}" for m in moved))
```

| Format | Bytes | Exponent, fraction bits | Spacing after 1 | Smallest normal number | Smallest positive number | Largest number |
|---|---|---|---|---|---|---|
| FP32 | 4 | 8, 23 | 1.2e-7 | 1.2e-38 | 1.4e-45 | 3.4e38 |
| TF32 | (4) | 8, 10 | 9.8e-4 | 1.2e-38 | 1.1e-41 | 3.4e38 |
| BF16 | 2 | 8, 7 | 7.8e-3 | 1.2e-38 | 9.2e-41 | 3.4e38 |
| FP16 | 2 | 5, 10 | 9.8e-4 | 6.1e-5 | 6.0e-8 | 65,504 |
| FP8 E5M2 | 1 | 5, 2 | 0.25 | 6.1e-5 | 1.5e-5 | 57,344 |
| FP8 E4M3 | 1 | 4, 3 | 0.125 | 0.016 | 0.002 | 448 |
| FP4 E2M1 | 0.5 | 2, 1 | 0.5 | 1 | 0.5 | 6 |

A **normal** number uses all digits of the significand. Between the smallest normal number and zero there are a few **subnormal** numbers with fewer digits. Some devices replace them by zero in fast modes. For TF32 the entry assumes that subnormal numbers are kept, which we did not check on hardware.

The names tell the division of the bits. E4M3 has four exponent bits and three fraction bits (M stands for mantissa, another word for the significand). FP16 and BF16 have the same size and opposite strengths. FP16 is eight times finer. BF16 has the range of FP32.

**TF32** is a format for the inside of the matrix units of NVIDIA GPUs since the Ampere generation. The numbers lie in memory as FP32, are cut to 10 fraction bits when they enter the matrix unit, and the sums are again collected in FP32. So TF32 saves time and no memory. In PyTorch it is off by default for matrix products. The setting is `torch.backends.cuda.matmul.fp32_precision` in versions after 2.9, and `torch.backends.cuda.matmul.allow_tf32` before ([PyTorch 2.16, CUDA semantics](https://docs.pytorch.org/docs/2.16/notes/cuda.html)).

### The update that disappears

The second part of the output asks how much of an update arrives. The number 1 means that the weight moved by exactly the requested amount, 0 means that it did not move.

| Weight | Update | BF16 | FP16 | FP32 |
|---|---|---|---|---|
| 1 | 0.0001 | 0 | 0 | 1.0002 |
| 0.05 | 0.0001 | 0 | 0.92 | 1.0000 |
| 0.05 | 0.00001 | 0 | 0 | 0.9999 |
| 0.002 | 0.00001 | 1.53 | 0.95 | 1.0000 |

Look at the second row. The weight 0.05 lies between $2^{-5}$ and $2^{-4}$, where the spacing of BF16 is $2^{-5-7}\approx0.00024$. Half of it is 0.00012, and 0.0001 is less, so the update is lost. In the last row the weight is small and the spacing fine enough. The weight moves, but one and a half times too far.

A simple rule follows. With rounding to nearest, a BF16 weight of size $w$ moves only if the update is larger than about $w/512$ to $w/256$. The exact limit depends on the position of $w$ between two powers of two. Adam's updates have a size close to the learning rate. With a learning rate of 0.001, many weights of a network, which are often around 0.01 to 0.1, still move. With 0.00001, as in fine-tuning, most of them stand still. We will see both cases in an experiment.

### Block-scaled formats

FP8 and FP4 have a tiny range. A tensor with values around 0.001 would become entirely zero in E4M3. So these formats are always used with a **scale**: the stored number is $x/s$, rounded, and $s$ is kept beside it. With one scale for the whole tensor, a single very large value, an **outlier**, forces a large scale, and all ordinary values fall below the smallest number. Therefore newer formats use one scale for each small **block** of neighbouring values.

| Format | Element | Values per scale | Scale | Bits per value |
|---|---|---|---|---|
| MXFP8 | E4M3 or E5M2 | 32 | power of two, 8 bits | 8.25 |
| MXFP6 | E2M3 or E3M2 | 32 | power of two, 8 bits | 6.25 |
| MXFP4 | E2M1 | 32 | power of two, 8 bits | 4.25 |
| NVFP4 | E2M1 | 16 | E4M3, 8 bits, and one FP32 scale per tensor | 4.5 |
| FP8 of DeepSeek-V3 | E4M3 | 128 (activations), 128 × 128 (weights) | FP32 in Transformer Engine, by default a power of two | 8.25 or less |

The MX formats are defined in a public standard, the [OCP MicroXcaling specification](https://www.opencompute.org/wp-content/uploads/2026/10/OCP_MicroXcaling_Spec_v1.1.0-1.pdf). Its version 1.1 of 9 October 2026 calls the scale format **UE8M0**: unsigned, eight exponent bits, no fraction. Older texts, and version 1.0 of 2023, write E8M0. Such a scale can only be a power of two, from $2^{-127}$ to $2^{127}$. NVFP4 is NVIDIA's own format. Its scale has three fraction bits and can therefore fit the block more closely.

The next program computes the last column and quantizes one block of four values by hand rules.

```python
# Bits per number of block-scaled formats, and one block quantized by hand rules.
def bits(element_bits, block, scale_bits=8):
    return element_bits + scale_bits / block

rows = {"MXFP8 (32)": bits(8, 32), "MXFP6 (32)": bits(6, 32),
        "MXFP4 (32)": bits(4, 32), "NVFP4 (16)": bits(4, 16),
        "FP8, tiles of 128, FP32 scale": bits(8, 128, 32)}
for name, b in rows.items():
    print(f"{name:30s} {b:6.3f} bits, BF16 is {16 / b:.2f} times larger")

block = np.array([7.0, 0.9, -2.2, 0.2])
largest = np.abs(block).max()
choices = {
    # The rule of version 1.0 of the standard: exponents only, rounded down.
    "floor": 2.0 ** (np.floor(np.log2(largest)) - 2),
    # Rounded up: the largest number always fits below 6.
    "ceil": 2.0 ** np.ceil(np.log2(largest / 6)),
    # NVFP4: the scale is an E4M3 number close to largest / 6.
    "NVFP4": float(to_format(largest / 6, "E4M3")),
}
for name, scale in choices.items():
    q = to_format(block / scale, "E2M1") * scale
    print(f"{name:6s} scale {scale:6.4f}: {np.round(q, 3)}   "
          f"sum of squared errors {np.sum((q - block) ** 2):.3f}")
```

The block is (7, 0.9, −2.2, 0.2). With a power of two as the scale there are two choices. The scale 1 cuts 7 down to 6, the largest number of FP4. The scale 2 turns 7 into 3.5, which is rounded to 4 and read back as 8. Both miss the 7 by one. NVFP4 uses the scale 7/6, rounded to the E4M3 number 1.125. The 7 comes back as 6.75, and the sum of squared errors falls from 1.09 to 0.16. The small value 0.2 becomes 0 in all three cases: below about one twenty-fourth of the largest value of the block, nothing survives in FP4. We come back to these rules in the section on numerics.

Compared with BF16, the block formats save a little less than the names promise, a factor 1.94 for MXFP8 and 3.56 for NVFP4. There is also a hidden cost. The matrix product of the forward pass runs along the rows of an array, and one product of the backward pass runs along its columns. Blocks along a row are different blocks from those along a column. The documentation of Transformer Engine says that both versions must be quantized separately from the original values, because one cannot be derived from the other ([MXFP8 page](https://github.com/NVIDIA/TransformerEngine/blob/main/docs/features/low_precision_training/mxfp8/mxfp8.rst)). A program that keeps both versions uses twice the bytes of the table.

### Quick exercise

A weight 0.75 is stored in BF16. Which updates in the positive direction are lost? And in E4M3 without a scale?

*Solution.* Between 0.5 and 1 the spacing of BF16 is $2^{-1-7}=1/256$. Updates below 1/512 ≈ 0.002 are lost. E4M3 has the spacing $2^{-1-3}=1/16$ there, so updates below 1/32 ≈ 0.031 are lost.

## Mixed precision

**Mixed precision** means that different parts of the training step use different formats. The matrix products use few bits, because they cost most of the time and tolerate rounding of their inputs. The sums that must not lose anything use many bits.

### Autocast

Automatic mixed precision chooses the format for each operation. In PyTorch it is a region of the program: inside `torch.autocast`, matrix products and convolutions convert their inputs to FP16 or BF16, and sensitive operations convert theirs to FP32. The [PyTorch documentation](https://docs.pytorch.org/docs/2.16/amp.html) lists the operations by name. On CUDA the 16-bit list contains, among others, `linear`, `matmul`, `bmm` and the convolutions. The FP32 list contains `softmax`, `log_softmax`, `cross_entropy`, `layer_norm`, `exp`, `log`, `pow`, `sum`, `norm` and `softplus`. A third list takes the widest format of its inputs. All other operations simply follow their inputs.

Why these lists? Three things make an operation sensitive. It can leave the range, as the exponential does. It can add many numbers, so that the running sum becomes large and the next number is too small to change it. Or it can subtract nearly equal numbers. Softmax, sums and norms do one or more of these. A matrix product also adds many numbers, but the hardware collects its sum in FP32 even when the factors have 16 bits.

Four details matter in practice.

The region should contain the forward pass and the loss, and not the backward pass. The backward operations use the same formats as their forward partners automatically.

One should not call `.half()` or `.bfloat16()` on the model in addition. The parameters stay in FP32, and this is what makes them master weights.

The 16-bit copies of the weights are kept in a **cache** until the region ends, so that a weight that is used twice is converted once. This cache costs up to 2 bytes per parameter during the forward pass. The laboratory at the end of the chapter measures it.

Under autocast, the outputs of an FP32 operation have four bytes. A layer norm in FP32 therefore produces FP32 arrays, and some of the saved activations do not become smaller. "Half the activation memory" is the best case.

What does one gain? The matrix units are faster. For an RTX 3090 NVIDIA's white paper gives 71 TFLOP/s for FP16 with FP32 accumulation and 35.6 TFLOP/s for FP32 (Chapter 38). The saved 16-bit arrays take half of the memory, and moving them takes half of the time. Gradients in 16 bits also need half the time on the network between GPUs.

### Loss scaling for FP16

The smallest positive number of FP16 is about $6\times10^{-8}$. In deep networks many gradients are smaller and become 0. FP16 also loses digits below $6.1\times10^{-5}$, where its subnormal numbers begin.

The remedy uses the fact that differentiation is linear. If we multiply the loss by a number $S$, every gradient is multiplied by $S$ as well. So we choose $S$ large, for example $2^{16}=65{,}536$, run the backward pass in FP16 with these larger numbers, and divide by $S$ afterwards in FP32. The factor $S$ is the **loss scale**. It moves the gradients into the range where FP16 has numbers. It does not change the direction of the update, and it is no hyperparameter of the model.

How large should $S$ be? As large as possible without overflow. This depends on the gradients, which change during training. **Dynamic loss scaling** finds the value by trying. If a gradient becomes infinite or NaN ("not a number", the result of invalid operations), the step is skipped, and $S$ is halved. After a number of good steps in a row, $S$ is doubled. PyTorch's `GradScaler` starts at 65,536 and doubles after 2,000 good steps. Four numbers show the mechanism.

```python
# Four gradient numbers on their way through FP16, with and without a loss scale.
import numpy as np

def to_fp16(x):
    with np.errstate(over="ignore"):
        return np.asarray(x, dtype=np.float16).astype(np.float64)

true = np.array([2e-8, 3e-7, 4e-5, 0.5])
print("true gradient  ", true)
for scale in (1.0, 2.0**10, 2.0**16, 2.0**18):
    received = to_fp16(true * scale)
    finite = np.isfinite(received).all()
    print(f"scale {scale:8.0f}    {received / scale}   "
          + ("step" if finite else "skip the step, halve the scale"))

# The order matters: clip the true gradient, not the scaled one.
def clip(g, limit=1.0):
    return g * min(1.0, limit / np.linalg.norm(g))

scale = 2.0**10
scaled = to_fp16(true * scale)
print("unscale, then clip:", np.linalg.norm(clip(scaled / scale)))
print("clip, then unscale:", np.linalg.norm(clip(scaled) / scale))
```

| Loss scale | 2e-8 arrives as | 3e-7 arrives as | 0.5 arrives as | Decision |
|---|---|---|---|---|
| 1 | 0 | 2.98e-7 | 0.5 | step, but the first gradient is lost |
| 1,024 | 2.002e-8 | 2.999e-7 | 0.5 | step |
| 65,536 | 1.999e-8 | 2.999e-7 | 0.5 | step |
| 262,144 | 1.999e-8 | 2.999e-7 | infinity | skip the step, halve the scale |

**The order of the operations.** After the last backward pass come four steps, and their order is not free. First **unscale**: divide the gradients by $S$. Second **clip**: if the total norm of the gradient exceeds a limit, shrink the gradient to this limit. Third, **step**: check that all gradients are finite and let the optimizer update the weights, or skip. Fourth, **update the scale**.

Why must unscaling come before clipping? The limit, say 1, is meant for the true gradient. The scaled gradient is a thousand times larger, so it would be cut although the true one is small. In the last two lines of the output, the correct order leaves the norm 0.5 as it is. The wrong order cuts the scaled norm 512 to 1 and then divides by 1,024, which leaves 0.00098. Such an error does not crash. With plain SGD the model just learns very slowly. With Adam, which divides by the usual size of the gradient, the damage is hidden better: nearly every step is clipped, large and small gradients count the same, and nobody sees why the run is worse.

A skipped step must skip *everything*: the weights, both averages of Adam, and its step counter. If the averages took in an infinite gradient, they would never recover. Skipped steps should also be counted and logged, since they are silent otherwise.

**Why BF16 does not need this.** BF16 has the exponent range of FP32, so a gradient of $10^{-20}$ is still a number. This is the main reason why BF16 replaced FP16 on hardware that has both. Its price is precision, 8 significant digits against 11. The matrix units therefore collect their sums in FP32, and the weights need a master copy. The documentation of PyTorch adds a warning in the other direction: many models that were trained in BF16 cannot run in FP16, because some of their activations are larger than 65,504. Loss scaling cannot repair this. It scales gradients, not activations.

### A complete training loop

The following loop contains everything that we have discussed, and one thing from a later section, the accumulation of several small batches. It runs on a CPU with FP16. With `device="cuda"` the same code runs on a GPU, and with `dtype=torch.bfloat16` the scaler is switched off.

```python
# A complete training loop: autocast, loss scaling, accumulation, clipping, skipping.
import torch
import torch.nn as nn
import torch.nn.functional as F

def train(model, batches, device="cpu", dtype=torch.float16, accumulate=4,
          max_norm=1.0, lr=1e-3, init_scale=2.0**16):
    """batches: list of (x, y); y = -100 marks a position without a label."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    # BF16 has the range of FP32, so the scaler is switched off for it.
    scaler = torch.amp.GradScaler(device, init_scale=init_scale,
                                  enabled=dtype == torch.float16)
    log = []
    for start in range(0, len(batches), accumulate):
        group = batches[start:start + accumulate]
        # The divisor is the number of labels in the whole group, known in advance.
        labels = sum(int((y != -100).sum()) for _, y in group)
        if labels == 0:
            continue
        total = 0.0
        for x, y in group:
            with torch.autocast(device, dtype=dtype):
                logits = model(x)
            # The loss is computed in FP32, outside the 16-bit region.
            loss = F.cross_entropy(logits.float(), y, reduction="sum") / labels
            scaler.scale(loss).backward()
            total += loss.item()
        # After the last backward pass, in this order: unscale, clip, step, update.
        scaler.unscale_(opt)
        norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        before = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        skipped = scaler.is_enabled() and scaler.get_scale() < before
        log.append((total, float(norm), scaler.get_scale(), skipped))
    return log

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(16, 64), nn.GELU(), nn.Linear(64, 5))
teacher = torch.randn(16, 5)
batches = []
for _ in range(160):
    x = torch.randn(32, 16)
    y = (x @ teacher).argmax(1)
    y[torch.rand(32) < 0.3 * torch.rand(())] = -100
    batches.append((x, y))
log = train(model, batches, lr=1e-2, init_scale=2.0**22)
for i in (0, 1, 2, 3, 4, 5, 6, 20, 39):
    loss, norm, scale, skipped = log[i]
    print(f"group {i:2d}  loss {loss:.3f}  norm {norm:8.3f}  "
          f"scale 2^{torch.tensor(scale).log2():.0f}  {'skipped' if skipped else ''}")
```

The start value of the scale was set too large on purpose, $2^{22}$. The first two groups overflow and are skipped, the scale falls to $2^{20}$, and from there the training runs. The printed norm is the norm of the true gradient, because it is measured after unscaling. Compare the lines of the loop with the text above: the loss is divided by the number of labels of the whole group, the scale stays the same within a group, `unscale_` is called once after the last backward pass, and `update` once at the end. All of this is required by the [PyTorch examples](https://docs.pytorch.org/docs/2.16/notes/amp_examples.html): if gradients were unscaled in the middle of a group, scaled and unscaled gradients would be added, and the sum could not be repaired.

### FP8 training

NVIDIA GPUs since the Hopper generation multiply FP8 matrices. Two formats exist because activations and gradients behave differently. E4M3 is finer and reaches 448. E5M2 is coarser and reaches 57,344. The recipe called *hybrid* uses E4M3 for weights and activations in the forward pass and E5M2 for the gradients that travel backwards. With small blocks, many recipes use E4M3 everywhere, because each block brings its own scale and the elements need less range ([Mishra et al., 2025](https://arxiv.org/abs/2506.08027); DeepSeek-V3).

How is the scale chosen? Call the largest absolute value of a tensor or block its **amax**.

**Delayed scaling** uses the amax values of earlier steps. In Transformer Engine the default is the largest amax of the last 1,024 steps. No extra pass over the data is needed before the conversion. The danger is a sudden jump: if the present values are larger than anything in the history, they saturate. An example: the largest value in the history is 2, so the scale maps 2 to 448. Now a value 3 arrives. It would be 672 and is cut to 448, which is read back as 2.

**Current scaling** computes the amax of the tensor itself, and then converts. It is always up to date and costs one more pass over the data.

**Block scaling** computes one scale per block of 32, 16 or 128 values, also from the present data. An outlier now spoils only its own block. On Blackwell GPUs the matrix units read these scales directly.

In all recipes the sums are collected in a higher precision, the master weights stay in FP32, and the sensitive parts stay in BF16 or FP32: normalization, softmax, usually attention, the embedding and the output layer. NVIDIA's library Transformer Engine implements the recipes. The class names in the version of December 2026 are `DelayedScaling`, `Float8CurrentScaling`, `Float8BlockScaling` (128 values), `MXFP8BlockScaling` and `NVFP4BlockScaling` ([source file of the recipes](https://github.com/NVIDIA/TransformerEngine/blob/main/transformer_engine/common/recipe/__init__.py)).

What does FP8 save? In theory the matrix units run at twice the speed of BF16, and the inputs of the matrix products can be kept in FP8 for the backward pass, which halves this part of the activation memory. The states do not become smaller. And if the backward pass needs a second, differently arranged version of an array, the saving disappears again. The risk is a slow and silent loss of quality. So one watches the amax values, the share of saturated values and the share of zeros, and compares the loss with a BF16 run.

### Practice

**Question.** A training run in FP16 uses a loss scale of 4,096. The largest true gradient is 20. What happens?

*Answer.* The scaled value is 81,920, above 65,504. The gradient becomes infinite, the step is skipped, and the scale falls to 2,048. Then the largest value is 40,960, which fits.

**Question.** Somebody trains with BF16 and also uses a `GradScaler`. Is this harmful?

*Answer.* Mostly it is only useless. The gradients are multiplied and divided by a power of two, which changes no digit. A large scale could push very large gradients out of the range, but this needs values around $10^{33}$. The scaler still offers one useful thing, the check for infinite gradients. One can have this check without scaling.

**Question.** The loss is fine for 5,000 steps in FP16, and then the scale falls to 1 within 200 steps and stays there. Is the scaler broken?

*Answer.* No. A scale that keeps falling means that something overflows whatever the scale is. A likely cause is an infinite activation in the forward pass, which no loss scale can repair. Find the first layer with a non-finite output.

## Activation memory

### What the backward pass needs

Every operation has a backward rule, and the rule says which arrays of the forward pass must be kept. In the running example the rules were simple. For a Transformer we go through all operations that occur. In each case the question is the same: *which forward values stand in the formula of the gradient?*

A **linear layer** $y=xW$ has the gradient $\nabla W=x^\top\nabla y$ for the weights and $\nabla x=\nabla y\thinspace W^\top$ for the input. The first formula contains $x$. So the input is kept. The second contains $W$, which is a parameter and is stored anyway. The output $y$ does not occur.

An **addition** has the gradient 1 for both inputs. It needs nothing. This is why the residual connection of a Transformer block, $x+f(x)$, costs nothing by itself.

A **product of two activations** $y=u\odot v$ has $\nabla u=\nabla y\odot v$ and $\nabla v=\nabla y\odot u$. Both factors are kept. Products occur in gated layers such as SwiGLU.

An **elementwise function** needs its input, or its output if the derivative can be written with it. For the sigmoid, $\sigma'=\sigma(1-\sigma)$, so the output is enough. For ReLU the output shows which entries were positive. GELU and SiLU keep their input.

A **softmax** needs its output, by the rule $\nabla x=p\odot(\nabla p-\langle p,\nabla p\rangle)$ that Chapter 2 derives.

A **dropout** layer sets random entries to zero and enlarges the others. It needs its mask, that is, which entries survived.

A **layer normalization** needs its input, or its normalized output, and two numbers per row: the mean and the inverse of the standard deviation. **RMS normalization** needs one number per row, since it subtracts no mean.

An array that two operations need is stored once. The input of one operation is often the output of the one before.

One need not believe such a list. PyTorch can tell what it keeps. A **saved-tensor hook** is a function that the library calls whenever it puts an array aside for the backward pass. The program registers such a function for one operation at a time and prints what arrives.

```python
# What does autograd really keep? One operation at a time.
import torch
import torch.nn as nn
import torch.nn.functional as F

def saved_by(function, *inputs):
    """Sizes of the distinct arrays that autograd saves, in numbers."""
    seen = {}
    def pack(t):
        storage = t.untyped_storage()
        seen[storage.data_ptr()] = storage.nbytes() // t.element_size()
        return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = function(*inputs)
    names = {out.untyped_storage().data_ptr(): "output"}
    for i, t in enumerate(inputs):
        names[t.untyped_storage().data_ptr()] = f"input {i + 1}"
    return ", ".join(f"{names.get(k, 'other')} ({n})" for k, n in seen.items())

torch.manual_seed(0)
x = torch.randn(4, 8, requires_grad=True)
y = torch.randn(4, 8, requires_grad=True)
w = torch.randn(8, 8, requires_grad=True)
q = torch.randn(1, 2, 4, 4, requires_grad=True)
operations = {
    "matrix product x w": (torch.matmul, x, w),
    "x + y": (torch.add, x, y),
    "x * y": (torch.mul, x, y),
    "relu": (F.relu, x),
    "sigmoid": (torch.sigmoid, x),
    "gelu": (F.gelu, x),
    "silu": (F.silu, x),
    "softmax": (lambda t: t.softmax(-1), x),
    "dropout 0.1": (lambda t: F.dropout(t, 0.1), x),
    "layer norm": (lambda t: F.layer_norm(t, (8,)), x),
    "rms norm": (lambda t: F.rms_norm(t, (8,)), x),
}
for name, (f, *inputs) in operations.items():
    print(f"{name:20s} keeps {saved_by(f, *inputs) or 'nothing'}")
```

| Operation on a 4 × 8 array | What autograd keeps |
|---|---|
| matrix product $xW$ | the input (32 numbers) and the weights (64, a parameter) |
| addition | nothing |
| product of two arrays | both inputs |
| ReLU, sigmoid, softmax | the output |
| GELU, SiLU | the input |
| dropout | an array of 32 that is neither input nor output: the mask |
| layer norm | the input and two arrays of 4, one number per row each |
| RMS norm without learned scale | the input and one array of 4 |

All rules agree with the list. One surprise is the mask of the dropout: in this version of PyTorch on the CPU it is stored with 4 bytes per entry, although one bit would be enough.

The total activation memory of a network is the sum of all these arrays. Each one is live from the moment when the forward pass creates it until the backward step of its operation has used it.

### A Transformer layer, term by term

[Korthikanti et al.](https://arxiv.org/abs/2205.05198) (2022) counted the activations of a classical GPT block, with 2 bytes per number. We repeat the count. The symbols are $s$ for the length of the sequence, $b$ for the number of sequences in the small batch, $h$ for the width of the vectors, and $a$ for the number of attention heads. One array "of the size $sbh$" holds one vector for each token. In 16 bits it takes $2sbh$ bytes.

The block computes attention and then an MLP (two linear layers) of inner width $4h$ with GELU. Before each part stands a layer norm, and a residual connection goes around it. The attention is written as separate operations, not as one fused kernel. Dropout acts on the attention probabilities, on the output of the attention part and on the output of the MLP. Its masks take 1 byte per entry.

*Attention block.* The output of the layer norm is the input of the projection that makes $Q$, $K$ and $V$: $2sbh$. The product $QK^\top$ needs both factors: $4sbh$. The softmax keeps its output, a table of $s\times s$ numbers for each of the $a$ heads and each of the $b$ sequences: $2as^2b$. Dropout on this table keeps a mask, $as^2b$. Its result is a factor of the product with $V$ and is kept: $2as^2b$. The other factor $V$ costs $2sbh$. The output projection keeps its input: $2sbh$. The dropout after it keeps a mask: $sbh$. The sum is $(2+4+2+2+1)sbh=11sbh$ plus $(2+1+2)as^2b=5as^2b$.

*MLP block.* The first linear layer keeps its input, the output of the layer norm: $2sbh$. GELU keeps its input, which is four times as wide: $8sbh$. The second linear layer keeps its input, the output of GELU: $8sbh$. The mask costs $sbh$. The sum is $19sbh$.

*Layer norms.* Each of the two keeps its input: $4sbh$ together. The few numbers per row are ignored.

Adding 11, 19 and 4 gives 34, and

```math
M_{\text{act/layer}}=34\thinspace sbh+5\thinspace as^2b=sbh\Big(34+\frac{5as}{h}\Big)\ \text{bytes}.
```

A small check: $s=4$, $b=1$, $h=8$, $a=2$ gives $sbh=32$ and $as^2b=32$, so 34 · 32 + 5 · 32 = 1,248 bytes.

The first part grows with $s$, the second with $s^2$. For $s=4096$, $a=32$ and $h=4096$ the bracket is 34 + 160. The tables of attention need almost five times as much as everything else.

This count tells which change removes which term.

**Fused attention** removes the second part. The tables come from $Q$ and $K$, so the backward pass can make them again, tile by tile, inside the fast memory of the chip. FlashAttention (Chapter 39) keeps only $Q$, $K$, $V$, the output, and one number per row and head, the logarithm of the denominator of the softmax. If it uses dropout, it makes the mask again from the same random seed.

**No dropout**, as in most pretraining of language models, removes the two masks that belong to the 34, so 32 remain. In the table part it removes three of the five: the mask, and one of the two copies of the probabilities, because the output of the softmax is then itself the factor of the product.

**Recomputing only the attention tables** removes the $5as^2b$ as well, without a fused kernel. It costs few operations compared to the memory that it saves. The authors call this selective activation recomputation. For their two largest models they calculate that it saves 70% and 65% of the activations for 2.7% and 1.6% more operations.

**Several GPUs that share one layer** (tensor parallelism with $t$ GPUs, together with what the paper calls sequence parallelism) divide every term by $t$. The result is $sbh\thinspace(34/t+5as/(ht))$, and Chapter 42 explains it.

The formula is a model and not a measurement. A modern block has other parts: a gated MLP with three projections, RMS normalization, fewer keys and values, no dropout. The section on theory counts such a block and gets another formula. Some programs keep FP32 copies, and libraries differ in what they fuse. Use the formula to estimate, and the profiler to know.

### Measure live memory without a GPU

To check such a count one would like to see the live bytes of a real program. On a GPU, PyTorch counts them. On a CPU it does not. But every operation of PyTorch passes a central place, and a program can listen there. The class `LiveMemory` does this: it notes the size of every new array, and it is told when the array disappears.

```python
# Measure the live memory of any PyTorch code, even without a GPU.
import weakref
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

class LiveMemory(TorchDispatchMode):
    """Watches every operation and counts the bytes of all new, still living arrays."""

    def __init__(self):
        super().__init__()
        self.live, self.peak, self.known = 0, 0, {}

    def track(self, tensors):
        for t in tree_leaves(tensors):
            if not isinstance(t, torch.Tensor):
                continue
            storage = t.untyped_storage()
            key = storage._cdata
            if key in self.known:
                continue
            size = storage.nbytes()
            self.known[key] = size
            self.live += size
            # When the last user of the array disappears, subtract it again.
            weakref.finalize(storage, self.release, key)
        self.peak = max(self.peak, self.live)

    def release(self, key):
        self.live -= self.known.pop(key, 0)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        # Arrays that existed before (weights, the batch) are known and count as 0.
        for t in tree_leaves((args, kwargs)):
            if isinstance(t, torch.Tensor):
                self.known.setdefault(t.untyped_storage()._cdata, 0)
        out = func(*args, **(kwargs or {}))
        self.track(out)
        return out

class Block(nn.Module):
    """A small modern decoder block: RMS norm, attention, SwiGLU."""

    def __init__(self, h, heads, f):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.RMSNorm(h), nn.RMSNorm(h)
        self.qkv = nn.Linear(h, 3 * h, bias=False)
        self.out = nn.Linear(h, h, bias=False)
        self.gate = nn.Linear(h, f, bias=False)
        self.up = nn.Linear(h, f, bias=False)
        self.down = nn.Linear(f, h, bias=False)

    def forward(self, x):
        b, s, h = x.shape
        qkv = self.qkv(self.n1(x)).view(b, s, 3, self.heads, h // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(a.transpose(1, 2).reshape(b, s, h))
        y = self.n2(x)
        return x + self.down(F.silu(self.gate(y)) * self.up(y))

torch.manual_seed(0)
blocks = nn.ModuleList(Block(256, 4, 768) for _ in range(12))
P = sum(p.numel() for p in blocks.parameters())
x = torch.randn(4, 256, 256)
memory = LiveMemory()
with memory:
    y = x
    for block in blocks:
        y = block(y)
    loss = y.square().mean()
    after_forward = memory.live
    loss.backward()
MB = 1e6
print(f"weights {4 * P / MB:.1f} MB (made before, not counted)")
arrays = after_forward / 4 / (12 * x.numel())
print(f"after the forward pass {after_forward / MB:.1f} MB, "
      f"that is {arrays:.2f} arrays of size bsh per layer")
print(f"peak {memory.peak / MB:.1f} MB; after backward {memory.live / MB:.1f} MB "
      f"(gradients {4 * P / MB:.1f} MB)")
```

The block in this program is a modern one. For each of its 12 layers it keeps 22.02 arrays of the size $bsh$. Let us count. The two norms keep their inputs and, because PyTorch multiplies by learned factors afterwards, also the normalized values, and each result is the input of a linear layer: 3 arrays per norm, 6 together. $Q$, $K$ and $V$ are 3 arrays here. The rearranged output of the attention is the input of the output projection, 1 array. The MLP has the inner width $3h$ and keeps four such arrays: the two projections that go into the gate, the output of SiLU, and the product. This is 12. The sum is 6 + 3 + 1 + 12 = 22. The small rest are the single numbers per token.

The attention kernel for the CPU does not keep its own output a second time. The formula that we derive later for FlashAttention counts it, so it would give 23. This is the kind of detail in which a formula and a program differ.

The peak, 285.2 MB, is slightly higher than the memory after the forward pass, 277.1 MB, because the first gradients of the backward pass come on top of the activations. After the backward pass only the gradients of the weights are left.

### Mixture-of-experts layers

In a mixture-of-experts layer (Chapter 20), a small network, the router, sends each token to $k$ of $E$ small MLPs, the experts. What does this change for the memory?

*States.* All $E$ experts have weights, gradients and optimizer states, whether a token visits them or not. A layer with 64 experts has 64 times the states of one expert.

*Activations.* A token leaves traces only in the $k$ experts that it visits. If each expert is a gated MLP of inner width $f$, a token keeps about $k(h+4f)$ numbers: its input vector, gathered once per chosen expert, and the four inner arrays. The $E$ router outputs per token are added, which is small.

So a mixture has *many states and few activations* per unit of computing. An example with $h=4096$ and $f=2048$, $E=64$ and $k=4$: the experts of one layer have 64 · 3 · 4096 · 2048 ≈ 1.6 billion parameters, or 26 GB of states at 16 bytes. One token keeps 4 · (4,096 + 8,192) = 49,152 numbers, 98 kB in BF16. A dense MLP with $f=14{,}336$ would keep 4,096 + 57,344 = 61,440 numbers with only 0.18 billion parameters. For the mixture, one first shards or compresses the states, and only then thinks about activations.

There is one new danger. The number of tokens per expert varies from step to step. Buffers for the exchange of tokens between GPUs must be large enough for the worst case, or tokens must be dropped. A sudden concentration on one expert can cause an out-of-memory error in the middle of a stable run. A preprint of September 2026, [Pandit et al.](https://arxiv.org/abs/2609.14306), names four peaks that such training must control at once: the dispatch of tokens to experts, the output layer over the vocabulary, the inputs kept by checkpointing, and the optimizer states. Which one is first depends on the model, the length and the number of GPUs, so lowering the largest one only uncovers the next. This is the advice of our table "which column is large", in a harder setting.

### Embeddings and logits

At the end of a language model, each token gets one number for each word piece of the vocabulary, the **logits**. With $V$ entries in the vocabulary these are $sbV$ numbers. For $V=128{,}000$ and 8,192 tokens this gives 1.05 billion numbers, or 2.1 GB in BF16. A simple cross-entropy converts them to FP32, which takes 4.2 GB, and keeps the result of the softmax in FP32, another 4.2 GB. So the last operation of the model can need more than 8 GB on top, more than all other activations of a small model.

There are two remedies. A **chunked** loss processes, say, 1,024 tokens at a time, adds up the loss, and recomputes the logits of each chunk in the backward pass. Its cost is one more product with the output matrix. A **fused** loss computes the gradient of the logits, softmax minus the correct answer, in the same kernel and overwrites the logits with it (Chapter 39). Moreover, in supervised training of answers many tokens have no label. For them one need not compute logits at all: select the labelled positions *before* the output layer.

### Worked example

A model of the 7B class has $L=32$ layers, $h=4096$, $a=32$ heads and a vocabulary of $V=32{,}000$. We train with one sequence of $s=4096$ tokens.

*States.* The model has 6.7 billion parameters. With mixed precision and Adam they need 16 · 6.7 ≈ 107 GB.

*Activations without fused attention, with dropout.* One layer keeps $sbh(34+5as/h)$ = 4096 · 4096 · 194 bytes ≈ 3.25 GB. For 32 layers this is 104 GB.

*Activations with fused attention, without dropout.* About $32sbh$ ≈ 0.54 GB per layer, 17 GB for 32 layers.

Even in the better case, one sequence needs about 124 GB for states and activations. The optimizer states alone, 12 · 6.7 = 80 GB, fill an 80 GB device. A smaller batch cannot make this configuration fit, since the batch is already one sequence. First change where the states are stored or how many there are: spread them over GPUs, or use a smaller optimizer. Then tune the activations. For the activations alone, fused attention has turned a quadratic problem into a linear one.

### Practice

**Question.** A network computes $y=\exp(x)$. Which array should its backward rule keep?

*Answer.* The derivative of the exponential is the exponential itself. So keep the output $y$. If the input is also needed by another operation, nothing is lost, but the output is enough.

**Question.** A colleague replaces `y = x * mask` by `y = x + bias` and wonders why the memory falls. Explain.

*Answer.* A product keeps both factors if both need gradients, and here at least the mask, for the gradient of $x$. An addition keeps nothing.

**Question.** In the classical count, which term would disappear if the MLP used ReLU instead of GELU?

*Answer.* GELU keeps its input, $8sbh$, and the next linear layer keeps the output, another $8sbh$. ReLU needs only its output, which is stored for the linear layer anyway. So $8sbh$ disappears, almost a quarter of the 34. A preprint of October 2026 ([BitSparse](https://arxiv.org/abs/2610.22256)) goes further and stores the outputs of ReLU-like functions in compressed form, because many of them are exactly zero.

## Gradient accumulation

### The idea and its limits

The gradient of a sum is the sum of the gradients. So a batch of 32 examples can be processed as four small batches of 8, one after another. Each **microbatch** makes a forward and a backward pass, and its gradient is added to the gradient arrays of the weights. After the fourth one the optimizer makes one step. This is **gradient accumulation**. PyTorch does the adding by itself: `backward()` always adds to `.grad`, and this is why one must clear the gradients between steps.

The activations of a microbatch are freed by its own backward pass. The peak of the activations is that of *one microbatch*. In the running example the part that depends on the batch fell from 5,632 to 1,408 bytes with four microbatches.

What does it not save? The weights, the averages and the gradients stay as they are, since the gradients occupy the same arrays whatever the number $k$ of microbatches is. Accumulation cannot rescue a model whose states do not fit.

What does it cost? The microbatches run one after another, so a step takes $k$ times as long as one microbatch. The arithmetic is the same as for the large batch, so little is lost as long as a microbatch keeps the GPU busy. If the microbatches are very small, the fixed costs of each operation begin to dominate.

With several GPUs, one adds a rule: exchange the gradients only after the last microbatch. In PyTorch's `DistributedDataParallel` the context `no_sync()` switches the exchange off for the others. Otherwise one pays for the communication $k$ times.

### Normalization with unequal token counts

The most common error in accumulation is a wrong division. Suppose that microbatch $j$ has $n_j$ tokens with a label, and that token $t$ has the loss $\ell_t$. The objective of the large batch is the average over *all* tokens,

```math
\mathcal{L}=\frac{1}{\sum_jn_j}\sum_{j=1}^k\sum_{t\in\text{mb}_j}\ell_t .
```

A loss function with the usual setting "mean" returns the average within its own microbatch. If we average these averages, we get $\frac1k\sum_j\frac1{n_j}\sum_t\ell_t$. In this formula a token of microbatch $j$ has the weight $1/(kn_j)$, and not $1/\sum_jn_j$. Tokens in short microbatches count more.

A tiny example: the first microbatch has one token with the loss 4, the second has three tokens with the losses 1, 1 and 2. The average over all four tokens is 8/4 = 2. The averages of the microbatches are 4 and 4/3, and their average is 2.67. The single token has got the weight 1/2 instead of 1/4.

The right way is to *sum* the losses in each microbatch and to divide by the total number of labelled tokens in the whole group. This number must be known before the first backward pass, so one counts the labels first, as our training loop does.

If all $n_j$ are equal, both ways agree for every possible loss. If they are not equal, the two values can agree by accident, but the weights still differ.

*With several GPUs* the same rule holds over all of them. Suppose that $R$ GPUs average their gradients with equal weights and that $N$ is the number of labelled tokens over all GPUs and microbatches. Then each GPU uses its summed loss times $R/N$. The averaging divides by $R$, and what remains is the gradient of the sum divided by $N$. To know $N$, the GPUs must add their counts first. If $N=0$, the average is undefined and the step must be skipped. If only one GPU has no labelled token, it must still take part in the exchange of gradients, with zeros. Otherwise the others wait for ever.

This error is not academic. In October 2024, [Hugging Face reported](https://huggingface.co/blog/gradient_accumulation) that its trainer averaged per microbatch in the default loss. Runs with and without accumulation gave different losses for this reason. The fix passes the number of labelled tokens of the whole group to the loss.

### When accumulation is not the large batch

Accumulation adds gradients of separate losses. It gives the gradient of the large batch only if the loss of the large batch *is* a sum of separate terms, one per example, and if nothing else in the program looks at the whole batch. The program compares both gradients for several cases.

```python
# When do four small batches give the gradient of the large batch?
import torch
import torch.nn as nn
import torch.nn.functional as F

def gradient(model, parts, weights):
    model.zero_grad()
    for (x, y), w in zip(parts, weights):
        (w * F.cross_entropy(model(x), y)).backward()
    return torch.cat([p.grad.flatten() for p in model.parameters()])

def clipped(g, limit):
    return g * min(1.0, limit / float(g.norm()))

def make(layer):
    return nn.Sequential(nn.Linear(20, 64), layer(), nn.ReLU(), nn.Linear(64, 10))

def compare(seed):
    torch.manual_seed(seed)
    x, y = torch.randn(64, 20), torch.randint(0, 10, (64,))
    out = {}
    layers = {"plain": nn.Identity, "layer norm": lambda: nn.LayerNorm(64),
              "batch norm": lambda: nn.BatchNorm1d(64),
              "dropout": lambda: nn.Dropout(0.1)}
    for name, layer in layers.items():
        model = make(layer)
        full = gradient(model, [(x, y)], [1.0])
        equal = list(zip(x.split(16), y.split(16)))
        out[name] = (gradient(model, equal, [0.25] * 4), full)
        if name == "plain":
            uneven = list(zip(x.split([2, 6, 16, 40]), y.split([2, 6, 16, 40])))
            out["uneven parts, mean of means"] = (
                gradient(model, uneven, [0.25] * 4), full)
            out["uneven parts, weighted by size"] = (
                gradient(model, uneven, [n / 64 for n in (2, 6, 16, 40)]), full)
            limit = 0.5 * float(full.norm())
            pieces = [clipped(gradient(model, [p], [1.0]), limit) for p in equal]
            out["clipping each part"] = (sum(pieces) / 4, clipped(full, limit))
    return {k: float((a - b).norm() / b.norm()) for k, (a, b) in out.items()}

results = [compare(seed) for seed in range(20)]
print("relative distance to the gradient of the large batch, 20 seeds")
for name in results[0]:
    values = torch.tensor([r[name] for r in results])
    print(f"{name:32s} mean {values.mean():.1e}   largest {values.max():.1e}")
```

| Case (batch 64 in four parts) | Mean relative distance to the large batch | Reason |
|---|---|---|
| Plain network, equal parts | 1.2e-7 | only rounding |
| Layer norm | 1.2e-7 | normalizes each example by itself |
| Unequal parts, average of averages | 1.4 | wrong weights |
| Unequal parts, weighted by size | 1.2e-7 | right weights |
| Clipping each part | 0.50 | the limit acts on another vector |
| Batch norm | 0.34 | each part has its own mean and variance |
| Dropout | 0.44 | other random masks |

The labels in this test are random, so the gradients are mostly noise, and the errors look larger than in a real network. The order of the cases is what matters. We go through the reasons.

**Batch normalization** in training mode subtracts the mean of the batch and divides by its standard deviation. Four small batches have four different means. The next subsection has an example on paper.

**Contrastive losses** compare each example with all others in the batch. With accumulation it sees only the others of its microbatch. Chapter 25 explains the problem and the solution, gradient caching: first compute all embeddings without keeping activations, then the loss and its gradient with respect to the embeddings, and then go through the encoder a second time, microbatch by microbatch.

**Dropout** draws random masks. With another division of the batch the random numbers fall on other entries. The result is different, but not wrong: both are random draws from the same distribution. The same holds for data augmentation.

**Clipping** must act once, on the accumulated gradient. If each microbatch is clipped alone, the limit is applied to vectors with more noise and larger norms, and the sum is something else. There is one exception with a purpose: private training clips the gradient of every single example on purpose, to bound the influence of one person's data.

**Rounding.** Adding in another order changes the last digits. FP32 gradient arrays keep this near $10^{-7}$. When gradients are accumulated in BF16, small contributions of late microbatches can be lost, for the same reason as small updates of a weight. This is why several recipes accumulate in FP32 and pay 4 bytes per parameter.

**Schedules and noise.** A step with $k$ microbatches is one step. Learning-rate schedules, averages of weights and logs must count optimizer steps and not microbatches. The noise of the accumulated gradient is that of the large batch. So the learning rate that suits the large batch is the right starting point, and one that was tuned for a single microbatch needs new tuning.

### Practice when splitting a batch changes its gradients

Four examples have the feature values 0, 0, 2 and 2. Batch normalization in training mode subtracts the mean of the batch and divides by the square root of its variance plus a small constant.

With all four in one batch the mean is 1 and the variance is 1. The results are −1, −1, 1 and 1.

Now put the two zeros in one microbatch and the two twos in another. The first has the mean 0 and the variance 0, so both results are 0. The second has the mean 2 and the variance 0, and both results are 0 again. The difference between the examples has disappeared completely. No weighting of the two gradients can repair this, because the layer computed another function in the forward pass.

So this problem is separate from the token counts. To test an accumulation loop, first use a model without batch normalization and without losses across examples. There the two gradients must agree up to rounding. Then test the real model and look at each layer that carries statistics.

**Statistical effect.** In short: with fixed weights, a loss that is a sum over examples, and the same random draws, accumulation reproduces the gradient of the large batch up to the last digits. Every exception above violates one of these three conditions.

**Zero versus None.** After the step, the gradients are cleared. With `set_to_none=True` PyTorch frees them, and with `False` it fills them with zeros. This changes more than memory. An optimizer skips a parameter whose `.grad` is `None`. If a layer was not used in a step, then with `None` its weights stay as they are. With zeros, AdamW still applies its weight decay, updates the averages, and may move the weight because of the old momentum.

**Question.** A group has four microbatches. The scaler finds an infinite gradient that came from the second one. Can one keep the other three?

*Answer.* Not afterwards. The gradients were added into the same arrays, so the infinity is in the sum. The whole step is skipped. To keep the others one would have to check after each backward pass, before adding, which needs a second set of arrays.

## Activation checkpointing

### Compute it again instead of keeping it

**Activation checkpointing**, also called gradient checkpointing or rematerialization, keeps only a few activations and computes the others a second time when the backward pass needs them ([Chen et al., 2016](https://arxiv.org/abs/1604.06174)). The word **checkpoint** means here an activation that is kept in memory. It has nothing to do with the files in which a training run saves its weights.

Take the running example with 8 layers and keep only $h_0$, $h_2$, $h_4$, $h_6$ and $h_8$. The forward pass computes $h_1$, uses it for $h_2$ and drops it. When the backward pass reaches layer 8, it needs $h_7$. So it starts from $h_6$, computes $h_7$ again, and goes back through layers 8 and 7. Then $h_7$ is dropped for good, and the same happens between $h_4$ and $h_6$. In Figure 40.1 these repetitions are the small hills on the right.

A stretch between two checkpoints is called a **segment**. What must be in memory at the worst moment? All the borders of the segments, plus the inside of *one* segment.

### Choosing a segment length

Let the network have $L$ equal layers. Let $A$ be the bytes that one layer keeps for its backward pass, and $C$ the bytes of the array at the border of a segment. With segments of $k$ layers there are about $L/k$ borders, and one segment needs $kA$ while it is worked on. So

```math
M(k)\approx \frac{LC}{k}+kA.
```

Long segments have few borders but a large inside. Short segments have the opposite. To find the best length, take the derivative with respect to $k$, which is $-LC/k^2+A$. It is zero at

```math
k^\ast=\sqrt{\frac{LC}{A}},\qquad M(k^\ast)=2\sqrt{LCA}.
```

The second derivative $2LC/k^3$ is positive, so this is a minimum. The number of layers in a segment must be a whole number between 1 and $L$, so one compares the neighbours of $k^\ast$.

Two cases show what the formula says. If a layer keeps only its input, then $A=C$, and $k^\ast=\sqrt L$. The memory grows like $\sqrt L$ instead of $L$: for 64 layers, 8 borders and 8 inner arrays, 16 instead of 64. This is the famous square-root rule, and our small network with 8 layers is of this kind, with the best length between 2 and 4.

If a layer keeps much more than its input, then $A$ is much larger than $C$ and $k^\ast$ falls. For the modern decoder block above, $A\approx22C$. With $L=32$ the formula gives $k^\ast=\sqrt{32/22}\approx1.2$. So segments of *one layer* are best. This is why checkpointing in Transformers almost always means "keep the input of each block". The memory is then $LC+A$, the inputs of all blocks and the inside of one.

**Quick exercise.** Suppose that $L=64$, that the border of a segment costs $C=2$ MiB, and that a layer keeps $A=8$ MiB. Compare $k=4$ and $k=8$.

**Solution.** With four layers per segment the estimate is (64/4) · 2 + 4 · 8 = 64 MiB. With eight it is (64/8) · 2 + 8 · 8 = 80 MiB. The formula gives $\sqrt{64\cdot2/8}=4$, which is already a whole number.

### What it costs

With segments, each layer is computed once more. How much longer does a step take?

Count the work in operations per token. A matrix product with a matrix of $N$ numbers takes about $2N$ operations per token, one multiplication and one addition for each number. For the whole model with $N$ parameters the forward pass takes about $2N$. The backward pass performs two such products per matrix, one for the gradient of the weights and one for the gradient of the input. So it takes about $4N$. A normal step costs $2N+4N=6N$, and with checkpointing $8N$, which is 33% more. (The operations of attention itself, which depend on the length, are left out.)

This holds for *every* segment length, as long as each layer is computed exactly twice. So in this simple scheme the segment length changes the memory, not the time. One can also checkpoint only some of the blocks, for example every second block. Then half of the extra memory comes back and half of the extra time disappears.

The measured time can differ from 33% in both directions. It is less if a part of the step is communication or input that is not repeated. The program below measures it. It also contains the next method.

### Selective checkpointing

Not all arrays inside a block are equally expensive. The output of SiLU is as large as the output of a matrix product, but computing it again costs one operation per number instead of thousands. **Selective checkpointing** keeps the outputs of the expensive operations and computes the cheap ones again. The choice is like packing a bag: each array has a size and a price for computing it again, and one wants to free the most bytes for the least time.

In PyTorch one writes a small function, the *policy*, which is asked for each operation whether its result must be kept ([documentation](https://docs.pytorch.org/docs/2.16/utils/checkpoint.html)). With `torch.compile` one can instead give a memory budget between 0 and 1, and the compiler chooses ([PyTorch blog](https://pytorch.org/blog/activation-checkpointing-techniques/)).

```python
# Checkpointing: saved memory against time, for several choices.
import time
from functools import partial
from torch.utils.checkpoint import (CheckpointPolicy, checkpoint,
                                    create_selective_checkpoint_contexts)

def keep_matrix_products(ctx, op, *args, **kwargs):
    """Selective policy: matrix products are stored, everything else is redone."""
    expensive = {torch.ops.aten.mm.default, torch.ops.aten.matmul.default,
                 torch.ops.aten.linear.default, torch.ops.aten.addmm.default}
    if op in expensive or "scaled_dot_product" in str(op):
        return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.PREFER_RECOMPUTE

selective = partial(create_selective_checkpoint_contexts, keep_matrix_products)

def run(blocks, x, segment, context=None):
    y = x
    if segment is None:
        for block in blocks:
            y = block(y)
        return y
    for a in range(0, len(blocks), segment):
        part = nn.Sequential(*blocks[a:a + segment])
        extra = {"context_fn": context} if context else {}
        y = checkpoint(part, y, use_reentrant=False, **extra)
    return y

def step(blocks, x, segment, context=None):
    run(blocks, x, segment, context).square().mean().backward()

def gradient_of(blocks):
    return torch.cat([p.grad.flatten() for p in blocks.parameters()])

cases = {"keep everything": (None, None), "every block": (1, None),
         "every 2 blocks": (2, None), "every 4 blocks": (4, None),
         "every 8 blocks": (8, None), "selective": (1, selective)}
times = {name: [] for name in cases}
for repeat in range(9):
    for name, case in cases.items():
        for p in blocks.parameters():
            p.grad = None
        start = time.perf_counter()
        step(blocks, x, *case)
        times[name].append(time.perf_counter() - start)
def median(values):
    # The first repetition warms up the caches and is not used.
    return float(torch.tensor(values[1:]).median())

print("                    peak MB   median time   against 'keep everything'")
for name, case in cases.items():
    for p in blocks.parameters():
        p.grad = None
    memory = LiveMemory()
    with memory:
        step(blocks, x, *case)
    if name == "keep everything":
        reference = gradient_of(blocks)
    assert torch.equal(gradient_of(blocks), reference), name
    t = median(times[name])
    print(f"{name:18s} {memory.peak / 1e6:8.1f} {1e3 * t:10.0f} ms "
          f"{t / median(times['keep everything']):14.2f}")
```

The program also asserts that the gradients are equal to the last bit. The next one repeats the comparison on a GPU, if there is one, with larger blocks, and puts the count of `LiveMemory` beside the real number of the device.

```python
# Optional: the count of LiveMemory against the memory of a real GPU.
def compare_on_gpu(h=1024, heads=16, f=2816, layers=8, b=4, s=1024, bf16=False):
    torch.manual_seed(0)
    net = nn.ModuleList(Block(h, heads, f) for _ in range(layers)).cuda()
    data = torch.randn(b, s, h, device="cuda")

    def one_step(case):
        net.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            y = run(net, data, *case)
        y.float().square().mean().backward()
        torch.cuda.synchronize()

    for name, case in cases.items():
        seconds = []
        for _ in range(6):
            start = time.perf_counter()
            one_step(case)
            seconds.append(time.perf_counter() - start)
        net.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        one_step(case)
        real = torch.cuda.max_memory_allocated() - before
        net.zero_grad(set_to_none=True)
        memory = LiveMemory()
        with memory:
            one_step(case)
        print(f"{name:18s} GPU {real / 1e6:7.1f} MB   counted "
              f"{memory.peak / 1e6:7.1f} MB   {1e3 * median(seconds):6.1f} ms")

if torch.cuda.is_available():
    print(torch.__version__, torch.cuda.get_device_name())
    compare_on_gpu()
    print("with BF16 autocast")
    compare_on_gpu(bf16=True)
else:
    print("no GPU: this comparison is skipped")
```

We ran both on a workstation with an RTX 3090 (PyTorch 2.8, driver 580.178). On the GPU the model has 8 blocks of width 1,024, and the batch has 4 sequences of 1,024 tokens.

| Kept | CPU, peak MB | CPU, time | GPU FP32, peak MB | counted MB | time | GPU BF16, peak MB | time |
|---|---|---|---|---|---|---|---|
| everything | 284 | 1.00 | 2,942 | 2,942 | 1.00 | 2,025 | 1.00 |
| input of every block | 68 | 1.25 | 835 | 833 | 1.37 | 674 | 1.28 |
| every 2 blocks | 87 | 1.26 | 1,136 | 1,134 | 1.33 | 867 | 1.30 |
| every 4 blocks | 127 | 1.26 | 1,739 | 1,737 | 1.33 | 1,253 | 1.31 |
| every 8 blocks | 206 | 1.26 | 2,942 | 2,942 | 1.34 | 2,028 | 1.32 |
| selective: matrix products and attention | 181 | 1.30 | 1,961 | 1,960 | 1.04 | 1,162 | 1.09 |

Four observations. *First*, the calculated count agrees with the real peak of the GPU within about 0.3%. Counting live arrays is enough to predict this number. *Second*, one block per segment needs the least memory, as the formula said for a layer with many inner arrays, and the time does not depend on the segment length. On the GPU it grows by 28 to 37%, close to the third that we derived. *Third*, with all 8 blocks in one segment nothing is saved, because the inside of the single segment is the whole network. *Fourth*, selective checkpointing is cheap on the GPU with large arrays, 4 to 9% more time, but on the CPU with small arrays it is the *slowest* choice. Its policy is a Python function that is called for every operation, and with small arrays this costs more than it saves. In a separate test on the same GPU with blocks of width 256, not printed here, the selective version took 31 ms against 12 ms for keeping everything. So measure with the sizes that you will use. Measure on an idle machine, too: when we repeated the program while another job used the GPU, the times doubled, and only the memory was the same.

BF16 did not halve the memory. It went from 2,942 to 2,025 MB, because the norms and the residual sums stay in FP32, and the copies of the weights are cached.

### What can go wrong

**Random numbers.** The second computation must give the same values as the first. If a segment contains dropout, the second pass must use the same random masks. PyTorch saves the state of the random-number generator at the start of each segment and restores it (`preserve_rng_state=True`, the default). Its documentation warns that this covers the CPU and one type of device, and not tensors that are moved to a new device inside the segment. If the masks differ, no error is raised. The gradient then belongs to a mixture of two networks.

**State that is changed twice.** A batch-normalization layer keeps a running mean for later use. In training it updates this mean with every forward pass. Take a running mean of 0, a batch mean of 10 and an update weight of 0.1. One update gives 1. If the recomputation updates again, the result is $0.9\cdot1+0.1\cdot10=1.9$, although there was only one batch. The same can happen with counters, caches, the statistics of FP8 scales and the balance statistics of a router in a mixture of experts. Compare the gradients *and* the stored statistics of a checkpointed model with those of a normal one. The laboratory contains such a test.

**Different arithmetic.** If the second pass runs with another setting, for example outside autocast, or if a kernel adds in another order from run to run, then the recomputed values differ in the last digits. Usually this is harmless noise. In FP8 or FP4 with stochastic rounding, the random numbers of the rounding must be repeated as well.

**Two variants in PyTorch.** The function `checkpoint` has an old variant (`use_reentrant=True`), which always repeats the whole segment, and a newer one (`False`), which is recommended and stops as soon as everything that is needed has been computed. The documentation asks to pass the parameter explicitly.

**A segment around the wrong thing.** A checkpoint inside a function that also returns a large intermediate result does not free it. And a peak that comes from the logits or from the optimizer does not become smaller at all, however many blocks one checkpoints.

Checkpointing changes only the saved activations. The memory of the parameters and the optimizer is decided by the formats and by the distribution over GPUs.

### Offloading: move it instead of computing it again

A third way is to copy the saved arrays to the memory of the host computer, which is much larger, and to bring them back when the backward pass needs them. This is **offloading**. In the forward pass the copies leave the GPU while the next layers are computed, and in the backward pass each array is fetched a little before it is used, which is called **prefetching**. In PyTorch, `torch.autograd.graph.save_on_cpu` is a simple version. It fetches an array only at the moment when it is needed, so the backward pass waits for the copies.

If the link is fast enough, offloading costs no time, because the copies run beside the computation. A later section calculates when this is the case. Often it is not possible for all arrays. But a combination works well: checkpoint every block, and offload only the *inputs* of the blocks. They are small compared to the inside, they are used once, and they live longest. The method of Pandit et al., cited above, is of this kind.

The optimizer states can also stay on the host. They are used only once per step, so they are natural candidates. The interview question Q3 calculates what this costs.

### Reversible networks: do not keep and do not recompute

Some networks can be run backwards. Split the vector of each token into two halves $x_1$ and $x_2$ and compute

```math
y_1=x_1+F(x_2),\qquad y_2=x_2+G(y_1).
```

$F$ and $G$ may be any functions, for example attention and an MLP. Then the inputs follow from the outputs: first $x_2=y_2-G(y_1)$, then $x_1=y_1-F(x_2)$. No inverse of $F$ or $G$ is needed. In the backward pass each layer rebuilds its input from its output, so nothing must be kept except the last output ([RevNet](https://arxiv.org/abs/1707.04585), Gomez et al., 2017; Reformer, Kitaev et al., 2020). The activation memory does not depend on the depth.

A tiny example with numbers: $x_1=1$, $x_2=2$, $F(x)=3x$ and $G(x)=x^2$. Then $y_1=1+6=7$ and $y_2=2+49=51$. Backwards: $x_2=51-49=2$ and $x_1=7-6=1$.

The price has three parts. $F$ and $G$ run once more, as with checkpointing. The architecture is restricted to this form. And the rebuilt values are not exact, because additions round. The program measures this for 64 layers.

```python
# A reversible network rebuilds its inputs from its outputs.
import torch

torch.manual_seed(0)
width, depth = 32, 64

def make(dtype):
    generator = torch.Generator().manual_seed(1)
    return [torch.randn(2, width, width, generator=generator).to(dtype) * 0.05
            for _ in range(depth)]

def forward(x1, x2, weights):
    for a, b in weights:
        x1 = x1 + torch.tanh(x2 @ a)
        x2 = x2 + torch.tanh(x1 @ b)
    return x1, x2

def rebuild(x1, x2, weights):
    # The same two additions, undone in the opposite order.
    for a, b in reversed(weights):
        x2 = x2 - torch.tanh(x1 @ b)
        x1 = x1 - torch.tanh(x2 @ a)
    return x1, x2

for dtype in (torch.float64, torch.float32, torch.bfloat16):
    weights = make(dtype)
    x1 = torch.randn(256, width).to(dtype)
    x2 = torch.randn(256, width).to(dtype)
    y = forward(x1, x2, weights)
    z1, z2 = rebuild(*y, weights)
    error = (z1.double() - x1.double()).norm() / x1.double().norm()
    print(f"{str(dtype):15s} relative error of the rebuilt input {error:.1e}")
```

| Format | Relative error of the rebuilt input after 64 layers |
|---|---|
| FP64 | 5e-15 |
| FP32 | 3e-6 |
| BF16 | 0.15 |

With FP32 the error is small. With BF16 the rebuilt input is wrong by 15%, since each addition loses digits that the subtraction cannot bring back. So the sums $y_1$ and $y_2$ need a high precision even if $F$ and $G$ run with few bits.

Reversible networks are used less than checkpointing. A report of June 2026, [Shravan](https://arxiv.org/abs/2606.07404), describes the training of a mixture-of-experts model with 120 billion stored parameters on a single machine with eight GPUs, with a reversible stack that rebuilds its activations. It is a preprint by one author, and we did not check it.

### The ways compared

| Method | Memory for activations | Price | Good when |
|---|---|---|---|
| Smaller microbatch | proportional to its size | steps in sequence; batch statistics change | the batch is larger than one example |
| Checkpoint each block | inputs of $L$ blocks and the inside of one | about a third more computing | nearly always the first choice for deep Transformers |
| Selective checkpointing | outputs of the expensive operations | a few percent, if the arrays are large | memory is almost enough |
| Offloading | the arrays in transit | needs a fast link and much host memory | arrays are used rarely |
| Reversible layers | independent of depth | one more forward pass, fixed architecture, rounding | very deep networks designed for it |

A recent line of work chooses between these ways automatically. [Checkmate](https://arxiv.org/abs/1910.02653) (Jain et al., 2019) formulates the choice as an optimization problem with whole numbers. TapeSAC, a preprint of November 2026 ([arXiv](https://arxiv.org/abs/2611.04897)), measures the price of each operation and plans under a memory limit. Its authors report steps that are 6% and 14% faster than with full checkpointing on two models with about 30 billion parameters. HiLoRe, a preprint of September 2026 ([arXiv](https://arxiv.org/abs/2609.33570)), chooses for each activation of a reinforcement-learning update between keeping, compressing and recomputing. We did not repeat these experiments.

## Memory-efficient optimizers

The methods of the last two sections shrink the part that depends on the batch. This section is about the other part, the bytes per parameter. In the mixed recipe with Adam the optimizer holds 12 of the 16 bytes. Chapter 5 explains the optimizers themselves. Here we ask what they store.

```python
# The state that real optimizers keep, in bytes per parameter.
import torch

def state_bytes(make, shape=(1024, 4096)):
    p = torch.nn.Parameter(torch.randn(shape) * 0.02)
    opt = make([p])
    for _ in range(2):
        p.grad = torch.randn(shape) * 1e-3
        opt.step()
    tensors = [t for t in opt.state[p].values() if torch.is_tensor(t)]
    return sum(t.numel() * t.element_size() for t in tensors) / p.numel()

optim = torch.optim
makers = {
    "SGD": lambda p: optim.SGD(p, lr=0.1),
    "SGD with momentum": lambda p: optim.SGD(p, lr=0.1, momentum=0.9),
    "AdamW": lambda p: optim.AdamW(p),
    "AdamW with amsgrad": lambda p: optim.AdamW(p, amsgrad=True),
    "Adafactor": lambda p: optim.Adafactor(p),
}
for name, make in makers.items():
    print(f"{name:20s} {state_bytes(make):8.4f} bytes per parameter")

# Low-rank gradients (the idea of GaLore) for one matrix, rank r.
m, n, r = 4096, 4096, 128
full = 2 * 4 * m * n
low = 2 * 4 * (r * n) + 4 * (m * r)
print(f"Adam {full / 1e6:.0f} MB, in {r} directions {low / 1e6:.1f} MB "
      f"with the basis ({full / low:.0f} times less)")
```

For a matrix of 1,024 × 4,096 numbers PyTorch's optimizers keep the following FP32 states:

| Optimizer | Bytes per parameter | What is kept |
|---|---|---|
| SGD | 0 | nothing |
| SGD with momentum | 4 | velocity |
| AdamW | 8 | $m$ and $v$ |
| AdamW with amsgrad | 12 | $m$, $v$ and the largest $v$ so far |
| Adafactor (without momentum) | 0.005 | one number per row and one per column |
| Muon | 4 | momentum (from its definition, not run here) |

### Adam's averages in 8 bits

The first idea is to store $m$ and $v$ with one byte per number. Before each update they are read back into FP32, one tensor after another, updated, and stored again.

Why is this not trivial? One byte has 255 useful codes. Suppose that we divide the range from minus to plus the largest value into equal steps. The averages of different weights differ by many powers of ten. If the largest value is 1, then every value below 0.004 becomes 0. If the $v$ of a weight becomes 0 while its $m$ does not, then Adam divides by almost nothing, and the step explodes.

[Dettmers et al.](https://arxiv.org/abs/2110.02861) (2022) use two remedies. **Block-wise quantization** cuts the tensor into blocks of 2,048 numbers with one scale each, so a very large value spoils only its own block. **Dynamic quantization** uses codes that are not equally spaced: they lie dense near zero and wide near the maximum, so small values keep their relative precision. A third measure concerns word embeddings, whose gradients are very uneven: a normalization after the embedding, and 32-bit states for this layer.

The program tests the two ideas on artificial gradients whose size varies strongly over the tensor. Its fine codes are a simple cubic map and not the original one.

```python
# Adam's averages in 8 bits: the scale per tensor or per block, and the map of codes.
import torch

def store8(x, block, power):
    """Write x in 8 bits and read it back. power 1: equal steps; 3: fine near zero."""
    b = x.reshape(-1, block)
    scale = b.abs().amax(1, keepdim=True).clamp(min=1e-30)
    codes = torch.round((b.abs() / scale) ** (1 / power) * 127)
    return (torch.sign(b) * (codes / 127) ** power * scale).reshape(x.shape)

def adam_step(grads, block=None, power=1, betas=(0.9, 0.999), eps=1e-8):
    """Adam's averages over all gradients, stored in 8 bits after every step."""
    m = torch.zeros_like(grads[0])
    v = torch.zeros_like(grads[0])
    for g in grads:
        m = betas[0] * m + (1 - betas[0]) * g
        v = betas[1] * v + (1 - betas[1]) * g * g
        if block:
            m, v = store8(m, block, power), store8(v, block, power)
    t = len(grads)
    m_hat = m / (1 - betas[0] ** t)
    v_hat = v / (1 - betas[1] ** t)
    return m_hat / (v_hat.sqrt() + eps)

torch.manual_seed(0)
size = 2**18
# Neighbouring numbers have a similar size; the size varies over the tensor.
local = torch.exp(1.5 * torch.randn(size // 256)).repeat_interleave(256)
grads = [1e-4 * local * (0.3 + torch.randn(size)) for _ in range(50)]
exact = adam_step(grads)
print("numbers with one scale   codes        steps wrong by more than 0.1")
for block, power in ((size, 1), (size, 3), (2048, 1), (2048, 3), (256, 1), (256, 3)):
    wrong = ((adam_step(grads, block, power) - exact).abs() > 0.1).double().mean()
    kind = "equal steps" if power == 1 else "finer near 0"
    print(f"{block:12d}             {kind:12s}  {100 * wrong:6.1f} %")
print(f"size of an exact step: median {exact.abs().median():.2f}")
```

| Numbers with one scale | Equal steps | Fine near zero |
|---|---|---|
| 262,144 (the whole tensor) | 85.2% | 48.2% |
| 2,048 | 49.4% | 6.4% |
| 256 | 0.0% | 0.0% |

The entries give the share of weights whose Adam step is wrong by more than 0.1, where a typical step has the size 0.3. Each remedy helps, and together they help most. The last row is ideal, because in our artificial data the size is constant within 256 neighbours. Real data are not so kind.

The memory of the averages falls from 8 to about 2 bytes per parameter. The scales add 4 bytes per block and moment, which is negligible. The authors report the same quality as 32-bit Adam on several tasks, among them a language model with 1.5 billion parameters.

Can one go below 8 bits? The averages are read, changed and rounded again *in every step*. With $\beta_2=0.999$ a value carries the rounding errors of about a thousand steps. If the rounding has a systematic direction, the errors add up. [BReD](https://arxiv.org/abs/2611.33951), a preprint of November 2026, removes most of this systematic part with random shifts that are made again from a seed, and reports 4-bit states that follow the full training closely. For FP4 training, [Full-Stack FP4](https://arxiv.org/abs/2607.04422) (July 2026) also stores the averages of AdamW in NVFP4. Both results come from the authors only.

### Adafactor: rows and columns

Adafactor ([Shazeer and Stern, 2018](https://arxiv.org/abs/1804.04235)) does not store the second moment of an $n\times m$ matrix entry by entry. It stores the average square per row, $r_i$, and per column, $c_j$, and estimates

```math
\hat v_{ij}=\frac{r_i\thinspace c_j}{\text{mean of all }r}.
```

These are $n+m$ numbers instead of $nm$. An example: the squares are 1, 2 in the first row and 3, 6 in the second. The row means are 1.5 and 4.5, the column means 2 and 4, and the total mean is 3. The estimate for the upper left entry is 1.5 · 2/3 = 1, which is exact. Here every entry is a row factor times a column factor, and then the estimate is always exact. If we change the 6 to 60, the row means are 1.5 and 31.5, the column means 2 and 31, the total mean 16.5, and the estimate for the upper left entry becomes 1.5 · 2/16.5 = 0.18 instead of 1. The step of this weight becomes 2.3 times too large. The original method limits the total size of an update for such reasons.

If one adds a momentum, 4 bytes per parameter come back.

### Muon

Muon (Chapter 5) keeps one momentum matrix per weight matrix and no second moment. This saves 4 bytes per parameter against Adam. The orthogonalization needs working space: a few matrices of the size of one weight matrix, one layer at a time. So the peak during the update can rise by a few times the *largest* matrix, not by a multiple of the model. Embeddings, output layer and vectors usually keep AdamW with its 8 bytes. PyTorch contains `torch.optim.Muon` for two-dimensional parameters since version 2.9.

### Low-rank gradients: GaLore and relatives

A gradient matrix is often well described by a few directions. **GaLore** ([Zhao et al., 2024](https://arxiv.org/abs/2403.03507)) uses this for the states. For an $m\times n$ gradient $G$ it keeps a matrix $Q$ of $m\times r$ numbers with orthogonal columns, which span the most important directions. Adam then works with the small matrix $Q^\top G$ of $r\times n$ numbers, and its step is multiplied by $Q$ again:

```math
\Delta W=-\eta\thinspace Q\cdot\mathrm{Adam}(Q^\top G).
```

Every few hundred steps $Q$ is computed anew from the present gradient. For $m=n=4096$ and $r=128$, Adam needs 134 MB for this matrix and the projected version 6.3 MB together with $Q$, 21 times less. In contrast to LoRA below, the *weights* stay full: over time the changing directions can move them everywhere.

What is saved is the optimizer state. The weights, the gradient of the layer in progress and the activations remain. The authors report up to 65.5% less memory for optimizer states, and more in combination with 8-bit states. Two later preprints look at the assumption behind the method. [Lotus](https://arxiv.org/abs/2602.01233) (February 2026) replaces the expensive decomposition by a random one. [Thomas](https://arxiv.org/abs/2607.05872) (July 2026) finds that most of the $r$ directions are not reproducible: two estimates from different small batches at the same step differ as much as two estimates at different times. Only about 39 of 128 directions were stable in one model. The method can still work, but the explanation "it follows a slowly moving subspace" is then doubtful.

### Train fewer numbers: LoRA and QLoRA

For fine-tuning one can freeze the weights and train only a small addition. **LoRA** ([Hu et al., 2021](https://arxiv.org/abs/2106.09685)) replaces a weight matrix $W$ by $W+BA$, where $B$ and $A$ have only $r$ columns or rows. Chapter 58 introduces it. From the memory side it does three things. The frozen weights need no gradients, no averages and no master copy, only 2 bytes each in BF16. The small matrices need the full 16 bytes per parameter, but they are few. The activations are saved only partly: a frozen matrix needs its input only for its own gradient, which nobody computes, but the input of $A$ is the same array and must be kept.

A 7B model shows it. Full training with Adam needs 16 · 7 = 112 GB of states. With LoRA the frozen weights take 14 GB. If the small matrices have 20 million parameters, they need 0.32 GB. The states are 14.3 GB, and the activations suddenly are the largest part.

**QLoRA** ([Dettmers et al., 2023](https://arxiv.org/abs/2305.14314)) also stores the frozen weights in 4 bits, in blocks of 64 with a scale. A 32-bit scale per 64 weights would add 32/64 = 0.5 bits per weight. The authors quantize the scales themselves, which leaves 8/64 + 32/(64 · 256) = 0.127 bits. So a weight takes 4.127 bits, or 0.52 bytes, and the 7B model 3.6 GB. In the forward pass each layer's weights are converted to BF16 just before use, and this copy is temporary. The paper contains a telling count for a 7B model with batch size 1: the small matrices take 26 MB, the 4-bit weights 5,048 MB in their setting, but the saved input gradients of the small matrices 567 MB, which checkpointing reduces to 18 MB per sequence on average. So checkpointing is almost always used together with QLoRA.

### Update while going backwards

**LOMO** ([Lv et al., 2023](https://arxiv.org/abs/2306.09782)) updates each weight matrix at the moment when its gradient is ready, and frees the gradient at once. With plain SGD there are no states either. The model states are then only the weights and *one* gradient matrix. The limits follow from what is missing: no accumulation over microbatches, clipping by the total norm only with a second backward pass, and an optimizer without memory of the past. The idea was combined with others later. **BAdam** ([Luo et al., 2024](https://arxiv.org/abs/2404.02827)) updates only one group of layers at a time with Adam, and moves to the next group after some steps.

### Which one?

| Method | States without weights, bytes per parameter | What changes |
|---|---|---|
| 8-bit Adam | about 2, plus gradient | small rounding errors; nearly the same algorithm |
| Adafactor | near 0, plus gradient | coarser second moment, usually other settings |
| Muon | 4, plus gradient | another update direction; needs tuning |
| GaLore | depends on rank | updates in a few directions at a time |
| LoRA | 0 for frozen weights | only a small correction is learned |
| LOMO, BAdam | near 0 | no complete gradient at any time |

Read the last column first. The upper lines keep the optimization problem nearly as it was. The lower lines change what can be learned. A smaller state that needs twice as many steps is no gain. So compare the loss after the same computing time, and not only the memory.

## Temporary and runtime memory

### What the tools report

Three numbers are often confused.

`torch.cuda.memory_allocated()` is the sum of the live tensors of this process. `max_memory_allocated()` is its peak since the last reset. This is the quantity that we calculate on paper.

`torch.cuda.memory_reserved()` is what PyTorch has taken from the driver, whether tensors live in it or not.

`nvidia-smi` shows what the driver has given to the process, or on a whole device. This includes the reserved memory and also the **CUDA context**.

**CUDA context and libraries.** The first use of CUDA costs a few hundred MiB per process for the context and the program code of the kernels. Libraries for matrix products, convolutions and communication take working space of their own. PyTorch does not see this memory. It appears in `nvidia-smi` and not in `memory_allocated()`. The [guide to memory snapshots](https://docs.pytorch.org/docs/2.16/torch_cuda_memory.html) names the communication library NCCL as a common example.

### The caching allocator

PyTorch does not return freed memory to the driver at once. It keeps the pieces, called **blocks**, and gives them to the next request. The reason is time: `cudaMalloc` and `cudaFree` are slow and can force the GPU to finish its work first. A piece that came from the driver in one call is a **segment**. A segment can be cut into several blocks.

The price is **fragmentation**. A tensor needs one connected block. Suppose that the cache holds two free blocks of 50 MB in different segments and a tensor of 80 MB is requested. There are 100 MB free, and neither block is large enough. If the driver has no more memory, the program ends with an out-of-memory error, although memory is free.

Fragmentation arises when the sizes change. A block that was made for a batch of length 900 is too small for length 901. The next program is a toy allocator with these rules. It trains on sequences of the lengths 40 to 100 in random order. Each layer needs one array during the step, and a smaller one that lives until the next step. The memory is 1,400 units, and the largest step needs 1,344.

```python
# A toy caching allocator: why a request can fail although enough memory is free.
class CachingAllocator:
    def __init__(self, capacity):
        self.capacity = capacity
        # Each segment is a list of [size, owner]; owner None means free.
        self.segments, self.failed = [], False

    def reserved(self):
        return sum(size for seg in self.segments for size, _ in seg)

    def allocated(self):
        return sum(size for seg in self.segments for size, who in seg if who)

    def alloc(self, who, size):
        fits = [(block[0], i, j) for i, seg in enumerate(self.segments)
                for j, block in enumerate(seg) if not block[1] and block[0] >= size]
        if not fits:
            if self.reserved() + size > self.capacity:
                self.release_empty_segments()
            if self.reserved() + size > self.capacity:
                raise MemoryError(f"wanted {size}, allocated {self.allocated()}, "
                                  f"reserved {self.reserved()} of {self.capacity}")
            self.segments.append([[size, who]])
            return
        # Best fit: take the smallest free block that is large enough and cut it.
        have, i, j = min(fits)
        rest = [[have - size, None]] if have > size else []
        self.segments[i][j:j + 1] = [[size, who]] + rest

    def free(self, who):
        for seg in self.segments:
            for block in seg:
                if block[1] == who:
                    block[1] = None
            # Join neighbouring free blocks of the same segment.
            joined = []
            for size, owner in seg:
                if joined and owner is None and joined[-1][1] is None:
                    joined[-1][0] += size
                else:
                    joined.append([size, owner])
            seg[:] = joined

    def release_empty_segments(self):
        self.segments = [seg for seg in self.segments if any(w for _, w in seg)]

def train(lengths, layers=12, capacity=1400):
    pool = CachingAllocator(capacity)
    for step, s in enumerate(lengths):
        try:
            for i in range(layers):
                pool.alloc(f"a{i}", s)
                # A smaller result of every layer lives on until the next step.
                pool.free(f"k{i}")
                pool.alloc(f"k{i}", s // 8)
            for i in range(layers):
                pool.free(f"a{i}")
        except MemoryError as error:
            return f"step {step}, length {s}: {error}"
    return f"fine, reserved {pool.reserved()} of {capacity}"

import random

def rounded(lengths):
    return [min(b for b in (60, 80, 100) if b >= s) for s in lengths]

print("largest need of one step:", 12 * (100 + 100 // 8))
orders = []
for seed in range(100):
    random.seed(seed)
    orders.append(random.sample(range(40, 101), 61))
print("one order:", train(orders[0]))
variants = {"as they come": lambda s: s, "rounded up to 60, 80, 100": rounded,
            "longest batch first": lambda s: [100] + s,
            "always 100": lambda s: [100] * len(s)}
for name, change in variants.items():
    bad = sum("wanted" in train(change(order)) for order in orders)
    print(f"{name:26s} out of memory in {bad:3d} of 100 orders")
```

| Lengths | Orders that end in an out-of-memory error, of 100 |
|---|---|
| as they come | 87 |
| rounded up to 60, 80 or 100 | 58 |
| the longest batch first | 32 |
| always 100 (padding) | 0 |

In the printed example a request for 90 units fails, although only 1,119 of 1,400 are allocated. The toy exaggerates, because it has no room to spare. But the remedies are the real ones. Rounding the lengths to a few values makes blocks reusable. A first step with the longest batch creates large blocks, which later requests cut into pieces. This helps, and it has a second advantage: if the longest batch does not fit, one learns it in the first minute and not in the night.

In PyTorch there is a further remedy, `expandable_segments:True`. The allocator then makes one segment that can grow at its end, instead of a new segment for each larger request. The documentation calls the option experimental and off by default. The environment variable is now named `PYTORCH_ALLOC_CONF`. The older name `PYTORCH_CUDA_ALLOC_CONF`, which many texts use, still works as an alias ([PyTorch 2.16](https://docs.pytorch.org/docs/2.16/notes/cuda.html)).

What about `torch.cuda.empty_cache()`? It returns blocks that are completely unused to the driver. This helps other processes on the same GPU. It does not free live tensors, and in a training loop it only makes the following allocations slower.

### Peak versus steady state

The largest memory of a run may occur in a step that nobody watches. Training can peak near the start of the backward pass, when all activations are live. It can peak at the first optimizer step, when Adam creates its averages. The evaluation has no saved activations, but it may use longer sequences, larger batches, or keep all logits for a metric. A look at the end of one training step misses all three.

For a diagnosis, reset the peak counter at each boundary and note live, reserved and peak bytes, together with the shape of the batch.

| Boundary | What to check |
| --- | --- |
| Before forward | Model state, gradient buffers left from earlier steps, and reserved bytes |
| End of forward | Saved activations, logits, and peak allocation since the boundary |
| End of backward | Live gradients after some activations have been released |
| End of optimizer step | Newly allocated moments and temporary optimizer buffers |
| Evaluation at the longest supported shape | Logits, attention workspace or cache, measured separately from training |

A GPU works through its tasks while the program already continues. Waiting at each boundary (`torch.cuda.synchronize()`) makes times correct, but it can change how operations on different streams overlap. So also measure one complete step without such waits.

One more source of temporary memory is the optimizer itself. PyTorch's documentation of AdamW notes that the default on CUDA, the `foreach` version, uses about the size of the parameters more peak memory than a simple loop, because it works with lists of tensors instead of single ones. In a small separate test we measured the extra peak on the RTX 3090 for 40 matrices of 4,096 × 1,024 numbers: 4.0 bytes per parameter with `foreach=True`, 0.3 with the simple loop, and nothing measurable with `fused=True`. So a run that fails in the optimizer step can sometimes be repaired with one argument.

An operation *in place* writes its result over its input and saves an array. This is allowed when no later operation needs the old value. If autograd has saved this value, the backward pass notices that it was changed and raises an error.

### Read a snapshot

A **memory snapshot** is a record of all allocations and frees with the line of code that caused them. Three calls make one:

```python
# Record every allocation with its place in the program (runs only with a GPU).
import torch

def record_snapshot(run_a_few_steps, path="snapshot.pickle"):
    torch.cuda.memory._record_memory_history(max_entries=100_000)
    run_a_few_steps()
    torch.cuda.memory._dump_snapshot(path)
    # Switch the recording off again.
    torch.cuda.memory._record_memory_history(enabled=None)
```

The file is opened in a browser at [pytorch.org/memory_viz](https://pytorch.org/memory_viz). It is read on your own computer and not uploaded. The most useful picture shows the live tensors over time, like our Figure 40.1.

What does one look for? A healthy training shows the same hill in each step, on a flat ground of weights and averages. The ground rises once, at the first optimizer step. If the ground rises in *every* step, there is a leak. If the hill is high and narrow, look at the single tensors at its top: often it is one large thing such as the logits. If the hill is made of many equal layers, these are the saved activations of the blocks, and checkpointing will help. If the total of the live tensors is far below the limit when the error occurs, the problem is fragmentation, and the second picture, the state of the segments, shows the holes.

### Find a leak

Python frees a tensor when no variable refers to it any more. A leak is a forgotten reference. The classical one is a list for logging. A loss tensor is only one number, but it carries the whole graph of its computation, with all saved activations. The program measures five habits.

```python
# A classical leak: a list of losses that keeps every graph alive.
import gc
import torch
import torch.nn as nn

def alive_after(steps, remember):
    net = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 1))
    opt = torch.optim.SGD(net.parameters(), lr=0.01)
    memory, history = LiveMemory(), []
    sizes = []
    with memory:
        for _ in range(steps):
            loss = net(torch.randn(128, 64)).square().mean()
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            remember(history, loss, net)
            del loss
            gc.collect()
            sizes.append(memory.live)
    return sizes

habits = {
    "nothing kept": lambda h, loss, net: None,
    "h.append(loss.item())": lambda h, loss, net: h.append(loss.item()),
    "h.append(loss) after backward": lambda h, loss, net: h.append(loss),
    "h.append(validation loss)": lambda h, loss, net: h.append(
        net(torch.randn(128, 64)).square().mean()),
    "the same under no_grad": lambda h, loss, net: h.append(
        torch.no_grad()(lambda: net(torch.randn(128, 64)).square().mean())()),
}
for name, remember in habits.items():
    print(f"{name:32s} live bytes after steps 1 to 4: {alive_after(4, remember)}")
```

| What the loop remembers in each step | Live bytes after steps 1, 2, 3 |
|---|---|
| nothing | 0, 0, 0 |
| `loss.item()`, a Python number | 0, 0, 0 |
| `loss`, after its backward pass | 4, 8, 12 |
| a validation loss without a backward pass | 164,356; 328,712; 493,068 |
| the same under `torch.no_grad()` | 4, 8, 12 |

The third line is a small surprise for many people. After `backward()` the saved activations are already freed, so keeping this loss costs only a few bytes on the device, plus the skeleton of the graph on the host. The fourth line is the real leak. A graph that never had a backward pass keeps everything. So the usual advice, `loss.item()` or `loss.detach()` for logs and `torch.no_grad()` for evaluation, is right, and the evaluation is the more dangerous place.

Other forgotten references are hidden states of a recurrent network that are carried from batch to batch without `detach()`, exceptions in a notebook that keep the local variables of the failed function alive, and hooks that store outputs in a dictionary.

### Evaluation, saving and loading

**Evaluation.** Without gradients, only the present layer needs memory, so much larger batches fit. But collecting all logits of a long test set in a list needs $sbV$ numbers per batch for ever. Compute the metric per batch and keep the sums.

**Saving.** A checkpoint file contains the weights and the optimizer states. For the mixed recipe these are 14 of the 16 bytes per parameter, or 12 if the BF16 copy is left out because it can be made from the master. Gathering the whole model on one process needs that much host memory at one place. Large runs therefore write one part per process (Chapter 43). Copying the state on the GPU before writing, so that training can continue, doubles the states for a moment.

**Loading.** A simple script creates the model, reads the file into memory, and copies. For a moment the weights exist twice in the memory of the host, or twice on the GPU if the file is read directly onto it. A remedy is to create the model without memory (on PyTorch's `meta` device), to map the file instead of reading it (`mmap=True` in `torch.load`), and to assign the arrays (`assign=True` in `load_state_dict`). A frequent surprise is that a run which trained for days fails at its restart with an out-of-memory error. In the first start, Adam's averages did not exist during the first forward pass. After loading they exist from the beginning, and the loaded file may still be alive.

**Inference.** Seven billion BF16 weights take exactly 14 billion bytes, about 13.04 GiB. Inference also needs temporary arrays and, for generation, a cache of keys and values. Let $L$ be the number of layers, $h_{\mathrm{kv}}$ here the number of key/value heads per layer, $d$ the numbers per head, and $S$ the sum of the stored tokens over all requests. The cache contains $2Lh_{\mathrm{kv}}dS$ numbers, where the 2 counts keys and values. For one request with 8,192 tokens, 32 layers, 8 heads and 128 numbers per head, BF16 gives 2 · 32 · 8 · 128 · 8,192 · 2 = 1,073,741,824 bytes. That is exactly 1 GiB (Chapter 44 continues here).

## Preview: sharding model states

If the states do not fit into one GPU, they must be spread over several. Let $N_d$ GPUs train copies of the same model on different data. In plain data parallelism each GPU keeps all 16 bytes per parameter, so more GPUs do not help at all.

The copies are identical, and this is what ZeRO uses. **Stage 1** gives each GPU only its share of the 12 bytes of optimizer states. Each GPU then needs $4+12/N_d$ bytes per parameter. **Stage 2** also divides the gradients: $2+14/N_d$. **Stage 3**, which PyTorch calls FSDP, also divides the weights: $16/N_d$, plus the weights of the layers that are being computed, which are fetched for a moment.

With 8 GPUs these are 5.5, 3.75 and 2 bytes. A 7B model needs 112, 38.5, 26 and 14 GB per GPU.

Stage 3 divides the storage, but each GPU still computes whole layers. **Tensor parallelism** divides the computation of each layer, and so both the parameters and the activations. Chapter 41 derives the communication that each stage costs, and Chapter 42 the other ways to divide a model.

## Long sequences and reinforcement learning, from the memory side

**Long sequences.** With fused attention all activations grow linearly with the length $s$. Checkpointing leaves the inputs of the blocks, $2sbhL$ bytes in BF16. For $h=4096$, $L=32$ and one million tokens these are 262 GB. So even perfect checkpointing does not fit a million tokens into one GPU. One must then divide the sequence over GPUs (Chapter 42), move the inputs of the blocks to the host, or cut the computation along the sequence. For a decoder the last way is possible without changing the gradient, because later tokens depend on earlier ones only through keys and values. [StreamBP](https://arxiv.org/abs/2506.03077) (Luo et al., 2025) splits the chain rule along the sequence in this way; the authors report sequences 2.8 to 5.5 times longer than with checkpointing. Cutting the *gradient* at some point of the sequence, as truncated backpropagation does for recurrent networks (Chapter 15), saves even more, but it changes the gradient.

**Reinforcement learning of language models** (Chapter 35) has several phases with different memory. While answers are generated, one needs weights and a cache of keys and values, and no activations. While the model is updated, one needs activations and optimizer states, and no cache. If both phases share a GPU, the engine for generation must give back its cache before the update, or the states of the optimizer are moved to the host while answers are generated. A reference model and a reward model need their weights, but no gradients.

Count the operations with the rule from above. For $N$ parameters per model, generating or scoring a token costs $2N$, and an update pass costs $6N$. If the policy generates (2N), the reference and the reward model score ($2N$ each), and the policy makes one update pass ($6N$), the sum is $12N$ per token. Half of it needs no saved activations.

The lengths of the answers vary strongly, so the shapes change in every batch, and fragmentation is common. Limiting the number of *tokens* per microbatch, instead of the number of sequences, keeps the peak constant.

Precision has a special meaning here. The generator usually works with a BF16 copy of the weights, while the optimizer changes the FP32 master weights by tiny steps. We come back to this in the section on FP8 and FP4 training, because in 2026 it became an active subject.

## Plan a run and repair an out-of-memory error

### A plan on paper

A plan needs seven steps and a page of paper. *First*, count the parameters. For a modern block with width $h$, key/value width $h_{\mathrm{kv}}$ and MLP width $f$ they are $2h^2+2hh_{\mathrm{kv}}+3hf$ per layer, plus $2Vh$ for embedding and output layer. *Second*, multiply by the bytes per parameter of the recipe. *Third*, calculate the activations of one block for one microbatch. *Fourth*, multiply by the number of layers, or use $L$ inputs and one inside if you checkpoint. *Fifth*, add the logits. *Sixth*, add about one GB for the context and libraries, and working space for the optimizer. *Seventh*, compare with 90% of the memory of the device, since something is always lost.

The program does this for a model with the shape of an 8B decoder and one sequence of 8,192 tokens.

```python
# A memory plan on paper for a decoder model on one device.
def plan(layers, h, h_kv, f, heads, vocab, s, b, *, weight=2, grad=2, optimizer=12,
         activation=2, checkpoint=False, logits=2, context=1.0):
    """Sizes in GB (10^9 bytes). weight, grad, optimizer: bytes per parameter."""
    per_layer = h * h + 2 * h * h_kv + h * h + 3 * h * f
    parameters = layers * per_layer + 2 * vocab * h
    n = s * b
    # The saved arrays of one modern block, derived in the section on theory.
    inside = n * (activation * (7 * h + 2 * h_kv + 4 * f) + 4 * (2 + heads))
    border = n * h * activation
    if checkpoint:
        saved = layers * border + inside
    else:
        saved = layers * inside
    parts = {
        "weights": parameters * weight,
        "gradients": parameters * grad,
        "optimizer": parameters * optimizer,
        "saved arrays": saved,
        # The logits, and one more copy for the gradient of the loss.
        "logits": 2 * n * vocab * logits,
        "context, libraries": context * 1e9,
    }
    parts = {k: v / 1e9 for k, v in parts.items()}
    return parameters, parts

shape = dict(layers=32, h=4096, h_kv=1024, f=14336, heads=32, vocab=128_256)
versions = {
    "plain": {},
    "checkpoint": dict(checkpoint=True),
    "+ 8-bit Adam": dict(checkpoint=True, optimizer=6),
    "BF16 only, 8-bit Adam": dict(checkpoint=True, optimizer=2),
    "SGD, no master": dict(checkpoint=True, optimizer=0),
}
for name, setting in versions.items():
    P, parts = plan(**shape, s=8192, b=1, **setting)
    listed = ", ".join(f"{k} {v:.1f}" for k, v in parts.items())
    print(f"{name:22s} {sum(parts.values()):6.1f} GB = {listed}")
print(f"parameters: {P / 1e9:.2f} billion")
```

| Recipe | Weights | Gradients | Optimizer | Activations | Logits | Total, GB |
|---|---|---|---|---|---|---|
| Mixed, Adam | 16.1 | 16.1 | 96.4 | 46.2 | 4.2 | 179.9 |
| and checkpoint each block | 16.1 | 16.1 | 96.4 | 3.6 | 4.2 | 137.3 |
| and 8-bit Adam | 16.1 | 16.1 | 48.2 | 3.6 | 4.2 | 89.1 |
| BF16 weights without master, 8-bit Adam | 16.1 | 16.1 | 16.1 | 3.6 | 4.2 | 57.0 |
| SGD without master | 16.1 | 16.1 | 0 | 3.6 | 4.2 | 40.9 |

The table is the conversation that an interviewer wants to have. After checkpointing, the optimizer is by far the largest entry. No further trick for the activations is worth the effort. The step from 89 to 57 GB removes the master weights, and with nearest rounding this can stop the learning. If the quality must not change at all, the honest answer for an 80 GB device is to use two GPUs or to move the optimizer states to the host.

The plan is a sum of parts and so an upper estimate for one moment, as we saw. The gradients and the activations, for example, do not reach their maxima together.

### Let the program make the plan

A plan can also be made by running the program without data. PyTorch's `FakeTensorMode` creates tensors that have a shape and no content. Together with our `LiveMemory` class it counts the peak of a model that does not fit on the machine. The next program does this for 32 of our blocks with the width of an 8B model.

```python
# The peak of a large model without its memory: tensors with a shape and no content.
from torch._subclasses.fake_tensor import FakeTensorMode

h, f, layers, tokens = 4096, 14336, 32, 8192
with FakeTensorMode():
    large = nn.ModuleList(Block(h, 32, f) for _ in range(layers)).to(torch.bfloat16)
    data = torch.empty(1, tokens, h, dtype=torch.bfloat16)
    for name in ("keep everything", "every block"):
        large.zero_grad(set_to_none=True)
        memory = LiveMemory()
        with memory:
            y = run(large, data, *cases[name])
            after_forward = memory.live
            y.float().square().mean().backward()
        print(f"{name:16s} after forward {after_forward / 1e9:5.1f} GB, "
              f"peak {memory.peak / 1e9:5.1f} GB")
P = sum(p.numel() for p in large.parameters())
print(f"{P / 1e9:.2f} billion weights, gradients in BF16 {2 * P / 1e9:.1f} GB")
```

It needs about two seconds on a CPU and prints 60.1 GB after the forward pass without checkpointing. With one checkpoint per block these are 2.1 GB, and the peak of 17.6 GB lies at the end of the backward pass, where 15.6 GB of gradients are live. Compare the first number with a count by hand. In this block the keys and values have the full width $h$, so with 2 bytes everywhere one expects 32 · 8,192 · 2 · (10 · 4,096 + 4 · 14,336) bytes = 51.5 GB. The program finds 8.6 GB more. The reason is inside the RMS normalization of PyTorch 2.8: for a BF16 input it calculates in FP32 and keeps two FP32 arrays per norm. This is a typical result of such a comparison. The formula was right about the mathematics and wrong about the library, and only the count could show it.

Research on such estimators ([Yousefzadeh-Asl-Miandoab et al., 2026](https://arxiv.org/abs/2602.17817)) reports that analytical formulas transfer badly to new architectures and that none of the approaches is reliable everywhere. So treat a plan as a plan.

### An out-of-memory error, step by step

*Read the message.* It gives the size of the failed request, the allocated and the reserved memory. A request of many gigabytes points to one large array, such as logits or an unfused attention table. A request of a few megabytes only means that the memory was already full, and the failing line is innocent.

*Look at the difference between reserved and allocated.* If it is large, suspect fragmentation. If it is small, the tensors really need the space.

*Ask when it happens.* In the first forward pass: the plan is wrong. In the first optimizer step: the averages were forgotten. In the second step: the averages now exist during the forward pass. After hours, at a random step: a long batch, a skewed router, or fragmentation. After hours, with a slowly rising ground: a leak. At the evaluation or at a restart: see the section above.

*Reproduce it in minutes.* Run a few steps with the longest batch that the data can produce. Record a snapshot.

*Change one thing, in the order of its price.* Free of charge are: `no_grad` in the evaluation, `set_to_none`, `.item()` in logs, fused attention, a chunked loss, padding to a few lengths. Next come changes that cost time: a smaller microbatch with accumulation, checkpointing. Then changes that touch the numerics: 8-bit states, FP8. Then changes that need more hardware or change the method: sharding, offloading, LoRA.

*Check that the result is still right.* Compare the gradient of one small batch before and after the change, and the loss of a short run.

### Practice

**Question.** A run needs 21 GB at the peak on a GPU with 24 GB and fails after 40 minutes. Allocated at the failure: 17 GB, reserved: 22.8 GB, request: 1.1 GB. What do you do?

*Answer.* 5.8 GB are reserved and unused, but in pieces below 1.1 GB. This is fragmentation. Group the sequences into a few lengths, run the longest batch first, or set `PYTORCH_ALLOC_CONF=expandable_segments:True`. A smaller batch would also help, but it would hide the cause.

**Question.** The same model trains with batch size 8 and fails with 9. The plan says that 12 should fit. Where do you look?

*Answer.* The part that depends on the batch is larger than planned. Measure the live memory after the forward pass for the batch sizes 1, 2 and 4. The slope is the memory per example, the intercept is the rest. Compare the slope with the formula. A slope that is twice as large often means FP32 activations, a missing fused kernel, or logits for all positions.

## Numerics of low-precision training

The sections above state the recipes. An expert is expected to explain why they work and when they fail. Four questions are behind them. How wrong is a matrix product with few bits, and why does its accumulator matter? What decides the error of a block-scaled format? When is random rounding better than exact rounding? How does the loss scale behave over time? Then we train a small network with all formats, and look at what the large experiments of the years 2024 to 2026 reported. The programs at the end of the next section imitate each format on the CPU. They test the arithmetic, and not a GPU's implementation of it.

### The error of a low-precision inner product

Each entry of a matrix product is a sum of products, $\sum_{i=1}^Ka_ib_i$. The number $K$ of terms is the width of the model, or in the backward pass the number of tokens. It is in the thousands.

One addition in floating point gives the exact result with a small relative error,

```math
\mathrm{fl}(a+b)=(a+b)(1+\delta),\qquad|\delta|\le u,
```

where $u$ is the **unit roundoff** of the format, $2^{-24}$ for FP32 with rounding to nearest. Now add $K$ products one after another. The first product passes through all following additions. Its error factor is a product of up to $K$ factors $(1+\delta)$. Such a product lies within $1\pm\gamma_K$ (Higham, 2002, Chapter 3), and so

```math
|\hat s-s|\le\gamma_K\sum_{i=1}^K|a_ib_i|,\qquad\gamma_K=\frac{Ku}{1-Ku}.
```

The bound grows in proportion to $K$. It describes the worst case, in which all errors point in the same direction. If the errors are independent and have the mean zero, they partly cancel, as the steps of a random walk do. The typical error is then of the order $\sqrt Ku$ ([Higham and Mary, 2019](https://doi.org/10.1137/18M1226312) make this precise). For $K=4096$ this is 64 times smaller than the bound.

The order of the additions matters too. If one adds blocks of $B$ terms and then the $K/B$ results, each product passes through at most $B+K/B$ additions. This is smallest for $B=\sqrt K$. Hardware does something similar, since a matrix unit adds a small group of products at once.

Both estimates assume rounding to nearest and an accumulator of known precision. FP8 matrix units can break both assumptions. The [report on DeepSeek-V3](https://arxiv.org/abs/2412.19437) observed that the FP8 products on their H800 GPUs are accumulated with only about 14 bits. In tests with random matrices and $K=4096$ the largest relative error was nearly 2%. If the surplus digits are cut off instead of rounded, there is a second problem: cutting always moves toward zero. The errors no longer cancel. Each addition makes the sum a little too small, and the loss grows in proportion to $K$.

The remedy is called *promotion*. After $N_C=128$ products the partial sum is moved from the matrix unit to an ordinary FP32 register and added there. So no chain in the short accumulator is longer than 128, and the sum of the 32 partial results in FP32 adds almost no error. The scales of the blocks are multiplied in at the same place. The additional instructions cost time. The report overlaps them with the next matrix operation, by letting two groups of threads take turns.

Our laboratory imitates this mechanism. Products of E4M3 numbers are taken in groups of 32, shifted to a common exponent and cut to 14 bits, and the running sum is cut to 14 bits too. The error is measured as the largest error divided by the largest result.

| Length $K$ | 14-bit accumulator | with FP32 after every 128 products | FP32 accumulator |
|---|---|---|---|
| 512 | 4.1e-4 | about 1e-4 | below 2e-7 |
| 4,096 | 3.3e-3 | about 1e-4 | below 2e-7 |
| 16,384 | 1.2e-2 | about 1e-4 | below 2e-7 |

The first column grows roughly in proportion to $K$, and the average signed error is negative, as cutting predicts. The second column does not grow. The cutting and the grouping are our assumptions about the hardware. So the program shows the mechanism and its growth, and it does not reproduce the 2% of the report, which is another statistic.

The inner precision is not part of the MX standard, which leaves it to the implementation. A preprint of December 2026, [Kim et al.](https://arxiv.org/abs/2612.26952), imitated the accumulators of two GPU generations exactly and found that they alone explain why the same quantized model gives different results on Hopper and Blackwell.

### Block-scaled formats and the error they control

A block-scaled format stores $n$ small numbers $q_i$ and one scale $s$, and represents $x_i\approx sq_i$. Two quantities decide the error.

The first is the relative precision of the element. Rounding to nearest with $m$ fraction bits has a relative error of at most $2^{-(m+1)}$ for normal numbers. This is 6.25% for E4M3 with $m=3$, and 25% for E2M1 with $m=1$.

The second is the **crest factor** of the block, the ratio of its largest absolute value to its typical size (the root mean square). The scale puts the largest value near the top of the range. A value that is 16 times smaller lies four powers of two lower. E4M3 still has numbers there. In E2M1 the positive numbers are only 0.5, 1, 1.5, 2, 3, 4 and 6. Everything below 0.25 is rounded to zero, and 0.25 is 1/24 of the top. So in FP4 every value below 1/24 of the largest value of its block is lost.

Data with rare, very large values have large crest factors. A smaller block contains fewer values and is less likely to contain an outlier. This is why the block size matters most for such data.

**The scale has a format, too.** In the MX formats it is a power of two. The first version of the standard took the exponent $\lfloor\log_2\max|x|\rfloor-e_{\max}$, where $\lfloor\cdot\rfloor$ means rounding down and $e_{\max}$ is the exponent of the largest number of the element format, 2 for E2M1 and 8 for E4M3. After division by this scale the largest value lies between $2^{e_{\max}}$ and $2^{e_{\max}+1}$. For E4M3 this is the interval from 256 to 512, but the format ends at 448. So some largest values are cut.

[Mishra et al.](https://arxiv.org/abs/2506.08027) (2025) round the scale up instead, $\lceil\log_2(\max|x|/x_{\max})\rceil$, where $x_{\max}$ is the largest number, 448 or 6. Nothing is cut, but sometimes only half of the range is used. In their pretraining experiments the original rule caused problems for some combinations of formats, and with rounding up MXFP8 matched BF16.

Version 1.1 of the standard, of October 2026, has taken up the point. It allows an optional correction that raises the exponent by one, and gives as an example the case in which the largest value, rounded to the precision of the element, would leave the range. The details are left to the implementation.

NVFP4 uses blocks of 16 and a scale in E4M3. With three fraction bits the scale hits the desired value within about 6%. Because E4M3 itself has a small range, a second scale in FP32 for the whole tensor brings the block scales into it.

How much does all this matter? The laboratory quantizes 65,536 random numbers, once from a normal distribution and once from a Student distribution with three degrees of freedom, which has many outliers. The result is given as a signal-to-noise ratio in decibels (dB): 10 dB more mean ten times less squared error.

| Format | Normal data | Data with outliers |
|---|---|---|
| FP8 E4M3, one scale per tensor | 31.5 | 31.5 |
| MXFP8, 32, rounded up | 31.5 | 31.5 |
| MXFP4, 32, rounded down (version 1.0) | 18.8 | 17.0 |
| MXFP4, 32, rounded up | 18.7 | 16.4 |
| NVFP4, 16 | 20.4 | 20.8 |
| FP4 with blocks of 128 | 18.0 | 13.7 |

Three things can be read off. The step from FP8 to FP4 costs more than 10 dB. Within FP4, the block size matters much more for data with outliers. And the two rounding rules for the scale are nearly equal in this *average* measure. They differ for the most important number: the largest element of each block has a mean relative error of 0.121 with rounding down and 0.098 with rounding up (0.113 and 0.089 for data with outliers). In a gradient, the few large entries carry much of the update.

The first two lines are equal, although one has a scale for the whole tensor. E4M3 covers about 18 powers of two, more than these artificial data need. Real activations can have single channels that are a thousand times larger than the others. There one scale per tensor fails, as Q5 below shows with numbers.

### Stochastic rounding and the random Hadamard transform

Rounding to nearest makes the smallest error for each single number. But it always decides in the same way. The value 2.3 in FP4 becomes 2, a thousand times out of a thousand. If a thousand such values are added, the sum is 300 too small.

**Stochastic rounding** decides at random. Let $x$ lie between the neighbours $\ell$ and $h$ of the format. It becomes $h$ with the probability $(x-\ell)/(h-\ell)$ and $\ell$ otherwise. For 2.3 between 2 and 3, the result is 3 in 30% of the cases. The mean is

```math
\ell+(h-\ell)\cdot\frac{x-\ell}{h-\ell}=x,
```

so the rounding is **unbiased**: right on average. The price is a variance. The error is $h-x$ with the probability $(x-\ell)/(h-\ell)$ and $\ell-x$ with the remaining probability. The mean of its square is

```math
\frac{(x-\ell)(h-x)^2+(h-x)(x-\ell)^2}{h-\ell}=(x-\ell)(h-x)\le\frac{(h-\ell)^2}{4}.
```

For the equality, take out the common factor $(x-\ell)(h-x)$; then $(h-x)+(x-\ell)$ cancels the denominator. For 2.3 this gives 0.3 · 0.7 = 0.21. Rounding to nearest has the squared error 0.09. So for a *single* number stochastic rounding is worse. The laboratory rounds 2.3 two hundred thousand times and finds the mean 2.3016 and the variance 0.2106.

When is it worth it? If the errors of many roundings are added. A systematic error grows in proportion to the number of terms, a random one only with its square root. Errors of gradients are added into the weights over many steps. Errors of a forward activation enter one computation. This is the usual argument for random rounding of gradients and exact rounding of activations and weights. The [NVFP4 report](https://arxiv.org/abs/2509.25149) found this at 12 billion parameters.

Now consider an outlier. In a block with one large value, the scale is large, and so is the distance between neighbours. Then *every* number in the block gets a large variance.

The **random Hadamard transform** spreads the outlier before rounding. A Hadamard matrix has only entries 1 and −1, and its rows are orthogonal. The smallest one, divided by $\sqrt2$ so that lengths do not change, is

```math
H=\frac1{\sqrt2}\begin{pmatrix}1&1\cr1&-1\end{pmatrix}.
```

Apply it to the block (8, 0): the result is (5.66, 5.66). The largest value has fallen from 8 to 5.66, and the information is still there. For a block of 16 numbers with one outlier of size 8, all entries become 8/4 = 2 in absolute value.

Why does the product stay right? For a product $ab^\top$ one transforms both factors with the same matrix. Since $HH^\top$ is the identity, $(aH)(bH)^\top=aHH^\top b^\top=ab^\top$. The transform cancels in the exact product, but the rounding between the two happens to more harmless numbers. Before the transform one flips the sign of randomly chosen positions, so that no fixed pattern of the data can fit the matrix by accident.

In the laboratory, blocks of 32 values with outliers have a mean crest factor of 3.17 before and 2.27 after the transform. Normal data have 2.37. For inner products of randomly rounded FP4 numbers with one outlier of 20 times the usual size, the mean is right in both cases, and the transform lowers the variance from 24.3 to 18.5. This gain is modest. [Tseng et al.](https://arxiv.org/abs/2502.20586) (2025) prove a bound for the variance and use the transform for MXFP4 training. NVIDIA saw a benefit only for the product that computes the gradient of the weights, and uses it only there.

**One weight, two versions.** The forward pass uses $W$ with blocks along its input side. The backward pass uses $W^\top$, whose blocks run along the other side. After rounding these are two different matrices. So the backward pass differentiates another function than the one that was computed. If the blocks of $W$ are squares of 16 × 16 numbers with one scale, both passes use the same rounded weights. This is why NVFP4 training uses two-dimensional blocks for weights, and DeepSeek-V3 uses squares of 128 × 128.

### Dynamic loss scaling as a control loop

The rule "halve after an overflow, double after $N$ good steps" is a simple control system. We can calculate how it behaves.

Let the largest gradient have the constant size $g>0$, and let a step be good if $Sg\le M$ with $M=65{,}504$. Let $S^\ast$ be the largest power of two that is good. After some time the scale is $S^\ast$. The system makes $N$ good steps and doubles. At $2S^\ast$ the next step overflows and is skipped, and the scale returns to $S^\ast$. So one of $N+1$ attempts is lost. For $N=2000$ this is 0.05%.

**Practice.** Set $g=1/4$ and $N=3$. The scale $2^{17}$ gives $Sg=32{,}768$, which is good. Doubling it gives 65,536, which is above the limit. The attempted scales repeat $2^{17},2^{17},2^{17},2^{18}$, and one attempt in four is skipped. If one counts successful optimizer steps instead of attempts, the ratio is one to three. Say which one you mean.

In real training the gradients vary. The laboratory adds random variation and finds a slightly lower rate, 0.044% instead of 0.050%, for $N=2000$. After an unusually large gradient the scale stays low for a while, and then there are fewer overflows.

A rate far above $1/(N+1)$ has another cause, and the counter does not tell which. The gradients may be growing. An intermediate result may overflow although the final gradient is small. Or the forward pass already contains an infinity, which no scale can change. So log the scale, the first tensor that is not finite, and the size of the unscaled gradients around each skipped step.

### An experiment: one network, seven recipes

Now we train the same network with several formats. It is a small one, on purpose, so that every reader can repeat it on a CPU: two hidden layers of 128 units, 1,200 images of handwritten digits for training and 597 for testing, 600 steps of Adam with a batch of 64. All three matrix products of the first two layers get rounded factors, the forward product and the two backward ones. The output layer stays in FP32. We use 12 random starts. For each recipe the starts and the batches are the same, so we can compare the test losses pairwise.

```python
# One small network, many number formats, 12 seeds at once.
import torch
from sklearn.datasets import load_digits

torch.manual_seed(0)
digits = load_digits()
X = torch.tensor(digits.data / 16.0 - 0.3, dtype=torch.float32)
Y = torch.tensor(digits.target)
order = torch.randperm(len(X))
train_set, test_set = order[:1200], order[1200:]
SEEDS = 12

def round_small(x, p, emin, top, stochastic):
    """Round to a format with p bits of precision; values above top become top."""
    exponent = torch.floor(torch.log2(x.abs().clamp(min=1e-38))).clamp(min=emin)
    step = 2.0 ** (exponent - p + 1)
    if stochastic:
        y = torch.floor(x / step + torch.rand_like(x)) * step
    else:
        y = torch.round(x / step) * step
    return y.clamp(-top, top)

def blocks_of(x, block, p, emin, top, stochastic):
    """One scale per block of the last dimension, chosen so that nothing overflows."""
    b = x.reshape(*x.shape[:-1], -1, block)
    scale = (b.abs().amax(-1, keepdim=True) / top).clamp(min=1e-30)
    return (round_small(b / scale, p, emin, top, stochastic) * scale).reshape(x.shape)

def to_bf16(x, stochastic=False):
    return round_small(x, 8, -126, 3.38e38, stochastic) if stochastic \
        else x.bfloat16().float()

QUANTIZERS = {
    "FP32": lambda x, s: x,
    "BF16": lambda x, s: to_bf16(x),
    "FP8": lambda x, s: blocks_of(x, 32, 4, -6, 448.0, s),
    "FP4": lambda x, s: blocks_of(x, 16, 2, 0, 6.0, s),
}

class Product(torch.autograd.Function):
    """y = x W with rounded factors in all three matrix products."""

    @staticmethod
    def forward(ctx, x, w, kind, stochastic):
        q = QUANTIZERS[kind]
        qx = q(x, False)
        # The blocks of a weight matrix run along its input dimension.
        qw = q(w.transpose(1, 2), False).transpose(1, 2)
        ctx.save_for_backward(qx, qw)
        ctx.kind, ctx.stochastic = kind, stochastic
        return qx @ qw

    @staticmethod
    def backward(ctx, g):
        qx, qw = ctx.saved_tensors
        quantize = QUANTIZERS[ctx.kind]
        qg = quantize(g, ctx.stochastic)
        return qg @ qw.transpose(1, 2), qx.transpose(1, 2) @ qg, None, None

def network(ws, x, kind, stochastic):
    h = torch.relu(Product.apply(x, ws[0], kind, stochastic))
    h = torch.relu(Product.apply(h, ws[1], kind, stochastic))
    # The output layer stays in high precision, as all published recipes do.
    return h @ ws[2]

def start_weights():
    generator = torch.Generator().manual_seed(1)
    sizes = ((64, 128), (128, 128), (128, 10))
    return [torch.randn(SEEDS, a, b, generator=generator) * (2 / a) ** 0.5
            for a, b in sizes]

def losses(ws, x, y, kind, stochastic=False):
    logits = network(ws, x, kind, stochastic)
    flat = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), y.flatten(), reduction="none")
    return flat.view(y.shape).mean(1), (logits.argmax(-1) == y).float().mean(1)

def fit(ws, kind="FP32", stochastic=False, store="FP32", steps=600, lr=1e-3):
    """Adam with FP32 averages. store: how the weights are kept between steps."""
    generator = torch.Generator().manual_seed(2)
    ws = [w.clone() for w in ws]
    m = [torch.zeros_like(w) for w in ws]
    v = [torch.zeros_like(w) for w in ws]
    keep = {"FP32": lambda w: w, "BF16": to_bf16,
            "BF16 stochastic": lambda w: to_bf16(w, True)}[store]
    ws = [keep(w) for w in ws]
    for t in range(1, steps + 1):
        pick = torch.randint(0, 1200, (SEEDS, 64), generator=generator)
        index = train_set[pick]
        live = [w.requires_grad_() for w in ws]
        loss, _ = losses(live, X[index], Y[index], kind, stochastic)
        grads = torch.autograd.grad(loss.sum(), live)
        with torch.no_grad():
            for i, g in enumerate(grads):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                move = m[i] / (1 - 0.9**t) / ((v[i] / (1 - 0.999**t)).sqrt() + 1e-8)
                ws[i] = keep(ws[i].detach() - lr * move)
    return ws

@torch.no_grad()
def evaluate(ws, kind):
    x, y = X[test_set].expand(SEEDS, -1, -1), Y[test_set].expand(SEEDS, -1)
    return losses(ws, x, y, kind)

recipes = {
    "FP32": {},
    "BF16, FP32 master": dict(kind="BF16"),
    "BF16, no master": dict(kind="BF16", store="BF16"),
    "BF16, no master, stochastic": dict(kind="BF16", store="BF16 stochastic"),
    "FP8 blocks of 32, FP32 master": dict(kind="FP8"),
    "FP4 blocks of 16, nearest": dict(kind="FP4"),
    "FP4 blocks of 16, stochastic gradients": dict(kind="FP4", stochastic=True),
}

def compare(start, **setting):
    print(f"{'recipe':40s} test loss   difference to FP32   accuracy")
    reference = None
    for name, recipe in recipes.items():
        torch.manual_seed(3)
        ws = fit(start, **recipe, **setting)
        loss, accuracy = evaluate(ws, recipe.get("kind", "FP32"))
        reference = loss if reference is None else reference
        d = loss - reference
        print(f"{name:40s} {loss.mean():.4f}    {d.mean():+.4f} "
              f"+- {d.std() / SEEDS**0.5:.4f}   {100 * accuracy.mean():.1f} %")

print("from random weights, learning rate 1e-3")
compare(start_weights(), steps=600, lr=1e-3)
```

| Recipe, learning rate 0.001 | Test loss | Difference to FP32 | Accuracy |
|---|---|---|---|
| FP32 | 0.0778 | | 97.9% |
| BF16 products, FP32 master weights | 0.0777 | −0.0000 ± 0.0001 | 97.8% |
| BF16, no master, nearest | 0.0922 | +0.0144 ± 0.0008 | 97.5% |
| BF16, no master, stochastic | 0.0777 | −0.0001 ± 0.0002 | 97.8% |
| FP8 in blocks of 32 | 0.0787 | +0.0009 ± 0.0004 | 97.9% |
| FP4 in blocks of 16, nearest | 0.0868 | +0.0090 ± 0.0010 | 97.5% |
| FP4 in blocks of 16, stochastic gradients | 0.0876 | +0.0098 ± 0.0011 | 97.6% |

The number after ± is the standard error over the 12 starts. It does not include the choice of the test images.

The usual story says that BF16 without master weights does not work. Here it works almost: the accuracy falls by 0.4 points. The updates of size 0.001 are large compared with the spacing at typical weights, so most of them arrive. The second program repeats the comparison in the situation of fine-tuning. The network is already half trained, and the learning rate is fifty times smaller.

```python
# The same comparison for fine-tuning: a trained network, small steps.
half_trained = fit(start_weights(), steps=60, lr=1e-3)
loss, accuracy = evaluate(half_trained, "FP32")
print(f"start of the fine-tuning: loss {loss.mean():.4f}, "
      f"accuracy {100 * accuracy.mean():.1f} %, "
      f"median weight {half_trained[1].abs().median():.3f}")
print("fine-tuning, learning rate 2e-5")
compare(half_trained, steps=600, lr=2e-5)
start = [to_bf16(w) for w in half_trained]
moved = fit(half_trained, kind="BF16", store="BF16", steps=600, lr=2e-5)
same = torch.cat([(a == b).flatten() for a, b in zip(start, moved)])
print(f"BF16 without master: {100 * same.float().mean():.1f} % of the weights "
      f"are unchanged after 600 steps")
```

| Recipe, learning rate 0.00002 | Test loss | Difference to FP32 | Accuracy |
|---|---|---|---|
| Before the fine-tuning | 0.3745 | | 91.3% |
| FP32 | 0.2847 | | 93.5% |
| BF16 products, FP32 master weights | 0.2846 | −0.0001 ± 0.0000 | 93.5% |
| BF16, no master, nearest | 0.3694 | +0.0848 ± 0.0028 | 91.5% |
| BF16, no master, stochastic | 0.2847 | +0.0001 ± 0.0001 | 93.5% |
| FP8 in blocks of 32 | 0.2854 | +0.0007 ± 0.0002 | 93.4% |
| FP4 in blocks of 16, nearest | 0.2867 | +0.0020 ± 0.0014 | 93.1% |
| FP4 in blocks of 16, stochastic gradients | 0.2862 | +0.0015 ± 0.0014 | 93.2% |

Now BF16 without a master learns almost nothing. 95.9% of its weights are bit for bit the same after 600 steps. The same format with stochastic rounding reaches the result of FP32, with 2 bytes per weight instead of 4. So the right statement is not "BF16 weights fail". It is: *rounding to nearest fails when the updates are small compared to the spacing at the weight.* This is a question of the learning rate and of the size of the weights, and one can check it before the run.

The other result contradicts what one might expect from the large experiments. Stochastic rounding of the gradients did not help FP4 here. In the first experiment the two FP4 rows are equal within the errors, in the second too. The NVFP4 report itself says that smaller models trained for a shorter time may not need all techniques. Our experiment cannot decide what happens after ten trillion tokens. It is a reminder that "stochastic rounding is necessary" is a result about certain sizes and lengths of training.

What the experiment does not show: the network has no attention and no normalization, the scales of the blocks are exact numbers instead of 8-bit ones, the gradients are blocked along the features and not along the examples, and nothing here was measured about speed.

### FP8 and FP4 training, 2024–2026

The following results are reported by their authors, and we have not repeated them. Many of the works from 2026 are preprints without review.

**FP8 at the trillion-token scale.** [Fishman et al.](https://arxiv.org/abs/2409.12517) (2024) trained with FP8 on up to 2 trillion tokens and met instabilities that shorter runs had not shown. They traced them to SwiGLU, which multiplies two projections of the same input. During long training the weight vectors of the two projections of a unit became aligned. Then both factors are large for the same inputs, and the product grows with the square of the input. Such outliers are bad for a format with one scale per tensor. Their Smooth-SwiGLU rescales inside the function without changing its result. They also stored both of Adam's averages in FP8 and trained a model with 7 billion parameters on par with BF16.

**DeepSeek-V3** (December 2024) trained a mixture-of-experts model with 671 billion parameters with FP8 matrix products. Activations have one scale per 128 values of a token and weights one per square of 128 × 128. The scales are calculated from the present data and not from a history. All factors use E4M3. The partial sums are promoted after 128 products. Master weights and gradients stay in higher precision, Adam's averages in BF16. Embedding, output head, router, normalization and attention stay in their original precision.

**Fully FP8.** [Hernández-Cano et al.](https://arxiv.org/abs/2505.20524) (2025) change the architecture so that it produces fewer outliers, and then use FP8 for all matrix products inside the blocks, including attention.

**MXFP8.** [Mishra et al.](https://arxiv.org/abs/2506.08027) (2025) report pretraining of models with up to 8 billion parameters on up to 15 trillion tokens. With E4M3 for all tensors and scales that are rounded up, the runs match BF16.

**FP4 in the backward pass.** Tseng et al. (2025) train GPT models of up to 6.7 billion parameters with more than half of the training operations in MXFP4, with stochastic rounding and the random Hadamard transform.

**NVFP4.** NVIDIA (2025) trained a hybrid Mamba-Transformer model with 12 billion parameters on 10 trillion tokens. The relative difference of the validation loss to an FP8 baseline stayed below 1% for most of the run and grew to slightly above 1.5% at the end, when the learning rate was reduced. The scores on most downstream tasks were comparable. The recipe has four parts: about 15% of the linear layers, mostly at the end of the network, stay in higher precision; the Hadamard transform of size 16 is applied to the inputs of the weight-gradient product; weights have two-dimensional blocks; gradients are rounded stochastically. With all linear layers in FP4 the training diverged. Switching to BF16 during the final phase reduced the difference in loss.

**Quartet** (Castro et al., [2025](https://arxiv.org/abs/2505.14669)) computes all linear layers in FP4 and chooses its method with a scaling law for low precision.

**What 2026 added.** The recipes became simpler, or more careful about single parts. [Hu, Luschi and Balança](https://arxiv.org/abs/2609.02846) (September) use scales in the unsigned format E5M3, which has a wider range. They leave out the Hadamard transform and the high-precision final blocks, and report lower losses than the recipe of Transformer Engine on a model with 8 billion parameters and 190 billion tokens, in software emulation. [Rahimifar et al.](https://arxiv.org/abs/2607.24953) (July) name the inconsistent scales after transposition as a main cause of instability and use two-dimensional blocks. AMD researchers ([Wang et al.](https://arxiv.org/abs/2610.32229), October) trained a mixture of experts with 20 billion parameters in simulated MXFP4 and came within 0.007 of the BF16 loss. They add a measure against weights that oscillate between two neighbouring FP4 values, and they also report which other ideas did not help. [Mummidi and Kundu](https://arxiv.org/abs/2611.39032) (November) look at the memory traffic around the FP4 products and gain about 10% speed by not writing intermediate results to the main memory.

One result asks whether we measure the right thing. [Lu and Zhang](https://arxiv.org/abs/2611.12832) (November) train small models on artificial biographies that appear a controlled number of times. With NVFP4 the validation loss differs by only 0.5% and 2% in two settings, but the model needs 1.32 and 1.52 times as many repetitions to learn a rare fact as with BF16. If this holds for large models, a nearly equal loss can hide a loss of rare knowledge.

**Small updates in reinforcement learning.** Fine-tuning with rewards uses very small learning rates, and the answers are generated by a copy of the weights in few bits. In 2025, [Qi et al.](https://arxiv.org/abs/2510.26788) argued for going back to FP16, because the rounding errors of BF16 make the generating and the training model differ. In 2026 several groups described the effect of our second experiment in this setting. [Nazemi et al.](https://arxiv.org/abs/2611.13545) call it weight sticking: the FP32 master weights move, but the BF16 copy that generates the answers does not. [Gao and Gao](https://arxiv.org/abs/2610.41073) measured that only 0.4 to 0.5% of the BF16 weights change per step in one model, so that the generating model lags behind by 50 to 150 steps. Both use stochastic rounding for the copy. [Behric](https://arxiv.org/abs/2612.18291) (December) finds that a 4-bit copy never changes with rounding to nearest, and trains with stochastic rounding instead. [Wang and Wang](https://arxiv.org/abs/2611.39082) (November) reuse the *same* random numbers at every copy, so that weights do not jump back and forth without reason.

**Scaling laws and design.** [Kumar et al.](https://arxiv.org/abs/2411.04330) (2024) describe training with fewer bits as training with fewer effective parameters. They also find that quantizing after training hurts more, the more data a model has seen. [Unit scaling](https://arxiv.org/abs/2303.11257) (Blake et al., 2023) designs a network such that weights, activations and gradients have variance one at the start, so that small formats fit without searching for scales. [u-μP](https://arxiv.org/abs/2407.17465) combines this with rules for transferring hyperparameters between model sizes.

The common lesson is that low-precision training is accounting. Which tensors, which block shape, which format of the scale, which rounding, which accumulator, and which layers stay in higher precision? An answer that names only the format misses most of it.

## Memory theory in depth

### Activation memory of a modern decoder block

The count with the number 34 belongs to a block of 2022. We now count a block as it is built today. It has RMS normalization, attention with fewer key/value heads than query heads (grouped-query attention), a fused attention kernel, a gated MLP called SwiGLU, and no dropout.

The symbols are $h$ for the width, $a$ for the number of query heads, $h_{\mathrm{kv}}$ for the total width of the keys (and of the values), $f$ for the inner width of the MLP, and $n=sb$ for the number of tokens in the microbatch. We count numbers, not bytes.

*First normalization.* RMS normalization computes $\rho=1/\sqrt{\text{mean of }x^2}$ for each token and returns $x\rho$, times a learned factor per feature. The backward rule needs the input $x$ and $\rho$: $nh$ and $n$ numbers.

*Projections.* $Q$, $K$ and $V$ are three linear layers with the *same* input, the normalized $x$. It is stored once: $nh$.

*Attention.* The fused kernel keeps $Q$ ($nh$), $K$ and $V$ ($nh_{\mathrm{kv}}$ each), its output ($nh$), and the logarithm of the softmax denominator for each token and query head ($na$).

*Output projection.* Its input is the output of the attention, rearranged so that the heads of one token lie side by side. This is a copy: $nh$.

*Second normalization.* Input, statistics and output again: $nh$, $n$ and $nh$.

*MLP.* SwiGLU computes $\mathrm{SiLU}(xW_g)\odot(xW_u)$ and multiplies by $W_d$. SiLU keeps its input ($nf$). The product keeps both factors, the output of SiLU ($nf$) and $xW_u$ ($nf$). The last linear layer keeps its input, the product ($nf$).

Collecting the terms: the width $h$ occurs in $x$, normalized $x$, $Q$, output, rearranged output, and twice in the second normalization, which is 7 times. So

```math
M_{\mathrm{act/layer}}=n\big(7h+2h_{\mathrm{kv}}+4f\big)+n(2+a),
```

in numbers. The last part is in FP32.

*A model of the 8B class.* With $h=4096$, $h_{\mathrm{kv}}=1024$, $f=14{,}336$ and $a=32$ the first bracket is 28,672 + 2,048 + 57,344 = 88,064 numbers, or 176,128 bytes in BF16. The second is 34 numbers, or 136 bytes. Together 176,264 bytes, 172 KiB per token and layer. The old formula $34h$, without the attention tables, gives 136 KiB. The MLP now needs almost two thirds. One sequence of 8,192 tokens needs 1.44 GB per layer and 46 GB for 32 layers. For this reason such models are trained with a checkpoint per block, or spread over several GPUs.

*Does a program really keep this?* The laboratory builds the block with an attention function that keeps exactly what FlashAttention keeps, and lets autograd report. For a small configuration it finds 1,346,048 numbers. The formula gives 1,214,976. The difference is 131,072, exactly $2nh$. PyTorch's RMS normalization consists of several operations, and the multiplication by the learned factor keeps the normalized values once more, $nh$ for each of the two norms. A fused kernel would compute them again. The attention function is checked against numerical derivatives.

### Optimal checkpointing: the binomial schedule

Earlier we divided the layers into equal segments, and each layer was repeated once. Is this the best that one can do with a given memory? No. If layers may be repeated more than once, a much smaller memory is enough.

We ask the question exactly. A chain has $l$ equal steps, $x_0\to x_1\to\dots\to x_l$. The backward pass needs the states $x_{l-1},\dots,x_0$ in this order. There are $s$ places in memory for states, and one of them holds the start $x_0$. How many forward steps are needed at least? We call this number $F(l,s)$. (The convention is that of Chapter 2, which contains the problem in full, with a table for four steps.)

*A small case.* For $l=3$ and only the place for the start, $s=1$: walk two steps to $x_2$ and reverse step 3. Go back to $x_0$, walk one step to $x_1$, reverse step 2. Then reverse step 1 from $x_0$. These are 2 + 1 + 0 = 3 forward steps. With two places, store $x_1$ on the way to $x_2$: the forward steps are 1 + 1 = 2, and nothing is repeated.

*The recursion.* In general, walk $j$ steps and store the state there. The remaining $l-j$ steps are then reversed with one place less. Afterwards the place is free again, and the first $j$ steps are reversed with all $s$ places. The best $j$ gives

```math
F(l,s)=\min_{1\le j< l}\big[j+F(l-j,s-1)+F(j,s)\big],\qquad F(1,s)=0.
```

*The solution.* Griewank (1992; Griewank and Walther, 2000) solved it in closed form. With $s$ places, a chain can be reversed without evaluating any step more than $r$ times exactly if its length is at most $\beta(s,r)=\binom{s+r}{s}$. The reason is short. Let the longest chain have the length $\beta(s,r)$. After the first walk, the part behind the stored state has one place less but all $r$ repetitions, so it can have the length $\beta(s-1,r)$. The part before it has all places, but each of its steps was already walked once: $\beta(s,r-1)$. So $\beta(s,r)=\beta(s-1,r)+\beta(s,r-1)$. This is the rule of Pascal's triangle, which the binomial numbers satisfy. For $\beta(s,r-1)< l\le\beta(s,r)$ the least number of forward steps is

```math
F(l,s)=r\thinspace l-\binom{s+r}{s+1}.
```

We do not derive this second formula here. The laboratory solves the recursion directly and confirms it for all $l\le60$ and $s\le5$, which is a test and not a proof.

*Numbers.* A chain of 64 steps with 8 places needs 137 forward steps. Storing everything needs 63, so this is 2.17 times as much, and no step is evaluated more than 3 times. With 3 places it needs 258, 4.10 times as much. A chain of 1,000 steps with 10 places needs 3,636, 3.64 times.

*Growth.* For $s=r$ the binomial number grows almost like $4^r$. So about $\log l$ places and $\log l$ repetitions are enough: very long chains with very little memory. If each step may be repeated only once more, $r=2$, we have $\binom{s+2}{2}=(s+2)(s+1)/2\ge l$, which gives about $s\approx\sqrt{2l}$ places.

The algorithm that carries out these schedules is called `revolve`. It is used for simulations with many time steps, whose gradients are computed backwards in time.

*Why Transformers do not need it.* In a chain, all states have the same size and a step has no inside. In a Transformer the inside of a block is ten to twenty times larger than its input, and the number of blocks is below a few hundred. The inputs of all blocks are then a small part of the memory. One more forward pass is acceptable, and three more are not. So the simple rule, one checkpoint per block, is close to the best.

*General networks* are not chains, and their operations have different sizes and prices. Then no closed formula is known. Checkmate (Jain et al., 2019) writes the choice as an optimization problem with yes/no variables, for "keep" and "compute again" at each time, and gives it to a solver. **Selective recomputation** is a simpler version. It resembles the knapsack problem: choose the arrays that free the most memory per repeated operation. The attention tables and the outputs of elementwise functions are chosen first, because they are large and cheap to compute.

### When offloading can be hidden

Moving a saved array to the host costs no time if the copy fits under the computation. Let a layer keep $A$ bytes, let the link carry $B_{\mathrm{link}}$ bytes per second, and let the forward pass of the layer take $t_{\mathrm f}$ seconds. The copy of one layer runs while the next layer is computed. If the copies take longer than the computation, they pile up. So the condition is

```math
\frac{A}{B_{\mathrm{link}}}\le t_{\mathrm f},
```

and in the backward pass the same with the time of a backward layer, which is about twice as long.

*Numbers.* The layer of the 8B class keeps $A=1.44$ GB for 8,192 tokens. Over a link of 64 GB/s this takes 22.6 ms. The layer has 218 million parameters. Its forward pass needs $2\cdot218\times10^6\cdot8192=3.6\times10^{12}$ operations for the matrices, and about $0.55\times10^{12}$ for the attention. At an assumed speed of 400 TFLOP/s this takes 10.3 ms. The copy needs more than twice this time. If everything were offloaded, the forward pass would last as long as the copies, 22.6 ms per layer. In the backward pass, which takes about 20.6 ms per layer, the copies would nearly fit. The step would grow from about 31 to 45 ms per layer.

Offloading *a part* can be hidden, about 10.3/22.6 = 46% of the arrays in this example. And the inputs of the blocks alone, 67 MB, take 1 ms.

*What changes with the size?* For a fixed model, $A$ and the operations of the matrices both grow in proportion to the number of tokens. Their ratio does not depend on the length. Only the attention, which grows with the square, gives the copy a little more time in long sequences. A faster GPU with the same link makes $t_{\mathrm f}$ shorter and offloading harder.

### Laboratory: low-precision numerics and memory

This program contains the checks for the last two sections: the short accumulator, the block-scaled formats, stochastic rounding and the Hadamard transform, the loss scaler, the count of the modern block, the binomial schedule, and the offloading example. Its parts are numbered in the output. It needs no GPU.

```python
# Low-precision numerics and memory theory: CPU emulations and exact counts. No GPU is used.
import math
import numpy as np
import torch
m40_rng = np.random.default_rng(4001)

# 1. Limited-precision accumulation (a model of the FP8 tensor-core behaviour described in the DeepSeek-V3 report):
#    products in groups of 32 are aligned to the group's largest exponent and truncated to p bits, and the running
#    sum is truncated to p bits; optionally the partial sum is promoted to an FP32 accumulator every 128 products.
def m40_trunc(x, p):
    m, e = np.frexp(x); return np.ldexp(np.trunc(m * 2.0 ** p) / 2.0 ** p, e)
def m40_dot_limited(a, b, p=14, promote=None):
    prods = a * b; acc = np.zeros(prods.shape[:-1]); total = np.zeros(prods.shape[:-1], np.float32)
    for g0 in range(0, prods.shape[-1], 32):
        g = prods[..., g0:g0 + 32]
        emax = np.frexp(np.abs(g).max(-1, keepdims=True))[1]
        q = np.trunc(g / 2.0 ** (emax - p)) * 2.0 ** (emax - p)      # keep the top p bits after alignment
        acc = m40_trunc(acc + q.sum(-1), p)
        if promote and (g0 + 32) % promote == 0:
            total = (total + acc.astype(np.float32)).astype(np.float32); acc = np.zeros_like(acc)
    return total.astype(np.float64) + acc
def m40_e4m3(x):
    return torch.tensor(x, dtype=torch.float32).to(torch.float8_e4m3fn).double().numpy()
for m40_K in (512, 4096, 16384):
    m40_A = m40_e4m3(m40_rng.standard_normal((64, m40_K))); m40_B = m40_e4m3(m40_rng.standard_normal((64, m40_K)))
    m40_ref = m40_A @ m40_B.T
    m40_lim = m40_dot_limited(m40_A[:, None, :], m40_B[None, :, :])
    m40_pro = m40_dot_limited(m40_A[:, None, :], m40_B[None, :, :], promote=128)
    m40_f32 = (m40_A.astype(np.float32) @ m40_B.T.astype(np.float32)).astype(np.float64)
    m40_err = lambda C: np.abs(C - m40_ref).max() / np.abs(m40_ref).max()
    print(f"1. K={m40_K:5d}: max error / max |C|: 14-bit accumulation {m40_err(m40_lim):.2e}, "
          f"with FP32 promotion every 128 {m40_err(m40_pro):.2e}, FP32 accumulation {m40_err(m40_f32):.2e}; "
          f"mean signed relative error, 14-bit {np.mean((m40_lim - m40_ref) * np.sign(m40_ref)) / np.abs(m40_ref).mean():+.2e}")

# 2. Block-scaled formats: quantisation SNR on Gaussian and heavy-tailed data.
m40_FP4 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6.0])
def m40_round_grid(x, grid):                                  # round to nearest on a symmetric grid, saturating
    g = np.concatenate([-grid[::-1], grid]); idx = np.abs(x[..., None] - g).argmin(-1); return g[idx]
def m40_quant(x, fmt, block, scale="ceil"):
    xb = x.reshape(-1, block); amax = np.abs(xb).max(1, keepdims=True) + 1e-30
    elem_max = 448.0 if fmt == "e4m3" else 6.0
    if scale == "e4m3":                                        # NVFP4: per-block scale in E4M3, per-tensor FP32 scale
        t = np.abs(x).max() / (448.0 * 6.0)
        s = m40_e4m3(amax / elem_max / t) * t
    else:                                                      # E8M0 power-of-two scale, rounded up (ceil) or down (floor)
        emax_elem = 8 if fmt == "e4m3" else 2                    # exponent of the largest normal element: 448 = 1.75*2^8, 6 = 1.5*2^2
        s = 2.0 ** (np.ceil(np.log2(amax / elem_max)) if scale == "ceil" else np.floor(np.log2(amax)) - emax_elem)
    y = xb / s
    q = m40_e4m3(np.clip(y, -448, 448)) if fmt == "e4m3" else m40_round_grid(y, m40_FP4)
    return (q * s).reshape(x.shape)
m40_snr = lambda x, q: 10 * np.log10((x ** 2).sum() / ((x - q) ** 2).sum())
m40_data = {"Gaussian": m40_rng.standard_normal(2 ** 16), "Student-t(3)": m40_rng.standard_t(3, 2 ** 16)}
for m40_name, m40_x in m40_data.items():
    m40_rows = [("per-tensor FP8 E4M3", m40_quant(m40_x, "e4m3", m40_x.size, "ceil")),
                ("MXFP8 (E4M3, 32, E8M0 up)", m40_quant(m40_x, "e4m3", 32, "ceil")),
                ("MXFP4 (E2M1, 32, E8M0 down)", m40_quant(m40_x, "e2m1", 32, "floor")),
                ("MXFP4 (E2M1, 32, E8M0 up)", m40_quant(m40_x, "e2m1", 32, "ceil")),
                ("NVFP4 (E2M1, 16, E4M3 scale)", m40_quant(m40_x, "e2m1", 16, "e4m3")),
                ("FP4 E2M1, 128, E8M0 up", m40_quant(m40_x, "e2m1", 128, "ceil"))]
    print(f"2. {m40_name}: " + "; ".join(f"{n} {m40_snr(m40_x, q):.1f} dB" for n, q in m40_rows))
    m40_xb = m40_x.reshape(-1, 32); m40_im = np.abs(m40_xb).argmax(1); m40_r = np.arange(len(m40_xb))
    m40_maxerr = {c: np.mean(np.abs(m40_quant(m40_x, "e2m1", 32, c).reshape(-1, 32)[m40_r, m40_im] - m40_xb[m40_r, m40_im]) / np.abs(m40_xb[m40_r, m40_im]))
                  for c in ("floor", "ceil")}
    print(f"2. {m40_name}: MXFP4 relative error of each block's largest element: {m40_maxerr['floor']:.3f} with the OCP floor scale, "
          f"{m40_maxerr['ceil']:.3f} with the rounded-up scale")

# 3. Stochastic rounding: unbiased, variance at most spacing^2 / 4; a random Hadamard transform shrinks block maxima.
def m40_sr(x, grid, rng):
    g = np.concatenate([-grid[::-1], grid]); g = np.unique(g)
    i = np.clip(np.searchsorted(g, x) - 1, 0, len(g) - 2); lo, hi = g[i], g[i + 1]
    return np.where(rng.random(x.shape) < (x - lo) / (hi - lo), hi, lo)
m40_v = np.full(200000, 2.3)
m40_draw = m40_sr(m40_v, m40_FP4, m40_rng)
print(f"3. SR of 2.3 on the FP4 grid: mean {m40_draw.mean():.4f}, variance {m40_draw.var():.4f} "
      f"(theory (2.3-2)(3-2.3) = {0.3 * 0.7:.2f}, bound spacing^2/4 = 0.25); nearest rounding gives 2.0 (bias -0.3)")
def m40_rht(n, rng):
    H = np.array([[1.0]])
    while H.shape[0] < n: H = np.block([[H, H], [H, -H]])
    return H / math.sqrt(n) * rng.choice([-1.0, 1.0], n)[None, :]
m40_g = m40_rng.standard_t(3, (4096, 32)); m40_g[::97, 5] *= 30          # heavy tails plus sparse outliers
m40_H = m40_rht(32, m40_rng)
m40_crest = lambda x: np.mean(np.abs(x).max(1) / np.sqrt((x ** 2).mean(1)))
print(f"3. block of 32, max/RMS: {m40_crest(m40_g):.2f} raw, {m40_crest(m40_g @ m40_H):.2f} after RHT "
      f"(Gaussian reference {m40_crest(m40_rng.standard_normal((4096, 32))):.2f})")
def m40_fp4_sr_dot_var(a, b, rng, trials=200):                # variance of an SR-quantised dot product estimator
    sa = np.abs(a).max(-1, keepdims=True) / 6; sb = np.abs(b).max(-1, keepdims=True) / 6
    est = [((m40_sr(a / sa, m40_FP4, rng) * sa) * (m40_sr(b / sb, m40_FP4, rng) * sb)).sum(-1) for _ in range(trials)]
    est = np.array(est); return np.mean(est.mean(0) - (a * b).sum(-1)), est.var(0).mean()
m40_a, m40_b = m40_rng.standard_normal((256, 32)), m40_rng.standard_normal((256, 32)); m40_a[:, 7] = 20.0   # one outlier channel
m40_bias0, m40_var0 = m40_fp4_sr_dot_var(m40_a, m40_b, m40_rng)
m40_bias1, m40_var1 = m40_fp4_sr_dot_var(m40_a @ m40_H, m40_b @ m40_H, m40_rng)
print(f"3. SR FP4 dot products (block 32): mean bias {m40_bias0:+.3f} raw, {m40_bias1:+.3f} with RHT; "
      f"variance {m40_var0:.2f} raw, {m40_var1:.2f} with RHT (ratio {m40_var0 / m40_var1:.1f})")

# 4. Dynamic loss scaling as a control loop: halve on overflow, double after N clean steps.
def m40_scaler(N, steps=200000, sigma=0.0, rng=m40_rng):
    S, clean, skipped = 2.0 ** 16, 0, 0
    gmax = 2.0 ** -2 * np.exp(sigma * rng.standard_normal(steps))     # largest gradient magnitude per step
    for t in range(steps):
        if S * gmax[t] > 65504:
            S /= 2; clean = 0; skipped += 1
        else:
            clean += 1
            if clean == N: S *= 2; clean = 0
    return skipped / steps
for m40_N in (100, 1000, 2000):
    print(f"4. growth interval N={m40_N:4d}: skipped fraction {m40_scaler(m40_N):.5f} constant gradients "
          f"(theory 1/(N+1) = {1 / (m40_N + 1):.5f}), {m40_scaler(m40_N, sigma=0.5):.5f} with log-normal jitter sigma=0.5")

# 5. Activation memory of a modern decoder block, counted from the tensors autograd actually saves.
class M40Attn(torch.autograd.Function):
    """Causal GQA attention that saves what a FlashAttention kernel saves: q, k, v, the output and the log-sum-exp."""
    @staticmethod
    def forward(ctx, q, k, v):
        g = q.shape[1] // k.shape[1]; ke, ve = k.repeat_interleave(g, 1), v.repeat_interleave(g, 1)
        s = q @ ke.transpose(-1, -2) / math.sqrt(q.shape[-1])
        s = s.masked_fill(torch.ones_like(s, dtype=torch.bool).triu(1), -math.inf)
        lse = torch.logsumexp(s, -1, keepdim=True); o = torch.exp(s - lse) @ ve
        ctx.save_for_backward(q, k, v, o, lse); return o
    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse = ctx.saved_tensors; g = q.shape[1] // k.shape[1]
        ke, ve = k.repeat_interleave(g, 1), v.repeat_interleave(g, 1); sc = 1 / math.sqrt(q.shape[-1])
        s = (q @ ke.transpose(-1, -2) * sc).masked_fill(torch.ones(q.shape[2], k.shape[2], dtype=torch.bool).triu(1), -math.inf)
        p = torch.exp(s - lse)                                  # recomputed probabilities
        dv = p.transpose(-1, -2) @ do; dp = do @ ve.transpose(-1, -2)
        ds = p * (dp - (do * o).sum(-1, keepdim=True))
        dq = ds @ ke * sc; dk = ds.transpose(-1, -2) @ q * sc
        fold = lambda t: t.view(t.shape[0], k.shape[1], g, *t.shape[2:]).sum(2)   # sum over the query heads of a group
        return dq, fold(dk), fold(dv)
class M40Block(torch.nn.Module):
    def __init__(s, h, a, kv, f):
        super().__init__(); s.a, s.kv, s.dh = a, kv, h // a
        s.n1, s.n2 = torch.nn.RMSNorm(h), torch.nn.RMSNorm(h)
        s.wq, s.wk, s.wv = torch.nn.Linear(h, h, bias=False), torch.nn.Linear(h, kv * s.dh, bias=False), torch.nn.Linear(h, kv * s.dh, bias=False)
        s.wo = torch.nn.Linear(h, h, bias=False)
        s.wg, s.wu, s.wd = torch.nn.Linear(h, f, bias=False), torch.nn.Linear(h, f, bias=False), torch.nn.Linear(f, h, bias=False)
    def forward(s, x):
        B, T, H = x.shape; y = s.n1(x)
        q = s.wq(y).view(B, T, s.a, s.dh).transpose(1, 2)
        k = s.wk(y).view(B, T, s.kv, s.dh).transpose(1, 2); v = s.wv(y).view(B, T, s.kv, s.dh).transpose(1, 2)
        o = M40Attn.apply(q, k, v)
        x = x + s.wo(o.transpose(1, 2).reshape(B, T, H))
        z = s.n2(x)
        return x + s.wd(torch.nn.functional.silu(s.wg(z)) * s.wu(z))
def m40_saved_elements(model, x):
    seen = {}
    def pack(t):
        key = (t.untyped_storage().data_ptr(), t.untyped_storage().nbytes())
        if t.requires_grad is False and t.grad_fn is None and t.is_leaf and key[0] in {p.untyped_storage().data_ptr() for p in model.parameters()}:
            return t                                           # parameters are model state, not activations
        seen[key] = t.untyped_storage().nbytes() // t.element_size(); return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        model(x).sum()
    params = {p.untyped_storage().data_ptr() for p in model.parameters()}
    return sum(n for (ptr, _), n in seen.items() if ptr not in params and ptr != x.untyped_storage().data_ptr()) + x.numel()
m40_h, m40_a, m40_kv, m40_f, m40_B, m40_T = 256, 8, 2, 704, 2, 128
with torch.random.fork_rng():
    torch.manual_seed(4002)
    m40_blk = M40Block(m40_h, m40_a, m40_kv, m40_f)
    m40_x = torch.randn(m40_B, m40_T, m40_h, requires_grad=True)
m40_n = m40_B * m40_T; m40_hkv = m40_kv * m40_h // m40_a
m40_meas = m40_saved_elements(m40_blk, m40_x)
with torch.random.fork_rng():
    torch.manual_seed(4003)
    m40_qc, m40_kc, m40_vc = (torch.randn(1, h_, 6, 4, dtype=torch.float64, requires_grad=True) for h_ in (4, 2, 2))
m40_gc = torch.autograd.gradcheck(M40Attn.apply, (m40_qc, m40_kc, m40_vc))
m40_pred = m40_n * (7 * m40_h + 2 * m40_hkv + 4 * m40_f) + m40_n * (2 + m40_a)
print(f"5. saved activation elements for one block: measured {m40_meas:,}; formula with fused norms n(7h + 2h_kv + 4f) + n(2 + a) = {m40_pred:,}; "
      f"plus the normalised input each composite RMSNorm keeps, 2nh = {2 * m40_n * m40_h:,}: {m40_pred + 2 * m40_n * m40_h:,}; "
      f"attention function passes gradcheck: {m40_gc}")

# 6. Binomial checkpointing: dynamic programming for the minimal number of forward steps to reverse a chain
#    of l steps with s checkpoint slots, against Griewank's closed form.
from functools import lru_cache
@lru_cache(None)
def m40_F(l, s):
    if l <= 1: return 0
    if s == 0: return math.inf
    return min(j + m40_F(l - j, s - 1) + m40_F(j, s) for j in range(1, l))
def m40_beta(s, r): return math.comb(s + r, s)
def m40_closed(l, s):
    r = 0
    while m40_beta(s, r) < l: r += 1
    return r * l - m40_beta(s + 1, r - 1)
m40_ok = all(m40_F(l, s) == m40_closed(l, s) for s in range(1, 6) for l in range(2, 61))
print(f"6. DP equals the closed form r*l - C(s+r, s+1) for all l <= 60, s <= 5: {m40_ok}")
for m40_L, m40_s in ((21, 5), (64, 8), (64, 3), (1000, 10)):
    m40_r = 0
    while m40_beta(m40_s, m40_r) < m40_L: m40_r += 1
    m40_tot = m40_closed(m40_L, m40_s)
    print(f"6. chain of {m40_L:4d} steps, {m40_s:2d} checkpoint slots: {m40_tot} forward steps in the reversal "
          f"(unlimited memory: {m40_L - 1}), {m40_tot / (m40_L - 1):.2f} times as many; no step evaluated more than r={m40_r} times")

# 7. The formula at the scale of an 8B-class block (h=4096, h_kv=1024, f=14336, 32 heads, bf16), and offloading.
m40_hh, m40_hk, m40_ff, m40_aa, m40_s = 4096, 1024, 14336, 32, 8192
m40_tok = 2 * (7 * m40_hh + 2 * m40_hk + 4 * m40_ff) + 4 * (2 + m40_aa)          # bytes per token per layer
m40_layer = m40_tok * m40_s
m40_P = m40_hh * (m40_hh + 2 * m40_hk) + m40_hh * m40_hh + 3 * m40_hh * m40_ff
m40_fwd = (2 * m40_P * m40_s + 2 * m40_s * m40_s * m40_hh) / 400e12           # projections + causal attention at 400 TFLOP/s
print(f"7. {m40_tok / 1024:.0f} KiB per token per layer (classic 34h = {34 * m40_hh / 1024:.0f} KiB); one 8,192-token sequence: "
      f"{m40_layer / 1e9:.2f} GB per layer, {32 * m40_layer / 1e9:.0f} GB for 32 layers")
print(f"7. offloading one layer's activations over 64 GB/s: {m40_layer / 64e9 * 1e3:.1f} ms; its forward at 400 TFLOP/s: "
      f"{m40_fwd * 1e3:.1f} ms ({m40_P / 1e6:.0f}M parameters per layer)")
```

In the output, compare part 1 with the table on accumulators, part 2 with the table on formats, part 5 with the count of the modern block, and part 6 with the numbers of the binomial schedule. Part 7 prints the two times of the offloading example.

## Implementation laboratory

The next program is written for a GPU and skips itself if there is none. It checks four statements of the chapter on a real device: the bytes per parameter, the growth of the activations with the batch, the lost updates in BF16, and the wrong division in gradient accumulation. The model has 8 classical blocks of width 1,024 and 100.8 million parameters.

```python
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
# Runs only on a CUDA device; the measured results quoted below are from the RTX 3090 run.
if not torch.cuda.is_available():
    print("GPU laboratory skipped: no CUDA device")
else:
    torch.manual_seed(0); dev = "cuda"
    MiB = 2 ** 20

    class Block(nn.Module):
        def __init__(s, h, a):
            super().__init__(); s.ln1, s.ln2 = nn.LayerNorm(h), nn.LayerNorm(h)
            s.qkv, s.proj = nn.Linear(h, 3 * h), nn.Linear(h, h)
            s.fc1, s.fc2 = nn.Linear(h, 4 * h), nn.Linear(4 * h, h); s.a = a
        def forward(s, x):
            B, S, H = x.shape
            q, k, v = s.qkv(s.ln1(x)).view(B, S, 3, s.a, H // s.a).permute(2, 0, 3, 1, 4)
            x = x + s.proj(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, S, H))
            return x + s.fc2(F.gelu(s.fc1(s.ln2(x))))

    class Model(nn.Module):
        def __init__(s, L=8, h=1024, a=16, ckpt=False):
            super().__init__(); s.blocks = nn.ModuleList(Block(h, a) for _ in range(L)); s.ckpt = ckpt
        def forward(s, x):
            for blk in s.blocks:
                x = checkpoint(blk, x, use_reentrant=False) if s.ckpt else blk(x)
            return x

    # 1. Model states: FP32 weights + FP32 grads + Adam m, v = 16 bytes per parameter.
    model = Model().to(dev); P = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    base = torch.cuda.memory_allocated()
    x = torch.randn(1, 128, 1024, device=dev)
    model(x).float().pow(2).mean().backward(); opt.step()
    del x; torch.cuda.synchronize()
    print(f"P = {P / 1e6:.1f}M; allocated after step: {torch.cuda.memory_allocated() / P:.2f} bytes/param (predicted 16)")
    opt.zero_grad(set_to_none=True)
    print(f"after zero_grad(set_to_none=True): {torch.cuda.memory_allocated() / P:.2f} bytes/param (predicted 12)")

    # 2. Activation memory under BF16 autocast: linear in microbatch size; checkpointing per layer shrinks it.
    def act_mem(b, ckpt, S=1024):
        model.ckpt = ckpt; x = torch.randn(b, S, 1024, device=dev)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); before = torch.cuda.memory_allocated()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = model(x)
        after_fwd = torch.cuda.memory_allocated() - before
        y.float().pow(2).mean().backward(); model.zero_grad(set_to_none=True)
        return after_fwd / MiB
    L, h, s = 8, 1024, 1024
    for b in (1, 2, 4):
        print(f"b={b}: saved activations {act_mem(b, False):7.1f} MiB (no ckpt), {act_mem(b, True):6.1f} MiB (ckpt per layer); "
              f"rough model 34*s*b*h*L = {34 * s * b * h * L / MiB:.0f} MiB")

    # 3. BF16 cannot hold small updates to weights of magnitude 1; FP32 can.
    w32, w16 = torch.ones(1000, device=dev), torch.ones(1000, device=dev, dtype=torch.bfloat16)
    for _ in range(1000):
        w32 -= 1e-4; w16 -= 1e-4
    print(f"after 1000 updates of -1e-4: fp32 weight {w32[0].item():.4f}, bf16 weight {w16[0].item():.4f} (exact 0.9000)")

    # 4. FP16 gradient underflow and loss scaling.
    g = torch.tensor([1e-8, 3e-6, 1e-3])
    print("fp16 without scaling:", g.half().tolist(), "| scaled by 2^16 then unscaled in fp32:", ((g * 2 ** 16).half().float() / 2 ** 16).tolist())

    # 5. Gradient accumulation with unequal token counts.
    torch.manual_seed(1)
    lin = nn.Linear(16, 50).to(dev)
    mbs = [(torch.randn(n, 16, device=dev), torch.randint(0, 50, (n,), device=dev)) for n in (7, 120, 33)]
    full_x, full_y = torch.cat([m[0] for m in mbs]), torch.cat([m[1] for m in mbs])
    lin.zero_grad(); F.cross_entropy(lin(full_x), full_y).backward(); g_full = lin.weight.grad.clone()
    lin.zero_grad()
    for xb, yb in mbs: (F.cross_entropy(lin(xb), yb) / len(mbs)).backward()          # mean of microbatch means
    g_wrong = lin.weight.grad.clone(); lin.zero_grad()
    ntok = sum(len(yb) for _, yb in mbs)
    for xb, yb in mbs: (F.cross_entropy(lin(xb), yb, reduction="sum") / ntok).backward()  # sum / total tokens
    g_right = lin.weight.grad.clone()
    rel = lambda a, b: ((a - b).norm() / b.norm()).item()
    print(f"relative gradient error: mean of means {rel(g_wrong, g_full):.3f}, token-weighted {rel(g_right, g_full):.1e}")

    # 6. sqrt(L) segment checkpointing: memory in layer units L/k + k.
    import math
    for Ln in (16, 64, 256):
        k = round(math.sqrt(Ln)); print(f"L={Ln}: no ckpt {Ln}, segments of k={k}: {Ln / k + k:.0f} layer-activations")
```

**Measured results.** The numbers come from an RTX 3090 with PyTorch 2.8. We ran the program again for this edition. The activations differed from the older run by less than 1 MiB, the other values not at all.

*States.* After the first step 16.18 bytes per parameter are allocated, and 12.17 after `zero_grad(set_to_none=True)` has freed the gradients. The predictions are 16 and 12. The rest consists of the small input and loss tensors and of rounding: the allocator gives memory in multiples of 512 bytes.

*Activations.* For 1, 2 and 4 sequences of 1,024 tokens, the forward pass leaves 481, 770 and 1,347 MiB. Each further sequence costs 289 MiB. The formula $34sbhL$ gives 272 MiB. The two differ for understandable reasons: this block has a fused attention and no dropout, which makes it smaller, and autocast keeps some arrays in FP32, which makes it larger.

The numbers do not start at zero. A straight line through them meets the axis at about 192 MiB. This is the cache of autocast: 100.8 million weights with 2 bytes are 201.6 million bytes, or 192 MiB. The BF16 copies live until the region ends. So they belong to the peak of the forward pass, although they are no activations. Measuring at two batch sizes and looking at slope *and* intercept has separated the two.

*With a checkpoint per block*, 32, 64 and 128 MiB remain. These are exactly the 8 inputs of the blocks in FP32, $4sbh$ bytes each. For one sequence this is 15 times less than before, and per additional sequence 9 times less.

*Lost updates.* After 1,000 updates of −0.0001 the FP32 weight has the value 0.9000, and the BF16 weight is still 1.0000.

*FP16.* Without scaling, the gradient $10^{-8}$ becomes 0, and $3\times10^{-6}$ becomes $2.98\times10^{-6}$, a subnormal number with few digits. With the scale $2^{16}$ both survive.

*Accumulation.* With microbatches of 7, 120 and 33 tokens, the average of the averages has a relative error of 1.66, and the right weighting $1.3\times10^{-7}$. The last lines print the square-root rule.

### Check a skipped optimizer step and a recomputed forward pass

Two statements of this chapter are easy to believe and easy to get wrong in code: a skipped step changes nothing, and a recomputed segment gives the same result. The next program tests them on a CPU.

The first part makes one normal step with Adam. Then it puts an infinity into the gradient by hand and calls the scaler. The weights, both averages and the step counter must be unchanged, and the scale must have been halved from 8 to 4. A training loop should therefore count attempts and successful updates separately. The test checks the logic of the scaler. It says nothing about how often overflows happen on a GPU. The order of the calls follows the [PyTorch examples](https://docs.pytorch.org/docs/2.16/notes/amp_examples.html).

The second part runs dropout with and without checkpointing and compares outputs and gradients. They agree, because the state of the random numbers is restored.

The third part shows the trap with batch normalization. The layer counts its batches. Without checkpointing the counter is 1 after one step, and with the variant that repeats the whole segment it is 2, and the running mean differs. The gradient may be right, but the stored statistics are not. In a real model, freeze these statistics, or move the layer out of the segment.

```python
import copy
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

parameter = nn.Parameter(torch.tensor([2.0]))
optimizer = torch.optim.AdamW([parameter], lr=0.1)
scaler = torch.amp.GradScaler("cpu", init_scale=8.0, growth_interval=2)
scaler.scale(parameter.square().sum()).backward()
scaler.step(optimizer)
scaler.update()
optimizer.zero_grad(set_to_none=True)
saved_weight = parameter.detach().clone()
saved_state = {key: value.clone() for key, value in optimizer.state[parameter].items()}
scaler.scale(parameter.square().sum()).backward()
parameter.grad.fill_(torch.inf)
scaler.unscale_(optimizer)
scaler.step(optimizer)
scaler.update()
torch.testing.assert_close(parameter, saved_weight)
for key, value in saved_state.items():
    torch.testing.assert_close(optimizer.state[parameter][key], value)
assert scaler.get_scale() == 4.0

x = torch.arange(24, dtype=torch.float32).reshape(6, 4)
dropout = nn.Dropout(p=0.25)

def gradient(use_checkpoint):
    torch.manual_seed(43)
    inputs = x.clone().requires_grad_()
    f = lambda samples: dropout(samples.square())
    output = checkpoint(f, inputs, use_reentrant=True, preserve_rng_state=True) if use_checkpoint else f(inputs)
    output.sum().backward()
    return output, inputs.grad

ordinary, ordinary_grad = gradient(False)
recomputed, recomputed_grad = gradient(True)
torch.testing.assert_close(ordinary, recomputed)
torch.testing.assert_close(ordinary_grad, recomputed_grad)

normal = nn.BatchNorm1d(4)
replayed = copy.deepcopy(normal)
normal(x.clone().requires_grad_()).square().sum().backward()
checkpoint(replayed, x.clone().requires_grad_(), use_reentrant=True).square().sum().backward()
assert normal.num_batches_tracked.item() == 1
assert replayed.num_batches_tracked.item() == 2
assert not torch.equal(normal.running_mean, replayed.running_mean)
```

The program prints nothing if all assertions hold.

## Interview questions with model answers

**"How much memory does training a 7B model with Adam need?"** The model states take about 16 bytes per parameter in mixed precision: 2 for the weights, 2 for the gradients, 4 for the FP32 master copy and 8 for Adam's two averages. That is about 112 GB for 7 billion parameters. The activations come on top. They depend on the batch, the length of the sequences, and on whether attention is fused and blocks are checkpointed. This does not fit on one GPU with 80 GB. One needs several GPUs, 8-bit optimizer states, or offloading.

**"Does mixed precision halve memory?"** It halves those activations that are really stored in 16 bits, and the traffic of 16-bit gradients. It does not halve the model states in the usual recipe, because the FP32 master weights and the two averages remain, and the 16-bit weights and gradients are added. In our measurement the peak of the part that depends on the batch fell by a third and not by half, since the norms ran in FP32.

**"Why do we need loss scaling with FP16 but not BF16?"** *(The purpose of loss scaling is also a reported question: PracHub, no company named, in our wording.)* The smallest number of FP16 is about 6e-8, and many gradients are smaller. They become zero. Multiplying the loss by a large factor multiplies all gradients by it and moves them into the range of FP16. BF16 has the exponent range of FP32, so nothing needs to be moved. A good follow-up is: "Adam divides by the size of the gradient, so why does it need the scaling?" Because the division comes too late. A gradient that has already become zero has lost its direction, too.

**"Derive the activation memory of a Transformer layer."** Go through the operations and say for each what its backward rule needs, as above. With 16-bit numbers, separate attention operations and dropout this gives $sbh(34+5as/h)$ bytes. Then say what removes each part: a fused attention removes the second term, leaving out dropout removes the masks, several GPUs divide the terms, and recomputation replaces the whole by the input of the layer.

**"What does gradient accumulation save, and what does it not?"** It saves activation memory, because only one microbatch is alive at a time. It does not save memory for the states. It costs time, because the microbatches run one after another. The loss must be divided by the total number of labelled tokens, and with several GPUs the gradients should be exchanged only after the last microbatch.

**"What is the cost of activation checkpointing?"** One more forward pass. If a normal step costs 6N operations per token for N parameters, a step with checkpoints costs 8N, a third more. With one checkpoint per block the memory falls to one input per block plus the inside of one block. With segments of $\sqrt L$ layers it grows like $\sqrt L$ if a layer keeps little more than its input. Selective recomputation keeps the matrix products and gets a large part of the saving for a few percent more time.

**"Training fits in step one but OOMs in step two. Why?"** Adam creates its averages in the first `step()`. So the first forward pass runs without them and the second one with them. Only the second step shows the steady state. Other causes are fragmentation when the shapes change, and references that keep old graphs alive, for example a stored loss of an evaluation without `no_grad`.

**"Your GPU shows 23 GB in use, but `memory_allocated` says 15 GB. Where are the other 8?"** Part of it is memory that PyTorch has reserved and not given to a tensor. Print `memory_reserved` to see how much. The rest is the CUDA context, libraries, and other processes. If reserved is much larger than allocated during an out-of-memory error, the free memory is in pieces.

**"What is in GPU memory at the peak of a training step, and how do you find out?"** Weights, optimizer states, the saved activations of all layers, the first gradients, and temporary arrays such as logits. I would calculate each part on paper, then compare with `max_memory_allocated`, and record a snapshot if the numbers do not agree. The slope of the memory over the batch size separates the part that depends on the batch from the rest.

**"When would you rather change the optimizer than checkpoint?"** When the states are the larger part. For an 8B model with one sequence of 8,192 tokens, after checkpointing the activations need about 4 GB and the optimizer 96 GB. More checkpointing cannot help there.

## Hard interview questions with worked answers

Memory questions belong to the most common systems questions for people who train models. Often they begin with quick arithmetic and continue with "and how would you make it fit?" As in Chapter 1, each answer gives what a strong candidate would say and the follow-ups. A program after Q13 checks the numbers of the first questions.

**Q1 (math). "How much memory does the model state of a 70B model need with mixed-precision Adam, and how is it divided under ZeRO-3 on 64 GPUs?"**

BF16 weights and gradients take 2 bytes each, and FP32 master weights, first and second moment 4 bytes each. This is 16 bytes per parameter, and $70\times10^9\cdot16=1.12$ TB, before activations.

ZeRO-3 divides everything by 64: 17.5 GB per GPU. This fits on devices with 80 GB and leaves room for activations, for the weights that are fetched layer by layer, and for buffers.

ZeRO-1 would divide only the 12 bytes of the optimizer. Each GPU would still hold weights and gradients, 4 · 70 = 280 GB, which does not fit. So this model needs full sharding or a division of the layers themselves.

*Follow-up.* What does it cost? ZeRO-3 moves about 1.5 times the data of plain data parallelism (Chapter 41).

**Q2 (depth). "What do 8-bit optimizers save, and how do they avoid destroying Adam's statistics?"**

Adam's two moments take 8 bytes per parameter in FP32 and about 2 in 8 bits. This saves 6 bytes, or 42 GB for a 7B model.

Equal steps between the smallest and largest value would not work. The moments cover many orders of magnitude, a few large values would force a coarse grid, and small values would become zero. If $v$ becomes zero and $m$ does not, the step explodes. The method of Dettmers et al. (2022) uses blocks of 2,048 values with their own scale, so an outlier damages only its block, and codes that lie closer together near zero. In our experiment with artificial data, the share of clearly wrong steps fell from 85% with one scale and equal steps to 6% with both measures. For word embeddings, whose statistics are especially uneven, the authors add a normalization and keep 32-bit states.

For the update, the values are converted to FP32, Adam runs as usual, and the result is stored in 8 bits again. The authors report results equal to 32-bit Adam on their tasks.

*Follow-up.* Why is it harder with 4 bits? The state is rounded again in every step, and an average with $\beta_2=0.999$ remembers about a thousand roundings. A systematic error accumulates.

**Q3 (math). "Why is CPU offloading of the optimizer slow, and when is it worth it?"**

The states stay in the memory of the host, and Adam runs on the CPU. In each step the gradients travel to the host and the new weights back. For 7B parameters in BF16 this is 14 GB in each direction. PCIe 5.0 with 16 lanes has nominally about 64 GB/s, so one direction takes at least 0.22 s, in practice longer. The Adam step on the CPU must read and write 7 billion entries of several arrays. With about 28 bytes per parameter (Chapter 39) these are 196 GB, and at an assumed 200 GB/s of memory bandwidth about one second.

If the step on the GPU takes several seconds, much of the transfer can overlap with the backward pass: the gradient of the last layer is ready first, and the CPU can already update this layer while the GPU works on the others. If a step takes half a second, offloading dominates.

It is worth it when the alternative is not to train at all: fine-tuning a large model on one GPU ([ZeRO-Offload](https://arxiv.org/abs/2101.06840), ZeRO-Infinity). In a large cluster, dividing the states over the GPUs is faster.

**Q4 (math). "Bfloat16 weights cannot absorb small updates. Show how stochastic rounding fixes that."**

Near 1 the spacing of BF16 is $2^{-7}=0.0078$. An update of 0.0001 is less than half of it. Rounding to nearest returns the old weight every time, and it never moves.

Stochastic rounding goes up to the next number with the probability (update)/(spacing) = 0.0001/0.0078 = 1.28%. After 1,000 updates we expect 12.8 jumps of 0.0078, together 0.1. This is right on average. The noise: the number of jumps has a standard deviation of about $\sqrt{12.8}\approx3.6$, which is 0.028 in the weight. The program below finds a mean of 1.0994 over 10,000 weights, against 1.1.

So one can train with BF16 weights and without an FP32 copy, and save 4 bytes per parameter.

*Follow-up: is there a way without noise?* Kahan summation keeps the rounding error in a second small array and adds it to the next update. PocketRL, a preprint of November 2026 ([arXiv](https://arxiv.org/abs/2611.37942)), uses half a byte per weight for this purpose.

**Q5 (depth). "How does FP8 training choose scaling factors?"**

E4M3 ends at 448, and everything below about 0.001 is rounded to zero. So each tensor or block is divided by a scale before the conversion.

With **current scaling** one computes the largest absolute value of the tensor and maps it to the top. This needs an extra pass over the data. **Delayed scaling** takes the largest value from a history of earlier steps. This avoids the pass, but a sudden growth overflows. **Block scaling** gives each group of 32 or 128 values its own scale.

Why blocks? In the program below, a tensor has ordinary values around 0.001 and a few outliers of 1,000. With one scale the ordinary values fall below the smallest number, and their mean relative error is 0.97: almost everything is lost. With one scale per 128 values the error is 0.26, and all of it is in the blocks that contain an outlier.

The sums are collected in higher precision, and normalization, softmax, output layer and optimizer states stay in BF16 or FP32. The point of the question is that FP8 is a problem of scales and accounting, and not a cast.

*Follow-up: how would you see that the scales are bad?* Count the share of values that hit the maximum and the share that become zero, per layer, and compare the loss with a BF16 run from the same start.

**Q6 (debugging). "Training OOMs with 70 GB reported as reserved but only 50 GB allocated. Why?"**

20 GB lie in the cache of PyTorch's allocator, free but in pieces. A new tensor needs one connected block, and no piece is large enough. This is fragmentation. It is typical when tensor sizes change, for example with sequences of different lengths.

Remedies: set `PYTORCH_ALLOC_CONF=expandable_segments:True` (the older name is `PYTORCH_CUDA_ALLOC_CONF`), so that segments can grow; round the lengths to a few values; run the longest batch first; avoid unnecessary temporary tensors. For the diagnosis use `torch.cuda.memory_summary()` and a memory snapshot, which shows the holes.

`torch.cuda.empty_cache()` gives unused blocks back to the driver. It can only return segments that are completely empty, so it rarely helps against holes inside segments, and it makes later allocations slower.

*Follow-up: and if reserved and allocated were both 70 GB?* Then the tensors need the space, and one must look for the largest ones.

**Q7 (depth). "Gradient accumulation gives the same gradient as a large batch. When does it not?"**

It gives the same gradient if the loss is a sum of separate terms, one per example, and each microbatch is weighted correctly. For equal microbatches this means dividing each mean loss by their number. Three things break it.

*Batch normalization* computes mean and variance per microbatch. So its output and its gradient differ from those of the large batch. Accumulation does not help the batch statistics. Use group or layer normalization, or synchronize the statistics over GPUs.

*Contrastive losses* use the other examples of the batch as negatives (Chapter 25). Each microbatch sees only its own. Gradient caching repairs this with a second forward pass.

*Division by the wrong token count.* If each microbatch is divided by its own number of tokens, short ones count too much. This error was found in a widely used training library in 2024. For microbatches with 10 and 200 tokens and losses 1.00 and 1.01, the two normalizations give 1.0050 and 1.0095.

*Follow-up: does the learning-rate schedule change?* No, if it was tuned for the large batch, because the number of optimizer steps per example is the same as with the large batch. A schedule that was tuned for the small batch does not transfer.

**Q8 (math). "Why does an FP8 GEMM need FP32 promotion every 128 elements if the hardware already accumulates in a wider format?"**

Because "wider" is not wide enough. When $K$ terms are added with the unit roundoff $u$, the worst error is about $Ku$ times the sum of the absolute values, and for random rounding errors about $\sqrt Ku$. The DeepSeek-V3 report found that the FP8 path of the H800 keeps only about 14 bits. If digits are cut off, $u\approx2^{-13}$, and all errors point in the same direction. They add up in proportion to $K$. For $K=4096$ the report measured nearly 2% as the largest relative error.

Promotion ends the short chain after 128 products and adds the partial sum in FP32. Then the error does not grow with $K$ any more. In our imitation it falls from 3.3e-3 of the largest output at $K=4096$, and 1.2e-2 at 16,384, to about 1e-4 for every $K$. The scales of the blocks are multiplied in at the same place.

*Follow-up: what does it cost?* Additional instructions outside the matrix units. DeepSeek-V3 lets two groups of threads alternate, so that one promotes while the other multiplies.

**Q9 (depth). "Compare MXFP4 and NVFP4, and explain why the MXFP8 recipe rounds the scale up."**

Both store elements in E2M1 with a shared scale. MXFP4 has blocks of 32 and a power of two as the scale. NVFP4 has blocks of 16, a scale in E4M3, and one FP32 scale for the tensor. Smaller blocks contain outliers less often. And the finer scale puts the largest value within about 6% of the top, whereas a power of two can miss it by almost a factor of two. In our emulation NVFP4 gains about 2 dB on normal data and 4 dB on data with outliers. It pays with 4.5 instead of 4.25 bits per value.

The rule of version 1.0 of the OCP standard rounds the exponent of the scale down. Then the largest value of the block can lie above the largest number of the format and is cut. Rounding up never cuts, but may use only half of the range. On average the two are similar. The largest element of each block, however, is hit harder by rounding down (mean relative error 0.121 against 0.098). Mishra et al. connect training problems of MXFP8 with this overflow. Version 1.1 of the standard (October 2026) allows a correction of the exponent for this case.

**Q10 (depth). "Why do FP4 training recipes use stochastic rounding for gradients but not for activations or weights?"**

Stochastic rounding is right on average, with the variance $(x-\ell)(h-x)$. Its mean squared error is never smaller than that of rounding to nearest, $\min(x-\ell,h-x)^2$.

Errors of gradients are added into the weights over many steps. A systematic part grows in proportion to the number of steps, and random parts partly cancel. There it is worth accepting more noise. A forward activation is used in one computation, where only the size of the error counts, so nearest is better. The NVFP4 report found this at 12 billion parameters.

A careful candidate adds that this depends on the scale of the experiment. In our small test, stochastic rounding of the gradients made no measurable difference.

*Follow-up.* The random Hadamard transform reduces the variance of the rounded product by spreading outliers over the block, because the variance grows with the square of the block's scale.

**Q11 (math). "A model trains in FP16 with a dynamic loss scaler whose growth interval is 2,000 steps. How many steps does it skip, and when is a high skip rate a symptom of something else?"**

With a constant largest gradient the scale stays at the largest power of two that works. After 2,000 good steps it doubles, the next step overflows, and it is halved. So one step of 2,001 is skipped, 0.05%. With varying gradients our simulation gives 0.044%.

A much higher rate means that the scale keeps falling. Then the gradients grow, or an infinity occurs that no scale can remove. This is an instability that needs a diagnosis (Chapter 43), and not a parameter of the scaler.

*Follow-ups.* Log the skipped steps. Clip only after unscaling. BF16 removes the problem.

**Q12 (math). "Estimate the activation memory per token of a Llama-style 8B block, and say which term dominates."**

State the assumptions: fused attention, fused normalization, no dropout, BF16. Then the block keeps seven arrays of width $h$: input and output of both norms, $Q$, the attention output, and the input of the output projection. It keeps $K$ and $V$ of width $h_{\mathrm{kv}}$ and four arrays of width $f$ in the gated MLP. With $h=4096$, $h_{\mathrm{kv}}=1024$, $f=14{,}336$ these are 88,064 numbers, or 172 KiB per token and layer with the small rest. The four arrays of the MLP are two thirds. A sequence of 8,192 tokens needs 1.44 GB per layer.

*Follow-up: how would you check it?* With saved-tensor hooks or a snapshot. Expect more than the formula, because unfused normalization keeps additional arrays, and in FP32.

**Q13 (math). "Is checkpointing every $\sqrt L$ layers optimal?"**

No, for two reasons.

*If a step may be repeated more than once*, dynamic programming gives better schedules. With $s$ places, a chain of up to $\binom{s+r}{s}$ steps can be reversed with no step evaluated more than $r$ times, and the least work is $rl-\binom{s+r}{s+1}$ forward steps. With $r=2$ about $\sqrt{2l}$ places are enough, fewer than the $2\sqrt l$ of equal segments. With $r$ about $\log l$, the memory grows only like $\log l$. For 64 steps, 8 places need 137 forward steps (2.17 times the 63 without a limit), and 3 places 258.

*If a layer keeps more than its input*, the balance shifts. The best segment has $\sqrt{LC/A}$ layers, where $C$ is the size of the input and $A$ that of the inside. For Transformers this is about 1. So one checkpoints every block.

*Follow-up.* Networks that are no chain need an optimization over the whole graph (Checkmate), and selective recomputation is a knapsack problem.

```python
# Checks for the interview answers of this section.
import numpy as np, torch
rng = np.random.default_rng(0); torch.manual_seed(0)   # seeded here so the checks are reproducible without the GPU block

# Q1: model-state memory.
P = 70e9; print(f"Q1 total {P * 16 / 1e12:.2f} TB, per GPU with ZeRO-3 on 64: {P * 16 / 64 / 1e9:.1f} GB, ZeRO-1 replicated weights+grads {P * 4 / 1e9:.0f} GB")

# Q2: 8-bit optimizer savings for 7B.
print(f"Q2 savings for 7B: {7e9 * 6 / 1e9:.0f} GB")

# Q3: offload transfer time.
print(f"Q3 7B bf16 weights {7e9 * 2 / 1e9:.0f} GB, PCIe at 64 GB/s: {7e9 * 2 / 64e9:.2f} s per direction")

# Q4: round-to-nearest loses small updates; stochastic rounding preserves them in expectation.
def to_bf16_stochastic(x):
    xi = x.float().view(torch.int32); noise = torch.randint(0, 1 << 16, xi.shape, dtype=torch.int32)
    return ((xi + noise) & ~0xFFFF).view(torch.float32).bfloat16()
w_rn = torch.ones(10000, dtype=torch.bfloat16); w_sr = torch.ones(10000, dtype=torch.bfloat16)
for _ in range(1000):
    w_rn = (w_rn.float() + 1e-4).bfloat16(); w_sr = to_bf16_stochastic(w_sr.float() + 1e-4)
print("Q4 after 1000 updates of 1e-4: round-to-nearest mean", w_rn.float().mean().item(), " stochastic mean", round(w_sr.float().mean().item(), 4), " target 1.1")

# Q5: per-tensor vs per-block scaling error for FP8 E4M3 on a tensor with outliers.
if hasattr(torch, 'float8_e4m3fn'):
    x = torch.randn(4096) * 1e-3; x[::512] = 1000.0   # outliers 10^6 times larger than typical values
    def fp8_roundtrip(t, block):
        out = torch.empty_like(t)
        for i in range(0, t.numel(), block):
            b = t[i:i + block]; s = 448.0 / b.abs().max(); out[i:i + block] = (b * s).to(torch.float8_e4m3fn).float() / s
        return out
    small = x.abs() < 1
    for block in (4096, 128):
        err = (fp8_roundtrip(x, block) - x)[small].abs().mean() / x[small].abs().mean()
        print(f"Q5 FP8 block size {block}: mean relative error on non-outlier values {err:.3f}")

# Q7: per-micro-batch token normalization differs from global normalization with variable lengths.
lens = [10, 200]; losses = [torch.full((L,), 1.0 + 0.01 * i) for i, L in enumerate(lens)]   # per-token losses
glob = torch.cat(losses).sum() / sum(lens); per_mb = sum(l.mean() for l in losses) / len(losses)
print(f"Q7 global token mean {glob.item():.5f} vs average of micro-batch means {per_mb.item():.5f}")
```

**Q14 (math). "Your model has 32 blocks. Each keeps 1.4 GB inside, and its input has 67 MB. You have 20 GB for activations. What do you do?"**

Without checkpoints: 32 · 1.4 = 44.8 GB. With a checkpoint for every block: 32 · 0.067 + 1.4 = 3.5 GB, far below the limit, and a third more time. We can afford more memory, so do not checkpoint every block. If $c$ blocks are checkpointed, the memory is $0.067c+1.4(32-c)$, plus 1.4 for the block that is recomputed, unless a normal block is live anyway. We need $1.4(33-c)+0.067c\le20$. This gives $1.333c\ge26.2$, so $c=20$. The memory is 1.34 + 18.2 = 19.5 GB. Only 20 of 32 blocks are repeated, and the additional time falls from 33% to about 21%.

*Follow-up.* Selective checkpointing in all blocks may be better still. Compare the time per saved gigabyte.

**Q15 (debugging). "A transformer training job crashes now and then under mixed precision with gradient accumulation. Where do you look?"** *(Part of a reported question: OpenAI, machine learning engineer, PracHub, date not given, in our wording.)*

First ask what "crash" means: an exception, an out-of-memory error, or a NaN.

*For the scaler*, check the order. In a group of microbatches the scale must be constant. `unscale_` comes once, after the last backward pass; a second call in the same step raises an error. Then clipping, `step`, `update`, and clearing the gradients. If `update` is called after each microbatch, the scale can change in the middle of a group, and gradients with different scales are added.

*For NaN*, note whether the first bad value is in the forward or in the backward pass. An overflow of an attention score in FP16 is a forward problem, and the scaler cannot help.

*For memory*, compare allocated and reserved, and look at the lengths of the sequences in the failing batch.

*To reproduce it*, save the batch, the weights, the state of the scaler and of the random numbers at the failure. Then repeat this one step in FP32. If it passes in FP32, the precision is the cause.

**Q16 (depth). "You remove the FP32 master weights to save memory. The loss still falls. Is everything fine?"**

Not necessarily. In our first experiment BF16 weights without a master reached a loss that was 0.014 higher, with 0.4 points less accuracy. This is easily overlooked. In the second one, with a learning rate fifty times smaller, 96% of the weights never moved. The loss still fell a little, from 0.3745 to 0.3694, because the smallest weights still move.

So measure the right quantity: the share of weights whose bits change per step, and the ratio between update and spacing. During a schedule that lowers the learning rate this share falls, so a run can be healthy at the start and frozen at the end. Compare with a short run that has master weights. If they differ, use stochastic rounding or a compensation array.

*Follow-up: where did this matter in 2026?* In reinforcement learning, where the generating model is a BF16 or FP4 copy. Several preprints found that most updates never reach the copy.

**Q17 (math). "Derive when recomputing an array is better than offloading it."**

Let the array have $A$ bytes, and let its recomputation take $w$ operations. Recomputation costs the time $w/\Pi$, where $\Pi$ is the speed of the GPU. A copy to the host and back costs $2A/B$ on the link, and if it is hidden, it costs nothing on the GPU. If the link is busy or the copy cannot be hidden, compare $w/\Pi$ with $2A/B$. The result depends on $w/A$, the operations per byte, against $2\Pi/B$.

With $\Pi=400$ TFLOP/s and $B=64$ GB/s, $2\Pi/B=12{,}500$ operations per byte. The output of SiLU costs about one operation per number, so it is recomputed. The output of a matrix product with inner size $h=4096$ costs $2h=8{,}192$ operations per number of 2 bytes, 4,096 per byte. That is still below the limit. So on this GPU even matrix products are cheaper to compute again than to move, unless the copy is hidden. The input of a block stands at the other end: to compute it again one would need all blocks before it.

*What this neglects.* Elementwise operations run at the speed of the memory and not at 400 TFLOP/s. The host's memory is limited, too.

**Q18 (depth). "Two frameworks train the same model with the same batch, and one uses 30% more memory. How do you find the reason?"**

Separate slope and intercept first: measure the peak for two batch sizes and two lengths. A different *intercept* points to states: a second copy of the weights, FP32 gradients, a `foreach` optimizer that needs one more copy of the parameters, or cached BF16 weights. A different *slope* points to activations: an unfused normalization, attention without a fused kernel (then the memory grows with the square of the length), dropout masks, FP32 instead of BF16, logits for all positions.

Then list the saved arrays of one block in both frameworks with hooks or a snapshot, and compare them line by line with the count on paper. In our own check, a formula was 14% too low because the normalization of the library worked in FP32.

**Q19 (math). "How long a sequence can you train on one 80 GB GPU with an 8B model, if only LoRA adapters are trained?"**

The frozen BF16 weights take 16 GB. The adapters are small, assume 0.5 GB with their states. Reserve 3 GB for context, buffers and safety. About 60 GB remain.

With a checkpoint per block, one token needs 32 inputs of 4,096 numbers with 2 bytes: 262 kB. The inside of one block needs 176 kB more. Logits for a vocabulary of 128,256 would need 257 kB per copy and token. With a chunked loss, or if few tokens have labels, they can be neglected.

So a token needs about 438 kB, and 60 GB are enough for about 137,000 tokens. If the inputs of the blocks are moved to the host, only the 176 kB count, and 340,000 tokens fit. In both cases the time grows with the square of the length because of the attention, so memory is not the only limit.

**Q20 (depth). "Why can the same model with the same quantized weights give different results on two GPU generations?"**

The format defines how numbers are stored. It does not define how a sum of products is computed inside. The MX standard says that the inner precision and the order of operations are defined by the implementation. Two accumulators with a different number of bits, or with cutting instead of rounding, give different last digits, and in a long generation one different token is enough to change the rest. Kim et al. (December 2026) imitated the accumulators and reproduced the results of the other GPU bit by bit.

*Consequence.* When a quantized model is compared with a reference, use the same hardware, or say how large the difference between devices is.

**Q21 (design). "You get two weeks to train a 3B model on eight GPUs with 24 GB. Make a memory plan."**

*States.* 3 · 16 = 48 GB. On one GPU impossible, divided over eight 6 GB each (ZeRO-3 or FSDP), plus the gathered weights of one or two blocks, below 1 GB.

*Activations.* Assume 28 blocks, $h=2560$, a gated MLP with $f=8{,}192$, key width 640, and sequences of 4,096 tokens in BF16. One block keeps 4,096 · 2 · (7 · 2,560 + 2 · 640 + 4 · 8,192) bytes = 0.43 GB per sequence. Without checkpoints this is 12 GB for 28 blocks. Two sequences would not fit next to the 7 GB of states. With checkpoints a sequence costs 28 · 21 MB = 0.6 GB, plus once 0.43 GB per sequence for the inside. So eight sequences need about 8.1 GB.

*Logits.* 8 · 4,096 tokens with 128,000 entries would be 8.4 GB in BF16. So the loss must be computed in chunks.

*Sum.* About 7 + 8.1 + 1 for the context and 1 for a chunk of logits = 17 GB. This leaves room for safety, and accumulation gives the batch size that the optimizer needs.

*Then check it.* Run ten steps with the longest batch, compare the peak with the plan, and compare the gradient with that of a version without checkpoints. Finally try to replace full by selective checkpointing, because the free 7 GB may buy back a part of the time.

**Q22 (research). "How would you test the claim that FP4 pretraining is as good as BF16?"**

State first what "as good" means: a limit for the difference, decided before the run. Then the same data, the same start and the same schedule for both, with several seeds at a small size to know the usual variation. Tune the learning rate for both formats with the same budget, since a noisy gradient can prefer another one.

Measure more than the average loss. Look at downstream tasks, at the loss on rare tokens and rare facts, and at the time course, because differences can appear only when the learning rate falls. The study of Lu and Zhang (2026) found a loss difference of 2% together with 1.5 times as many repetitions needed for rare facts.

Add ablations that can contradict the explanation: FP4 only in the forward pass, only in the backward pass, and noise of the same size without quantization. And report speed only from real kernels. Many FP4 papers imitate the format in software, which shows the quality but not the time.

## Exercises

The first ten exercises repeat the main ideas. The others go from easy to hard. Unless something else is said, GB means $10^9$ bytes.

**Exercise 40.1.** Compute the model-state memory per GPU for a 70B model trained with mixed-precision Adam under ZeRO-3 on 64 GPUs.

*Solution.* 16 · 70/64 = 17.5 GB per GPU, plus the weights of the layers that are fetched at the moment.

**Exercise 40.2.** For $s=8192$, $b=1$, $h=8192$, and $a=64$, compare the two terms of $sbh(34+5as/h)$.

*Solution.* $5as/h$ = 5 · 64 · 8192/8192 = 320, against 34. The attention tables are 90% of the total. With $sbh$ = 67.1 million this is 21.5 GB of 23.8 GB per layer. A fused attention removes the large part.

**Exercise 40.3.** Show that averaging per-microbatch mean losses gives the full-batch gradient if and only if all microbatches have equal token counts (assuming the per-token gradients are generic).

*Solution.* The average of the averages gives a token of microbatch $j$ the weight $1/(kn_j)$. The full batch gives it $1/\sum_in_i$. If all $n_j$ are equal to $n$, both are $1/(kn)$. In the other direction, equal weights for all tokens mean $kn_j=\sum_in_i$ for every $j$, so all $n_j$ are equal. "Generic" means that no accidental relation between the gradients makes two different weightings give the same sum.

**Exercise 40.4.** A BF16 weight equals 4.0. What is the smallest update that changes it?

*Solution.* Above 4 the spacing is $4\cdot2^{-7}=2^{-5}=0.03125$. An increase must be larger than half of it, $2^{-6}\approx0.0156$. Below 4, in the interval from 2 to 4, the spacing is $2^{-6}$, so a decrease must be larger than $2^{-7}\approx0.0078$. An update of exactly half a spacing is a tie and goes back to 4, whose last digit is even. Smaller updates are lost, unless they are collected in higher precision or rounded stochastically.

**Exercise 40.5.** With per-layer checkpointing and BF16, what activation memory remains for the 7B example?

*Solution.* There are 32 inputs of $2sbh$ = 2 · 4096 · 4096 bytes = 32 MiB each, about 1 GiB. During the recomputation the inside of one layer is added, about 0.5 GiB with fused attention, and the logits: 4,096 · 32,000 numbers are 0.26 GB in BF16 and twice as much in FP32. The total is below 3 GiB, against 17 GB without checkpoints.

**Exercise 40.6.** Using $\gamma_K\approx Ku$, bound the relative error of an FP32-accumulated dot product of length $K=16{,}384$ with positive terms, and compare it with the typical $\sqrt Ku$.

*Solution.* $Ku=2^{14}\cdot2^{-24}=2^{-10}\approx9.8\times10^{-4}$. The typical value is $\sqrt Ku=2^7\cdot2^{-24}\approx7.6\times10^{-6}$. The laboratory measured $1.7\times10^{-7}$ of the largest output for its FP32 accumulation. This is below both, because its terms have random signs, and because the library adds in blocks.

**Exercise 40.7.** A block of 32 values has maximum magnitude 5.0. Give the MXFP4 scale under the OCP rule and under the rounded-up rule, and the representation of the value 5.0 under each.

*Solution.* Rounding down: $\lfloor\log_25\rfloor-2=0$, so the scale is 1. The value 5.0 lies in the middle between 4 and 6. The tie goes to 4, whose last bit is 0, with the error 1. Rounding up: $\lceil\log_2(5/6)\rceil=0$, also the scale 1. Here both rules agree.

For a maximum of 7.0, rounding down still gives the scale 1, and 7.0 is cut to 6. Rounding up gives $\lceil\log_2(7/6)\rceil=1$, the scale 2, and 7/2 = 3.5 becomes 4 (a tie again) and is read back as 8. The error is 1 both times, but nothing is cut. With the correction that version 1.1 of the standard gives as an example, 7.0 rounded to one fraction bit without a limit is 8, which leaves the interval, so the exponent is raised and the scale is 2 as well.

**Exercise 40.8.** Show that stochastic rounding's mean squared error is at least that of rounding to nearest.

*Solution.* Let $d=x-\ell$ and $\Delta=h-\ell$. The mean squared error of stochastic rounding is $\frac d\Delta(\Delta-d)^2+\frac{\Delta-d}\Delta d^2=d(\Delta-d)$. Rounding to nearest has $\min(d,\Delta-d)^2$. If $d\le\Delta/2$, then $\Delta-d\ge d$, so $d(\Delta-d)\ge d^2$. In the other case exchange the roles. In the middle, for $d=\Delta/2$, both are equal, and they are both zero if $x$ is a number of the format.

**Exercise 40.9.** With $s=4$ checkpoint slots, what is the longest chain that can be reversed with each step evaluated at most three times, and how many forward evaluations does a chain of that length need?

*Solution.* $\beta(4,3)=\binom73=35$ steps. The work is $3\cdot35-\binom75$ = 105 − 21 = 84 forward steps, against 34 with unlimited memory.

**Exercise 40.10.** A layer saves 0.6 GB of activations per microbatch and its forward pass takes 4 ms. Can offloading over a 50 GB/s link be hidden, and what fraction of the activations can be?

*Solution.* Moving 0.6 GB takes 12 ms, three times the forward time. So not everything can be hidden. In 4 ms the link carries 0.2 GB, one third. This assumes that copy and computation overlap perfectly and nobody else uses the link.

### Warm-up

**Exercise 40.11.** How many GB do 1.3 billion parameters need in FP32, BF16, FP8 and FP4 without scales? How many GiB is the first number?

*Solution.* 5.2, 2.6, 1.3 and 0.65 GB. 5.2 GB are $5.2\times10^9/2^{30}$ = 4.84 GiB.

**Exercise 40.12.** In the network with two layers and a batch of 2, which arrays are live directly after the forward pass, and how large are they?

*Solution.* Weights 128 bytes, averages 256, and $h_0$, $h_1$, $h_2$ with 32 bytes each: 480 bytes.

**Exercise 40.13.** The running example (8 layers, 32 rows) uses two microbatches of 16 rows. Calculate the peak at the start of the second backward pass.

*Solution.* Weights and averages 1,536, all gradients from the first microbatch 512, and 11 arrays of 256 bytes = 2,816. Together 4,864 bytes.

**Exercise 40.14.** Which arrays do these operations keep for their backward pass: $y=x+3$; $y=3x$; $y=x^2$; $y=\tanh(x)$?

*Solution.* $x+3$: nothing. $3x$: nothing but the constant 3. $x^2$: the input, since the derivative is $2x$. $\tanh$: the output, since the derivative is $1-y^2$.

**Exercise 40.15.** A gradient has the true value 5e-9. Which powers of two as a loss scale bring it into the range of normal FP16 numbers? The largest gradient is 0.1. Does such a scale exist?

*Solution.* Normal numbers begin at 6.1e-5. We need a scale of at least 6.1e-5/5e-9 = 12,200, so $2^{14}$ or more. The largest gradient allows at most 65,504/0.1 = 655,040, so at most $2^{19}$. All powers from $2^{14}$ to $2^{19}$ work.

**Exercise 40.16.** Somebody calls `clip_grad_norm_(params, 1.0)` before `scaler.unscale_(opt)`. The scale is 65,536 and the true norm 0.2. What norm does the optimizer see?

*Solution.* The scaled norm is 13,107. It is cut to 1. After unscaling, the norm is 1/65,536 ≈ 1.5e-5, instead of 0.2.

**Exercise 40.17.** A group consists of two microbatches with 100 and 300 labelled tokens. The mean losses are 2.0 and 1.0. What are the right and the wrong loss of the group?

*Solution.* Right: (200 + 300)/400 = 1.25. Wrong: (2 + 1)/2 = 1.5.

**Exercise 40.18.** The memory of a step was measured as 9.1 GB for batch size 2 and 13.5 GB for 4. Predict it for 7. What is the largest batch for 24 GB, if 1.5 GB should stay free?

*Solution.* The slope is 2.2 GB per example and the intercept 4.7 GB. For 7: 4.7 + 15.4 = 20.1 GB. The limit is 22.5 GB, so (22.5 − 4.7)/2.2 = 8.09, and the largest batch is 8.

### Medium

**Exercise 40.19.** Derive the bits per value of a block-scaled format with elements of $d$ bits, blocks of $k$ values and a scale of $w$ bits. For which block size does FP4 with an 8-bit scale need 10% more than 4 bits?

*Solution.* A block has $w+kd$ bits, so one value has $d+w/k$ bits. The condition $8/k=0.4$ gives $k=20$.

**Exercise 40.20.** Without fused attention but with gradient memory in mind, a colleague stores the attention scores in FP32 instead of BF16. Which numbers of the classical count change?

*Solution.* The output of the softmax and the result of its dropout grow from 2 to 4 bytes per entry. The table part becomes $(4+1+4)as^2b=9as^2b$ instead of $5as^2b$.

**Exercise 40.21.** A block keeps $A=300$ MB inside, and its input has $C=20$ MB. The model has 48 blocks. Compare one checkpoint per block, one per two blocks, and one per four blocks.

*Solution.* $M(k)=48\cdot20/k+300k$. $k=1$: 960 + 300 = 1,260 MB. $k=2$: 480 + 600 = 1,080 MB. $k=4$: 240 + 1,200 = 1,440 MB. The formula gives $k^\ast=\sqrt{48\cdot20/300}=1.79$, so 2 is best.

**Exercise 40.22.** Derive the additional time if only every third block is checkpointed. Which part of the memory of the insides is saved?

*Solution.* One third of the forward work is repeated: $2N/3$ on top of $6N$, that is 11%. The insides of one third of the blocks are not kept, so about one third of this memory is saved.

**Exercise 40.23.** An Adafactor state for the squared gradients with the rows (4, 1) and (8, 2): compute the row means, the column means and the estimate. Is it exact?

*Solution.* Row means 2.5 and 5, column means 6 and 1.5, total mean 3.75. The estimates are 2.5 · 6/3.75 = 4, 2.5 · 1.5/3.75 = 1, 5 · 6/3.75 = 8 and 5 · 1.5/3.75 = 2. It is exact, because the second row is twice the first.

**Exercise 40.24.** How much memory do the weights of a 13B model need in QLoRA's format with double quantization (4.127 bits), and in BF16?

*Solution.* 13 · 4.127/8 = 6.7 GB, against 26 GB.

**Exercise 40.25.** A model of 7B parameters is fine-tuned with LoRA of rank 16 on matrices of 4096 × 4096. There are 4 such matrices in each of 32 layers. How many parameters are trained, and how large are their states?

*Solution.* Each matrix gets 16 · (4096 + 4096) = 131,072 parameters. Times 128 matrices: 16.8 million. With 16 bytes each these are 0.27 GB. The frozen weights in BF16 take 14 GB.

**Exercise 40.26.** Apply the normalized 4 × 4 Hadamard matrix (all entries ±1/2) to the block (12, 0, 0, 0). What are the largest value before and after, and the scale of an FP4 block (largest value/6)?

*Solution.* Each entry becomes ±6. The largest value falls from 12 to 6, and the scale from 2 to 1. The length stays the same: 12² = 4 · 6².

**Exercise 40.27.** Stochastic rounding moves a BF16 weight at 0.5 with updates of 0.00005. How many steps does it take on average until the first change?

*Solution.* Between 0.5 and 1 the spacing is $2^{-8}=0.0039$. The probability of a jump is 0.00005/0.0039 = 0.0128. The mean waiting time is 1/0.0128 = 78 steps.

**Exercise 40.28.** A loss scaler has the growth interval 500, a growth factor of 2, and a backoff factor of 1/4. With constant gradients, what share of the attempts is skipped?

*Solution.* From the good scale $S^\ast$, one doubling leads to an overflow. The scale falls to $S^\ast/2$. Then 500 good steps lead to $S^\ast$, and 500 more to $2S^\ast$, which overflows. So one attempt in 1,001 is skipped. The price is that half of the time the scale is lower than necessary.

### Hard

**Exercise 40.29.** Prove that in our toy network with segments of length $k$ the number of activation arrays at the worst moment is about $L/k+k$, and find the smallest value for $L=100$.

*Solution.* After the forward pass the $L/k$ borders are live. When the last segment is recomputed, its $k$ inner arrays are added. When the next segment is recomputed, the last border and the last inside are already free. So the largest number is $L/k+k$, up to the arrays of the backward signal. By the inequality of the arithmetic and geometric mean, $L/k+k\ge2\sqrt L=20$ with equality for $k=10$.

**Exercise 40.30.** Checkpointing can be nested: divide $L$ layers into two halves, keep the state in the middle, and apply the same method to each half when it is needed. Show that the memory grows like $\log_2L$ and the forward work like $\frac12L\log_2L$ in addition to the first pass.

*Solution.* Let $m(L)$ be the number of stored states and $c(L)$ the forward steps to reverse $L$ layers from a stored start. Walk to the middle, $L/2$ steps, and store the state. Reverse the second half with $m(L/2)$ states besides the stored one, free everything, and reverse the first half. So $m(L)=1+m(L/2)$, which gives $\log_2L$ states. The work is $c(L)=L/2+2c(L/2)$. Each of the $\log_2L$ levels contributes $L/2$, so $c(L)=\frac12L\log_2L$. The binomial schedule is better, because it does not always split in the middle.

**Exercise 40.31.** Derive the backward pass of a reversible block with one layer kept in memory, and count its operations per token in units of the forward pass.

*Solution.* Given $y_1,y_2$ and their gradients $g_1,g_2$. From $y_2=x_2+G(y_1)$: compute $G(y_1)$ again with its graph (one half of a forward pass), set $x_2=y_2-G(y_1)$, and add to $g_1$ the product of $g_2$ with the derivative of $G$. This is the gradient with respect to $y_1$ before it was used in $G$. Then compute $F(x_2)$ again (the other half), set $x_1=y_1-F(x_2)$, and add to $g_2$ the product of the new $g_1$ with the derivative of $F$. The gradients with respect to the inputs are the new $g_1$ and $g_2$. The work is one forward pass for rebuilding, and two for the backward products. With the original forward pass these are 4 units against 3, the same as with checkpointing.

**Exercise 40.32.** A sum of $n$ rounded gradients has a systematic error $\beta$ per term (nearest) or a random error with standard deviation $\sigma$ and mean zero (stochastic). From which $n$ on is the stochastic sum better? Use the FP4 example 2.3.

*Solution.* The squared error of the sum is $(n\beta)^2$ for nearest and $n\sigma^2$ for stochastic rounding. The second is smaller if $n>\sigma^2/\beta^2$. For 2.3 we have $\beta=0.3$ and $\sigma^2=0.21$, so $n>2.33$. From three terms on, stochastic rounding is better, provided that the error of nearest is always the same. If the values vary, the errors of nearest partly cancel too, and the advantage becomes smaller. This may be one reason why our small training experiment showed no difference.

**Exercise 40.33.** A mixture-of-experts model has 60 layers with 256 experts of 45 million parameters each, and 8 experts per token. How large are the states of the experts at 16 bytes? How many GPUs with 80 GB are needed for them alone, if 60 GB per GPU may be used? What does this say about the number of parameters that are active?

*Solution.* 60 · 256 · 45 million = 691 billion parameters, or 11.1 TB. Divided by 60 GB this gives 185 GPUs. Only 8/256 = 3% of the expert parameters work on a given token. The memory follows from the stored parameters, the computing time from the active ones.

**Exercise 40.34.** Peak or sum? The states of a run without gradients take 30 GB, the gradients 10 GB. The activations at the start of the backward pass take 25 GB, and they fall linearly to 0 while the gradients grow linearly to 10 GB. The optimizer needs 10 GB of working space. Find the peak.

*Solution.* During the backward pass with the finished share $t$, the memory is $30+10t+25(1-t)=55-15t$. The largest value is 55 GB at the start. In the update it is 30 + 10 + 10 = 50 GB. So the peak is 55 GB, at the start of the backward pass. If checkpointing reduces the 25 GB to 5, the start needs 35, the end of the backward pass 40, and the update 50 GB. Now the optimizer decides, and more checkpointing is useless.

**Exercise 40.35.** Program: change the block in the `LiveMemory` experiment such that it uses ReLU in a normal MLP with $f=4h$ instead of SwiGLU. Predict the number of arrays per layer first.

*Solution.* The two norms keep 6 arrays, $Q$, $K$, $V$ three, the attention output one. The MLP keeps the output of ReLU, $4h$ wide, which serves both ReLU and the last linear layer: 4 arrays. The prediction is 14 (on the CPU). With GELU it is 18, because its input must be kept as well.

```python
# The small hand calculations of this chapter.
from math import comb, log2, sqrt
import numpy as np

def near(x, y, tol=0.006):
    x, y = np.atleast_1d(x).astype(float), np.atleast_1d(y).astype(float)
    return x.shape == y.shape and bool(np.all(abs(x - y) <= tol * abs(y) + 1e-9))

# The network on paper, and the sum of the separate peaks.
assert [128 + 256 + 32, 128 + 256 + 3 * 32, 512 + 64] == [416, 480, 576]
assert [1536 + 11 * 512, 1536 + 512 + 5632] == [7168, 7680]
# States, units, updates in BF16.
assert near([16 * 7, 1e10 * 2 / 2**30, 14e9 / 2**30], [112, 18.6, 13.04])
assert near([4 + 12 / 8, 2 + 14 / 8, 16 / 8], [5.5, 3.75, 2])
assert near([2**-12, 672 / 448 * 2], [0.00024, 3], 0.02)
# The classical block, logits, the example with 7B parameters.
s = h = 4096
assert near([34 + 5 * 32 * s / h, 194 * s * h / 1e9, 32 * s * h / 1e9],
            [194, 3.25, 0.54])
assert near([8192 * 128_000 * 2 / 1e9, 34 * 32 + 5 * 32], [2.1, 1248])
assert near([64 * 3 * 4096 * 2048 * 16 / 1e9, 4 * (4096 + 4 * 2048) * 2 / 1e3],
            [25.8, 98.3])
# Accumulation, batch normalization, the running mean.
assert near([(4 + 1 + 1 + 2) / 4, (4 + 4 / 3) / 2], [2, 2.667])
assert near(0.9 * (0.1 * 10) + 0.1 * 10, 1.9)
# Checkpointing: segments, the binomial numbers, equal segments for a real block.
assert [64 // 4 * 2 + 4 * 8, 64 // 8 * 2 + 8 * 8] == [64, 80]
assert near([sqrt(64 * 2 / 8), sqrt(32 / 22)], [4, 1.206])
assert [comb(7, 3), 3 * 35 - comb(7, 5), 1 * 3 - comb(3, 3)] == [35, 84, 2]
# Optimizers.
row, column = np.array([1.5, 31.5]), np.array([2, 31])
assert near([row[0] * column[0] / 16.5, sqrt(16.5 / 3)], [0.18, 2.345], 0.02)
assert near([8 / 64 + 32 / (64 * 256), 7 * 4.127 / 8], [0.127, 3.6])
assert near([2 * 4 * 4096**2 / 1e6, (8 + 4) * 128 * 4096 / 1e6], [134, 6.3])
# Hadamard, stochastic rounding, stuck weights.
H = np.array([[1, 1], [1, -1]]) / sqrt(2)
assert near(np.array([8, 0]) @ H, [5.657, 5.657])
assert near([0.3 * 0.7, 0.3**2, 1000 * 1e-4 / 2**-7], [0.21, 0.09, 12.8])
# The modern block and offloading.
numbers = 7 * 4096 + 2 * 1024 + 4 * 14336
layer = (2 * numbers + 4 * 34) * 8192
work = 2 * 218.1e6 * 8192 + 2 * 8192**2 * 4096
assert near([numbers, layer / 1e9, layer / 64e6, work / 400e9],
            [88064, 1.44, 22.6, 10.3])
assert near([32 * 1e6 * 4096 * 2 / 1e9, 8192 * 4096 * 2 / 1e6], [262, 67])
# Hard questions.
assert near([32 * 0.067 + 1.4, 26.2 / 1.333, 0.067 * 20 + 1.4 * 13],
            [3.54, 19.7, 19.54])
assert near([60e9 / (32 * 8192 + 176_264), 60e9 / 176_264], [137e3, 340e3])
assert near([2 * 400e12 / 64e9, 2 * 4096 / 2], [12500, 4096])
block = 4096 * 2 * (7 * 2560 + 2 * 640 + 4 * 8192) / 1e9
assert near([block, 8 * (28 * 4096 * 2560 * 2 / 1e9 + block)], [0.426, 8.10])
# Exercises.
assert near([8192**2 * 320 / 1e9, 8192**2 * 354 / 1e9], [21.5, 23.8])
assert near([5.2e9 / 2**30, 6.1e-5 / 5e-9, 65504 / 0.1], [4.84, 12200, 655040])
assert near([0.2 * 65536, 1 / 65536, (22.5 - 4.7) / 2.2], [13107, 1.526e-5, 8.09])
assert near([48 * 20 / k + 300 * k for k in (1, 2, 4)], [1260, 1080, 1440])
assert near([13 * 4.127 / 8, 128 * 16 * 8192 * 16 / 1e9], [6.7, 0.268])
assert near([2**-8 / 5e-5, 0.21 / 0.09], [78, 2.33])
assert near([60 * 256 * 45e6 / 1e9, 60 * 256 * 45e6 * 16 / 60e9], [691, 184.3])
print("all small calculations of this chapter: passed")
```

This last program repeats the small calculations of the chapter.

## Fundamentals and follow-up

### Activation checkpointing

**Fundamentals.** An activation consumes 10 MiB per layer. Four such activations coexist. How much storage do these four objects require?

**Follow-up.** A backward pass can reconstruct two of those activations by rerunning their forward operations. How much persistent activation storage is saved, and what must be handled if one operation uses dropout?

### Worked solutions

**Fundamentals.** They occupy 4 · 10 = 40 MiB. This counts only the four saved arrays. Parameters, gradients, temporary arrays and the losses of the allocator come on top.

**Follow-up.** Leaving out two arrays saves 20 MiB of the 40. During the backward pass one of them may exist for a short time while it is computed again. The second computation must produce the same values as the first, and this includes the dropout mask. Save the state of the random-number generator before the first pass and restore it before the second, or compute the mask from a fixed key. Otherwise the backward pass differentiates another function than the one that produced the loss.

## Further reading

Current course PDFs (verified 1 November 2026): [MIT Deep Learning (Fall 2026)](source:C02); [Stanford CS336 (Spring 2026)](source:C05). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes. For the memory hierarchy of a GPU see Chapter 38 and [D2L](source:B02), Chapter 13. For optimizers see Chapter 5 and [Algorithms for Optimization](source:B06).

*Revised in December 2026.* What was read for this edition, and how far: for every arXiv link of this chapter the abstract was read and compared with our sentences. Of some papers we also read the parts that we quote: DeepSeek-V3 (the section on FP8 training), the NVFP4 report (format, results, methodology), Mishra et al. (rounding of the scales), Korthikanti et al. (selective recomputation), 8-bit optimizers (quantization and embeddings), QLoRA (memory and double quantization), Fishman et al. (the analysis of SwiGLU). We repeated none of their experiments. Many works of 2026 are preprints without review.

**Documents of formats and libraries, opened on 26 December 2026.** [OCP MicroXcaling specification, version 1.1](https://www.opencompute.org/wp-content/uploads/2026/10/OCP_MicroXcaling_Spec_v1.1.0-1.pdf) (9 October 2026; what we say about version 1.0 of 2023 comes from its version history and from Mishra et al.). PyTorch 2.16: [automatic mixed precision](https://docs.pytorch.org/docs/2.16/amp.html), [AMP examples](https://docs.pytorch.org/docs/2.16/notes/amp_examples.html), [checkpoint](https://docs.pytorch.org/docs/2.16/utils/checkpoint.html), [CUDA semantics](https://docs.pytorch.org/docs/2.16/notes/cuda.html), [memory snapshots](https://docs.pytorch.org/docs/2.16/torch_cuda_memory.html), [AdamW](https://docs.pytorch.org/docs/2.16/generated/torch.optim.AdamW.html), [Muon](https://docs.pytorch.org/docs/2.16/generated/torch.optim.Muon.html); and the [blog post on activation checkpointing](https://pytorch.org/blog/activation-checkpointing-techniques/) (2025). NVIDIA Transformer Engine, development version 3.1: the [recipes](https://github.com/NVIDIA/TransformerEngine/blob/main/transformer_engine/common/recipe/__init__.py) and the [pages on low precision](https://github.com/NVIDIA/TransformerEngine/tree/main/docs/features/low_precision_training). Our programs ran with PyTorch 2.8, so options that exist only in newer versions were not tried.

**Mixed precision and states.** Micikevicius et al., ["Mixed precision training"](https://arxiv.org/abs/1710.03740) (2018), introduces master weights and loss scaling. Rajbhandari et al., ["ZeRO"](https://arxiv.org/abs/1910.02054) (2020), counts the 16 bytes per parameter and the stages of sharding. Ren et al., ["ZeRO-Offload"](https://arxiv.org/abs/2101.06840), and Rajbhandari et al., ["ZeRO-Infinity"](https://arxiv.org/abs/2104.07857) (2021), move states to the host. Micikevicius et al., ["FP8 formats for deep learning"](https://arxiv.org/abs/2209.05433) (2022), defines E4M3 and E5M2. Rouhani et al., ["Microscaling data formats"](https://arxiv.org/abs/2310.10537) (2023).

**Activations and checkpointing.** Korthikanti et al., ["Reducing activation recomputation in large Transformer models"](https://arxiv.org/abs/2205.05198) (2022); Chen et al., ["Training deep nets with sublinear memory cost"](https://arxiv.org/abs/1604.06174) (2016); Jain et al., ["Checkmate"](https://arxiv.org/abs/1910.02653) (2019); Gomez et al., ["The reversible residual network"](https://arxiv.org/abs/1707.04585) (2017); Kitaev et al., ["Reformer"](https://arxiv.org/abs/2001.04451) (2020); Gao et al., ["Scaling deep contrastive learning batch size under memory limited setup"](https://arxiv.org/abs/2101.06983) (gradient caching, 2021); Luo et al., ["StreamBP"](https://arxiv.org/abs/2506.03077) (2025); Ren et al., ["TapeSAC"](https://arxiv.org/abs/2611.04897) (2026); Zhu et al., ["BitSparse"](https://arxiv.org/abs/2610.22256) (2026); Pandit et al., ["Flattening every memory peak in long-context mixture-of-experts training"](https://arxiv.org/abs/2609.14306) (2026); Chen et al., ["HiLoRe"](https://arxiv.org/abs/2609.33570) (2026); Shravan, ["Reversible foundations"](https://arxiv.org/abs/2606.07404) (2026). For further study: Ahmed and Oyallon, ["Know what you need"](https://arxiv.org/abs/2611.09614) (2026), recompute only the most important parts of a layer and accept approximate gradients.

**Optimizers.** Dettmers et al., ["8-bit optimizers via block-wise quantization"](https://arxiv.org/abs/2110.02861) (2022); Shazeer and Stern, ["Adafactor"](https://arxiv.org/abs/1804.04235) (2018); Chen et al., ["Symbolic discovery of optimization algorithms"](https://arxiv.org/abs/2302.06675) (Lion, 2023); Liu et al., ["Muon is scalable for LLM training"](https://arxiv.org/abs/2502.16982) (2025); Zhao et al., ["GaLore"](https://arxiv.org/abs/2403.03507) (2024), with ["Q-GaLore"](https://arxiv.org/abs/2407.08296) (2024), ["Lotus"](https://arxiv.org/abs/2602.01233) (2026) and Thomas, ["No subspace to track"](https://arxiv.org/abs/2607.05872) (2026); Zhu et al., ["APOLLO"](https://arxiv.org/abs/2412.05270) (2024), which keeps a random projection of the gradient for the step sizes; Lv et al., ["Full parameter fine-tuning for large language models with limited resources"](https://arxiv.org/abs/2306.09782) (LOMO, 2023); Luo et al., ["BAdam"](https://arxiv.org/abs/2404.02827) (2024); Hu et al., ["LoRA"](https://arxiv.org/abs/2106.09685) (2021); Dettmers et al., ["QLoRA"](https://arxiv.org/abs/2305.14314) (2023); Zhan et al., ["BReD"](https://arxiv.org/abs/2611.33951) (2026).

**Low precision.** DeepSeek-AI, ["DeepSeek-V3 technical report"](https://arxiv.org/abs/2412.19437) (2024); Fishman et al., ["Scaling FP8 training to trillion-token LLMs"](https://arxiv.org/abs/2409.12517) (2024); Lee et al., ["To FP8 and back again"](https://arxiv.org/abs/2405.18710) (2024), a critical study of stability; Hernández-Cano et al., ["Towards fully FP8 GEMM LLM training at scale"](https://arxiv.org/abs/2505.20524) (2025); Mishra et al., ["Recipes for pre-training LLMs with MXFP8"](https://arxiv.org/abs/2506.08027) (2025); Tseng et al., ["Training LLMs with MXFP4"](https://arxiv.org/abs/2502.20586) (2025); NVIDIA, ["Pretraining large language models with NVFP4"](https://arxiv.org/abs/2509.25149) (2025); Castro et al., ["Quartet"](https://arxiv.org/abs/2505.14669) (2025); Hu et al., ["Elucidating the design space of FP4 training"](https://arxiv.org/abs/2509.17791) (2025); Hu et al., ["UE5M3 FP4 block scaling"](https://arxiv.org/abs/2609.02846) (2026); Rahimifar et al., ["Stable FP4 training via transposition-invariant block quantization"](https://arxiv.org/abs/2607.24953) (2026); Ding et al., ["Full-stack FP4"](https://arxiv.org/abs/2607.04422) (2026); Wang et al., ["Training an MoE LLM in MXFP4"](https://arxiv.org/abs/2610.32229) (2026); Mummidi and Kundu, ["Reducing memory traffic in FP4 LLM training"](https://arxiv.org/abs/2611.39032) (2026); Lu and Zhang, ["What the loss curve misses"](https://arxiv.org/abs/2611.12832) (2026); Kim et al., ["Not all dot products are equal"](https://arxiv.org/abs/2612.26952) (2026); Kumar et al., ["Scaling laws for precision"](https://arxiv.org/abs/2411.04330) (2024); Blake et al., ["Unit scaling"](https://arxiv.org/abs/2303.11257) (2023) and ["u-μP"](https://arxiv.org/abs/2407.17465) (2024); Tang et al., ["A convergence analysis of adaptive optimizers under floating-point quantization"](https://arxiv.org/abs/2510.21314) (2025), who prove convergence rates and find Adam more sensitive than Muon to errors in its states.

**Rounding and reinforcement learning.** Gupta et al., ["Deep learning with limited numerical precision"](https://arxiv.org/abs/1502.02551) (2015), an early use of stochastic rounding in training; Qi et al., ["Defeating the training-inference mismatch via FP16"](https://arxiv.org/abs/2510.26788) (2025); Nazemi et al., ["Closing the BF16-FP16 convergence speed gap"](https://arxiv.org/abs/2611.13545) (2026); Gao and Gao, ["bf16 rounding silently discards most RL policy updates"](https://arxiv.org/abs/2610.41073) (2026); Behric, ["Stochastic rounding enables end-to-end low-precision asynchronous RL"](https://arxiv.org/abs/2612.18291) (2026); Wang and Wang, ["Draw once"](https://arxiv.org/abs/2611.39082) (2026); Chung and Du, ["PocketRL"](https://arxiv.org/abs/2611.37942) (2026).

**Not opened again for this edition,** and cited from the earlier one: Higham, *Accuracy and Stability of Numerical Algorithms* (2nd ed., 2002), Chapter 3; Higham and Mary, "A new approach to probabilistic rounding error analysis" (SIAM J. Sci. Comput., 2019); Croci et al., "Stochastic rounding: implementation, error analysis and applications" (Royal Society Open Science, 2022); Griewank, "Achieving logarithmic growth of temporal and spatial complexity in reverse automatic differentiation" (1992); Griewank and Walther, "Algorithm 799: revolve" (ACM TOMS, 2000), and their book *Evaluating Derivatives*.

**Programs.** All programs run on a CPU; two contain a part for a GPU and skip it if there is none. The GPU numbers were measured on 26 December 2026 on an RTX 3090 with 24 GB that also drives a desktop (PyTorch 2.8.0, CUDA 12.8, driver 580.178.04). Times on such a machine vary by some percent. The experiment on number formats uses one small network, one dataset and 12 seeds.

**Reported questions.** The question on crashes under mixed precision with accumulation is part of [a question on PracHub](https://prachub.com/interview-questions/debug-a-transformer-training-pipeline) that names OpenAI, a technical screen for machine learning engineers. The question on loss scaling follows [another PracHub entry](https://prachub.com/interview-questions/what-is-the-purpose-of-loss-scaling-in-mixed-precision-training) without a company. We saw both only as extracts of a search. The question on what is in GPU memory at the peak resembles one in [an article on distributed-training interviews](https://www.techinterview.org/post/3233477286/distributed-training-interview-questions/) (August 2026), which does not claim that candidates reported it. The wording and the answers are ours. Whether and where these questions were really asked was not verified.
