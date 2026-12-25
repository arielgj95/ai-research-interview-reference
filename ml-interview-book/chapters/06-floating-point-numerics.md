# Floating point and numerical computing

Suppose a model adds a small update to a weight, but the stored weight stays the same. The update may have reached the right line of code and still disappeared when the result was rounded. To diagnose this, we need to know which numbers the format can store near the current weight. Those numbers are farther apart at some magnitudes than at others.

This lost update is the example that we follow through the chapter. The weight is 1, the update is about 0.1, and at first we store both in a tiny number format with only six bits, which is small enough to write down completely. In this format the update disappears. Then we ask the questions that follow from it. Which numbers exist, and how far apart are they? How large can the error of one operation be, and of a million operations? How can an update survive that is smaller than the distance to the next number? The answers for the tiny format carry over to the formats that train real models, with only the constants changed.

The chapter assumes school arithmetic, sums written with $\sum$, and, in the second half, derivatives (Chapter 2). It does not assume that you have ever seen a binary number.

| Part | The question that it answers |
|---|---|
| Representation | Which numbers can be stored at all? |
| Rounding error and its propagation | How wrong is one operation, and what happens to the error afterwards? |
| Stable formulas | Which of two formulas that are equal on paper should be programmed? |
| Integers | When does an index leave the range of its type? |
| Mixed precision | Which steps of training can use few bits, and which cannot? |
| Reproducibility and tests | Why do two correct runs differ, and how does one compare them? |
| Solved problems | How does one differentiate through a solver? |
| Error analysis | Where do the bounds come from, and when do they hold? |

## Representation

### Binary fractions: numbers as sums of halves

In the decimal number 5.25, the position of each digit tells what it is worth. The 5 counts ones, the 2 counts tenths and the last 5 counts hundredths. A **binary** number works in the same way, but each position is worth two times the position to its right, and there are only two digits, 0 and 1. A binary digit is called a **bit**. To the left of the point the positions are worth 1, 2, 4, 8 and so on. To the right they are worth 1/2, 1/4, 1/8 and so on.

So the binary number 101.01 is worth $4+0+1+0+\tfrac14=5.25$. When it is not clear which system is meant, this chapter says "binary" in front of the digits.

Many ordinary decimal numbers have no finite binary form. Take 0.1. To find its binary digits, double the number again and again. Whenever the result reaches 1, write the digit 1 and remove the 1. Otherwise write 0:

| Step | Doubled value | Digit | What remains |
|---|---|---|---|
| 1 | 0.2 | 0 | 0.2 |
| 2 | 0.4 | 0 | 0.4 |
| 3 | 0.8 | 0 | 0.8 |
| 4 | 1.6 | 1 | 0.6 |
| 5 | 1.2 | 1 | 0.2 |

After step 5 the remainder is 0.2, as it was after step 1. From here the digits repeat for ever: 0.1 is binary 0.0 0011 0011 0011 and so on. A computer has a fixed number of bits, so it must stop somewhere, and what it stores is a number close to 0.1, not 0.1 itself. This is the same effect as writing 1/3 in decimal as 0.333. In general, a fraction in lowest terms has a finite binary form only if its denominator is a power of two.

### Why the point must float

How should a computer spend, say, 16 bits on one number? One way is a **fixed-point** format: decide once where the point stands, for example 8 bits before it and 8 bits after it. The stored numbers are then equally spaced, 1/256 apart, from 0 up to just below 256. This is simple, but a gradient of 0.0001 becomes 0, and an activation of 3,000 does not fit. The values in a neural network differ by many powers of ten, so equal spacing wastes bits in one place and lacks them in another.

The remedy is what scientists do on paper. They write $3.2\times10^{-7}$ and $6.0\times10^{23}$. Each number has a few leading digits and, separately, an exponent that says where the point belongs. The point "floats". In binary, the same idea reads

```math
x=\pm\,(\text{a number from 1 up to, not including, 2})\times2^{\text{exponent}}.
```

The first factor is the **significand**. Many texts, and this book too, also call its bits the mantissa. As an example, $5.25=1.3125\times2^2$, and in binary 1.3125 is 1.0101. Every number except zero can be written like this in exactly one way: halve or double it until it lies between 1 and 2, and count how often you did it.

Notice the first digit. A binary number between 1 and 2 always starts with a 1. A digit that is always the same carries no information, so it is not stored. This saves one bit and is called the **implicit leading one**.

### A format with six bits, written out completely

Let us now build a format. We use one bit for the sign, three bits for the exponent and two bits for the fraction, that is, for the digits of the significand after the leading one. We call it the **mini format**.

Two bits after the point give four significands: binary 1.00, 1.01, 1.10 and 1.11, which are 1, 1.25, 1.5 and 1.75. The three exponent bits hold a whole number $E$ from 0 to 7. We also need negative exponents, for numbers below 1. Therefore the format stores the exponent with an offset, the **exponent bias**. Here the bias is 3, and the true exponent is $E-3$. For example, the bits 0 011 01 mean: sign plus, $E=3$, true exponent 0, significand 1.25. The number is 1.25.

Two values of $E$ get a special meaning. The largest one, $E=7$, is kept for infinity and for "not a number", which we need below. The smallest one, $E=0$, is kept for zero and its neighbourhood. Without this rule the number zero could not be stored at all, since the implicit leading one makes every significand at least 1. For $E=0$ the leading one is dropped, and the exponent is that of $E=1$, namely 1 − 3 = −2. The four bit patterns then give 0, 1/4, 2/4 and 3/4 times $2^{-2}$.

Here are all numbers of the mini format that are not negative. For each of them except zero there is a negative twin.

| $E$ | True exponent | Numbers | Distance between neighbours |
|---|---|---|---|
| 0 | −2, no leading one | 0, 0.0625, 0.125, 0.1875 | 0.0625 |
| 1 | −2 | 0.25, 0.3125, 0.375, 0.4375 | 0.0625 |
| 2 | −1 | 0.5, 0.625, 0.75, 0.875 | 0.125 |
| 3 | 0 | 1, 1.25, 1.5, 1.75 | 0.25 |
| 4 | 1 | 2, 2.5, 3, 3.5 | 0.5 |
| 5 | 2 | 4, 5, 6, 7 | 1 |
| 6 | 3 | 8, 10, 12, 14 | 2 |

Study this table for a moment, because almost everything in the chapter can be seen in it. Each row covers one doubling, for example from 2 up to 4. Such a range is called a **binade**. Each binade contains the same count of numbers, four. Therefore the distance between neighbours doubles from row to row. Compared with the size of the numbers, however, the distance stays about the same: between one eighth and one quarter of the number.

Now our weight. It is 1, and we want to add 0.1. The update itself is not in the table. Its nearest neighbour is 0.125. The sum 1 + 0.125 = 1.125 is not in the table either. It lies exactly in the middle between 1 and 1.25. A common rule, which is explained below, chooses 1 in this case. The weight has not moved, and since the next step starts from the same weight, it will not move in a thousand steps. This is called **stagnation**.

```python
def values(e, f, top_is_special=True):
    """All numbers >= 0 of a format with e exponent bits and f fraction bits."""
    bias = 2 ** (e - 1) - 1
    rows = []
    for E in range(2 ** e - top_is_special):
        if E == 0:
            # Without the leading 1: zero and the subnormal numbers.
            rows.append([F / 2**f * 2.0 ** (1 - bias) for F in range(2**f)])
        else:
            rows.append([(1 + F / 2**f) * 2.0 ** (E - bias) for F in range(2**f)])
    return rows

for E, row in enumerate(values(3, 2)):
    print(f"E = {E:03b}:", row)

# FP4 (E2M1) gives the top exponent to ordinary numbers. E4M3 does this too,
# except for the very last bit pattern, which is NaN.
print("FP4 E2M1:", sum(values(2, 1, False), []))
print("E4M3 max:", sum(values(4, 3, False), [])[-2])
print("E5M2 max:", sum(values(5, 2), [])[-1])
```

The program lists the same rows. It works for every format, so you can also see all positive numbers of a format with four bits, and the largest numbers of two formats with eight bits. We come back to them soon.

### Normalized binary floating point

The general rule only replaces the numbers 3 and 2 by letters. A binary floating-point number stores a sign bit $s$, an exponent field $E$ of $e$ bits, and a fraction field $F$ of $f$ bits. Here $E$ and $F$ are read as ordinary whole numbers. For a **normal** number, one with the leading one, the value is

```math
x=(-1)^s\times\Big(1+\frac{F}{2^f}\Big)\times2^{E-\text{bias}},\qquad\text{bias}=2^{e-1}-1.
```

The factor $(-1)^s$ is +1 for $s=0$ and −1 for $s=1$. The bracket is the significand: $F$ counts steps of size $2^{-f}$ above 1. The last factor moves the point. In the mini format $e=3$ and $f=2$, the bias is $2^2-1=3$, and the bits 0 101 10 give $E=5$ and $F=2$. The value is $(1+\tfrac24)\cdot2^{5-3}=1.5\cdot4=6$.

The leading 1 of the significand is implicit, so a format with $f$ stored fraction bits has $p=f+1$ bits of **precision**. The mini format stores two fraction bits and has $p=3$. Always ask which of the two numbers is meant when somebody says "ten bits of mantissa".

The exponent sets the scale, that is, how large and how small numbers can be. This is the **dynamic range**. The significand sets the relative precision within each scale. Take the binade from $2^k$ up to $2^{k+1}$. The significand moves in steps of $2^{-f}$, and the last factor stretches these steps by $2^k$. So the numbers in this binade are equally spaced with the distance

```math
\text{spacing}=2^{k-f}.
```

In the mini format, the binade from 4 to 8 has $k=2$ and the spacing $2^{2-2}=1$, as in the table. This distance is also called one **ulp**, short for "unit in the last place", because it is what the last stored bit is worth. The spacing doubles in each successive binade. Floating point therefore has roughly constant relative resolution and highly non-uniform absolute resolution: numbers are dense near zero and sparse at large magnitude.

### Zero, subnormal numbers, infinity and NaN

The lowest and the highest value of the exponent field are reserved.

If all bits of $E$ are zero, the leading one is dropped, and the value is

```math
x=(-1)^s\times\frac{F}{2^f}\times2^{1-\text{bias}}.
```

For $F=0$ this is zero. The sign bit still exists, so there are two zeros, +0 and −0, which compare as equal. For $F\ne0$ these are the **subnormal** numbers. They fill the gap between zero and the smallest normal number with evenly spaced values. In the mini format they are 0.0625, 0.125 and 0.1875. They have fewer significant bits than normal numbers: 0.0625 is binary 0.01 times $2^{-2}$, with a single significant bit.

What are they good for? Without them, the smallest positive number would be 0.25, and the difference of the two stored numbers 0.3125 and 0.25, which is 0.0625, would be rounded to 0. A program could then test `x != y`, divide by `x - y`, and still divide by zero. With subnormal numbers a difference of two different numbers is never rounded to zero. Results fade out step by step instead of falling into a hole. This is called **gradual underflow**. **Underflow** in general means that a result is too small for the normal range. Some processors handle subnormal numbers slowly, and so some programs replace them by zero. This setting is called **flush to zero**. It can also be switched on by compiler options for fast mathematics.

If all bits of $E$ are one, the number is **infinity** when $F=0$, and **NaN**, "not a number", when $F\ne0$. Infinity is the result when a value is too large for the format, which is called **overflow**, and also the result of dividing a nonzero number by zero. NaN is the answer to a question without an answer. The following rules are worth knowing by heart, because debugging depends on them.

| Operation | Result | Reason |
|---|---|---|
| 1/0 | $\infty$ | the quotient grows without limit |
| $\infty+1$, $\ 2\cdot\infty$ | $\infty$ | still too large |
| $1/\infty$ | 0 | the quotient shrinks to zero |
| $\infty-\infty$, $\ 0/0$, $\ \infty/\infty$, $\ 0\cdot\infty$ | NaN | any answer could be right |
| $\sqrt{-1}$, $\ \log(-1)$ | NaN | no real answer |
| $\log 0$ | $-\infty$ | the limit from above |
| any calculation with NaN | NaN | the question stays open |
| NaN `==` NaN | false | so `x != x` is a test for NaN |

A comparison with NaN is false in each case, also `nan < 1` and `nan > 1`. Therefore the clamp `x if x < 1 else 1` turns NaN into 1, and the condition `if loss > limit: stop` never stops for a NaN loss. One should ask the other way around: continue only if the loss is finite.

### Machine epsilon and unit roundoff

The next representable number **above** 1 is $1+2^{-f}$, where $f$ is the number of stored fraction bits. The gap $2^{-f}$ is often called **machine epsilon**. In the mini format it is 0.25. The next number **below** 1 lies in the preceding binade from 1/2 to 1, where the spacing is half as large. In the mini format it is 0.875. At such a boundary, the distance that you need to move to round away from a stored value depends on the direction.

**Rounding to nearest** replaces a number by the closest number of the format. How large can the error be? Let the exact result $x$ lie between $2^k$ and $2^{k+1}$. The spacing there is $2^{k-f}$. The closest number is at most half a spacing away, so the absolute error is at most $2^{k-f-1}$. Now divide by $x$. Since $x$ is at least $2^k$, the relative error is at most

```math
\frac{2^{k-f-1}}{2^k}=2^{-f-1}=2^{-p}=u.
```

The exponent $k$ has cancelled. The bound is the same for large and small numbers. It is called the **unit roundoff** and is written $u$. It is half of machine epsilon. In the mini format $u=2^{-3}=0.125$: each rounding can change a number by up to one eighth of its size. The same argument applies to negative numbers with absolute values. Near zero the subnormal numbers have a fixed absolute spacing, and there the relative bound can fail. In the mini format 0.04 becomes 0.0625, an error of 56 percent, and 0.03 becomes 0, an error of 100 percent.

Some books and libraries write "machine epsilon" for $2^{-f}$ and others for $2^{-p}$. The factor two rarely matters, but say which one you mean. In this chapter epsilon is the gap above 1, as in `torch.finfo`, and $u$ is the largest relative error.

**Worked example.** In bfloat16, a format with $f=7$, the first value above 1 is $1+2^{-7}=1.0078125$. The midpoint is 1.00390625. If an exact real result is 1.003, it rounds to 1. If it is 1.004, it rounds up to 1.0078125. Below 1 the previous value is $1-2^{-8}=0.99609375$, and the midpoint is 0.998046875. The exact result 0.997 rounds down to 0.99609375. These examples round the final exact sum once. An implementation may round the operands as well.

### Ties, and when a counter stops

What if a number lies exactly in the middle, as 1.125 does between 1 and 1.25? We could always round such ties up. But then a long sum with many ties would drift upwards. The usual rule is **round to nearest, ties to even**: choose the neighbour whose last stored bit is 0. The number 1 has the fraction bits 00, and 1.25 has 01. So 1.125 becomes 1. The tie 1.375 lies between 1.25 (bits 01) and 1.5 (bits 10), so it becomes 1.5. Neighbours alternate between even and odd, and so ties go down about as often as they go up.

Now count in the mini format: 1, 2, 3, 4, 5, 6, 7, 8. The next step should give 9, the tie between 8 (bits 00) and 10 (bits 01). It becomes 8, and the counter stands still for ever. The general rule is simple. Every whole number up to $2^p$ can be stored, because up to there the spacing is at most one. Above $2^p$ the spacing is two, and $2^p+1$ is a tie. The even neighbour is $2^p$ itself, because its fraction bits are all zero.

In float16, $p=11$, and 2049 is halfway between 2048 and 2050. Round-to-nearest-even chooses 2048. In bfloat16 the same thing happens at 257. This is how a counter stored in low precision can stop incrementing even though the arithmetic keeps adding one.

The next program contains the function `fl`, which rounds to any of our formats. It is used by many later programs. Read its three steps: find the binade with `frexp`, calculate the spacing there, and round to a multiple of the spacing. The function `np.rint` rounds ties to the even whole number, and this is just the rule that we need. The program then follows our weight through ten updates of 0.1, and through 1,000 smaller updates of 0.003.

```python
import numpy as np

# name: (bits of precision p, exponent of the smallest normal number, largest)
FORMATS = {
    "mini": (3, -2, 14.0),
    "FP8 E4M3": (4, -6, 448.0),
    "BF16": (8, -126, (2 - 2.0**-7) * 2.0**127),
    "FP16": (11, -14, 65504.0),
    "FP32": (24, -126, (2 - 2.0**-23) * 2.0**127),
}

def fl(x, name):
    """Round float64 values to the format: nearest, ties to even."""
    p, emin, largest = FORMATS[name]
    x = np.asarray(x, dtype=np.float64)
    # np.frexp writes x = m * 2**k with 0.5 <= |m| < 1.
    exponent = np.maximum(np.frexp(x)[1] - 1, emin)
    spacing = 2.0 ** (exponent - p + 1)
    y = np.rint(x / spacing) * spacing
    return np.where(np.abs(y) > largest, np.copysign(np.inf, x), y)

print("format     0.1 is stored as       1/3 is stored as")
for name in FORMATS:
    print(f"{name:9s}  {float(fl(0.1, name)):<21.17g}  {float(fl(1/3, name)):.17g}")

# Ten updates of 0.1 to a weight that starts at 1. On paper it reaches 2.
for name in FORMATS:
    w = 1.0
    for _ in range(10):
        w = float(fl(w + fl(0.1, name), name))
    print(f"{name:9s} weight after ten updates: {w:.8g}")
# The same with updates of 0.003.
for name in FORMATS:
    w = 1.0
    for _ in range(1000):
        w = float(fl(w + fl(0.003, name), name))
    print(f"{name:9s} after 1000 updates of 0.003 (exact 4): {w:.6g}")

# Compare with PyTorch's own conversion on 200,000 numbers of all sizes.
import torch
x = np.random.default_rng(0).standard_normal(200_000)
x = (x * 10.0 ** np.linspace(-9, 4, 200_000)).astype(np.float32)
for name, dtype in (("BF16", torch.bfloat16), ("FP16", torch.float16)):
    library = torch.tensor(x).to(dtype).double().numpy()
    assert np.array_equal(fl(x, name), library)
```

| Format | Weight 1 after ten updates of 0.1 (exact: 2) | Weight 1 after 1,000 updates of 0.003 (exact: 4) |
|---|---|---|
| mini | 1 | 1 |
| FP8 E4M3 | 2 | 1 |
| BF16 | 2.015625 | 1 |
| FP16 | 1.996094 | 4.57 |
| FP32 | 2.0000002 | 4.00002 |

The first column shows nothing alarming except for the mini format. The second column shows two different kinds of damage. In E4M3 and BF16 the weight does not move at all: 0.003 is below half of the spacing at 1. In FP16 it moves, but too far. Between 2 and 4 the spacing of FP16 is about 0.00195, and 0.003 is about one and a half spacings. Each time it is rounded up to two spacings, always in the same direction. So an error can also have a system, and then it does not average out. We will need this observation when we discuss how errors add up.

The last lines of the program compare our function with the conversion in PyTorch on 200,000 numbers of very different sizes. Both agree on each of them.

### The formats used in machine learning

In tables we write 2.2e-16, as programs do, for $2.2\times10^{-16}$, and 1.8e308 for $1.8\times10^{308}$.

| Format | Exponent, fraction bits | Precision $p$ | $\epsilon_{\text{mach}}$ | Largest finite | Smallest normal |
|---|---|---|---|---|---|
| FP64 | 11, 52 | 53 | 2.2e-16 | 1.8e308 | 2.2e-308 |
| FP32 | 8, 23 | 24 | 1.19e-7 | 3.4e38 | 1.18e-38 |
| TF32 (compute only) | 8, 10 | 11 | 9.8e-4 | 3.4e38 | 1.18e-38 |
| FP16 | 5, 10 | 11 | 9.8e-4 | 65,504 | 6.1e-5 |
| BF16 | 8, 7 | 8 | 7.8e-3 | 3.39e38 | 1.18e-38 |
| FP8 E4M3 | 4, 3 | 4 | 0.125 | 448 | 1.56e-2 |
| FP8 E5M2 | 5, 2 | 3 | 0.25 | 57,344 | 6.1e-5 |

FP32 is also called float32 or single precision, FP64 double precision, FP16 half precision, and BF16 bfloat16. The name E4M3 says it directly: four exponent bits, three mantissa bits. The formats FP64, FP32 and FP16 are defined in the standard IEEE 754, which also defines how operations round.

You can derive each row. Take FP16. With $e=5$ the bias is $2^4-1=15$. The field $E$ runs from 1 to 30 for normal numbers, because 0 and 31 are reserved. The smallest normal number is $2^{1-15}=2^{-14}\approx6.1\times10^{-5}$. The largest has $E=30$ and all ten fraction bits set: $(2-2^{-10})\cdot2^{15}=65{,}536-32=65{,}504$. The smallest positive subnormal number is $2^{-10}\cdot2^{-14}=2^{-24}\approx5.96\times10^{-8}$.

How many decimal digits is this? A format with $u=2^{-p}$ distinguishes about $p\log_{10}2\approx0.3p$ decimal digits. That is about 7 digits for FP32, 3 for FP16 and 2 to 3 for BF16.

**FP16 against BF16.** Both have 16 bits and spend them differently. FP16 has three more fraction bits than BF16, and so it is eight times finer. But its range is far smaller. Its largest finite value is 65,504. A number above it still rounds to 65,504 as long as it is closer to it than to the next step 65,536, which does not exist any more. The middle is 65,520, and this tie already goes to infinity. So $e^z$ in FP16 first overflows at $z=\ln65520\approx11.09$, and a squared activation of 256 overflows. At the lower end, magnitudes below half of the smallest subnormal number round to zero under ideal rounding to nearest, while flush-to-zero paths of a device can discard the whole subnormal range.

BF16 and FP32 both use an 8-bit exponent with the same bias. So they share the smallest positive normal number $2^{-126}$. The shorter significand of BF16 makes its largest finite value slightly smaller. Its smallest positive subnormal number is $2^{-133}$, against $2^{-149}$ for FP32.

Why did BF16 largely replace FP16 for training on hardware that supports it? The two kinds of damage are different. When a value leaves the range, the result is infinity or zero, at once and completely. When the precision is low, each result is a little wrong, and training often tolerates this. BF16 avoids the first kind. A second reason is convenience: BF16 is the upper half of an FP32 number, so converting means dropping the low 16 bits, with rounding. We will see below that for one kind of training, reinforcement learning of language models, researchers have argued for the way back to FP16.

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

The program prints the limits of five formats as PyTorch knows them. Then it repeats four of our hand calculations: 2049 becomes 2048 in FP16 and 257 becomes 256 in BF16, 1 + 0.003 stays at 1 and 1 + 0.004 becomes 1.0078 in BF16, and 65,520 becomes infinity in FP16.

### A float32 product that is not calculated in float32

**TF32** is not a storage format but a way of calculating. The matrix units of NVIDIA GPUs since the Ampere generation can take FP32 inputs, round them to 10 fraction bits, multiply, and add the products in FP32. This makes FP32 programs much faster, with the precision of FP16 for the inputs and the range of FP32. The data type of the result is still float32. So a program can print `torch.float32` and nevertheless have lost 13 bits of each factor.

In PyTorch the switch for matrix products is `torch.backends.cuda.matmul.allow_tf32`, or `torch.set_float32_matmul_precision("high")`. The documentation that we read for this edition (version 2.16) says that this flag is off by default for matrix products, while the corresponding flag for convolutions, `torch.backends.cudnn.allow_tf32`, is **on** by default. It also says that newer settings named `fp32_precision` are to replace both. In its example with two random matrices of size 10240×10240 on an A100, TF32 is about seven times faster, and the largest error of an entry rises to 0.17. The result of a "float32" program therefore depends on a flag, and this matters when numbers from two machines are compared.

### Eight bits and four bits: small formats need a scale

The two FP8 formats divide seven bits (the eighth is the sign) in two ways. E4M3 has more precision and is typically used for weights and activations in the forward pass. E5M2 has more range and is typically used for gradients.

Why is the largest number of E4M3 448? Work it out with the rules. The bias is $2^3-1=7$. If the top exponent $E=15$ were reserved, as in the other formats, the largest number would have $E=14$ and the significand 1.875, which gives $1.875\cdot2^7=240$. This is a small range. The designers of E4M3 therefore gave up infinity and used $E=15$ for ordinary numbers too, except for one bit pattern, the one with all three fraction bits set, which is NaN. The largest remaining significand is 1.75, and $1.75\cdot2^8=448$. Libraries write `fn` for such a variant, for "finite only, with NaN". E5M2 keeps infinities, and its largest number is $1.75\cdot2^{15}=57{,}344$.

A format without infinity must do something with a number that is too large. Two conventions exist. In the **saturating** mode it becomes the largest number, here 448. In the other mode it becomes NaN. PyTorch's direct conversion does the second: 464 becomes 448, by the tie rule, and 465 becomes NaN. Code for FP8 therefore clamps the values before it converts them.

**FP4** in the version E2M1 has only two exponent bits and one fraction bit. The bias is 1. No pattern is reserved at the top. The positive numbers, printed by our first program, are 0.5, 1, 1.5, 2, 3, 4 and 6. With zero and the signs there are fifteen different values.

Because these ranges are tiny, FP8 and FP4 are never used without a **scale**. Each tensor, or each block of a tensor, carries a scale factor in a format with more range. The stored number is the true number divided by the scale, and the scale is chosen so that the values fill the range of the small format. Chapter 40 describes how FP8 training chooses the scales.

**Block-scaled formats** use one scale for a small group of neighbours. The OCP microscaling (MX) formats store blocks of 32 elements in FP8, FP6, FP4 or INT8 with one shared 8-bit scale, which is a power of two. NVIDIA's NVFP4 uses blocks of 16 elements in FP4 with an FP8 scale for each block and an FP32 scale for the tensor. A shared scale for a small block follows the local size of the numbers, and the few bits of each element can be spent on relative precision.

**A block by hand.** Let the block be $(5,\ 0.3,\ -1.2,\ 0.1)$, and let the scale be a power of two. The largest number of FP4 is 6, so the scale 1 works. Rounding each number to the FP4 list gives $(4,\ 0.5,\ -1,\ 0)$. Here 5 is a tie between 4 and 6 and goes to 4, whose last bit is 0. The number 0.1 is lost. Now move the 5 to another block. The largest of the remaining three is 1.2, and the scale 1/4 fits: divided by the scale the numbers are $(1.2,\ -4.8,\ 0.4)$, rounded $(1,\ -4,\ 0.5)$, and multiplied by the scale again $(0.25,\ -1,\ 0.125)$. The 0.1 has survived as 0.125. One large number spoils its whole block, and that is why small blocks help. The section on error analysis makes this precise.

Our mini format, by the way, is almost a real one. The microscaling standard contains an FP6 element with three exponent and two fraction bits, called E3M2. It has the same small numbers as our table. The only difference is that it does not reserve the top exponent, so it has four more numbers, up to 28.

## Rounding error and its propagation

### The standard model

We now know which numbers exist. The next question is what the machine does when the result of an operation is not one of them. The standard IEEE 754 gives a simple promise for the operations $+,-,\times,\div$ and $\sqrt{}$. The result must be the same as if the machine had first calculated the exact result, with infinitely many digits, and then rounded it once. This is called **correct rounding**.

Write $\mathrm{fl}(\cdot)$ for "rounded to the format", and let the small circle in $x\circ y$ stand for any of the four operations. We found above that rounding to nearest changes a number by a relative amount of at most $u$. So if no overflow or underflow occurs,

```math
\mathrm{fl}(x\circ y)=(x\circ y)(1+\delta),\qquad|\delta|\le u.
```

This line is the **standard model** of floating-point arithmetic. The number $\delta$ is the relative error of this one operation. We usually do not know it, but we know its largest size. All error bounds in this chapter are built from this line.

**Example.** In the mini format, $\mathrm{fl}(1+0.125)=1$. The exact sum is 1.125, and $1=1.125\thinspace (1+\delta)$ gives $\delta=-1/9\approx-0.111$. This is indeed smaller in size than $u=0.125$. Losing the whole update is thus no violation of the promise. The machine promised a good sum. It never promised a good *change* of the weight.

Functions such as `exp` and `log` are not covered by the promise. Good libraries are usually accurate to one or two units in the last place, but they are not necessarily correctly rounded. Fast versions for GPUs, such as `__expf` in CUDA, are less accurate still. Different libraries can therefore return different last bits for the same input.

**Another way to round.** Rounding to nearest breaks ties toward the value with an even last bit. This avoids the systematic drift of always rounding halves up. **Stochastic rounding** goes further and uses chance. Let $x$ lie between the neighbours $a$ and $b$, with $a\le x\le b$ and $a< b$. Choose $b$ with the probability $(x-a)/(b-a)$, and $a$ otherwise. The closer $x$ is to $b$, the more likely $b$ becomes. For our weight, $x=1.1$ lies between 1 and 1.25. The probability of going up is 0.1/0.25 = 0.4. On average the result is

```math
0.4\cdot1.25+0.6\cdot1=1.1 .
```

The same calculation with letters gives

```math
a+(b-a)\cdot\frac{x-a}{b-a}=a+(x-a)=x .
```

The average is exactly right. So repeated tiny updates, which rounding to nearest would throw away one after the other, survive on average. This is why stochastic rounding makes weight updates in low precision possible (Chapter 5). We return to it at the end of the chapter, with its variance and its limits.

### Guard digits, and one rounding instead of two

How can hardware round the exact result when it cannot store it? It keeps a few additional bits during the operation, the **guard digits**. Take the mini format and calculate 1 − 0.875. To subtract, the smaller number must be shifted to the exponent of the larger one: 0.875 is binary 1.11 times $2^{-1}$, and shifted it is 0.111 times $2^0$. This has three bits after the point, but the format has only two. Without a guard digit the hardware would drop the last bit, calculate 1.00 − 0.11 in binary, and return 0.25. The right answer is 0.125, so the result would be wrong by 100 percent. With one additional bit during the subtraction the result is exact. Correct rounding for every input needs three such bits, usually called guard, round and sticky. The sticky bit only remembers whether anything nonzero was shifted out further to the right. That is enough to tell a tie from a number just above a tie.

A **fused multiply-add**, or FMA, calculates $ab+c$ with one rounding at the end instead of one rounding for the product and another for the sum. It is the basic step of every matrix product, so it is worth knowing what it changes. Let $x=1+2^{-6}$ in FP16. The exact square is $1+2^{-5}+2^{-12}$. The last term does not fit into the 11 bits, so the stored square is $y=1+2^{-5}$. Now calculate $x\cdot x-y$. With two roundings, the product is rounded to $y$ and the difference is 0. With an FMA the whole product takes part, and the result is $2^{-12}\approx0.000244$, the exact answer. So an FMA can recover the rounding error of a product. It also means that two correct programs, one with FMA and one without, can differ.

The error of a *sum* can be recovered too, with a few ordinary operations. This trick is called **TwoSum**, and it is the idea behind Kahan's method below.

```python
def two_sum(a, b, name):
    """The rounded sum and its exact rounding error, with rounded steps only."""
    r = lambda v: float(fl(v, name))
    s = r(a + b)
    b_seen = r(s - a)
    a_seen = r(s - b_seen)
    return s, r(r(a - a_seen) + r(b - b_seen))

print("mini, 1 + 0.125:", two_sum(1.0, 0.125, "mini"))
print("FP16, 2048 + 1: ", two_sum(2048.0, 1.0, "FP16"))

# One rounding (fused) against two: x*x - y with x = 1 + 2**-6 in FP16.
x = 1 + 2.0**-6
y = float(fl(x * x, "FP16"))
two = float(fl(fl(x * x, "FP16") - y, "FP16"))
one = float(fl(x * x - y, "FP16"))
print("x*x - y: two roundings", two, " fused", one, " exact", x * x - y)
```

In the first line of the output the mini format adds 1 and 0.125. The stored sum is 1, and the function also returns the lost part, 0.125, exactly. In the second line FP16 loses a 1 when it is added to 2048, and again the function finds it.

Rounding twice has one more trap. Suppose a value is first rounded to a middle format and then to a small one. Take the decimal number 3.4999 and round it to one decimal, which gives 3.5, and then to a whole number, which gives 4. The direct way gives 3. This is **double rounding**. It can happen on the way from FP64 over FP32 to BF16, and it is one reason why two conversions of the same number may differ in the last bit.

### Forward error, backward error, and conditioning

Suppose a program should calculate $y=f(x)$ and returns $\hat y$ instead. The hat marks a computed value. There are two ways to say how wrong it is.

The **forward error** is the distance from the right answer, $|\hat y-y|$, or this distance divided by $|y|$. It is what we care about in the end.

The **backward error** asks something else: for which input would $\hat y$ be the exact answer? Formally, it is the size of the smallest change $\Delta x$ such that $\hat y=f(x+\Delta x)$. If this change is tiny, the program has solved a problem that is almost the one we gave it. Our input was probably rounded or measured anyway, so we cannot ask for more. An algorithm is **backward stable** if its relative backward error is a small multiple of $u$. It computes the exact answer to a nearby problem.

**Example.** The square root of 2 is 1.41421... A program returns 1.4. The forward error is 0.01421. The backward error follows from $1.4^2=1.96$: the value 1.4 is the exact square root of 1.96, so $\Delta x=-0.04$. Relative to the input this is 2 percent, and the relative forward error is 0.01421/1.41421 = 1 percent. The square root has halved the error.

This factor between the two errors is what we want in general. Let $x$ and $f(x)$ be nonzero, and let $f$ have a derivative $f'$. For a small change of the input,

```math
f(x+\Delta x)-f(x)\approx f'(x)\thinspace \Delta x .
```

Divide both sides by $f(x)$ to get the relative error of the output. On the right, multiply and divide by $x$, so that the relative error of the input appears:

```math
\frac{f(x+\Delta x)-f(x)}{f(x)}\approx\frac{x\thinspace f'(x)}{f(x)}\cdot\frac{\Delta x}{x}.
```

The factor in front, with absolute values, is the local **condition number** $\kappa_f(x)$, and

```math
\text{relative forward error}\lesssim\kappa_f(x)\times\text{relative backward error},\qquad\kappa_f(x)=\Big|\frac{xf'(x)}{f(x)}\Big|.
```

For the square root, $f'(x)=1/(2\sqrt x)$, so $\kappa=x/(2\sqrt x\sqrt x)=\tfrac12$. This explains the halving in the example. For the logarithm, $f'(x)=1/x$ and $\kappa=1/|\ln x|$. This is harmless for $x=100$, but near $x=1$ the logarithm is almost zero and $\kappa$ is huge. For the exponential, $\kappa=|x|$, so $e^{80}$ multiplies a relative input error by 80. For the difference $f(x)=1-x$, $\kappa=|x/(1-x)|$, which explodes near $x=1$.

The condition number belongs to the *problem*, not to the program. No program can give a good answer for $1-x$ when the stored $x$ is already wrong and close to 1. The backward error belongs to the *algorithm*. A bad result can come from a sensitive problem, from an unstable algorithm, or from both, and it is good practice to say which one it is.

```python
u = 2.0**-24
print("function      x         condition   predicted u*cond   largest measured")
cases = {
    "sqrt(x)": (np.sqrt, lambda x: 0.5, 2.0),
    "log(x)": (np.log, lambda x: 1 / abs(np.log(x)), 1.0001),
    "1 - x": (lambda x: 1 - x, lambda x: abs(x / (1 - x)), 0.9999),
    "exp(x)": (np.exp, lambda x: abs(x), 80.0),
}
rng = np.random.default_rng(1)
for label, (f, cond, x0) in cases.items():
    x = x0 * (1 + 1e-7 * rng.random(20_000))
    # The only error here is the rounding of the input to float32.
    y = f(np.float64(np.float32(x)))
    worst = np.max(np.abs(y - f(x)) / np.abs(f(x)))
    k = cond(x0)
    print(f"{label:8s}  {x0:8g}  {k:10.4g}  {u * k:14.2e}  {worst:18.2e}")
```

| Function at $x$ | Condition | Predicted error $u\kappa$ | Largest measured error |
|---|---|---|---|
| square root at 2 | 0.5 | 2.98e-8 | 2.98e-8 |
| logarithm at 1.0001 | 10,000 | 5.96e-4 | 5.96e-4 |
| $1-x$ at 0.9999 | 9,999 | 5.96e-4 | 2.98e-4 |
| exponential at 80 | 80 | 4.77e-6 | 3.81e-6 |

In this program only the input is rounded to FP32. The function itself is calculated in FP64. The prediction is an upper limit, and each measured error stays at or below it. For $1-x$ only half of the limit is reached, because the numbers just below 1 lie twice as close together as those just above 1.

An **ill-conditioned** problem, one with a large condition number, can turn a small backward error into a large forward error. The condition number bounds the worst local amplification. A particular perturbation may be much less damaging. Chapter 1 gave the version for linear systems, $\kappa(A)=\sigma_{\max}/\sigma_{\min}$, the ratio of the largest and the smallest singular value of the matrix.

A useful example is least squares, where we look for the weights that fit a table $A$ of features to targets. The textbook formula uses $A^\top A$ (the "normal equations"). If the matrix $A$ has full column rank and singular values $\sigma_i$, the eigenvalues of $A^\top A$ are $\sigma_i^2$. The condition number is therefore squared: $\kappa(A^\top A)=\kappa(A)^2$. With $\kappa(A)=10^4$ in FP32, the squared value $10^8$ is larger than $1/u\approx1.7\times10^7$, and no digit of the answer is safe. The Cholesky method solves the system with $A^\top A$ stably, but stability with respect to *that* system does not mean a small change of the original data. The method of Householder QR never forms $A^\top A$ and works with $\kappa(A)$ itself as long as the fit is good.

### Catastrophic cancellation

Subtracting two nearly equal computed numbers cancels their shared leading digits. What remains may be mostly error. Imagine two prices that are each known to three digits, 7.28 and 7.27. Their difference 0.01 looks clean, but each price may be off by 0.005, so the true difference may lie anywhere between 0 and 0.02.

The subtraction itself is innocent. For positive floating-point numbers within a factor of two of each other, it is even exact, when the format has subnormal numbers. This is **Sterbenz's lemma**. The reason is easy to see in the mini format. Take 7 and 4. Both are whole multiples of the spacing 1, and their difference 3 is a smaller multiple of the same spacing, so it fits. The damage comes from errors that are *already in* the operands. The subtraction only exposes them.

How large does the relative error become? Let $a$ and $b$ each carry a relative error of up to $u$. Then $a-b$ carries an absolute error of up to $u(|a|+|b|)\approx2u|a|$. If the difference is $10^k$ times smaller than $a$, the relative error of the result is of order $10^ku$. In words: cancelling $k$ digits costs $k$ digits.

### The variance: a formula that fails

The most important example of cancellation in machine learning is the variance. The formula $\mathop{\mathrm{Var}}\nolimits (X)=\mathbb E[X^2]-\mathbb E[X]^2$ is exact on paper. The first term is the mean of the squares, the second the square of the mean.

Take the data 100, 101, 102 and a decimal machine that stores three digits. The true mean is 101 and the true variance is (1 + 0 + 1)/3 = 0.667. The squares are 10,000, 10,201 and 10,404, stored as 10,000, 10,200 and 10,400. Their mean is 10,200. The square of the mean is 10,201, stored as 10,200. The difference is 0. All information about the variance was in the digits that were cut off.

Real data show the same. For observations close to $10^4$ with a standard deviation of about one, both terms are close to $10^8$. In float32, adjacent values near $10^8$ are 8 apart, so a true difference near 1 can be hidden by rounding. Subtracting the two computed terms can even give a negative variance, and its square root is then NaN.

### Two passes, or one pass with Welford's method

**Two passes.** First calculate the mean. Then go through the data again and average the squared distances from it. Now the subtraction $x_i-\text{mean}$ happens *before* squaring, on numbers that carry almost no error yet. In the example the distances are −1, 0 and 1, and the variance is 0.667.

**One pass, Welford's method.** If the data come as a stream, or if a second pass over memory is too slow, we can keep three numbers and correct them with each new observation: the number of observations $n$, their mean $\mu_n$, and the sum of squared deviations $`M_n=\sum_{i=1}^n(x_i-\mu_n)^2`$. Begin with $\mu_1=x_1$ and $M_1=0$. When the observation $x_n$ arrives, with $n\ge2$, let $\delta=x_n-\mu_{n-1}$ be its distance from the old mean.

*The mean.* The sum of the old observations is $(n-1)\mu_{n-1}$. The new sum is $(n-1)\mu_{n-1}+x_n=n\mu_{n-1}+\delta$. Divide by $n$:

```math
\mu_n=\mu_{n-1}+\frac{\delta}{n}.
```

*The old observations.* Their deviations are now measured from a mean that has moved by $\delta/n$. The deviation of an old point was $d_i$ and is now $d_i-\delta/n$. Square and add over the $n-1$ old points:

```math
\sum_i\Big(d_i-\frac\delta n\Big)^2=\sum_id_i^2-\frac{2\delta}{n}\sum_id_i+(n-1)\frac{\delta^2}{n^2}.
```

The first sum is $M_{n-1}$. The middle sum is zero, because deviations from the mean always add to zero. So the old points contribute $M_{n-1}+(n-1)\delta^2/n^2$.

*The new observation.* It lies $x_n-\mu_n=\delta-\delta/n=\delta(1-1/n)$ from the new mean, and contributes $\delta^2(1-1/n)^2$.

*Add both.* With $1-1/n=(n-1)/n$, the two corrections are

```math
\delta^2\Big(\frac{n-1}{n^2}+\frac{(n-1)^2}{n^2}\Big)=\delta^2\thinspace \frac{(n-1)\thinspace n}{n^2}=\delta^2\Big(1-\frac1n\Big).
```

Since $\delta(1-1/n)$ is just $x_n-\mu_n$, the result can be written in the form that programs use:

```math
M_n=M_{n-1}+\delta^2(1-1/n)
=M_{n-1}+(x_n-\mu_{n-1})(x_n-\mu_n).
```

This is Welford's update. Each new term is a product of one deviation from the old mean and one from the new mean. Both have the same sign, so $M_n$ never decreases and never becomes negative. The variance with divisor $n$ is $M_n/n$. To estimate the variance of a population from independent observations, the usual unbiased estimate divides by $n-1$ instead, for $n\ge2$.

### Merging two summaries

GPUs and clusters calculate the statistics of parts in parallel. How do two summaries become one? Let the counts be $n_a,n_b$, the means $\mu_a,\mu_b$, and the sums of squared deviations $M_a,M_b$. Let $\Delta=\mu_b-\mu_a$ and $n=n_a+n_b$. The common mean is the weighted mean, and it can be written as a step from $\mu_a$ towards $\mu_b$:

```math
\mu=\frac{n_a\mu_a+n_b\mu_b}{n}=\mu_a+\frac{n_b}{n}\Delta .
```

So the mean of part $a$ is moved by $(n_b/n)\Delta$, and the mean of part $b$ by $-(n_a/n)\Delta$. For each part we use again that deviations from the own mean add to zero. A move by $c$ adds (number of points) times $c^2$. Therefore $M=M_a+M_b$ plus the correction

```math
n_a(\mu_a-\mu)^2+n_b(\mu_b-\mu)^2
=\Delta^2\frac{n_a n_b^2+n_b n_a^2}{n^2}
=\Delta^2\frac{n_a n_b}{n}.
```

In the last step $n_an_b$ was taken out of the numerator, which leaves $n_b+n_a=n$. With one point in part $b$ the merge is Welford's update: $n_b=1$, $n_a=n-1$, and the correction is $\delta^2(n-1)/n$.

In exact arithmetic the merge gives the same statistic as one pass over all data. In floating point a tree of merges can differ in the low bits from a serial update. An empty part has no counts and no squared deviations, and leaves the other summary unchanged. A program should test for it, since $n=0$ would divide by zero.

**Worked example.** Split (2, 4, 8) into (2, 4) and (8). The first batch has $\mu_a=3$ and $M_a=2$. The second has $\mu_b=8$ and $M_b=0$. The merged mean is $3+\tfrac13\cdot5=14/3$. The merged sum is $2+0+(8-3)^2\cdot2\cdot1/3=56/3$. Thus the mean squared deviation is 56/9, and the sample variance with divisor two is 28/3.

### The methods compared

The program shifts the same noise by a growing constant and calculates its variance in float32 in four ways.

```python
def summary(x):
    """Count, mean and sum of squared deviations, every step in float32."""
    n, mean, M = 0, np.float32(0), np.float32(0)
    for v in x:
        n += 1
        delta = v - mean
        mean = mean + delta / np.float32(n)
        M = M + delta * (v - mean)
    return n, mean, M

def merge(a, b):
    na, mean_a, Ma = a
    nb, mean_b, Mb = b
    n = na + nb
    delta = mean_b - mean_a
    mean = mean_a + delta * np.float32(nb / n)
    return n, mean, Ma + Mb + delta * delta * np.float32(na * nb / n)

noise = np.random.default_rng(3).standard_normal(8192)
print("mean      exact     E[x^2]-E[x]^2   two passes   Welford   8 merged parts")
for centre in (0.0, 1e2, 1e3, 1e4, 1e5):
    x = (centre + noise).astype(np.float32)
    exact = x.astype(np.float64).var()
    naive = np.mean(x * x) - np.mean(x) ** 2
    two_pass = np.mean((x - np.mean(x)) ** 2)
    n, _, M = summary(x)
    parts = [summary(p) for p in np.split(x, 8)]
    while len(parts) > 1:
        parts = [merge(a, b) for a, b in zip(parts[::2], parts[1::2])]
    print(f"{centre:8.0f}  {exact:.6f}  {naive:13.6f}  {two_pass:10.6f}"
          f"  {M / n:9.6f}  {parts[0][2] / n:9.6f}")
```

| Mean of the data | Exact variance | $\mathbb E[X^2]-\mathbb E[X]^2$ | Two passes | Welford | Eight merged parts |
|---|---|---|---|---|---|
| 0 | 1.008512 | 1.008512 | 1.008512 | 1.008513 | 1.008512 |
| 100 | 1.008512 | 1.008050 | 1.008512 | 1.008513 | 1.008512 |
| 1,000 | 1.008512 | 1.000970 | 1.008512 | 1.008533 | 1.008511 |
| 10,000 | 1.008511 | −2.593759 | 1.008511 | 1.008419 | 1.008604 |
| 100,000 | 1.008523 | 1024 | 1.008530 | 1.009725 | 1.010134 |

The textbook formula loses one digit after the other, then gives a negative number and finally 1024. The other three keep at least two correct digits even when the mean is 100,000 times larger than the standard deviation. The two passes are the most accurate. Welford and the merge depend on the running mean, which is itself rounded: near 100,000 the spacing of float32 is 0.0078, and this uncertainty enters each $\delta$. If you need more, subtract any rough guess of the mean from all data first. A shift by a constant does not change the variance.

### The quadratic formula

The equation $x^2+bx+c=0$ has the two solutions

```math
x=\frac{-b\pm\sqrt{b^2-4c}}{2}.
```

Let $b$ be positive and $b^2$ much larger than $|c|$. Then the root is nearly $b$, and the solution with the plus sign subtracts nearly equal numbers. Take $b=100$ and $c=1$ on a decimal machine with three digits. Then $b^2-4c=9996$ is stored as 10,000, its root is 100, and the solution becomes (−100 + 100)/2 = 0. The right answer is about −0.010001. In FP64 the same happens for larger numbers. With $b=10^8$, the laboratory of this chapter gets $-7.45\times10^{-9}$ instead of $-10^{-8}$, an error of 25 percent.

The other solution has no cancellation, since both of its terms have the same sign. So calculate the larger one first and get the smaller one from the fact that the product of the two solutions is $c$. (Multiply out $(x-x_1)(x-x_2)$ to see this.)

```math
x_1=\frac{-b-\mathrm{sign}(b)\sqrt{b^2-4c}}{2},\qquad x_2=\frac{c}{x_1}.
```

On the three-digit machine this gives $x_1=-100$ and $x_2=1/(-100)=-0.01$, which is right to three digits.

The general lesson: when a formula subtracts nearly equal quantities, look for an algebraically equivalent form that does not. The stable formulas for softmax and cross-entropy below follow the same idea.

### Non-associativity and reproducibility

For real numbers $(a+b)+c=a+(b+c)$. This rule is called associativity, and floating-point addition does not have it. In the mini format, add 0.125 to 1 and then 0.125 again. The first addition returns 1, and so does the second. But if the two small numbers are added first, they give 0.25, and 1 + 0.25 = 1.25 is stored exactly. The order decides whether the small numbers can join forces before they meet the large one.

In float32 the numbers are larger, but the effect is the same. The spacing at $10^8$ is 8. So $(10^8+1)-10^8=0$, because $10^8+1$ rounds to $10^8$. Also $10^8+(1-10^8)$ returns 0, because $1-10^8$ rounds to $-10^8$. But $(10^8-10^8)+1=1$.

The order of a sum changes its result, and in a parallel program the order depends on how the work was divided: on the number of threads, blocks or devices, and on the algorithm that combines their partial sums. The next program adds the same 4,096 numbers as if they were spread over 1, 2, 4, 8 or 16 devices, and then in 1,000 random orders.

```python
import math

rng = np.random.default_rng(4)
g = (rng.standard_normal(4096) * 10.0 ** rng.uniform(-4, 1, 4096)).astype(np.float32)

def reduce_on(devices, values):
    """Each device adds its part in order, then the partial sums are added."""
    parts = [np.cumsum(p)[-1] for p in np.split(values, devices)]
    return np.cumsum(np.array(parts, dtype=np.float32))[-1]

exact = math.fsum(g.astype(np.float64))
print(f"exact sum: {exact:.9f}")
for devices in (1, 2, 4, 8, 16):
    print(f"{devices:2d} devices: {reduce_on(devices, g):.9f}")
orders = {float(np.cumsum(rng.permutation(g))[-1]) for _ in range(1000)}
print("1000 random orders give", len(orders), "different float32 sums")

# A sum that cannot depend on the order: round to a fixed grid, add integers.
grid = 2.0**-30
def grid_sum(values):
    return int(np.sum(np.rint(values.astype(np.float64) / grid).astype(np.int64)))
totals = {grid_sum(rng.permutation(g)) for _ in range(1000)}
print("on the grid:", len(totals), "result,", f"{totals.pop() * grid:.9f}")
```

| How the sum was formed | Result |
|---|---|
| exact | −106.427586052 |
| 1 device | −106.427795410 |
| 8 devices | −106.427581787 |
| 16 devices | −106.427528381 |
| 1,000 random orders | 109 different results |
| on a grid, 1,000 random orders | always −106.427586049 |

None of these results is a mistake. They agree in the first six digits, which is what float32 can promise. But they are not equal bit by bit.

The last line shows that a sum can be made independent of the order. The program rounds each number to a multiple of $2^{-30}$, a fixed grid, and adds the multiples as 64-bit whole numbers. Addition of whole numbers *is* associative, as long as nothing overflows. The price is a grid that must fit the data: numbers below the grid are lost, and very large numbers would overflow. Methods for **reproducible summation** used in scientific computing refine this idea with several grids. A recent work on reinforcement learning, Unimatch, also turns the additions between GPUs into additions of whole numbers for this reason.

Several consequences for training follow directly. The same model can produce results that differ in the last bits on 8 and on 16 GPUs. Atomic floating-point additions on GPUs, used in some scatter and backward kernels, add in the order in which the threads arrive, and this order changes from run to run. A library may choose different algorithms on different hardware, in different versions, or when several streams run at the same time. Small differences then grow through nonlinear training, so two runs that differ only in the order of a reduction can end with visibly different losses.

Setting a random seed controls pseudorandom numbers, not these effects. What does help is described in the section on reproducibility below. For scientific comparisons, the practical answer is to report the variation across seeds (Chapter 4) rather than to rely on bitwise reproducibility.

### Summation algorithms

Since most of machine learning consists of sums, it pays to know three ways of adding $n$ numbers.

**One after the other.** A running sum $s$ takes in each number in turn. This is called recursive summation. Each addition can err by up to $u$ times the current partial sum. A partial sum is never larger than $\sum_i|x_i|$, and there are $n-1$ additions. So the total error is at most about

```math
(n-1)\thinspace u\sum_i|x_i| .
```

The bound grows linearly with $n$. If the single errors behave like independent random numbers, they partly cancel, and the error grows only like $\sqrt n$. Both statements are proved in the section on error analysis.

A float32 accumulator that adds $10^8$ ones stops at $2^{24}$, which is 16,777,216, because adding 1 to $2^{24}$ rounds back down. This is our stagnating weight again, in large.

**In pairs.** Add neighbours, then add neighbouring sums, and so on, like the matches of a tournament. With eight numbers there are three rounds, with a million numbers twenty. This is **pairwise** or tree summation. Each number now takes part in only $\log_2n$ additions, so the bound is about $u\log_2n\sum_i|x_i|$. It is also exactly the shape of a parallel reduction. So a GPU reduction is usually *more* accurate than a simple serial loop, not less.

**With a memory for what was lost.** Kahan's **compensated summation** keeps a second number $c$ that holds the low-order part lost in the last addition, and gives it back in the next step:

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

Follow it by hand with our weight. The mini format has the weight $s=1$, the correction $c=0$, and the stored update is 0.125.

| Step | $y=x-c$ | $s+y$ exactly | stored $t$ | new $c=(t-s)-y$ |
|---|---|---|---|---|
| 1 | 0.125 | 1.125 | 1 | (1 − 1) − 0.125 = −0.125 |
| 2 | 0.125 + 0.125 = 0.25 | 1.25 | 1.25 | 0.25 − 0.25 = 0 |
| 3 | 0.125 | 1.375 | 1.5 | 0.25 − 0.125 = 0.125 |
| 4 | 0.125 − 0.125 = 0 | 1.5 | 1.5 | 0 |

The weight itself cannot move by 0.125. But the correction remembers the lost update, and in step 2 both together are large enough. In step 3 the tie is rounded up, too far, and the correction remembers this as well. After four updates the weight is 1.5, exactly 1 + 4·0.125. The same six bits that lost every update now lose none. An optimizer can use this trick with a second low-precision buffer per weight.

The standard bound for the error of Kahan's method is, to leading order,

```math
\bigl(2u+O(nu^2)\bigr)\sum_i|x_i| .
```

The symbol $O(nu^2)$ stands for terms of the size $n$ times $u$ squared, which are negligible until $n$ approaches $1/u$. So the bound does not grow with $n$ in practice. The price is four operations for each number instead of one, and a chain of steps that cannot be done in parallel. On GPUs a wider accumulator is usually the cheaper remedy.

One warning. Read the third line of the loop as a mathematician: $(t-s)-y$ with $t=s+y$ is zero. A compiler with "fast math" options may read it like this too, "simplify" the line to zero, and silently destroy the algorithm.

## Stable formulas for the functions ML uses

Two formulas can be equal for all real numbers and still give different results on a machine. This section goes through the functions that a model calculates in every step and gives for each the form that should be programmed.

### Softmax and log-sum-exp

**Logits** are the raw scores that a model produces before they become probabilities. With the logits $z_1,\ldots,z_K$, the **softmax** probability at position $i$ is

```math
p_i=\frac{e^{z_i}}{\sum_je^{z_j}} .
```

Calculated as written, this fails when a logit is large. In the mini format the largest number is 14, and $e^3\approx20.1$ already overflows. In FP16 the limit is $z=11.09$, in FP32 and BF16 about 88.7. The numerator is then infinite, the sum too, and $\infty/\infty$ is NaN.

The remedy uses a property of the softmax. Subtract the same number $m$ from all logits. Each exponential is multiplied by $e^{-m}$, in the numerator and in the sum, and the factor cancels:

```math
\frac{e^{z_i-m}}{\sum_je^{z_j-m}}=\frac{e^{-m}e^{z_i}}{e^{-m}\sum_je^{z_j}}=p_i .
```

So we may choose $m$ freely. Choose the largest logit, $m=\max_jz_j$. Then all shifted logits are zero or negative. The largest exponential is exactly 1, and all others lie between 0 and 1. The sum lies between 1 and the number of logits $K$. Overflow is impossible as long as the format can hold $K$. An exponential of a very negative number may still underflow to zero, but it then belongs to a probability that is negligible next to 1.

**Example in the mini format.** The logits are 3 and 2. Unshifted, $e^3$ overflows. Shifted they are 0 and −1. The exponentials are 1 and 0.368, stored as 0.375. Their sum 1.375 is a tie and becomes 1.5. Finally 1/1.5 = 0.667 is stored as 0.625. The true probability is 0.731. This is a crude answer from six bits, but it is an answer and not NaN.

**Log-sum-exp**, written LSE, is the logarithm of the denominator. It needs the shift as well, and here the shift must be paid back:

```math
\log\sum_ie^{z_i}=\log\Big(e^m\sum_ie^{z_i-m}\Big)=m+\log\sum_ie^{z_i-m}.
```

For the logits 1000 and 999 this is $1000+\log(1+e^{-1})\approx1000.313$. The direct way overflows in every format of this chapter, also in FP64, whose exponential overflows near 710.

**Masks.** A mask excludes some positions from the normalization, for example the padding of a short text. A common way is to give these positions the logit $-\infty$. As long as one allowed logit is finite, the excluded positions contribute $e^{-\infty}=0$, as they should. If *all* positions are excluded, the sum of exponentials is zero, and log-sum-exp has the value $-\infty$. A softmax does not exist in this case, since no probabilities over an empty set can add to one. The shift itself fails too: it would calculate $-\infty-(-\infty)$, which is NaN. A general softmax can report an error. A masked attention may return a vector of zero weights and a zero output, if this is its documented behaviour. Decide which one you want, and test for the case before subtracting the maximum.

### Work through a shift before writing softmax

To form the log-sum-exp, choose $m=\max_iz_i$ and factor $e^m$ out of the sum. To obtain the softmax, factor out the same quantity from the numerator and the denominator. For logits 1000 and 999 the shifted logits are zero and −1, and the first probability is $1/(1+e^{-1})\approx0.731$.

For the log loss there is one more trap. The loss is $\log\sum_je^{z_j}-z_y$, where $z_y$ is the logit of the correct class. It is tempting to call a stable log-sum-exp and then to subtract $z_y$. This adds $m$ and immediately subtracts a number close to $m$, and the small loss is rounded away in between. Subtract the target's **shifted** logit from the shifted log normalizer instead, so that $m$ never appears. Think of two classes whose logits are both $10^{20}$. The correct negative log probability is $\log2\approx0.693$. In float32 the late subtraction gives 0, because $10^{20}+0.693$ is rounded to $10^{20}$.

### Cross-entropy from logits

Let $y$ be the index of the correct class. The **cross-entropy** loss is the negative logarithm of its softmax probability. Write the probability with the shifted logits and take the logarithm on paper:

```math
-\log\frac{e^{z_y-m}}{\sum_j e^{z_j-m}}
=\log\sum_j e^{z_j-m}-(z_y-m).
```

The right side never forms the probability itself, which could be so small that it rounds to zero and has the logarithm $-\infty$. It also avoids adding $m$ and subtracting it again. The correct class must be an allowed class with a finite logit. Otherwise the loss is infinite, and rightly so.

```python
def loss_naive(z, y):
    p = torch.exp(z) / torch.exp(z).sum()
    return -torch.log(p[y])

def loss_late(z, y):
    # Shifted, but the large numbers m and z[y] are subtracted at the end.
    m = z.max()
    return m + torch.log(torch.exp(z - m).sum()) - z[y]

def loss_shifted(z, y):
    s = z - z.max()
    return torch.log(torch.exp(s).sum()) - s[y]

print("logits             naive      late shift   early shift   PyTorch")
for z, y in (([3., 2.], 1), ([100., 99.], 1), ([5000., 4999.], 1),
             ([1e8, 1e8], 0), ([0., 200.], 0)):
    z = torch.tensor(z)
    lib = torch.nn.functional.cross_entropy(z[None], torch.tensor([y]))
    row = [f(z, y).item() for f in (loss_naive, loss_late, loss_shifted)]
    print(f"{str(z.tolist()):22s}" + "".join(f"{v:12.6f}" for v in row + [lib.item()]))

# The gradient of the correct logit is p - 1. For a very sure model it is lost.
print("margin   p-1 in float32    minus the sum of the others   exact")
for margin in (5.0, 15.0, 18.0, 30.0):
    z = torch.tensor([margin, 0.0, 0.0])
    p = torch.softmax(z, 0)
    exact = -2 * math.exp(-margin) / (1 + 2 * math.exp(-margin))
    print(f"{margin:6.0f}   {(p[0] - 1).item():14.3e}   {-(p[1:].sum()).item():20.3e}"
          f"   {exact:20.3e}")
```

| Logits, correct class | Naive | Shifted, $m$ subtracted late | Shifted, $m$ never added | PyTorch |
|---|---|---|---|---|
| (3, 2), second | 1.313262 | 1.313262 | 1.313262 | 1.313262 |
| (100, 99), second | NaN | 1.313263 | 1.313262 | 1.313262 |
| (5000, 4999), second | NaN | 1.313477 | 1.313262 | 1.313262 |
| $(10^8,10^8)$, first | NaN | 0 | 0.693147 | 0.693147 |
| (0, 200), first | $\infty$ | 200 | 200 | 200 |

The first four rows show why the order of the subtraction matters. With growing logits the third column loses digits, and at $10^8$ the loss is gone. In the last row the probability of the correct class is $e^{-200}$. This is below the range of float32, so the naive way takes the logarithm of zero.

**The gradient of a very sure model.** The second part of the output concerns the backward pass. The derivative of the loss with respect to the logit of the correct class is $p_y-1$, and for the other classes it is $p_j$. These numbers add to zero on paper. Suppose the correct logit is 18 larger than two others. Then $p_y$ differs from 1 by only $3\times10^{-8}$. This is less than half of the spacing below 1 in float32, so $p_y$ is stored as 1, and $p_y-1$ is exactly 0. The other two derivatives are still there, about $1.5\times10^{-8}$ each. So the gradient no longer adds to zero: the wrong classes are pushed down, but the correct one is not pushed up. The same value written as "minus the sum of the other probabilities" is correct at each margin, as the third column of the output shows.

A paper by Barron and co-authors (October 2026) calls this effect softmax collapse and describes a second one, which occurs in distillation when the logits of student and teacher are almost equal. It gives simple implementations that repair both and reports effects on small tasks such as grokking. A follow-up by Sun and Wang (December 2026) tested models up to 8 billion parameters. It found that in usual pretraining and fine-tuning the repairs change results only within the variation of the hardware, because other parts of the gradient hide the effect. So this is good to know when you study tiny losses, and rarely the reason of a bad language model.

### Binary cross-entropy from logits

With two classes, a model usually returns one logit $z$, and the probability of class 1 is the **sigmoid** $\sigma(z)=1/(1+e^{-z})$. For a label $y$ of 0 or 1 the loss is

```math
\ell=-y\log\sigma(z)-(1-y)\log(1-\sigma(z)).
```

Calculated in this order it fails for large $|z|$. In float32, $\sigma(40)$ rounds to exactly 1, because $e^{-40}\approx4\times10^{-18}$ is far below the spacing at 1. Then $\log(1-\sigma(z))$ is $\log0=-\infty$.

Let us remove the sigmoid on paper. First,

```math
\log\sigma(z)=\log\frac{1}{1+e^{-z}}=-\log(1+e^{-z}).
```

Second, $1-\sigma(z)=e^{-z}/(1+e^{-z})$, and so $\log(1-\sigma(z))=-z-\log(1+e^{-z})$. Insert both:

```math
\ell=y\log(1+e^{-z})+(1-y)\big(z+\log(1+e^{-z})\big)=(1-y)z+\log(1+e^{-z}).
```

The two terms with $\log(1+e^{-z})$ had the weights $y$ and $1-y$, which add to one. This form is good for positive $z$. For $z=-100$ in float32 the exponential $e^{100}$ overflows. In that case, take $e^{-z}$ out of the bracket: $\log(1+e^{-z})=\log(e^{-z}(e^z+1))=-z+\log(1+e^{z})$. Now the exponent $z$ is negative. Both cases have the form

```math
\log(1+e^{-z})=\max(-z,0)+\log\big(1+e^{-|z|}\big).
```

Insert this. For $z\ge0$ the maximum is 0 and the first part is $(1-y)z=z-zy$. For $z<0$ it is $-z$ and the first part is $(1-y)z-z=-zy$. Together:

```math
\ell(z,y)=\max(z,0)-zy+\log\big(1+e^{-|z|}\big),
```

where the exponent $-|z|$ is never positive. **Check** with $z=2$ and $y=1$: $2-2+\log(1+e^{-2})=0.1269$, and directly $-\log\sigma(2)=-\log0.8808=0.1269$.

This is what `binary_cross_entropy_with_logits` computes, and it is why the "with logits" losses of a framework should be preferred to a sigmoid followed by a loss on probabilities. PyTorch's `BCELoss`, which takes probabilities, protects itself differently: it does not let the logarithm go below −100. The loss stays finite, but for a hopeless example it is the wrong number.

### log1p, expm1, softplus and the sigmoid

Let $x$ be small, say $10^{-8}$, and calculate $\log(1+x)$ in float32. The sum $1+x$ is rounded first, to 1, and the logarithm of 1 is 0. The digits of $x$ were lost *before* the logarithm saw them. The right answer is almost exactly $x$, since $\log(1+x)=x-x^2/2+\ldots$ for small $x$. The library function `log1p(x)` calculates $\log(1+x)$ from $x$ directly and is accurate. In the same way `expm1(x)` calculates $e^x-1$, where the direct way would subtract 1 from a number close to 1.

The **softplus** function $\log(1+e^z)$ is a smooth version of $\max(z,0)$. By the calculation of the last section it is evaluated as

```math
\mathrm{softplus}(z)=\max(z,0)+\mathrm{log1p}\big(e^{-|z|}\big).
```

The logarithm of the sigmoid is $\log\sigma(z)=-\mathrm{softplus}(-z)$, so it needs no code of its own.

The **sigmoid** itself is safe for $z\ge0$, where its exponential has a negative or zero argument. For $z<0$, multiply numerator and denominator by $e^z$:

```math
\sigma(z)=\frac{1}{1+e^{-z}}=\frac{e^z}{e^z+1}.
```

The argument is again negative. In array code, evaluate each branch only on the entries that use it. If you pass two complete arrays into a selection function such as `np.where`, both formulas are calculated for all entries, and the dangerous exponential is evaluated before the selection hides it.

```python
print("x        log(1+x)     log1p(x)     exp(x)-1     expm1(x)   (float32)")
for x in (1e-2, 1e-4, 1e-6, 1e-8):
    v, one = np.float32(x), np.float32(1)
    print(f"{x:.0e}  {np.log(one + v):.5e}  {np.log1p(v):.5e}"
          f"  {np.exp(v) - one:.5e}  {np.expm1(v):.5e}")

print("z       log(1+exp(z))   max(z,0)+log1p(exp(-|z|))   log(sigmoid(z))")
with np.errstate(over="ignore", divide="ignore"):
    for z in (-100, -20, 0, 20, 100):
        v = np.float32(z)
        direct = np.log(np.float32(1) + np.exp(v))
        stable = np.maximum(v, 0) + np.log1p(np.exp(-abs(v)))
        log_sigmoid = np.log(np.float32(1) / (np.float32(1) + np.exp(-v)))
        print(f"{z:5d}   {direct:13.6e}   {stable:16.6e}   {log_sigmoid:22.6e}")
```

| $x$ | $\log(1+x)$ | `log1p(x)` | $e^x-1$ | `expm1(x)` |
|---|---|---|---|---|
| 1e-2 | 9.95032e-3 | 9.95033e-3 | 1.00503e-2 | 1.00502e-2 |
| 1e-4 | 1.00012e-4 | 9.99950e-5 | 1.00017e-4 | 1.00005e-4 |
| 1e-6 | 9.5e-7 | 1.0e-6 | 1.07e-6 | 1.0e-6 |
| 1e-8 | 0 | 1.0e-8 | 0 | 1.0e-8 |

With each factor of 100 in $x$ the direct formulas lose two digits. The second half of the output compares three ways to use the softplus. At $z=100$ the direct formula overflows to infinity. At $z=-20$ it returns 0 instead of $2\times10^{-9}$. The logarithm of a calculated sigmoid is $-\infty$ at $z=-100$. The stable form is right everywhere.

### Norms

The length $\sqrt{\sum_ix_i^2}$ of a vector squares its entries. If the largest number of the format is $L$, the square overflows as soon as $|x_i|$ exceeds $\sqrt L$. In FP16 this is 256. The vector (200, 200, 200) has the length 346.4, which FP16 can store easily. But $200^2=40{,}000$ and the sum 120,000 is beyond 65,504. The calculation passes through infinity on its way to a small number. At the other end, the squares of tiny entries underflow to zero.

The remedy is a scale again. For finite inputs let $m=\max_i|x_i|$. If $m=0$, return zero. Otherwise

```math
\Vert x\Vert=m\sqrt{\sum_i(x_i/m)^2}.
```

All squared terms are now at most 1. They still need an accumulator that can hold their sum, and the final norm can exceed the output format if the vector is long. The gradient norm for clipping goes over billions of numbers. It should be accumulated in float32, whatever the type of the gradients is.

### Epsilon in normalization layers and in Adam

A **layer normalization** subtracts the mean of the features and divides by $\sqrt{v+\epsilon}$, where $v$ is their variance. **RMS normalization** divides the original features by $\sqrt{q+\epsilon}$, where $q$ is the mean of their squares. The small positive constant $\epsilon$ keeps the denominator at least $\sqrt\epsilon$, so that a constant or a zero vector does not cause a division by zero. The sums over thousands of features should be computed in float32 even when the inputs are bfloat16, and fused implementations do this.

The **Adam** optimizer divides the averaged gradient by $\sqrt{\hat v}+\epsilon$, where $\hat v$ is the average of the squared gradients. The usual value is $\epsilon=10^{-8}$. Notice the different place: in Adam the constant stands outside the root, in the normalization inside.

Now look at the number formats. The smallest positive number of FP16 is about $6\times10^{-8}$, and everything below $3\times10^{-8}$ becomes zero. So in FP16 the constant $10^{-8}$ *is zero*. The protection is gone without any message. In addition, the square of a gradient of $10^{-4}$ is $10^{-8}$, which is zero as well. Adam then divides by zero.

```python
# Which epsilons survive in each format, and what Adam's division then does.
print("epsilon   FP16        BF16        largest 1/eps or 1/sqrt(eps)")
for eps in (1e-5, 1e-6, 1e-8, 1e-12):
    print(f"{eps:.0e}   {float(fl(eps, 'FP16')):.3e}   {float(fl(eps, 'BF16')):.3e}"
          f"   {1 / eps:.0e}, {eps ** -0.5:.0e}")

def adam_step(g, eps, name):
    """First step of Adam (bias corrected) with every number in one format."""
    v = fl(np.float64(g) ** 2, name)
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(fl(g / fl(fl(np.sqrt(v), name) + fl(eps, name), name), name))

print("gradient   FP16, eps 1e-8   FP16, eps 1e-5   FP32, eps 1e-8")
for g in (1e-2, 1e-4, 1e-5, 0.0):
    row = adam_step(g, 1e-8, "FP16"), adam_step(g, 1e-5, "FP16")
    print(f"{g:7.0e}   {row[0]:14.4f}   {row[1]:14.4f}   "
          f"{adam_step(g, 1e-8, 'FP32'):14.4f}")
```

| Gradient | FP16, $\epsilon=10^{-8}$ | FP16, $\epsilon=10^{-5}$ | FP32, $\epsilon=10^{-8}$ |
|---|---|---|---|
| 1e-2 | 1.0000 | 0.9990 | 1.0000 |
| 1e-4 | $\infty$ | 9.98 | 0.9999 |
| 1e-5 | $\infty$ | 0.9985 | 0.9990 |
| 0 | NaN | 0 | 0 |

The entries are the size of Adam's first step, divided by the learning rate. It should be close to 1 for each gradient that is not zero. With all numbers in FP16 the step is infinite for small gradients. A larger constant removes the infinity, but not the error: for the gradient $10^{-4}$ the step is ten times too large, because the squared gradient has vanished and only $\epsilon$ is left. The right remedy is to keep the optimizer state in FP32. In BF16 the constant $10^{-8}$ survives, since BF16 has the range of FP32.

A constant can also be too small in a format that can store it. The derivative of $1/\sqrt{v+\epsilon}$ can reach the size $\epsilon^{-3/2}/2$. With $\epsilon=10^{-12}$ this is $5\times10^{17}$, which is finite in FP32 but not in FP16. And changing $\epsilon$ is changing the model: weights that were trained with $\epsilon=10^{-6}$ should be used with the same value.

### Products of many probabilities

**Logarithms of probabilities.** Multiply probabilities by adding their logarithms. A text of 1,000 tokens, each with the probability 0.1, has the probability $10^{-1000}$. This is below the range of FP64, and the product is stored as zero. Its logarithm is $1000\ln0.1=-2302.6$, a completely ordinary number.

When probabilities must be *added* in this representation, use log-sum-exp. If $a=\log p$ and $b=\log q$, then $\log(p+q)=\log(e^a+e^b)$, which libraries offer as `logaddexp`. The recursions of hidden Markov models and conditional random fields, beam search and sequence likelihoods all work in this **log space**: products become sums, and sums become log-sum-exp.

### Division and square roots near zero

The derivative of $\sqrt x$ is $1/(2\sqrt x)$, which is infinite at 0. The direction $x/\Vert x\Vert$ of a vector is undefined at the zero vector. Add $\epsilon$ inside the root, or keep the denominator above a small limit with a clamp.

There is a trap with conditions. A program may write `torch.where(x > 0, torch.sqrt(x), 0)` and seem safe. The forward pass is indeed fine. But the backward pass goes through both branches (Chapter 2). For $x=0$ the branch with the root contributes the derivative $\infty$, and the selection multiplies it by 0, because this branch was not chosen. The product $0\cdot\infty$ is NaN. So make the *input* of the unused branch harmless: `torch.sqrt(torch.where(x > 0, x, 1.0))`, and then select. We will see this error in a program when we hunt for NaNs.

## Integer arithmetic and indexing

Whole numbers are stored exactly, and for this reason one forgets that they too have a limit. A signed 32-bit integer uses one bit for the sign and can represent values from $-2^{31}$ through $2^{31}-1$, which is 2,147,483,647. If a result is larger, most hardware keeps only the last 32 bits. The value then "wraps around" and appears as a negative number, without any warning. In C and C++ the overflow of a signed integer is even undefined behaviour, and the compiler may do what it wants. Floating point turns an overflow into infinity, which one can at least notice.

Two billion sounds like much, but large tensors exceed it. Consider an array with 8,192 rows and 262,144 columns. Its entry count is $2^{13}\cdot2^{18}=2^{31}$. The valid flat indices, counted from zero, still fit, because the last index is $2^{31}-1$. The entry count itself, the exclusive upper bound of a loop, and many byte offsets already need a wider type. With 8,193 rows, the last row starts at index $8192\cdot262144=2^{31}$, so even some valid indices exceed the limit.

Widen the operands *before* evaluating an expression such as `row * width + col`. In C, `(int64_t)(row * width + col)` is too late: the multiplication has already happened in 32 bits. Right is `(int64_t)row * width + col`. For a strided array, apply the same check to the sum of index-times-stride terms, and to any conversion from element offsets to bytes. A tensor of 600 million float32 numbers has fewer than $2^{31}$ elements but 2.4 billion bytes.

**Integers that stand for real numbers.** In quantized inference an 8-bit whole number $q$ represents the real number $x\approx sq$, with a scale $s$ for the tensor or for each row. With $s=0.01$, the weight 0.374 is stored as $q=37$ and read as 0.37. In contrast to floating point, the spacing is the same everywhere, namely $s$. The largest error is $s/2$ as long as $q$ stays between −128 and 127. Chapter 45 explains how $s$ is chosen.

**Integers that accumulate.** An INT8 matrix product adds products of 8-bit numbers in a 32-bit accumulator. Can it overflow? The largest absolute product is $128^2=2^{14}$, because −128 is a valid operand. With 4,096 terms the sum is at most $2^{12}\cdot2^{14}=2^{26}$, which fits. There is room for $2^{31}/2^{14}=2^{17}$, that is 131,072, terms of this size, where the sum would first exceed the limit. If the product subtracts a zero point, an offset used by some quantized formats, from an operand, the difference can be as large as 255, and the bound must be calculated again.

**Whole numbers inside floating point.** A step counter or a position is often stored as a floating-point number, because the rest of the formula is floating point. Then the limit is $2^p$, not $2^{31}$. Position indices in bfloat16 are exact only up to 256.

```python
positions = np.arange(8192)
print("format  different positions   largest gap   worst error of the angle")
for name in ("BF16", "FP16", "FP32"):
    stored = fl(positions, name)
    # The fastest pair of rotary embeddings turns by 1 radian per position.
    wrong = np.abs(np.cos(stored) - np.cos(positions))
    print(f"{name:6s}  {len(np.unique(stored)):10d} of 8192   "
          f"{int(np.diff(np.unique(stored)).max()):8d}   {wrong.max():14.2f}")
```

| Format | Different values among the positions 0 to 8191 | Largest gap | Worst error of $\cos(\text{position})$ |
|---|---|---|---|
| BF16 | 897 | 32 | 1.99 |
| FP16 | 4,097 | 4 | 1.68 |
| FP32 | 8,192 | 1 | 0.00 |

In BF16, about nine of ten positions fall together with a neighbour. Above 4,096, 32 consecutive tokens share a position. Rotary position embeddings turn a pair of features by an angle that is the position times a frequency. For the fastest pair this frequency is 1, and the cosine of the rounded position can be wrong by nearly 2, the largest possible error. For this reason positions and angles are computed in float32, and only the finished sine and cosine are converted to the format of the model. This error often survives testing, because all sequences below 256 tokens are correct.

## Mixed-precision computation

### Storage, multiply, accumulate, output

"This model runs in BF16" is an incomplete sentence. Every operation in a mixed-precision program involves four separate choices of a number format: the format in which the inputs are stored, the format in which products are formed, the format of the **accumulator**, that is, of the running sum, and the format of the output.

Tensor cores, the matrix units of a GPU, multiply FP16, BF16 or FP8 inputs and accumulate in FP32 or in a format close to it. Accumulating in FP16 exists on some hardware. It is faster and much less accurate.

Why is the accumulator so important? Take one entry of a matrix product, $\sum_{k=1}^na_kb_k$ with $n=4096$. Rounding the inputs to BF16 changes each factor by a relative amount of at most $2^{-8}$, so each product by about $2\cdot2^{-8}$. These errors do not depend on $n$. Products of two BF16 numbers have at most 16 significant bits, and FP32 stores them exactly. Then come 4,096 additions. In FP32 they contribute at most about $4096\cdot2^{-24}\approx0.0002$, less than the inputs did. In BF16 the running sum would soon reach a size where the next product is below half a spacing, and the sum would stagnate. So a product of BF16 matrices with an FP32 accumulator is as good as its inputs. Other reductions, such as sums, norms, means, variances and softmax denominators, are more sensitive than single products for the same reason, and are kept in FP32.

The accumulator can be a real weakness of the hardware. The DeepSeek-V3 report (2024) observed that on their H800 GPUs the accumulation of FP8 products keeps only about 14 bits. Their remedy was to move the partial sums to ordinary FP32 registers after every 128 elements. The next program imitates this with an accumulator of 14 bits.

```python
FORMATS["14 bits"] = (14, -126, 2.0**127)

def chunked_dot(a, b, chunk, inner="14 bits"):
    """FP8 inputs, a short accumulator, moved to FP32 after every chunk."""
    total, partial = np.zeros(a.shape[0]), np.zeros(a.shape[0])
    for k in range(a.shape[1]):
        partial = fl(partial + a[:, k] * b[:, k], inner)
        if (k + 1) % chunk == 0:
            total, partial = fl(total + partial, "FP32"), np.zeros(a.shape[0])
    return total

rng = np.random.default_rng(10)
n = 4096
a = fl(np.abs(rng.standard_normal((200, n))), "FP8 E4M3")
b = fl(np.abs(rng.standard_normal((200, n))), "FP8 E4M3")
exact = np.sum(a * b, axis=1)
print("moved to FP32 after    typical relative error")
for chunk in (4096, 1024, 128, 16):
    error = np.abs(chunked_dot(a, b, chunk) - exact) / exact
    print(f"{chunk:10d} products    {np.sqrt(np.mean(error**2)):.1e}")
error = np.abs(chunked_dot(a, b, 1024, "FP32") - exact) / exact
print(f"FP32 all the time       {np.sqrt(np.mean(error**2)):.1e}")
```

| Partial sums are moved to FP32 | Typical relative error of a product with $n=4096$ |
|---|---|
| only at the end | 3.6e-3 |
| every 1,024 products | 4.8e-4 |
| every 128 products | 2.6e-5 |
| every 16 products | 2.2e-6 |
| accumulator is FP32 | 4.4e-8 |

All products are positive here, which is the hard case, because the partial sum grows steadily. The inputs were already rounded to FP8, so the table shows only the error of the accumulation. A short chunk keeps the partial sum small, and a small sum has a fine spacing.

A paper of December 2026 ("Not all dot products are equal") finds the consequence for users. The microscaling standard leaves the inner precision and the order of additions to the implementation. The same model in the same format therefore gives different benchmark scores on two GPU generations, and the authors could reproduce each score exactly by imitating the accumulator.

### Which operations stay in float32

The rule behind the lists is short. A matrix product is a good candidate for few bits, because it costs most of the time and its errors average out. An operation is a bad candidate if it can leave the range (exponentials, powers, sums of squares), if it adds many numbers (norms, means), if it subtracts nearly equal numbers, or if its input is close to a point where the function is very sensitive (logarithms near 1, divisions by small numbers).

| Operation | Format | Reason |
|---|---|---|
| matrix products, convolutions | 16 or 8 bits, FP32 accumulator | most of the work, tolerant of input rounding |
| exponential, softmax, logarithm, losses | FP32 | range of the exponential, small differences |
| normalization, norms, sums, means | FP32 | squares overflow, long sums stagnate |
| positions and rotary angles | FP32 or integers | whole numbers above $2^p$ are not exact |
| master weights | FP32 | the update is far smaller than the weight |
| Adam's averages, $\epsilon$ | FP32 | squares of small gradients underflow |
| running averages with a rate near 1 | FP32 | the change is below half a spacing |
| logits at the end of the model | often FP32 | tiny differences decide between tokens |

The **master weight** is the word for our example. Keep the weight in FP32, where the update of 0.003 is not lost. For the forward and backward pass, use a rounded copy in BF16. The copy may stay the same for many steps, but the master collects the updates, and after enough of them the rounded copy jumps to its next value.

### Loss scaling

In FP16 the smallest positive number is about $6\times10^{-8}$. Many gradients in deep networks are smaller, and they become zero in the backward pass, before the optimizer sees them. FP32 master weights cannot help, because the gradient is already zero when it arrives.

**Loss scaling** (Micikevicius et al., 2018) uses the fact that the derivative is linear. Multiply the loss by a constant $S$ before the backward pass. By the chain rule *every* gradient in the network is then multiplied by $S$, because each of them contains the derivative of the loss as a factor:

```math
\frac{\partial(SL)}{\partial w}=S\thinspace \frac{\partial L}{\partial w}.
```

A gradient of $10^{-9}$ is lost in FP16. With $S=2^{16}=65{,}536$ it becomes $6.6\times10^{-5}$, which is stored with full precision. After the backward pass, convert the gradients to FP32 and divide by $S$. The result is the true gradient, and the update is the same as without scaling.

In the mini format: the gradient 0.02 is stored as 0. Scaled by 8 it is 0.16, stored as 0.1875, and divided by 8 it is 0.0234. This has an error of 17 percent, but the information that there was a gradient, its sign and its approximate size have survived.

Which $S$ is right? Too small a value does not help, and too large a value makes the large gradients overflow. The best value changes during training. **Dynamic loss scaling** finds it by trying. Start with a large $S$. If a gradient is infinite or NaN after the backward pass, throw this step away and halve $S$. After a certain number of good steps in a row, double $S$. In PyTorch the defaults are a start at 65,536, a factor 2 up, a factor 0.5 down, and 2,000 good steps before each increase. When the scale has found its place, about one step in 2,000 is therefore lost to the next attempt. This is normal. Many skipped steps in a row are a sign of a real overflow or of NaNs that do not come from the scale.

```python
class LossScaler:
    """Dynamic loss scaling as in PyTorch, with a shorter growth interval."""
    def __init__(self, scale=2.0**16, growth_interval=50):
        self.scale, self.good, self.interval = scale, 0, growth_interval
        self.skipped = 0

    def step(self, scaled_grad, apply):
        if np.all(np.isfinite(scaled_grad)):
            # Divide in high precision, only then clip or update.
            apply(scaled_grad / self.scale)
            self.good += 1
            if self.good == self.interval:
                self.scale, self.good = self.scale * 2, 0
        else:
            self.scale, self.good = self.scale / 2, 0
            self.skipped += 1

rng = np.random.default_rng(6)
X = rng.standard_normal((256, 4)) * np.array([1e-5, 1e-3, 1.0, 1.0])
true_w = np.array([3e4, -4e2, 1.0, -0.5])
y = X @ true_w + 0.5 * rng.standard_normal(256)
best_w = np.linalg.lstsq(X, y, rcond=None)[0]

def train(scaler, steps=1000):
    w = np.zeros(4)
    size = np.array([1e10, 1e6, 1.0, 1.0])
    def apply(g):
        # A separate learning rate per weight stands in for Adam.
        w[:] = w - 0.5 * size * g
    for _ in range(steps):
        error = X @ w - y
        s = scaler.scale if scaler else 1.0
        # The backward pass in FP16: the scale enters with the loss.
        upstream = fl(s * error / len(y), "FP16")
        parts = fl(X * upstream[:, None], "FP16")
        g = fl(parts.sum(axis=0), "FP16")
        if scaler:
            scaler.step(g, apply)
        else:
            apply(g)
    return w

show = lambda w: "  ".join(f"{v:9.2f}" for v in w)
print("least squares:  ", show(best_w))
print("without scaling:", show(train(None)))
scaler = LossScaler()
print("with scaling:   ", show(train(scaler)))
print("skipped", scaler.skipped, " final scale 2 **", int(np.log2(scaler.scale)))
```

| Weights after 1,000 steps | First | Second | Third | Fourth |
|---|---|---|---|---|
| least squares, the goal | 21,010.83 | −360.45 | 0.97 | −0.50 |
| backward pass in FP16 without scaling | 19,371.51 | −360.37 | 0.97 | −0.50 |
| with dynamic scaling | 21,011.35 | −360.45 | 0.97 | −0.50 |

The program fits a linear model with four weights. Each weight has its own learning rate, which stands in for Adam. The first feature has very small values, and so its gradients are very small too. Without scaling they fall below the range of FP16 as soon as the errors become small. The first weight stops 8 percent before its goal, while the others are fine. No error message appears and the loss looks good, so this kind of failure is easily missed. With scaling the weight arrives. On the way 13 steps were skipped, and the scale settled at $2^{22}$.

**Clipping and scaling.** Gradient clipping compares the norm of the gradient, $\Vert g\Vert$, with a limit $c$ and shrinks the gradient if the norm is larger. After the backward pass the program holds $Sg$, not $g$. If it clips now, it compares $S\Vert g\Vert$ with $c$, which is the same as comparing $\Vert g\Vert$ with $c/S$. For $c=1$ and $S=65{,}536$ the true limit would be 0.000015. Nearly every gradient would be shrunk to this tiny length, and the limit would change each time the scale changes. So the order is: backward pass, divide by $S$, clip, update. When gradients are accumulated over several small batches, divide only once, after the last of them, and use the same scale for all.

BF16 has the exponent range of FP32, and so it needs no loss scaling in general.

### Automatic mixed precision in PyTorch

`torch.autocast` chooses the format for each operation inside its region. The documentation (version 2.16, read for this edition) lists for CUDA which operations run in the lower precision, among them `matmul`, `linear` and the convolutions, and which are run in float32, among them `softmax`, `log_softmax`, `log`, `exp`, `pow`, `sum`, `norm`, `layer_norm`, `cross_entropy` and `binary_cross_entropy_with_logits`. A third group, for example `addcmul` and `dot`, uses the widest format of its inputs. Operations that are not listed run in the format of their inputs.

The parameters remain in float32. Autocast converts them when they are used, so the optimizer updates float32 master weights without further work. Do not call `model.half()` in addition, since this would convert the master weights themselves. Only the forward pass and the loss belong into the region. The backward operations run in the same formats as their forward partners.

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

Read the comments in the order of the numbers. The call `unscale_` divides the gradients in place, so that the clipping in the next line sees the true gradients. `scaler.step` skips the update if a gradient is not finite. `scaler.update` then changes the scale. Clipping before `unscale_` would be the error that we just discussed.

The lists differ from device to device. This can be tested on any computer:

```python
a, b = torch.randn(8, 8), torch.randn(8, 8)
with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
    product = a @ b
    print("matmul under autocast:", product.dtype)
    print("softmax of it:", torch.softmax(product, -1).dtype,
          "  layer norm:", torch.nn.functional.layer_norm(product, (8,)).dtype)
    print("product + float32 tensor:", (product + a).dtype)
print("the inputs stay", a.dtype)

# The Euclidean norm of (200, 200, 200) in FP16, first naive, then scaled.
v = np.full(3, 200.0)
naive = fl(np.sqrt(fl(np.sum(fl(v * v, "FP16")), "FP16")), "FP16")
m = np.abs(v).max()
scaled = fl(m * np.sqrt(np.sum((v / m) ** 2)), "FP16")
print("norm in FP16: naive", float(naive), " scaled", float(scaled))
```

On the CPU, PyTorch 2.8 leaves softmax and layer normalization in BF16 when their input is BF16, while the CUDA lists say float32 for both. So a test on the CPU is no proof of the behaviour on the GPU. Print the types in the setting that you use. The last two lines show the norm from the section on stable formulas, where the direct way overflows.

### Low-precision training at scale

Large models are typically trained with BF16 parameters for the computation, FP32 master weights, FP32 optimizer averages, and FP32 for the sums of gradients across GPUs, or BF16 gradients with an FP32 accumulator.

**FP8 training** runs the large matrix multiplications in FP8. The scale of a tensor can be computed from its current largest absolute value. This is called **current scaling**. It is accurate but needs an additional pass over the data. **Delayed scaling** uses the largest values of recent steps instead. It is cheaper but can be surprised by a sudden outlier. Recent recipes use a finer division: one scale for a tile of 128 elements, or the MX block formats with 32.

The main obstacle is **activation outliers**, a few channels with values tens of times larger than the rest. If one scale must serve the whole tensor, it must be large enough for the outliers, and all other values are crushed toward zero. Our hand example with the block (5, 0.3, −1.2, 0.1) was the smallest case of this. Chapter 45 discusses the same problem for quantized inference.

Several reports show how far this has come. We checked each sentence below against the abstract or the text of the report.

| Report | What the authors state |
|---|---|
| FP8 formats (Micikevicius et al., 2022) | E4M3 and E5M2 match 16-bit training, with models up to 175 billion parameters |
| DeepSeek-V3 (2024) | FP8 matrix products in a model with 671 billion parameters, with an FP32 step after every 128 products |
| FP8 at trillion-token scale (Fishman et al., 2024) | new instabilities appear only in long runs, traced to outliers from the SwiGLU activation |
| MXFP8 recipes (Mishra et al., 2025) | block scales with E4M3 match BF16, with up to 8 billion parameters and 15 trillion tokens |
| NVFP4 pretraining (NVIDIA, 2025) | 12 billion parameters, 10 trillion tokens, close to an FP8 baseline |

The NVFP4 report is worth a closer look, because its four measures match four ideas of this chapter. A few sensitive layers stay in a wider format. A random rotation (a Hadamard transform) spreads an outlier over its whole block, so that no single number dominates the scale. The weights are scaled in square blocks, so that the forward and the backward pass see the same rounded weights. And the *gradients* are rounded stochastically, because rounding to nearest gives them a bias. The authors also tested stochastic rounding of weights and activations, and there the training diverged. Their explanation is that a single stochastic rounding is less accurate than rounding to nearest, and in the forward pass nothing averages it out.

### Rounding that stalls a running state

Weights are not the only things that change in small steps. Hybrid language models contain recurrent layers with a **state** that is updated at each token, roughly as $s\leftarrow as+(1-a)x$ with $a$ close to 1. With $a=0.999$ the state should lose 0.1 percent in each step when no input comes. Half a spacing in BF16 is between 0.2 and 0.4 percent of the number. So the loss is rounded away, and the state never decays.

A paper by Qin and Shao (December 2026) finds this in practice. It reports that serving engines often store this state in BF16, that ten tested reasoning models ran into the token limit more often than with FP32, and that accuracy fell by up to 9.2 points in one setting and 20 in another. Rounding just the lost updates stochastically repaired it. The title says it well: "Cannot forget, cannot stop". It is our weight with the update of 0.1 again.

### FP16 or BF16 for reinforcement learning

When a language model is fine-tuned with reinforcement learning, two programs calculate the same probabilities. A fast inference engine writes the answers and stores the probability of each token. The trainer calculates the probabilities again to form the gradient. On paper both are equal. In practice the programs add in different orders, and the probabilities differ a little. This is the **training–inference mismatch**. The ratio of the two probabilities appears in the gradient, and errors of many tokens multiply along a long answer.

Qi and co-authors (October 2025) argued that a large part of the mismatch is simply the coarse rounding of BF16, and that FP16, with three more bits, makes the training more stable. They needed loss scaling again, and they say themselves that the small range may become a problem for very large models. The next program shows the size of the effect in one layer with random weights. The function `add_up` adds numbers in blocks, as a parallel kernel does, and rounds after each addition.

```python
def add_up(terms, block, name):
    """Sum over the last axis: first inside blocks, then over the blocks."""
    s = np.zeros(terms.shape[:-1] + (terms.shape[-1] // block,))
    for j in range(block):
        s = fl(s + terms[..., j::block], name)
    total = np.zeros(terms.shape[:-1])
    for j in range(s.shape[-1]):
        total = fl(total + s[..., j], name)
    return total

# One layer of scores, computed by a "trainer" and by a "generator" that add in
# a different order. How far apart are the two probability distributions?
rng = np.random.default_rng(9)
D, V = 256, 1000
W = rng.standard_normal((V, D)) / math.sqrt(D)
h = 3 * rng.standard_normal((50, D))

def log_probs(name, block):
    terms = fl(fl(W, name) * fl(h, name)[:, None, :], name)
    z = add_up(terms, block, name)
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))

print("format   KL(trainer, generator)   largest probability ratio")
for name in ("BF16", "FP16", "FP32"):
    a, b = log_probs(name, 1), log_probs(name, 16)
    kl = np.mean(np.sum(np.exp(a) * (a - b), axis=1))
    print(f"{name:6s}   {kl:22.2e}   {np.exp(np.abs(a - b).max()):25.5f}")
```

| Format | KL divergence between the two programs | Largest ratio of two probabilities |
|---|---|---|
| BF16 | 7.5e-3 | 1.64 |
| FP16 | 9.9e-5 | 1.08 |
| FP32 | 1.5e-12 | 1.00001 |

The **KL divergence** measures how far two probability distributions are apart, and it is zero when they are equal (Chapter 3). FP16 is about 75 times better here. This fits a simple argument. Three more bits make each rounding error 8 times smaller, and the KL divergence grows with the square of a small difference, so one expects a factor of about 64. The toy layer accumulates in 16 bits, which real matrix units do not, so do not take the absolute numbers for those of a real model.

Others remove the mismatch at its root by making both programs add in the same way. This belongs to the next section.

## Reproducibility in training and serving

### Which differences come from where

If two runs differ, three kinds of causes are possible, and each needs another remedy.

| Cause | Example | Remedy |
|---|---|---|
| Random numbers | initialization, dropout, order of the data | seeds for each generator, also in the data loader's workers |
| The order changes from run to run | atomic additions in `index_add` or `scatter_add`, a kernel chosen by a noisy speed test | deterministic kernels |
| The order depends on the shape of the work | another batch size, another number of GPUs, another GPU type | fixed shapes, or kernels that do not depend on the shape |

**The second kind.** For this, PyTorch offers `torch.use_deterministic_algorithms(True)`. It selects deterministic algorithms where they exist and raises an error where they do not. The documentation names further settings. `torch.backends.cudnn.benchmark = False` stops cuDNN from choosing the fastest convolution by a measurement, which can end differently each time. For the matrix library cuBLAS the situation is often described wrongly. Its documentation states that all routines of one version give bitwise the same results in each run on GPUs of the same architecture with the same number of processors. The guarantee is lost when several streams run at the same time, and it can be restored with the environment variable `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Deterministic operations are often slower. They do not make results equal across library versions, CPU and GPU, or different hardware.

**The third kind.** Such a program is deterministic: the same input in the same batch gives the same bits. But the batch is part of the input. This is the answer to a question that interviewers like.

### Why the same prompt gets different answers at temperature zero

With **temperature zero** a language model always takes the most probable next token. No random number is involved. Nevertheless the same prompt, sent twice to the same service, can receive two different answers.

A popular explanation is that GPUs add in a random order. He and co-authors at Thinking Machines (September 2025) examined this and found that it does not explain the main effect. The kernels of a usual forward pass contain no atomic additions and repeat exactly. But the server puts requests of many users into one batch, and the size of the batch changes with the load. With another batch size, the kernels divide the work differently and add in another order. The last bits of the logits change. If two tokens are almost equally probable, the order of the two flips. From there on the text is different, because the model reads its own words. In their test, 1,000 requests for the same prompt gave 80 different answers, and the first difference appeared at token 103.

The next program shows each step of this chain without a GPU. A toy generator chooses each token by the largest score. We run it twice. The only difference is that the function `add_up` from the last program adds the scores in blocks of 1 or of 8.

```python
# A toy text generator: a fixed random table gives each token a vector. The next
# token is the one with the largest score, so no random choice is involved.
rng = np.random.default_rng(5)
V, D = 100, 32
table = rng.standard_normal((V, D))
out = rng.standard_normal((V, D)) / 8

def generate(block, name, texts=100, length=100):
    state, token = np.zeros((texts, D)), np.arange(texts)
    written = []
    for _ in range(length):
        state = fl(np.tanh(0.9 * state + table[token]), name)
        terms = fl(out * state[:, None, :], name)
        token = np.argmax(add_up(terms, block, name), axis=1)
        written.append(token)
    return np.array(written).T

print("format   texts that differ   median position of the first difference")
for name in ("BF16", "FP16", "FP32"):
    differs = generate(1, name) != generate(8, name)
    changed = differs.any(axis=1)
    first = np.median(differs[changed].argmax(axis=1)) if changed.any() else "-"
    print(f"{name:6s}  {changed.sum():10d} of 100   {first}")

# And a real library: one row alone, and the same row as part of a larger batch.
torch.manual_seed(0)
A, B = torch.randn(64, 512), torch.randn(512, 512)
alone, together = A[:1] @ B, (A @ B)[:1]
print("entries that differ:", int((alone != together).sum()), "of 512, largest",
      f"{(alone - together).abs().max().item():.1e}")
```

| Format | Texts that differ, of 100 | Median position of the first difference |
|---|---|---|
| BF16 | 99 | 26 |
| FP16 | 19 | 28 |
| FP32 | 0 | none within 100 tokens |

The last line of the output is not a toy. It multiplies one row by a matrix, alone and as part of 64 rows, with PyTorch on a CPU. On our computer 470 of the 512 entries differ, by at most $5\times10^{-5}$. The PyTorch documentation says explicitly that this can happen.

A study by Yuan and co-authors (2025) measured the effect on benchmarks. In BF16 with greedy decoding, the accuracy of a small reasoning model varied by up to 9 percent between different batch sizes, GPU counts and GPU types.

What can one do? The first way is to make the kernels **batch-invariant**: always cut the sums into the same pieces, whatever the batch size is. In the test of Thinking Machines all 1,000 answers were then equal, and the time rose from 26 to 42 seconds after some optimization. The second way is to keep the shapes fixed by filling the batch with padding (CoRun, August 2026). For several GPUs, one can use the same tree of additions inside and between the GPUs (Zhang et al., November 2025), or avoid additions between GPUs and use whole numbers for the rest (Unimatch, November 2026). The last two were built for reinforcement learning, where the trainer and the generator should agree bit by bit. In September 2026 a small language model, Open-1B, was published together with a training procedure in which others can repeat each single step bit by bit on other hardware.

Do you need this? For debugging, for audits, and for the mismatch in reinforcement learning, yes. For the question whether method A is better than method B, no: there, a result that holds only for one order of additions is not a result. Use several seeds and report the spread.

### Comparing floating-point results in tests

How should a test decide whether a new kernel is right? Not with `==`, because a correct kernel may add in another order. And not with a tolerance that is raised until the test passes. The tolerance should come from the precision and from the length of the sums.

A common test is

```math
|a-b|\le\text{atol}+\text{rtol}\cdot|b| .
```

The relative part `rtol` handles numbers of ordinary size. The absolute part `atol` is needed near zero, where a relative comparison makes no sense. Both have to be chosen with the data in mind. PyTorch's `assert_close` uses $\text{rtol}=1.3\times10^{-6}$ and $\text{atol}=10^{-5}$ for float32, and $\text{rtol}=0.016$ for BF16. If all your numbers are around $10^{-9}$, the absolute part accepts everything.

For a sum or a matrix product there is a better yardstick than $|b|$. Because of cancellation, the result can be near zero although the terms are large. The errors belong to the terms. So divide the error by $\sum_k|a_kb_k|$, which for matrices is the product of the absolute values, $|A||B|$. Relative to this, an entry with inputs rounded to a format with $u_{\text{in}}$ and an accumulator with $u_{\text{acc}}$ has an error of about

```math
2u_{\text{in}}+\sqrt n\thinspace u_{\text{acc}}
```

in the typical case, and $n\thinspace u_{\text{acc}}$ instead of $\sqrt n\thinspace u_{\text{acc}}$ in the worst case. A small safety factor, 2 in the program, is enough.

```python
def dot(a, b, inputs, accumulator):
    """Row-by-column products with a chosen input and accumulator format."""
    a, b = fl(a, inputs), fl(b, inputs)
    total = np.zeros(a.shape[0])
    for k in range(a.shape[1]):
        # A product of two short significands is exact in float64.
        total = fl(total + a[:, k] * b[:, k], accumulator)
    return total

def tolerance(n, inputs, accumulator, safety=2):
    """Allowed error relative to the sum of the |products|."""
    u_in, u_acc = (2.0 ** -FORMATS[f][0] for f in (inputs, accumulator))
    return safety * (2 * u_in + math.sqrt(n) * u_acc)

rng = np.random.default_rng(7)
print("inputs  accumulator     n   largest error   tolerance")
for inputs, acc in (("BF16", "BF16"), ("BF16", "FP32"), ("FP32", "FP32")):
    for n in (64, 1024, 4096):
        a, b = rng.standard_normal((2, 200, n))
        size = np.sum(np.abs(a * b), axis=1)
        error = np.max(np.abs(dot(a, b, inputs, acc) - np.sum(a * b, axis=1)) / size)
        print(f"{inputs:6s}  {acc:11s} {n:5d}   {error:13.1e}"
              f"   {tolerance(n, inputs, acc):9.1e}")

a = torch.tensor([1e-9, 1.0])
b = torch.tensor([2e-9, 1.0 + 1e-6])
torch.testing.assert_close(a, b)
print("assert_close accepts 1e-9 against 2e-9: the absolute part decides")
try:
    torch.testing.assert_close(a, b, rtol=1.3e-6, atol=0.0)
except AssertionError as text:
    print("with atol = 0:", str(text).splitlines()[2])
```

| Inputs | Accumulator | $n$ | Largest error of 200 products | Tolerance |
|---|---|---|---|---|
| BF16 | BF16 | 4096 | 8.6e-3 | 0.52 |
| BF16 | FP32 | 64 | 1.6e-3 | 0.016 |
| BF16 | FP32 | 4096 | 1.9e-4 | 0.016 |
| FP32 | FP32 | 4096 | 1.1e-7 | 7.9e-6 |

All errors lie within the tolerance, often far within, since the errors of the inputs partly cancel in a long product. With an FP32 accumulator the error does not grow with $n$. If a kernel with BF16 inputs shows an error that grows with $n$, its accumulator is too short. In this way a test can even find the cause.

A good test compares with a reference in FP64, reports the largest error *and its position*, uses lengths such as 1, one block, and one block plus one, and includes zeros, very large values and NaN. It keeps a separate exact test where equality is promised, for example for integer operations or for running the same kernel twice.

## Debugging NaNs and infinities

A NaN at the loss is the end of a chain. The goal is to find its first link.

### Step one: find the place

Start with cheap questions. Are the inputs and targets of the failing batch finite? Does the failure repeat with the same batch and the same weights? If yes, you have a test case, and the rest is quick. If the run is long, reload the last good checkpoint and replay from there. Save the batch number and the state of the random generators for this purpose.

Then find the first module whose output is not finite although its input was. Hooks do this without changing the model. A **hook** is a function that the framework calls after each module. For the backward pass, `torch.autograd.detect_anomaly()` reports the operation that first returned NaN. It is slow, so use it only on the failing step.

```python
import torch.nn as nn

class Direction(nn.Module):
    def forward(self, x):
        return x / x.norm(dim=-1, keepdim=True)

class PositiveRoot(nn.Module):
    def forward(self, x):
        # Looks safe, because the square root is used only where x > 0.
        return torch.where(x > 0, torch.sqrt(x), torch.zeros_like(x))

def first_bad_module(model, x):
    """Name of the first module whose output is not finite, or None."""
    found, handles = [], []
    def watch(name):
        def hook(module, inputs, output):
            ok_in = all(torch.isfinite(v).all() for v in inputs)
            if not torch.isfinite(output).all():
                found.append((name, "input was fine" if ok_in else "input was bad"))
        return hook
    for name, module in model.named_modules():
        if name:
            handles.append(module.register_forward_hook(watch(name)))
    model(x)
    for h in handles:
        h.remove()
    return found[0] if found else None

torch.manual_seed(1)
model = nn.Sequential(nn.Linear(3, 4, bias=False), Direction(),
                      PositiveRoot(), nn.Linear(4, 1))
good = torch.randn(5, 3)
bad = good.clone()
bad[2] = 0.0
print("good batch:", first_bad_module(model, good))
print("batch with an all-zero row:", first_bad_module(model, bad))

# The forward pass can be clean while the backward pass is not.
loss = model(good).sum()
loss.backward()
print("loss finite:", torch.isfinite(loss).item(),
      "  gradients finite:",
      [torch.isfinite(p.grad).all().item() for p in model.parameters()])
import warnings

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    with torch.autograd.detect_anomaly():
        try:
            model(good).sum().backward()
        except RuntimeError as problem:
            print("anomaly mode:", str(problem).split(".")[0])
```

The small model normalizes each row to length one and then takes the root of the positive entries. The program tests two batches.

In the batch with a row of zeros, module 1, the normalization, has a fine input and a bad output: 0/0. Notice that module 2 hides it. The comparison `x > 0` is false for NaN, so `torch.where` returns zeros, and the final output looks healthy. A test of the loss alone would not have found anything.

The good batch contains negative entries after the normalization, but no zero row. All outputs are finite, and so is the loss. But the gradient of the first layer is NaN. This is the trap with `torch.where` from the section on division and roots: for a negative entry, the derivative of the root is NaN, and NaN times 0 is NaN. The anomaly mode names the guilty operation, `SqrtBackward0`.

### Step two: name the cause

Only a few mechanisms create a NaN or an infinity.

| What happened | Typical source |
|---|---|
| overflow to infinity, then $\infty-\infty$, $0\cdot\infty$ or $\infty/\infty$ | exponential of a large logit, a product above 65,504 in FP16, sum of squares |
| division by zero or by a tiny number | norm of a zero vector, variance of a constant feature, an average over an empty mask |
| logarithm or root of a negative number | a variance from $\mathbb E[X^2]-\mathbb E[X]^2$ |
| logarithm of zero | a probability that underflowed, or labels at a class with $-\infty$ |
| softmax of a row that is completely masked | an empty or fully padded sequence |
| infinite derivative of a finite value | $\sqrt x$ or a norm at zero, an unused branch of `where` |
| real divergence | learning rate, a bad batch, weights that have grown for hours |

One case deserves attention because its cause and its effect lie far apart. If one infinite gradient reaches the Adam optimizer, its running averages become infinite or NaN, and they stay so for ever, because a running average never forgets NaN. All later steps are ruined although the data are fine again. So check the gradients *before* the optimizer step.

### Step three: the smallest repair

Choose the narrowest change that restores the violated assumption: a stable formula (log-sum-exp, losses with logits, Welford), float32 for one sensitive reduction, an $\epsilon$ or a clamp at the right place, gradient clipping, a smaller learning rate, or a normalization of queries and keys when attention logits grow. "Switch everything to FP32" hides the cause and costs throughput. Replacing NaN by zero with `nan_to_num` hides it completely.

For runs of several weeks, prepare for the event. Log the gradient norm of each layer and the largest activation, since the weights often grow for hours before the NaN. Skip a step whose gradients are not finite, count these skips, and stop after several in a row. Keep checkpoints from before the growth began, and not only the latest one.

## Differentiate the solved problem, not an imagined exact computation

Some layers of modern models do not apply a formula. They *solve* something: a system of linear equations, a small optimization problem, a fixed point, a differential equation. How does one calculate the gradient of a loss through such a layer? There are two answers. One can differentiate the mathematical solution, as if it had been found exactly. Or one can differentiate the steps that the solver has executed. The two are related but not the same. If the solver has converged, the derivative of the solution is a good description. If it stopped early, the output is not the solution, and only the derivative of the steps describes the program. How close the two are, and how rounding errors enter, depends again on conditioning.

### A linear solve has an adjoint solve

**One number first.** Let the layer solve $ax=b$, so $x=b/a$. Change $a$ by a small $da$, $b$ by $db$, and let $dx$ be the resulting change of $x$. The equation must still hold. Its left side changes by $(da)x+a\thinspace dx$, by the product rule, and its right side by $db$. Therefore

```math
(da)x+a\thinspace dx=db,\qquad dx=\frac{db-(da)x}{a}.
```

Now let a loss $L$ follow, and let $g=dL/dx$ be its derivative, which backpropagation has already delivered. Then $dL=g\thinspace dx$. Define $\lambda=g/a$. This gives

```math
dL=\lambda\thinspace db-\lambda x\thinspace da .
```

So the derivative for $b$ is $\lambda$, and the derivative for $a$ is $-\lambda x$. **Example:** $a=2$, $b=6$, $x=3$, and $L=x^2/2$, so $g=3$. Then $\lambda=1.5$. The derivative for $a$ is −4.5. To check, write $L=b^2/(2a^2)$. Its derivative is $-b^2/a^3=-36/8=-4.5$.

**Now matrices.** Suppose $A(\theta)x(\theta)=b(\theta)$, where $A$ is square and has an inverse, and $\theta$ stands for any parameters on which both depend. Differentiate the equation rather than an explicit inverse. The steps are the same, only the order of the factors must be kept:

```math
(dA)x+A\thinspace dx=db,\qquad dx=A^{-1}(db-(dA)x).
```

Let $g=\nabla_xL$ be the vector of the derivatives of the loss with respect to $x$. Then $dL=g^\top dx=g^\top A^{-1}(db-(dA)x)$. The expression can be calculated from the right, by solving for each possible $dA$. This needs one solve for each parameter. Or it can be calculated from the left: first the row vector $g^\top A^{-1}$, once and for all. Call it $\lambda^\top$. Multiply $\lambda^\top=g^\top A^{-1}$ by $A$ from the right and transpose, and you see that $\lambda$ is the solution of

```math
A^\top\lambda=g .
```

This is the **adjoint equation**, and $\lambda$ is the **adjoint** vector. With it,

```math
dL=g^\top dx=\lambda^\top db-\lambda^\top(dA)x.
```

Read off the derivatives. The vector $\lambda$ is the derivative with respect to $b$. The term $\lambda^\top(dA)x$ is the sum of $\lambda_i\thinspace dA_{ij}\thinspace x_j$ over all entries, so the derivative with respect to $A_{ij}$ is $-\lambda_ix_j$. As a matrix this is $-\lambda x^\top$. In the language of automatic differentiation, a derivative that is passed backwards is called a **cotangent**. So the cotangent for $b$ is $\lambda$, and the cotangent for a free matrix $A$ is $-\lambda x^\top$.

**Example with two equations.** Let

```math
A=\begin{bmatrix}2&1\cr0&1\end{bmatrix},\qquad b=\begin{bmatrix}4\cr2\end{bmatrix}.
```

The second equation gives $x_2=2$, the first $2x_1+2=4$, so $x_1=1$. Let the loss be simply $L=x_1$, so $g=(1,0)$. The adjoint equation $A^\top\lambda=g$ reads $2\lambda_1=1$ and $\lambda_1+\lambda_2=0$. So $\lambda=(0.5,-0.5)$. The derivative with respect to the entry $A_{12}$ is $-\lambda_1x_2=-1$. Directly: $x_1=(4-2A_{12})/2$, and its derivative is −1.

The cost is one additional solve with the transposed matrix. The factorization of $A$ from the forward pass can be used again, so this solve is cheap. No inverse is stored, and no solve per parameter is needed. If $A$ is built from fewer parameters, for example if it is symmetric or sparse, pass this cotangent on through the construction. A shared parameter that appears in two entries receives the sum of both derivatives. Using only one of them loses a term.

**How exact is it?** If a solver returns $\widehat x$, one can calculate the **residual** $r=b-A\widehat x$, which shows how well the equation is satisfied. Since $b=Ax$, we have $r=A(x-\widehat x)$ and

```math
x-\widehat x=A^{-1}r .
```

So a small residual means a small error only if $A^{-1}$ does not enlarge it. For an ill-conditioned $A$ the residual can be tiny and the error large. The same holds for the adjoint solve. Test the residuals of both solves, look at an estimate of the condition number, and compare the gradient with a small perturbation of the actual loss. An optimizer that receives a noisy gradient from a loosely converged solver can behave badly even when the predictions look accurate.

### Implicit differentiation of an optimizer

Now the layer returns the minimum of a function. Again we start with one number. Let the layer minimize

```math
F(x,\theta)=\tfrac12(x-3)^2+\tfrac\theta2x^2
```

over $x$. The first term pulls $x$ to 3, the second pulls it to 0 with the strength $\theta$. At the minimum the derivative with respect to $x$ is zero: $(x-3)+\theta x=0$, so $x^\star=3/(1+\theta)$. The star marks the solution. For $\theta=1$ it is 1.5.

How does $x^\star$ react to $\theta$? Here we could differentiate the formula. In general there is no formula, but there is still the equation, and it must stay true when $\theta$ changes. Differentiate the whole equation with respect to $\theta$, and remember that $x^\star$ depends on $\theta$:

```math
\frac{dx^\star}{d\theta}+x^\star+\theta\frac{dx^\star}{d\theta}=0,\qquad\text{so}\qquad\frac{dx^\star}{d\theta}=-\frac{x^\star}{1+\theta}.
```

For $\theta=1$ this is −0.75. This method is **implicit differentiation**: the solution is given only implicitly, by an equation, and one differentiates the equation.

In general, let $x^\star(\theta)$ minimize a twice differentiable function $F(x,\theta)$. Let $H=\nabla_{xx}^2F$ be the matrix of second derivatives with respect to $x$ at this point, the Hessian. We assume that it has an inverse. The condition for the minimum is $\nabla_xF(x^\star,\theta)=0$. Differentiating gives

```math
H\frac{dx^\star}{d\theta}+\nabla_{x\theta}^2F=0.
```

Here $\nabla_{x\theta}^2F$ contains the mixed derivatives, first by $x$, then by $\theta$. In the example $H=1+\theta$ and the mixed derivative is $x^\star$. For a loss $L(x^\star)$ with the gradient $g$ we need only $g^\top dx^\star/d\theta$. By the trick of the last section, solve $Hv=g$ once. The result is $-v^\top\nabla_{x\theta}^2F$. The Hessian itself need not be formed: an iterative solver such as conjugate gradients asks only for products $Hv$, and automatic differentiation delivers these.

**Conditions.** The derivation needs a solution that is isolated and a Hessian that has an inverse. With constraints, the equation for the minimum is replaced by the KKT conditions, the general conditions for a constrained minimum, and one must know which constraints are active. At a point where a constraint is about to become active, the solution can have a kink, and the ordinary derivative does not exist. If $H$ is nearly singular, the solve is ill-conditioned. This is not only a numerical nuisance. It says that the solution itself reacts strongly to small changes.

**The other way: unrolling.** A solver with a fixed number of steps $x_{k+1}=G(x_k,\theta)$ is an ordinary program, and one can backpropagate through all of its steps. This is called unrolling. It needs memory for each step, and it differentiates what was really calculated.

```python
def solve_by_steps(theta, steps, rate=0.2, x=0.0):
    """Gradient descent on (x-3)^2/2 + theta x^2/2, and d x / d theta."""
    dx = 0.0
    for _ in range(steps):
        # Differentiate the update rule itself, then apply it.
        dx = dx - rate * ((1 + theta) * dx + x)
        x = x - rate * ((x - 3) + theta * x)
    return x, dx

print("steps      x        unrolled dx/dtheta   implicit formula at that x")
for steps in (1, 5, 10, 20, 50):
    x, dx = solve_by_steps(1.0, steps)
    print(f"{steps:5d}  {x:.6f}   {dx:18.6f}   {-x / 2:20.6f}")
print("exact:", 3 / 2, -3 / 4)
```

| Gradient steps of the solver | Its output $x$ | Derivative of the steps | Implicit formula at this $x$ |
|---|---|---|---|
| 1 | 0.600000 | 0 | −0.300000 |
| 5 | 1.383360 | −0.497280 | −0.691680 |
| 10 | 1.490930 | −0.715232 | −0.745465 |
| 20 | 1.499945 | −0.749607 | −0.749973 |
| 50 | 1.500000 | −0.750000 | −0.750000 |

With few steps the two derivatives disagree. After one step from $x=0$ the output does not depend on $\theta$ at all, because the penalty has no slope at zero, so the derivative of the steps is 0. That is the truth about this one-step program. The implicit formula describes a solution that has not been reached. With many steps both converge to −0.75, and the implicit formula gets there earlier.

If the solver stops when a tolerance is reached, the number of steps itself depends on the data. Differentiating the executed steps usually ignores this decision. This can be a sensible choice, but it should be said. So there are three different things that one may do: backpropagate through a fixed number of steps, differentiate the exact solution, or stop the gradient at the solver. They are three different estimators, and changing from one to another changes the training algorithm.

### Gradient checks need a range of step sizes

How does one test a derivative that was programmed by hand? Compare it with a difference quotient. The question is how to choose the step $h$. The answer is a small model of two errors.

**One-sided difference.** The Taylor expansion says $f(x+h)=f(x)+hf'(x)+\tfrac12h^2f''(x)+\ldots$. Solve for the derivative:

```math
\frac{f(x+h)-f(x)}{h}=f'(x)+\frac h2f''(x)+\ldots
```

The term $\tfrac h2f''$ is the **truncation error**. It gets smaller with $h$. But the two function values are rounded, each with an error of up to $u|f|$. Their difference may be wrong by $2u|f|$, and dividing by the small $h$ enlarges this to $2u|f|/h$. This **rounding error** *grows* when $h$ gets smaller. The total is about

```math
E(h)=\frac h2|f''|+\frac{2u|f|}{h}.
```

At the best step the derivative of $E$ with respect to $h$ is zero: $\tfrac12|f''|-2u|f|/h^2=0$. Hence

```math
h=2\sqrt{u\thinspace \frac{|f|}{|f''|}} .
```

If $f$ and $f''$ have about the same size, $h\approx2\sqrt u$. In FP64, with $u=2^{-53}$, this is $2\times10^{-8}$, and the error is about as large. So a one-sided difference gives only about eight of the sixteen digits.

**Central difference.** Take the values on both sides, $[f(x+h)-f(x-h)]/(2h)$. In the two Taylor expansions the terms with $h^2f''$ are equal and cancel. The first remaining error is $h^2f'''/6$. The rounding error is $2u|f|/(2h)=u|f|/h$. The derivative of $\tfrac16h^2|f'''|+u|f|/h$ is zero at

```math
h=\Big(3u\thinspace \frac{|f|}{|f'''|}\Big)^{1/3},
```

which is about $7\times10^{-6}$ in FP64, with an error near $10^{-11}$. The central difference costs two evaluations for each direction and gains three digits.

![An illustrative central-difference error model separates truncation from rounding amplification; the constants are not measurements.](../diagrams/publication-gradient-step.svg)

```python
f, x0, exact = np.exp, 1.0, math.e
print("h        one-sided    central      complex step   (relative errors)")
for k in range(1, 16, 2):
    h = 10.0**-k
    one = (f(x0 + h) - f(x0)) / h
    central = (f(x0 + h) - f(x0 - h)) / (2 * h)
    comp = np.imag(np.exp(x0 + 1j * h)) / h
    errors = [abs(v - exact) / exact for v in (one, central, comp)]
    print(f"1e-{k:02d}  " + "   ".join(f"{e:10.1e}" for e in errors))
u = 2.0**-53
print("predicted best h: one-sided", f"{2 * math.sqrt(u):.1e}",
      " central", f"{(3 * u) ** (1 / 3):.1e}")
```

| $h$ | One-sided | Central | Complex step |
|---|---|---|---|
| 1e-1 | 5.2e-2 | 1.7e-3 | 1.7e-3 |
| 1e-3 | 5.0e-4 | 1.7e-7 | 1.7e-7 |
| 1e-5 | 5.0e-6 | 2.2e-11 | 1.7e-11 |
| 1e-7 | 5.1e-8 | 2.2e-11 | 1.6e-15 |
| 1e-9 | 7.9e-8 | 2.4e-9 | 0 |
| 1e-11 | 1.2e-5 | 3.8e-6 | 0 |
| 1e-15 | 1.4e-1 | 6.2e-2 | 0 |

The table shows the relative errors for $f=e^x$ at $x=1$. Both differences first improve and then get worse, with the best steps near the predicted ones. Making $h$ arbitrarily small therefore makes the check worse. In practice, sweep several steps spaced by powers of ten and look for a region where the numbers agree. For a function of many parameters, check the derivative along a random direction $v$, that is $[f(x+hv)-f(x-hv)]/(2h)$ against $v^\top\nabla f$. Scale directions and parameters sensibly, use float64, and stay away from kinks such as the zero of a ReLU, unless the test is about them.

**The complex step.** Extend $f$ to complex numbers and evaluate it at $x+ih$, where $i^2=-1$. The Taylor expansion is $f(x)+ihf'(x)-\tfrac12h^2f''(x)-\ldots$. The derivative stands in the imaginary part, separated from $f(x)$. Take the imaginary part and divide by $h$. No subtraction happens, nothing cancels, and $h$ can be as small as one likes. The last column shows that the error falls to zero in the printed digits. This is not a universal substitute, however. The function must be analytic, roughly speaking built from formulas that also work for complex numbers. An absolute value, a comparison, a complex conjugate or a piece of code that drops the imaginary part breaks the method without a message.

**Randomness and solvers.** For code with random numbers, use the same random numbers in both evaluations. With new ones, the noise of the sampling is divided by the small $h$ and hides everything. Whether fixed numbers are the right test depends on the claim. They test the derivative of one random path. If the claim is about the derivative of an expected value, average over many paths. For iterative solvers, tighten the tolerance until the error of the solver is well below the difference that you want to see. A failed check can come from a wrong derivative, an unsuitable step, an unstable solve, randomness, or a function that is not smooth there.

### A worked ill-conditioning diagnosis

Let $A$ be the diagonal matrix with the entries 1 and $10^{-8}$. Change the second entry of the right-hand side by $10^{-8}$. The second entry of the solution changes by $10^{-8}/10^{-8}=1$. The change of the right-hand side, or a residual of this size, looks tiny. But in this direction the solution is extremely sensitive.

Replacing the solver by an explicit inverse does not help, because the inverse contains the entry $10^8$. A stable algorithm solves a nearby problem exactly, and here the nearby problem has a really different solution. The difficulty lies in the question, not in the program.

**Regularization** changes the question. Solving $(A+\lambda I)x=b$ with $\lambda=10^{-4}$ replaces the entry $10^{-8}$ by about $10^{-4}$. The same perturbation now moves the solution by only 0.0001. But the solution for the second entry has also become 10,000 times smaller than before, for every right-hand side. This may be what you want, if you believe that such large values are noise. It should then be justified by the statistical or numerical purpose of the model, and reported. "Use a larger epsilon" is not a reason why the changed solution is appropriate.

### Laboratory: independent perturbations of a solve

The program checks the adjoint formula for a free matrix with two rows. It perturbs all entries of $A$ and $b$ at once in a random-looking direction, and compares the predicted change of the loss with a central difference for four step sizes. The last lines repeat the ill-conditioned example.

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

**Exercise 6.P1 (symmetric parameters).** A parameter $a$ appears in both $A_{12}$ and $A_{21}$. Given the free-matrix cotangent $\overline A$, what derivative belongs to $a$? **Solution.** $\overline A_{12}+\overline A_{21}$, by the chain rule through the shared parameterization. Changing $a$ changes both entries, and both changes reach the loss. Extracting a single matrix entry is insufficient.

**Exercise 6.P2 (tiny residual).** Does $\lVert b-A\widehat x\rVert<10^{-10}$ establish a tiny parameter gradient error? **Solution.** No. The scale of the numbers, the conditioning of $A$, the adjoint solve and the sensitivity of the loss all matter. Bound or estimate the relevant amplification, and compare a directional derivative at a solver tolerance appropriate to the signal.

**Exercise 6.P3 (truncated optimization).** A neural layer performs exactly five gradient steps. Must its unrolled derivative equal implicit differentiation at the minimizer? **Solution.** No. The layer computes the five-step map, which can remain far from the optimum and still depend on the starting point. In our table the two derivatives after five steps are −0.497 and −0.692. Equality requires additional arguments about convergence and regularity. Changing the derivative method otherwise changes the training algorithm.

## Rounding-error analysis, proved and measured

So far we have used several error bounds without a proof: that the error of a sum grows like $nu$, or like $u\log_2n$ in pairs, or like $2u$ with Kahan's method, and that random errors grow only like $\sqrt n$. An expert interview asks where these statements come from and when they hold, because low-precision training and quantized inference are designed with them. This section proves the bounds in small steps, states the assumptions of the probabilistic version, analyses stochastic rounding, and derives the error of block formats. A laboratory follows each part.

### The $\gamma_n$ lemma and the error of sums, dot products and matrix products

**A bound for several rounding steps.** Each operation multiplies its result by a factor $1+\delta$ with $|\delta|\le u$. After several operations there is a product of such factors. How far can it be from 1?

Take two factors in the mini format, where $u=1/8$. The largest product is $(9/8)^2=1.266$, the smallest $(7/8)^2=0.766$. The errors are 0.266 and −0.234. They are close to $2u=0.25$, but the first is a little larger. We look for a simple bound for $n$ factors that is always safe.

Some factors may also stand in a denominator, so let each factor be either $1+\delta_i$ or $1/(1+\delta_i)$. In both cases it lies between $1-u$ and $1/(1-u)$. For the upper end note that $(1+u)(1-u)=1-u^2\le1$, so $1+u\le1/(1-u)$. For the lower end the same inequality gives $1/(1+u)\ge1-u$. The product $P$ of $n$ such factors therefore satisfies

```math
(1-u)^n\le P\le\frac{1}{(1-u)^n}.
```

Next we need $(1-u)^n\ge1-nu$. For $n=1$ both sides are equal. If it holds for $n$, multiply by $1-u$: the left side becomes $(1-u)^{n+1}$, and the right side becomes $(1-nu)(1-u)=1-(n+1)u+nu^2$, which is at least $1-(n+1)u$. So it holds for $n+1$, and hence for all $n$. Now assume $nu<1$ and insert this:

```math
1-nu\le P\le\frac{1}{1-nu}.
```

Subtract 1. Downwards the error is at most $nu$. Upwards it is at most $\frac{1}{1-nu}-1=\frac{nu}{1-nu}$, which is larger. So we can write

```math
P=1+\theta_n,\qquad|\theta_n|\le\gamma_n,\qquad\gamma_n=\frac{nu}{1-nu}.
```

This is the $\gamma_n$ lemma (Higham 2002, Lemma 3.1). In the mini example $\gamma_2=0.25/0.75=0.333$, which is safely above 0.266. For small $nu$, $\gamma_n$ is practically $nu$. Its use is that it turns a messy product into one number.

**The running sum.** Add three numbers. The first addition gives $(x_1+x_2)(1+\delta_2)$. The second adds $x_3$ and rounds again:

```math
\hat s=\big((x_1+x_2)(1+\delta_2)+x_3\big)(1+\delta_3)=(x_1+x_2)(1+\delta_2)(1+\delta_3)+x_3(1+\delta_3).
```

Each number carries one factor for every addition through which it has passed. The first two have passed through both, the last one only through one. For $n$ numbers the same pattern reads

```math
\hat s=x_1\prod_{j=2}^n(1+\delta_j)+\sum_{i=2}^nx_i\prod_{j=i}^n(1+\delta_j).
```

The symbol $\prod$ stands for a product, as $\sum$ stands for a sum. No number has more than $n-1$ factors. By the lemma each product is $1+\theta$ with $|\theta|\le\gamma_{n-1}$. The exact sum is the part with the ones. What remains is the error:

```math
|\hat s-s|\le\gamma_{n-1}\sum_i|x_i| .
```

Read the formula for $\hat s$ once more. It says that the computed sum is the *exact* sum of slightly changed numbers $x_i(1+\theta)$. This is a **backward** error statement: summation is backward stable, with a backward error of at most $\gamma_{n-1}$. The relative **forward** error follows by dividing by $|s|$. It is bounded by $\gamma_{n-1}$ times $\sum_i|x_i|/|\sum_ix_i|$. This ratio is the condition number of the sum. For positive numbers it is 1. If large terms cancel, it can be as large as one likes.

**Better orders.** The number of factors on a term is the number of additions through which it passes. This immediately gives the bounds for other ways of adding. In pairwise summation each term passes through $\lceil\log_2n\rceil$ additions (the brackets mean "rounded up"), so the bound is $\gamma_{\lceil\log_2n\rceil}$. In **blocked summation**, blocks of $b$ numbers are added one after the other, and then the $n/b$ block sums. A term passes through at most $b-1$ additions in its block and $n/b-1$ afterwards, so the bound is $\gamma_{b+n/b-2}$. This is how matrix libraries and GPU reductions work. Which $b$ is best? The derivative of $b+n/b$ is $1-n/b^2$, which is zero at $b=\sqrt n$. For $n=10^6$ the best blocks have 1,000 numbers, and the constant falls from a million to about 2,000.

**Dot products and matrices.** A dot product of length $n$ first multiplies, which adds one more factor to each term. So

```math
|\mathrm{fl}(x^\top y)-x^\top y|\le\gamma_n\sum_i|x_i||y_i|=\gamma_n|x|^\top|y| .
```

Every entry of a matrix product $C=AB$ is a dot product. With absolute values taken entry by entry,

```math
|\hat C-C|\le\gamma_n|A||B| .
```

This bound explains two facts. Matrix products are accurate when $|A||B|$ is comparable with $|AB|$, for example for positive data, and they lose accuracy when large terms cancel. And the inner dimension $n$ governs the error, not the size of the output. It is also the reason for the yardstick in our test of kernels.

**Kahan's compensated summation** keeps a correction term. Each step computes $y=x_i-c$, $t=s+y$, $c=(t-s)-y$ and $s=t$. When $|s|\ge|y|$, the quantity $(t-s)-y$ is computed without error, and it equals the rounding error of the addition $s+y$. This is known as the Fast2Sum property. The idea of the proof: $t$ and $s$ are close to each other, so $t-s$ is exact by Sterbenz's lemma, and what remains is a difference of two nearly equal numbers, which fits again. The error of each addition is thus carried into the next one instead of being lost. Only the errors of the small corrections themselves remain, and the bound is

```math
|\hat s-s|\le(2u+O(nu^2))\sum_i|x_i| ,
```

independent of $n$ to first order (Higham 2002, Section 4.3). It costs four operations for each number and a chain of dependent steps. On accelerators a wider accumulator achieves the same effect more cheaply. This is why products of FP8 and FP16 numbers are accumulated in FP32, and why an accumulator with too few bits is a known danger for FP8 training, as we saw with 14 bits.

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

For $n$ uniform random values between 0 and 1, summed in float32 with $u=2^{-24}$, the program gives:

| $n$ | Running sum | Worst-case bound | $\sqrt n\thinspace u$ | In pairs | Its bound |
|---|---|---|---|---|---|
| $10^3$ | 1.07e-7 | 5.95e-5 | 1.88e-6 | 1.40e-8 | 5.96e-7 |
| $10^4$ | 1.19e-7 | 5.96e-4 | 5.96e-6 | 2.11e-8 | 8.34e-7 |
| $10^5$ | 1.98e-7 | 6.00e-3 | 1.88e-5 | 3.52e-8 | 1.01e-6 |
| $10^6$ | 1.12e-5 | 6.34e-2 | 5.96e-5 | 3.14e-8 | 1.19e-6 |

The errors of the running sum are far inside the worst-case bound, and also inside the scale $\sqrt n\thinspace u$. The sum in pairs hardly gets worse with $n$. The last line of the program is the warning. It adds the constant 0.1 a million times. The relative error is $9.58\times10^{-3}$, more than 150 times $\sqrt n\thinspace u$. The reason is that the same number is added again and again, and within one binade each addition is rounded in the same direction.

### Probabilistic error analysis: when $\sqrt n$ is justified

The worst case $nu$ happens only if every rounding error has its largest size and the same sign. What do we expect in a normal case?

**The idea in one step.** Think of each $\delta_i$ as a random number between $-u$ and $u$ with the mean zero, independent of the others. The logarithm of the product $\prod(1+\delta_i)$ is $\sum\log(1+\delta_i)\approx\sum\delta_i$, since $\log(1+\delta)\approx\delta$ for small $\delta$. For independent numbers the variances add (Chapter 3). Each variance is at most $u^2$, so the variance of the sum is at most $nu^2$, and the standard deviation is at most $\sqrt n\thinspace u$. This is the same reason why a drunken walker is about $\sqrt n$ steps away from the start after $n$ steps, and not $n$.

**With a guarantee.** Hoeffding's inequality (Chapter 3) turns this into a probability. For $n$ independent numbers with mean zero between $-u$ and $u$,

```math
P\Big(\Big|\sum_i\delta_i\Big|\ge\lambda\sqrt n\thinspace u\Big)\le2e^{-\lambda^2/2}.
```

Here $\lambda$ counts how many times $\sqrt n\thinspace u$ we allow. Higham and Mary (2019, *SIAM J. Sci. Comput.* 41(5), [MIMS EPrint 2018.33](https://eprints.maths.manchester.ac.uk/2673/)) carried out the details, including the difference between $\log(1+\delta)$ and $\delta$, which is of order $u^2$. If the $\delta_i$ are independent and have mean zero, then for any $\lambda>0$, with probability at least $1-2\exp(-\lambda^2(1-u)^2/2)$,

```math
|\theta_n|\le\tilde\gamma_n(\lambda)=\exp\Big(\lambda\sqrt nu+\frac{nu^2}{1-u}\Big)-1=\lambda\sqrt nu+O(u^2).
```

So $\gamma_n$ can be replaced by $\tilde\gamma_n(\lambda)$ in all bounds of the last section: sums, dot products and matrix products have error constants of order $\lambda\sqrt n$ with high probability.

**Numbers.** With $\lambda=6$ the probability of failure is $2e^{-18}\approx3\times10^{-8}$ for one product of factors. A float32 dot product of length $10^6$ is then expected to have a relative backward error of at most about $6\times10^3u\approx3.6\times10^{-4}$, and not $nu\approx6\times10^{-2}$. One detail: a dot product has $n$ such products, one for each term, and all of them should be small at the same time. Adding their failure probabilities gives $10^6\cdot3\times10^{-8}\approx3$ percent. With $\lambda=8$ it is about $3\times10^{-8}$, and the bound grows only from 6 to 8 times $\sqrt n\thinspace u$.

**When the assumptions fail.** Rounding to nearest is not random at all. The error is a fixed function of the data. For well-mixed data the errors behave *as if* they were independent, but there are two common exceptions. The first is a sum of equal numbers, or of numbers of the same sign and size, where each addition loses the same low bits, as in the sum of 0.1. The second is **stagnation**, where the accumulator has become so large that each new number is below half of its spacing, as with the counter that stops at $2^{24}$ and with our weight. In both cases the error grows linearly with $n$. So the probabilistic bound is the right model for well-mixed data. It is the wrong one for many small updates, and this is just the case that matters for optimizer states in low precision.

### Stochastic rounding

Stochastic rounding makes the random model true. It maps $x$ between consecutive representable numbers $a< x< b$ to $b$ with probability $p=(x-a)/(b-a)$ and to $a$ otherwise. We have seen that the average is exactly $x$, so the error $\mathrm{fl}(x)-x$ has the mean zero.

**The price is variance.** The error is $b-x$ with probability $p$ and $-(x-a)$ with probability $1-p=(b-x)/(b-a)$. Its mean square is

```math
\frac{x-a}{b-a}(b-x)^2+\frac{b-x}{b-a}(x-a)^2=\frac{(x-a)(b-x)}{b-a}\big[(b-x)+(x-a)\big]=(x-a)(b-x).
```

The bracket is $b-a$ and cancels. A product of two numbers with a fixed sum is largest when both are equal, so the variance is at most $(b-a)^2/4$, and the standard deviation is at most half a spacing, about $u|x|$. A single error, however, can be almost a full spacing, twice as large as the largest error of rounding to nearest. For our weight, $x=1.1$ between 1 and 1.25, the variance is 0.1·0.15 = 0.015 and the standard deviation 0.12.

**No stagnation on average.** An update $\Delta$ below half of the spacing at $w$ is lost by rounding to nearest, every time. Stochastic rounding moves $w$ to the next number with the probability $\Delta/\text{spacing}$. The expected change is exactly $\Delta$. Most updates still do nothing, but now and then one of them makes a full step, just often enough. After many updates the errors have partly averaged out. How large is the remaining spread? Each update adds the variance $\Delta(\text{spacing}-\Delta)$. For a total distance $D$ one needs $D/\Delta$ updates, so the variances add up to $D\thinspace (\text{spacing}-\Delta)$.

### What theory and hardware add

**Theory.** Connolly, Higham and Mary (2021, *SIAM J. Sci. Comput.*) show that the rounding errors of a computation under stochastic rounding are **mean independent**: whatever happened before, the next error has the mean zero. This is weaker than independence, but it is enough. Azuma's inequality, the version of Hoeffding's for such sequences, which are called martingale differences, gives the $\lambda\sqrt n\thinspace u$ bounds of the last section without any assumption on the data. For rounding to nearest these bounds are a model. For stochastic rounding they are a theorem.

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

In float16, with $u=2^{-11}\approx4.88\times10^{-4}$, the running sum of 20,000 uniform values has the relative error 0.794. The sum stagnates at 2,048, where the spacing is 2 and every number below 1 rounds away. Kahan's summation in the same format has the relative error $7.99\times10^{-6}$. A weight of 1 receives 10,000 updates of $10^{-4}$, below half of the float16 spacing of $9.8\times10^{-4}$ at 1. Rounding to nearest leaves it at exactly 1.0000. Under stochastic rounding, 200 independent runs end with the mean 2.0042 and the standard deviation 0.0303, and the exact value is 2. Our estimate of the spread gives $\sqrt{1\cdot(0.00098-0.0001)}=0.0296$, which fits.

**Hardware uses few random bits.** The exact version compares the fraction $(x-a)/(b-a)$ with a random number of unlimited precision. A chip compares only the first $r$ bits, and the fraction is cut to $r$ bits before. The cut always goes down, so a small bias comes back.

```python
def fl_stochastic(x, name, rng, bits=None):
    """Stochastic rounding; bits limits the precision of the random number."""
    p, emin, _ = FORMATS[name]
    x = np.asarray(x, dtype=np.float64)
    exponent = np.maximum(np.frexp(x)[1] - 1, emin)
    spacing = 2.0 ** (exponent - p + 1)
    low = np.floor(x / spacing)
    fraction = x / spacing - low
    r = rng.random(np.shape(x))
    if bits is not None:
        # The hardware compares only the first few bits.
        fraction = np.floor(fraction * 2**bits) / 2**bits
        r = np.floor(r * 2**bits) / 2**bits
    return (low + (r < fraction)) * spacing

rng = np.random.default_rng(8)
print("mini format, 100,000 copies of 1.1:")
sample = fl_stochastic(np.full(100_000, 1.1), "mini", rng)
print("  share rounded up", np.mean(sample == 1.25), " mean", round(sample.mean(), 4))

print("BF16 weight 1, 1000 updates of 0.003, exact result 4 (400 runs)")
print("  nearest:", 1.0, end="")
for bits in (None, 8, 2, 1):
    w = np.ones(400)
    for _ in range(1000):
        w = fl_stochastic(w + 0.003, "BF16", rng, bits)
    label = "exact" if bits is None else f"{bits} bits"
    print(f"   {label}: {w.mean():.3f} (sd {w.std():.3f})", end="")
print()

# Products of n factors (1 + delta): the typical and the worst-case error.
print("     n   95% of errors below   2 sqrt(n) u   n u    (stochastic, FP16)")
u = 2.0**-11
for n in (100, 1000, 10_000):
    exact, rounded = np.ones(1000), np.ones(1000)
    for _ in range(n):
        factor = 1 + 0.01 * rng.standard_normal(1000)
        exact = exact * factor
        rounded = fl_stochastic(rounded * factor, "FP16", rng)
    error = np.quantile(np.abs(rounded / exact - 1), 0.95)
    print(f"{n:6d}   {error:19.4f}   {2 * math.sqrt(n) * u:11.4f}   {n * u:.2f}")
```

| BF16 weight 1 after 1,000 updates of 0.003 (exact: 4) | Mean of 400 runs | Standard deviation |
|---|---|---|
| nearest | 1 | 0 |
| stochastic, exact comparison | 4.002 | 0.180 |
| stochastic, 8 random bits | 3.973 | 0.166 |
| stochastic, 2 random bits | 2.000 | 0 |
| stochastic, 1 random bit | 1.000 | 0 |

The row with two bits is instructive. Near 1 the fraction is 0.003/0.0078 = 0.38. Cut to two bits it is 0.25, so the weight moves, though too slowly. From 2 on the spacing is twice as large, the fraction is 0.19, and cut to two bits it is 0. The weight stagnates at exactly 2, in each run. Our estimate for the exact version is a variance of 1·(0.0078 − 0.003) + 2·(0.0156 − 0.003) = 0.030, so a standard deviation of 0.17, near the measured 0.18.

The second part of the output checks the bound with $\sqrt n$. It multiplies up to 10,000 random factors in FP16 with stochastic rounding. In 95 percent of the runs the relative error stays below 0.056 for $n=10{,}000$. The bound with $\lambda=2$ is 0.098, and the worst case $nu$ would be 4.9, which says nothing.

**Where it is used.** Gupta and co-authors (2015) trained networks with 16-bit fixed-point numbers with stochastic rounding. Today it allows weights and optimizer states in BF16 or less without an FP32 master copy, and recipes for FP4 training use it for gradients. A paper of December 2026 by Behric shows a new case. In reinforcement learning, the trainer updates master weights and sends rounded copies to the inference engines. With a 4-bit format and rounding to nearest the copies *never changed*, although the masters learned. Rounding the copies stochastically at each transfer repaired this.

The cost is a random number for each rounding and a variance that does not vanish. So it is used for updates and gradients, where many errors average out, and usually not for activations in the forward pass. One more limit: unbiased numbers do not give unbiased results of a curved function. If $\hat x$ has the mean $x$ and the variance $v$, then $\hat x^2$ has the mean $x^2+v$. A paper of December 2026 by Beuzeville and co-authors derives conditions under which a whole network is nevertheless exact in expectation.

### Block floating point and microscaled formats

A format with few exponent bits has a narrow range, so a tensor is stored as small numbers times a scale. With one scale per tensor, a single outlier fixes the scale for every element. **Block floating point** shares one scale across a block of $b$ consecutive elements.

**The rule for the scale.** The OCP Microscaling (MX) specification fixes $b=32$, a scale that is a power of two stored in 8 bits, and element formats FP8, FP6, FP4 or INT8. Version 1.0 (2023) called the scale format E8M0. Version 1.1 (October 2026) renamed it to UE8M0, with U for "unsigned". Let $M$ be the largest absolute value in the block, and let $e_{\max}$ be the largest exponent of the element format, 2 for FP4, whose largest number is $1.5\cdot2^2=6$. The scale is

```math
X=2^{\lfloor\log_2M\rfloor-e_{\max}}.
```

The brackets mean "rounded down". For $M=5$: $\log_25=2.3$, rounded down 2, minus 2 gives 0, and the scale is 1. This is what we used by hand. In general $M/X$ lies between 4 and 8, in the top binade of FP4. Values above 6 are cut to 6. If $M/X$ is close to 8, this costs up to a quarter of the largest value. Version 1.1 therefore allows an adjustment that doubles the scale in such cases.

NVIDIA's NVFP4 uses blocks of 16, a scale in FP8 (E4M3) and a second FP32 scale for the whole tensor. An FP8 scale is not restricted to powers of two, so the largest value of the block can be mapped very close to 6. The price is one scale for 16 elements instead of 32, and a real multiplication. The storage follows by counting: MXFP4 needs 4 + 8/32 = 4.25 bits for each element, NVFP4 4 + 8/16 = 4.5 bits.

**The error of one element.** Divide an element by the scale and call the result $y$. The error depends on where $y$ falls among the FP4 numbers 0, 0.5, 1, 1.5, 2, 3, 4, 6.

| Size of $y$ | Spacing of FP4 there | Largest relative error |
|---|---|---|
| 4 to 6 | 2 | 20 percent |
| 2 to 4 | 1 | 20 percent |
| 1 to 2 | 0.5 | 20 percent |
| 0.5 to 1 | 0.5 | 33 percent |
| 0.25 to 0.5 | 0.5 | up to 100 percent |
| below 0.25 | | 100 percent, the element becomes 0 |

In the first three rows the exponent bits of the element do their work: the spacing shrinks with the number, and the relative error is at most $\tfrac14/\tfrac54=20$ percent, reached at the middle between 1 and 1.5. Below 1 the exponent bits are used up. The numbers are subnormal, the spacing stays at 0.5, and the relative error grows. Below 0.25 nothing is left. Since the largest element of the block has $y$ between 4 and 8, every element that is more than 16 to 32 times smaller than the largest one is lost.

In an older kind of block floating point the elements are plain integers without own exponent bits. There the spacing is the same for the whole block, and an element $k$ binades below the largest one loses $k$ bits, one for each binade. Exponent bits in the elements postpone this loss.

So the error is governed by the **dynamic range within each block**. Smaller blocks reduce it, because an outlier spoils only its own block. The costs are the storage for the scales and hardware that can apply them inside the matrix product. Rotations that spread outliers across channels before the rounding (Chapter 45) attack the same problem from the other side: they do not shrink the block, they make its numbers more equal.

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

The data are 131,072 Gaussian numbers, of which one in 997 is multiplied by 30.

| One scale for | Relative error | Share of elements that become zero |
|---|---|---|
| the whole tensor | 0.7444 | 99.91 percent |
| 1,024 elements | 0.4637 | 58.97 percent |
| 32 elements | 0.1461 | 10.27 percent |
| 16 elements | 0.1360 | 8.18 percent |

With one scale for the tensor, practically only the outliers survive. With 16 or 32 elements most blocks contain no outlier, and the error comes near what FP4 can do.

**Exercise 6.E1.** A reduction over $n=2^{20}$ float32 values is implemented as 1,024 blocks of 1,024 sequential additions followed by a sequential sum of the block results. What is its worst-case error constant, and how does it compare with sequential and pairwise summation? **Solution.** Each term passes through at most 1023 + 1023 additions, so the bound is $\gamma_{2046}\approx2046u\approx1.2\times10^{-4}$. For sequential summation it is $`\gamma_{2^{20}-1}\approx6.7\times10^{-2}`$, and for pairwise summation $\gamma_{20}\approx1.2\times10^{-6}$. Under the probabilistic model all three shrink to roughly the square root of their counts times $u$.

**Exercise 6.E2.** An optimiser keeps the Adam second-moment estimate in bfloat16 and updates it with $\beta_2=0.999$. Late in training the estimate stops changing. Why, and what are two fixes? **Solution.** The update adds $(1-\beta_2)(g^2-v)$. When $g^2$ is of the same order as $v$, this is a relative change of order $10^{-3}$. Half of the bfloat16 spacing is between $2\times10^{-3}$ and $4\times10^{-3}$ of the number, so round-to-nearest discards the update: stagnation. Keeping the state in FP32 fixes it, or updating it with stochastic rounding, which preserves the expected change. A third option is Kahan-style compensation with a second bfloat16 buffer.

**Exercise 6.E3.** Why do MX formats use power-of-two scales, and what accuracy does that cost? **Solution.** A power-of-two scale is applied by adding to the exponent, which is exact and cheap in hardware, and it is stored in 8 bits. The cost is that the block maximum lands anywhere in the top binade of the element format, between 4 and 8 for FP4, instead of at the largest element value 6. Up to one bit of the range is wasted, or the maximum is cut. The FP8 scale of NVFP4 recovers most of this at the price of a real multiplication.

## Implementation laboratory

The laboratory collects the short formulas of the chapter in one program, so that you can change numbers and see what breaks. It contains, in this order: the cancellation in the variance, the float32 accumulator that stalls, the binary cross-entropy in three versions, a sigmoid that calculates each branch only where it is safe, attention weights with an explicit rule for a completely masked row, the softmax overflow in float16, the quadratic formula, and the dependence of a sum on its order.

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

Look at four lines of the output. The variance from the textbook formula is −4.47 in float32, while the true value is 1.00. The naive cross-entropy is infinite for the logit −100 with label 1 and for 40 and 100 with label 0. The stable version agrees with PyTorch in all five cases. The naive solution of the quadratic equation is $-7.45\times10^{-9}$, and the stable one $-10^{-8}$. And the same million numbers, added in two orders, differ by 0.00018.

## Failure cases to recognize

| What was written | What goes wrong | What to do |
|---|---|---|
| `torch.log(torch.softmax(z))` | the probability underflows, the logarithm is $-\infty$ | `log_softmax`, or the loss with logits |
| `x == 0.3` after a calculation | 0.3 is not a stored number | compare with a tolerance |
| optimizer state in FP16 with $\epsilon=10^{-8}$ | $\epsilon$ is stored as 0 | state in FP32 |
| weights in BF16 without master weights | small updates are rounded away | FP32 master, or stochastic rounding |
| running average with rate 0.999 in BF16 | it stops changing | FP32 state |
| clipping before `unscale_` | the limit is divided by the loss scale | unscale first |
| positions in the type of the model | positions above 256 fall together in BF16 | integers or float32 |
| `(int64_t)(row * width + col)` | the overflow happened before the cast | cast an operand |
| `torch.where` around a root or logarithm | NaN gradient from the unused branch | make the input of this branch safe |
| variance as mean of squares minus square of the mean | negative variance, NaN after the root | Welford or two passes |
| `if loss > 1e3: stop` | false for NaN | test `isfinite` |
| one benchmark run with another batch size | differences of rounding look like progress | several seeds, the same settings |

## Interview questions with model answers

These are answers as one would say them, in about half a minute each.

**"What does a floating-point number consist of?"** A sign, an exponent and a fraction. The value is the significand, a number from 1 up to 2, times a power of two. The exponent bits set the range and the fraction bits set the relative precision. Neighbouring numbers are equally spaced inside one doubling, and the spacing doubles with each doubling.

**"Why is 0.1 + 0.2 not equal to 0.3?"** None of the three numbers has a finite binary form, since their denominators are not powers of two. The stored values are the nearest neighbours, and the sum is rounded again. In FP64 the result is 0.30000000000000004. Compare with a tolerance.

**"BF16 or FP16?"** BF16 has the range of FP32 with 8 bits of precision. FP16 has 11 bits of precision, but its largest number is 65,504 and small gradients vanish. For training, range failures are worse, so BF16 is the usual choice and needs no loss scaling. FP16 can be better when two programs must agree closely, as in reinforcement learning.

**"What is a master weight?"** The FP32 copy of a weight that receives the updates. An update is often a thousand times smaller than the weight, and half of the BF16 spacing is about 0.2 to 0.4 percent of the weight. Without the FP32 copy most updates would be rounded away.

**"What is catastrophic cancellation?"** Two nearly equal numbers are subtracted, and the leading digits cancel. The subtraction itself is exact, but the rounding errors already in the two numbers become large relative to the small result. The cure is another formula, for example `log1p`, Welford's variance, or a shifted softmax.

**"How do you compute softmax safely?"** Subtract the largest logit from all logits. The result does not change, because the common factor cancels, and the largest exponential is 1. For the loss, subtract the shifted correct logit from the logarithm of the shifted sum, so that the maximum is never added back.

**"Why do two runs with the same seed differ?"** A seed fixes the random numbers but not the order of additions, and floating-point addition depends on the order. Atomic additions change the order from run to run. Another batch size or number of GPUs changes it in a repeatable way. Deterministic settings remove the first, only fixed shapes or invariant kernels remove the second.

**"What do you do when the loss is NaN?"** Repeat the failing step with the same batch and weights. Check inputs, then activations with hooks, then gradients. Find the first module with a finite input and a bad output. Then repair that operation, and not the whole model.

**"Is Kahan summation used on GPUs?"** Rarely. It needs four dependent operations for each number. Hardware usually offers a wider accumulator, which solves the same problem more cheaply. Its idea is useful for optimizer states: a second low-precision buffer keeps what the rounding lost.

## Hard interview questions with worked answers

Numerical questions appear in research-engineer, ML-systems, and quantitative-developer interviews. The best answers give the specific numbers (bits, ranges, thresholds) and then the remedy. Try each question before you read the answer.

**Q1 (breadth). "Compare float32, float16, bfloat16, and the two FP8 formats. Why did bfloat16 win for training?"**

*The principle.* The formats differ in how they split their bits between the exponent, which gives range, and the mantissa, which gives precision.

*The numbers.* Float32 has 8 exponent bits and 23 stored mantissa bits: machine epsilon $2^{-23}\approx1.2\times10^{-7}$, maximum about $3.4\times10^{38}$. Float16 has 5 and 10: epsilon $2^{-10}\approx9.8\times10^{-4}$, maximum 65,504, smallest normal number $6.1\times10^{-5}$, smallest subnormal $6.0\times10^{-8}$. Bfloat16 has 8 and 7: the same exponent width and the same smallest normal number as float32, but epsilon $2^{-7}\approx7.8\times10^{-3}$, about two to three decimal digits. FP8 E4M3 has the maximum 448 and E5M2 the maximum 57,344.

*Why bfloat16 won.* Training failures come mostly from range, that is, from overflowing activations and vanishing gradients, and not from precision. With the range of float32, training can usually do without loss scaling. Conversion from float32 only means rounding to the upper half of the bits. The low precision is tolerable because matrix products accumulate in float32, and master weights and optimizer states stay in float32 (Chapter 40).

*And FP8.* E4M3 is used for weights and activations in the forward pass, and often E5M2 for gradients, which need range more than precision. Both need scales per tensor or per block.

**Q2 (depth). "In float32, start at zero and add 1.0 a hundred million times. What do you get?"**

*The answer* is 16,777,216, which is $2^{24}$.

*Why.* Float32 has 24 significant bits, 23 stored and the implicit one. Whole numbers are exact up to $2^{24}$. From there the spacing is 2, and $2^{24}+1$ is exactly halfway between two neighbours. It rounds to the one with an even mantissa, which is $2^{24}$ itself. Every further addition does nothing.

*The general lesson.* The absolute rounding error of a running sum grows with the size of the sum, so adding many small terms loses them. Ten million copies of 0.1, added one after the other in float32, give 1,087,937 instead of $10^6$. NumPy's pairwise summation gives 999,989.

*Remedies.* Pairwise summation, whose bound grows like $\log n$ instead of $n$ and which GPU reductions effectively use. Kahan's compensated summation, which carries the lost part along. Or a wider accumulator.

*The connection to training.* An update smaller than half of the spacing of a bfloat16 weight, about $2^{-8}$ of the weight or less, rounds to no change. For a weight of 1 the spacing is $2^{-7}=0.0078$, and updates below 0.0039 vanish. This is why master weights are kept in float32 or updated with stochastic rounding.

**Q3 (math). "Write a numerically stable binary cross-entropy that takes a logit."**

*Start.* For the label $y$, 0 or 1, and the logit $z$, $L=-y\log\sigma(z)-(1-y)\log(1-\sigma(z))$.

*Remove the sigmoid.* With $\log\sigma(z)=-\log(1+e^{-z})$ and $\log(1-\sigma(z))=-z-\log(1+e^{-z})$ the loss becomes $L=(1-y)z+\log(1+e^{-z})$.

*Remove the overflow.* For large negative $z$ the exponential overflows. Rewrite $\log(1+e^{-z})=\max(-z,0)+\log(1+e^{-\vert z\vert})$. This gives

```math
L=\max(z,0)-zy+\log\left(1+e^{-\vert z\vert}\right),
```

where the last term is computed with `log1p`. This is the softplus of $z$ minus $zy$. It never overflows for a finite logit whose size the format can hold, and it keeps full precision for confident predictions.

*Why not the direct way.* It fails twice. For $z=-100$, $\sigma(z)$ underflows in float32 calculated as $1/(1+e^{100})$, and the loss is infinite. For $z=40$, $1-\sigma(z)$ is exactly 0. This is why frameworks provide `binary_cross_entropy_with_logits` and why models should output logits.

**Q4 (depth). "Why can the same PyTorch training run give different results on the same GPU, and what can you do about it?"**

*The root.* Floating-point addition is not associative: $(a+b)+c$ can differ from $a+(b+c)$ in the last bits, and much more under cancellation.

*What changes the order on one GPU.* Atomic additions in operations such as `index_add` and `scatter_add`, some convolution algorithms of cuDNN and its choice of an algorithm by a speed test, and matrix kernels that combine partial sums atomically or run in several streams. The usual cuBLAS matrix product is not on this list: with one stream it repeats bit by bit on the same hardware and version. Other batch sizes or kernels change the order too, but in a repeatable way.

*Why it matters.* The training amplifies small differences, so that two runs from the same seed can look visibly different after thousands of steps.

*Remedies.* `torch.use_deterministic_algorithms(True)`, which selects deterministic kernels or raises an error. The variable `CUBLAS_WORKSPACE_CONFIG`. No cuDNN benchmarking. Seeds for each random generator, including the workers of the data loader. This costs speed and does not make results equal across hardware or library versions. For scientific claims the right response is several seeds and a reported spread (Chapter 62).

**Q5 (math). "Why is $\mathbb E[x^2]-\mathbb E[x]^2$ a bad way to compute a variance, and what is better?"**

*The problem.* If the mean is large relative to the standard deviation, the two terms are nearly equal, and their difference suffers catastrophic cancellation. The relative error of the result is about $\epsilon_{\text{mach}}\thinspace\mathbb E[x^2]/\mathrm{Var}(x)$. With mean $10^4$ and standard deviation 1 the ratio is $10^8$, and in float32 every digit can be wrong. The result can even be negative.

*Two passes.* Calculate the mean, then average the squared deviations.

*One pass.* Welford's algorithm updates the mean and the sum of squared deviations: $\delta=x-\bar x$, then $\bar x\leftarrow\bar x+\delta/n$, then $M_2\leftarrow M_2+\delta(x-\bar x)$. The variance is $M_2/n$.

*In parallel.* Two partial results are merged with $\Delta=\bar x_b-\bar x_a$ by $\bar x=\bar x_a+\Delta\thinspace n_b/n$ and $M=M_a+M_b+\Delta^2n_an_b/n$. Kernels for normalization layers can use both formulas to compute the statistics in one pass over memory.

**Q6 (depth). "What is loss scaling, and why is it needed for float16 but not bfloat16?"**

*The problem.* In float16 the smallest positive number is about $6\times10^{-8}$. Many gradients in deep networks are smaller, and they become zero.

*The method.* Multiply the loss by a factor $S$, for example $2^{16}$. By the chain rule every gradient is multiplied by $S$ and moves into the representable range. Divide by $S$ in float32 before the optimizer step.

*Dynamic scaling.* Increase $S$ from time to time. If an infinity or NaN appears, skip the step and halve $S$.

*Bfloat16* has the exponent range of float32, so small gradients remain representable, with reduced precision, and no scaling is required.

*Follow-up: clipping.* Divide by $S$ before clipping by norm. Otherwise the limit is applied to scaled values, and the effective limit is $c/S$.

**Q7 (debugging). "Your loss becomes NaN at step 12,000. How do you find the cause?"** *(A similar question about the usual causes, with follow-ups on loss scaling, bfloat16 and slowly growing weights, is reported on PracHub, 2026, for machine-learning engineers, without a company, in our wording.)*

*Find the first bad operation.* Reload the last checkpoint and replay. Check the batch, the loss, and the gradient norm of each parameter, which should be logged anyway. Use `torch.autograd.detect_anomaly()` on the failing step for the backward pass, and hooks that test the output of each module for the forward pass.

*Know the usual sources.* The logarithm of a probability that has become zero. A division by a variance or norm that is zero, for example in a sequence that consists only of padding. The derivative of the square root at zero. The exponential in float16 above about 11.1. Attention rows that are completely masked, so that the softmax computes 0/0. A learning rate or a batch that makes the weights diverge first.

*If the weights grew slowly for hours,* the NaN is only the last act. The logs of the norms show where the growth began. Look there for the cause, for example missing weight decay, attention logits without normalization, or a learning rate that is too high for one layer.

*Useful facts.* The test `x != x` is true exactly for NaN. A single NaN goes through every sum. With dynamic loss scaling, occasional skipped steps are normal and many in a row are not.

*Automatic recovery.* Skip the update when gradients are not finite, count the skips, and go back to an older checkpoint after several in a row. Without the count, a run can skip every step for days.

**Q8 (depth). "Is $x+1=x$ possible in floating point? For which $x$?"**

*Yes,* as soon as the spacing at $x$ is at least 2, because 1 is then at most half a spacing. In float32 this first happens at $x=2^{24}$, which is 16,777,216, where $2^{24}+1$ is a tie and rounds to the even neighbour $2^{24}$. In float64 the threshold is $2^{53}\approx9\times10^{15}$, in bfloat16 it is $2^8=256$, and in float16 $2^{11}=2048$. For infinity it holds as well.

*One detail.* Directly above the threshold not every number has this property. At $x=2^{24}+2$, the sum $x+1$ is a tie whose even neighbour is $2^{24}+4$, so the result is $x+2$. From $2^{25}$ on the spacing is 4, and $x+1=x$ holds for every number.

*Where it matters.* A step counter in float32 stops after 16.8 million steps. Position indices computed in bfloat16 cannot all be distinguished above 256, a source of long-context errors, which is why positions and angles are computed in float32. And token counts must not be accumulated in low precision.

**Q9 (breadth). "What do `log1p`, `expm1`, and `logaddexp` buy you?"**

`log1p(x)` calculates $\log(1+x)$ without rounding $1+x$ first. In float32, $\log(1+10^{-8})$ calculated literally is $\log1=0$, while `log1p` returns $10^{-8}$. `expm1(x)` calculates $e^x-1$ without the subtraction and keeps full relative precision for small $x$.

`logaddexp(a, b)` calculates $\log(e^a+e^b)=\max(a,b)+\mathrm{log1p}(e^{-\vert a-b\vert})$ without overflow. It is the building block of dynamic programming in log space: the forward algorithm for hidden Markov models and CTC (Chapters 48 and 52), log-domain Sinkhorn iterations, and sums of log-probabilities in beam search. With more than two terms the same idea is log-sum-exp.

These functions turn formulas that are correct on paper into formulas that are correct on the machine.

**Q10 (depth). "A tensor has three billion elements and your custom kernel produces garbage for the last part of it. What is a likely cause?"**

*Integer overflow in index arithmetic.* A signed 32-bit integer holds values up to $2^{31}-1\approx2.147\times10^9$. A linear index computed as `blockIdx.x * blockDim.x + threadIdx.x` in `int`, or a byte offset computed in 32 bits, wraps around for large tensors and reads or writes the wrong memory.

*The clue* is that the failure starts at a size boundary, near element $2^{31}$, or at element $2^{29}$ if byte offsets of 4-byte numbers overflow, and not at a random place.

*The repair.* Convert to 64 bits before multiplying. In Triton, offsets of very large tensors need explicit `tl.int64` casts.

*Related errors.* The product of the dimensions can overflow when a size is computed. A data loader that stores token offsets in int32 fails for corpora above two billion tokens. Add a test with a tensor just above the limit, or a unit test of the index function alone, which needs no memory.

**Q11 (depth). "How do you compare two floating-point results in a test?"**

*Not with equality,* except for operations that are exact by design. Use $\vert a-b\vert\le\mathrm{atol}+\mathrm{rtol}\thinspace\vert b\vert$. The relative part handles ordinary values, the absolute part values near zero, for which relative error is meaningless.

*The tolerance comes from the computation.* A dot product of length $n$ in float32 has a worst-case error of order $n\epsilon_{\text{mach}}$ and a typical error of order $\sqrt n\thinspace \epsilon_{\text{mach}}$, relative to $\sum_i\vert u_iv_i\vert$. A bfloat16 kernel against a float64 reference needs a tolerance of about a few times $10^{-2}$, a float32 kernel around $10^{-5}$ to $10^{-6}$. In the program below, sequential float32 dot products of length $10^3$ to $10^7$ have errors of only $3\times10^{-8}$ to $10^{-7}$ relative to that sum, far below the worst case.

*Good practice.* Compare with a higher-precision computation of the same mathematical result, and report the largest error and where it occurs, not just pass or fail (Chapter 38).

**Q12 (math). "Derive the error bound for summing $n$ numbers, and say when $\sqrt n$ is allowed."**

*Each addition* returns the exact sum times $1+\delta$ with $|\delta|\le u$. The term $x_i$ passes through at most $n-1$ additions and collects that many factors.

*Many factors.* The product of $k$ of them is $1+\theta$ with $|\theta|\le\gamma_k=ku/(1-ku)$. So $|\hat s-s|\le\gamma_{n-1}\sum_i|x_i|$.

*Interpretation.* The computed sum is the exact sum of slightly changed inputs. The relative error is $\gamma_{n-1}$ times the condition number $\sum|x_i|/|\sum x_i|$.

*The square root.* If the errors are independent with mean zero, their sum has a standard deviation of at most $\sqrt n\thinspace u$, and Hoeffding's inequality gives $\lambda\sqrt n\thinspace u$ with probability at least about $1-2e^{-\lambda^2/2}$. For rounding to nearest this is a model. It fails when equal numbers are added or when the sum stagnates. For stochastic rounding it is a theorem, because each error has mean zero whatever happened before.

**Q13 (systems). "The same prompt at temperature zero gives different answers from our API. Where does this come from, and how would you remove it?"**

*Not from sampling,* since the largest logit is chosen. And usually not from random thread order either: the kernels of a normal forward pass repeat exactly for the same input.

*From the batch.* The server groups requests by load. Another batch size leads to another division of the sums, and the logits change in the last bits. When two tokens are almost equal, the choice flips, and all later tokens depend on it. In one published test, 1,000 equal requests gave 80 different texts.

*How to verify.* Send the same request alone several times. Then send it in batches of different sizes. Log the first token that differs and the gap between its two largest logits. Also exclude trivial causes: a changed model version, a prefix cache in another format, another GPU type.

*How to remove it.* Batch-invariant kernels, which cut each sum into the same pieces for every batch size, or fixed shapes with padding. Both cost speed. With several GPUs the reduction between them must be fixed too.

*Is it worth it?* For audits, debugging and reinforcement learning, often yes. For a chat product, explain the behaviour and keep the speed.

**Q14 (coding). "Implement a loss that aggregates per-sample losses, clips large values and ignores NaN and infinity. What are the dangers?"** *(Reported: PracHub, 2026, company not stated, in our wording.)*

*The code* first makes a mask `ok = np.isfinite(loss)`. It clips `np.minimum(loss[ok], limit)`, multiplies by the weights, and divides by the sum of the weights of the finite samples. It returns the loss together with the number of clipped and the number of dropped samples. If no sample is left, it must not divide by zero.

*The gradient* of a clipped loss is zero. So the hardest examples, and the wrongly labelled ones, no longer teach anything. A softer choice is a loss that grows more slowly, such as the Huber loss, or clipping the gradient norm.

*The denominator.* If clipped samples stay in it, the loss keeps its meaning as an average. If they were removed, the loss would jump whenever a sample crosses the limit.

*The main danger* is that dropped samples become invisible. A few NaNs can be the beginning of a real problem. Log the count, alarm on it, and stop when it rises.

**Q15 (math). "Show that stochastic rounding is unbiased, calculate its variance, and say what it does for a weight update that is smaller than the spacing."**

*Unbiased.* Let $x$ lie between the neighbours $a$ and $b$, and let $p=(x-a)/(b-a)$ be the probability of $b$. The mean is $a+p(b-a)=x$.

*Variance.* $p(b-x)^2+(1-p)(x-a)^2=(x-a)(b-x)$, at most a quarter of the squared spacing.

*The update.* With $x=w+\Delta$ and the spacing $h$, the weight jumps by $h$ with probability $\Delta/h$ and otherwise stays. The mean change is $\Delta$. After $T$ updates the mean is $w+T\Delta$ and the variance is $T\Delta(h-\Delta)$, as long as the spacing does not change. Relative to the distance $T\Delta$, the noise has the size $\sqrt{(h-\Delta)/(T\Delta)}$, which falls with the number of updates. Rounding to nearest has no noise and never moves.

*Limits.* The unbiasedness holds for sums. It is lost under a curved function, and with only a few random bits in the hardware.

**Q16 (design). "We want to train in FP8. Which tensors do you convert, how do you choose scales, and how do you find out that something is wrong?"**

*Convert* the inputs of the large matrix products: weights, activations, and their gradients. Keep embeddings, the output layer, normalization, softmax, the loss, master weights and optimizer states in wider formats.

*Formats.* E4M3 for weights and activations. E5M2 or E4M3 with fine scales for gradients.

*Scales.* One scale per tensor is the cheapest and fails with outliers. Scales per block, 32 elements in MX or tiles of 128, contain the damage. A scale from the current tensor is safer than one from past steps.

*The accumulator.* Ask how many bits the hardware keeps, and move partial sums to FP32 often enough.

*Finding errors.* Train a small model in both formats with the same data and compare the loss curves over a long time, since some instabilities appear late. For single layers, log the share of values that became zero or were cut, and compare the gradient with a BF16 gradient of the same batch by its cosine. Test per layer, by switching one layer back at a time.

**Q17 (math). "Derive the best step size for a finite-difference gradient check, one-sided and central."**

*Two errors.* The truncation error falls with $h$, the rounding error grows like $1/h$. One-sided: $E(h)=\tfrac h2|f''|+2u|f|/h$. Setting the derivative to zero gives $h=2\sqrt{u|f|/|f''|}$, about $2\times10^{-8}$ in FP64, and an error of the same size.

*Central.* The terms with $f''$ cancel. $E(h)=\tfrac{h^2}6|f'''|+u|f|/h$ gives $h=(3u|f|/|f'''|)^{1/3}$, about $7\times10^{-6}$, and an error near $10^{-11}$.

*In FP32* the same formulas with $u=2^{-24}$ give $h\approx5\times10^{-4}$ for one side and about $6\times10^{-3}$ for the central difference. The errors are then about $5\times10^{-4}$ and $2\times10^{-5}$. This is why gradient checks use FP64.

**Q18 (math). "A layer returns the solution of $Ax=b$. Derive its backward pass and its cost."**

*Differentiate the equation:* $(dA)x+A\thinspace dx=db$. With the incoming gradient $g$, $dL=g^\top A^{-1}(db-(dA)x)$.

*Adjoint.* Solve $A^\top\lambda=g$. Then the gradient for $b$ is $\lambda$, and for $A$ it is $-\lambda x^\top$.

*Cost.* The forward pass factorizes $A$ in about $\tfrac23d^3$ operations. The adjoint uses the same factors in about $2d^2$. Explicit inverses are not needed.

*Traps.* A symmetric $A$ shares entries, so add both derivatives. The residual of the adjoint solve must be small too. For an ill-conditioned $A$ the gradient can be wrong although both residuals are small.

**Q19 (depth). "Which epsilon goes into LayerNorm and which into Adam, and what changes in FP16?"**

*Normalization* divides by $\sqrt{v+\epsilon}$, with typical values from $10^{-6}$ to $10^{-5}$. It guards against a zero variance. *Adam* divides by $\sqrt{\hat v}+\epsilon$, usually with $10^{-8}$. It guards against a zero gradient and also limits the step for very small gradients.

*In FP16* everything below about $3\times10^{-8}$ is stored as zero. So $10^{-8}$ disappears, and $10^{-6}$ is stored as a subnormal number, or as zero if the device flushes subnormals. Squares of gradients below about $1.7\times10^{-4}$ vanish too. Therefore the statistics and the optimizer state are computed in FP32, and the constant is chosen there.

*Do not change it silently.* The constant is part of the model. Loading weights with another $\epsilon$ changes the outputs, most of all for features with a small variance.

**Q20 (depth). "Our RL trainer in BF16 is unstable, and somebody proposes FP16. Explain the argument and what you would test."**

*The argument.* The generator and the trainer calculate the same token probabilities in different orders. In BF16 these differ noticeably, and the ratio of both enters the gradient. FP16 has three more bits, so each error is 8 times smaller, and divergences that grow with the square of the error are about 64 times smaller. The range is less critical here, since the pretrained weights have a known size and loss scaling protects the gradients.

*What I would test.* First measure the mismatch directly: the difference of the log-probabilities on the same tokens, for BF16, FP16 and FP32, before changing the training. Then run each format with several seeds and the same algorithm. As a control, make the two programs bitwise equal and see whether the instability disappears. If it does not, the format was not the cause.

*What can go wrong.* Overflow of activations above 65,504, skipped steps, a scale that keeps falling. And a deployment in BF16 or FP4 later is again another function than the one that was trained.

**Q21 (coding). "Compute log-sum-exp over a stream that arrives in chunks."** *(A follow-up of this kind is reported on PracHub, 2026, company not stated, in our wording.)*

*State.* Keep the largest value $m$ so far and $r=\sum_ie^{z_i-m}$. The result at any time is $m+\log r$.

*A new value* $z$. If $z\le m$, add $e^{z-m}$ to $r$. If $z>m$, the old sum must be expressed with the new maximum: multiply $r$ by $e^{m-z}$, add 1, and set $m=z$. The factor is below 1, so nothing overflows.

*Merging two states* works in the same way: take the larger $m$, shift the other $r$, and add. So it can run on many machines.

*Edge cases.* Start with $m=-\infty$ and $r=0$. As long as all values are $-\infty$, the result is $-\infty$, and no difference of two infinities may be formed. A long stream adds many small terms to $r$, so use FP64 for it.

Here are the programs for the two coding questions, Q14 and Q21. The first line of the output shows that one of five losses was cut and two were dropped, and that the mean of 0.5, 10 and 1.5 is 4. The last line compares the stream with a calculation on all numbers at once.

```python
def guarded_loss(losses, weights, limit):
    """Weighted mean; large losses are cut, NaN and infinite ones are dropped."""
    losses, weights = np.asarray(losses, float), np.asarray(weights, float)
    ok = np.isfinite(losses)
    kept = np.minimum(losses[ok], limit)
    total = weights[ok].sum()
    value = float(np.sum(weights[ok] * kept) / total) if total > 0 else 0.0
    return value, int(np.sum(losses[ok] > limit)), int(np.sum(~ok))

class StreamingLSE:
    """log(sum(exp(z))) for values that arrive in chunks, and for merging."""
    def __init__(self):
        self.m, self.r = -np.inf, 0.0

    def merge(self, m, r):
        if m == -np.inf:
            return
        top = max(self.m, m)
        old = self.r * np.exp(self.m - top) if self.r > 0 else 0.0
        self.m, self.r = top, old + r * np.exp(m - top)

    def add(self, z):
        m = np.max(z)
        if m > -np.inf:
            self.merge(m, np.sum(np.exp(z - m)))

    def value(self):
        return self.m + np.log(self.r) if self.r > 0 else -np.inf

print(guarded_loss([0.5, 90.0, np.nan, 1.5, np.inf], np.ones(5), limit=10.0))
z = np.random.default_rng(11).normal(0, 300, 10_000)
stream = StreamingLSE()
print("empty stream:", stream.value())
for chunk in np.split(z, 10):
    stream.add(chunk)
at_once = torch.logsumexp(torch.tensor(z), 0).item()
print("stream:", stream.value(), "  at once:", at_once)
```

The following program checks the numbers in the answers to Q1 to Q11.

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

The first six exercises repeat the main ideas. The others go from easy to hard.

**Exercise 6.1.** What is the smallest positive integer that cannot be represented exactly in float16, in bfloat16, and in float32?

*Solution.* With $p$ bits of precision, all integers up to $2^p$ are exact and $2^p+1$ is not. Float16: $2^{11}+1=2049$. Bfloat16: $2^8+1=257$. Float32: $2^{24}+1=16{,}777{,}217$.

**Exercise 6.2.** An attention score is computed as $q^\top k/\sqrt{d}$ in float16 with $d=128$, and every entry of $q$ and $k$ is about 30. Does anything overflow?

*Solution.* The dot product is about 128·900 = 115,200, which overflows float16 (maximum 65,504) before the division by $\sqrt{128}\approx11.3$. The final score, about 10,200, would have fitted. Scaling $q$ by $1/\sqrt d$ before the product, or accumulating in float32 (as tensor cores do) and dividing before the conversion, avoids it. Growth of the norms of $q$ and $k$ during training is a known instability that QK-normalization addresses.

**Exercise 6.3.** Show that $\max(z,0)-zy+\log(1+e^{-|z|})$ equals the binary cross-entropy $-y\log\sigma(z)-(1-y)\log(1-\sigma(z))$.

*Solution.* The binary cross-entropy simplifies to $(1-y)z+\log(1+e^{-z})$. For $z\ge0$ this is the stated form, since $\max(z,0)-zy=(1-y)z$. For $z<0$, use $\log(1+e^{-z})=-z+\log(1+e^{z})=-z+\log(1+e^{-|z|})$. Adding $(1-y)z$ gives $-zy+\log(1+e^{-|z|})$, which is again the stated form since $\max(z,0)=0$.

**Exercise 6.4.** A model is trained in bfloat16 with no master weights. A weight of magnitude 1 receives Adam updates of magnitude $10^{-3}$. What happens, and what is the fix?

*Solution.* The bfloat16 spacing at 1 is $2^{-7}\approx0.0078$, so updates below about 0.0039 upwards round to zero, and the weight never grows. Downwards the spacing is half as large and the limit is 0.002, which is still above the update. Keep float32 master weights, use stochastic rounding, or use Kahan-compensated updates in the optimizer.

**Exercise 6.5.** Why can the same training script give slightly different losses when run on 8 GPUs versus 16, with the same seed and global batch?

*Solution.* Gradient all-reduces sum in a different order, and different per-device batch shapes can select different kernels, so floating-point sums differ in their last bits. The nonlinear training dynamics amplify these differences. The order of the data across ranks may also differ, unless the sampler is designed to produce the same global batches, and dropout may use other random numbers on each device.

**Exercise 6.6.** Merge two Welford summaries: $(n_a,\mu_a,M_a)=(3,2,2)$ for the data $\lbrace1,2,3\rbrace$ and $(n_b,\mu_b,M_b)=(2,10,2)$ for $\lbrace9,11\rbrace$. Verify against the direct computation.

*Solution.* $n=5$, $\delta=8$, $\mu=2+8\cdot\frac25=5.2$, $M=2+2+64\cdot\frac{6}{5}=80.8$, variance 80.8/5 = 16.16. Directly: the mean of $\lbrace1,2,3,9,11\rbrace$ is 26/5 = 5.2, and the sum of squared deviations is 17.64 + 10.24 + 4.84 + 14.44 + 33.64 = 80.8.

### Warm-up

**Exercise 6.7.** Write 6.375 and 0.8125 in binary. Which of 0.5, 0.6, 0.75 and 0.7 can be stored exactly in binary?

*Solution.* $6.375=4+2+\tfrac14+\tfrac18$ is binary 110.011. $0.8125=\tfrac12+\tfrac14+\tfrac1{16}$ is binary 0.1101. Exact are $0.5=\tfrac12$ and $0.75=\tfrac34$. The others are $\tfrac35$ and $\tfrac7{10}$, whose denominators are not powers of two.

**Exercise 6.8.** Decode the mini-format numbers with the bits 0 100 11, 1 010 00 and 0 000 10. Which bits belong to 12?

*Solution.* $E=4$, $F=3$: $1.75\cdot2^1=3.5$. Sign minus, $E=2$, $F=0$: $-1\cdot2^{-1}=-0.5$. $E=0$: no leading one, $\tfrac24\cdot2^{-2}=0.125$. And $12=1.5\cdot2^3$, so $E=6$ and $F=2$: 0 110 10.

**Exercise 6.9.** Round to the mini format with ties to even: 2.2, 2.25, 2.75, 9, 11, 0.09, 14.9 and 15.

*Solution.* 2.2 becomes 2. 2.25 is a tie between 2 (bits 00) and 2.5 (bits 01) and becomes 2. 2.75 is a tie between 2.5 (01) and 3 (10) and becomes 3. 9 becomes 8, and 11 is a tie between 10 (01) and 12 (10) and becomes 12. 0.09 lies between 0.0625 and 0.125, whose middle is 0.09375, and becomes 0.0625. 14.9 becomes 14. 15 is the tie between 14 and the next step 16, which does not exist, and it becomes infinity.

**Exercise 6.10.** How far apart are neighbouring numbers near 1,000 in FP32, FP16 and BF16?

*Solution.* 1,000 lies between $2^9$ and $2^{10}$, so the spacing is $2^{9-f}$. FP32: $2^{-14}\approx0.00006$. FP16: $2^{-1}=0.5$. BF16: $2^2=4$.

**Exercise 6.11.** What do these return: `inf - inf`, `1 / inf`, `0 * inf`, `nan == nan`, `max(1, nan)` in Python?

*Solution.* NaN, 0, NaN, False. The last one is a trap: Python's `max` keeps the first argument unless the comparison says that a later one is larger. The comparison with NaN is false, so the result is 1, while `max(nan, 1)` is NaN. Never rely on `max` to detect NaN.

**Exercise 6.12.** A loss scale of $2^{16}$ is used. A gradient is $4\times10^{-9}$. What is stored in FP16 without and with the scale? Which gradients overflow with the scale?

*Solution.* Without the scale it is below $3\times10^{-8}$ and becomes 0. With it, $4\times10^{-9}\cdot65{,}536=2.6\times10^{-4}$, a normal number. Gradients of size 1 or more overflow, since 1·65,536 is above 65,520. The scaler would then skip the step and halve the scale.

**Exercise 6.13.** Which of these expressions are dangerous, and what would you write: $\log(\sum_ie^{z_i})$, $\sqrt{a^2+b^2}$ in FP16, $1-\cos x$ for small $x$, $\log(1-p)$ for tiny $p$?

*Solution.* Log-sum-exp with the maximum taken out. `hypot(a, b)`, or scaling by the larger value. $2\sin^2(x/2)$, since $1-\cos x$ subtracts nearly equal numbers. `log1p(-p)`.

### Calculations and derivations

**Exercise 6.14.** Derive the largest number, the smallest normal number and the smallest subnormal number of FP16 and of an FP6 format E3M2 that does not reserve the top exponent.

*Solution.* FP16: bias 15, largest $(2-2^{-10})\cdot2^{15}=65{,}504$, smallest normal $2^{-14}$, smallest subnormal $2^{-24}$. E3M2: bias 3. The top exponent is 7 − 3 = 4, so the largest number is $1.75\cdot2^4=28$. The smallest normal number is $2^{-2}=0.25$, the smallest subnormal $\tfrac14\cdot2^{-2}=0.0625$.

**Exercise 6.15.** Show that the relative error of rounding to nearest is at most $u/(1+u)$, slightly better than $u$. Where is it reached?

*Solution.* Scale $x$ into the interval from 1 to 2, where half a spacing is $u$. Let the rounded value be $m$. If $x$ is at least $1+u$, the relative error is at most $u/x\le u/(1+u)$. If $x$ lies between 1 and $1+u$, it is rounded to 1, the error is $x-1$, and $(x-1)/x$ grows with $x$ up to $u/(1+u)$. So the bound holds everywhere and is reached at $x=1+u$, the first tie above 1. In FP4, $u=\tfrac14$ gives 20 percent, as in our table.

**Exercise 6.16.** Add 8 + 0.5 + 0.5 + 0.5 + 0.5 in the mini format from left to right, from right to left, and with Kahan's method.

*Solution.* From the left: the spacing at 8 is 2, each 0.5 is below half of it, and the result is 8. From the right: 0.5 + 0.5 = 1, then 1.5, then 2, and 2 + 8 = 10, which is exact. Kahan, with the values of $y$: 0.5 gives $t=8$ and $c=-0.5$. Then $y=1$, a tie, $t=8$, $c=-1$. Then $y=1.5$, 8 + 1.5 = 9.5 becomes $t=10$, and $c=(10-8)-1.5=0.5$. Then $y=0$, and the result is 10. The correct sum is reached although every single 0.5 was too small.

**Exercise 6.17.** Give the condition numbers of $f(x)=x^3$, $f(x)=\sin x$ near $\pi$ and the softplus for very negative $x$. What do they mean?

*Solution.* $x\cdot3x^2/x^3=3$: the relative error triples, always. For the sine, $|x\cos x/\sin x|$ grows without limit near $\pi$, because the result is near zero while the input is not. For $x\to-\infty$ the softplus is about $e^x$, and the condition number is about $|x|$, as for the exponential.

**Exercise 6.18.** A float32 sum has $n=10^8$ positive terms. Give the worst-case bound for a running sum, for pairwise summation, and for blocks of $10^4$. Which are useful?

*Solution.* $nu=10^8\cdot6\times10^{-8}\approx6$, so $nu<1$ is violated and the lemma says nothing. Pairwise: $\lceil\log_210^8\rceil=27$ additions, $27u\approx1.6\times10^{-6}$. Blocks: $10^4+10^4-2\approx2\times10^4$ additions, $1.2\times10^{-3}$. The last two are useful.

**Exercise 6.19.** Derive Welford's update as a special case of the merge formula.

*Solution.* Let part $b$ be the single new point: $n_b=1$, $\mu_b=x_n$, $M_b=0$, and $n_a=n-1$. Then $\Delta=x_n-\mu_{n-1}=\delta$, the mean is $\mu_{n-1}+\delta/n$, and $M=M_{n-1}+\delta^2(n-1)/n$. Since $x_n-\mu_n=\delta(n-1)/n$, the last term is $\delta(x_n-\mu_n)$.

**Exercise 6.20.** Two summaries are merged in FP32 with $n_a=n_b$. Somebody writes the mean as $(n_a\mu_a+n_b\mu_b)/n$. Compare with $\mu_a+\Delta\thinspace n_b/n$ when both means are near 10,000 and $n_a=10^7$.

*Solution.* The products are near $10^{11}$, where the float32 spacing is 8,192. Each product and the sum are rounded, but the relative error stays near $u$ for each step, so the mean has an error of a few times $10^4u\approx0.0006$. The second form adds a small correction to $\mu_a$ and has one rounding of this size at the end. So the difference is a small factor, not a catastrophe. The more important danger is an integer overflow of $n_an_b=10^{14}$ in 32 bits when the correction of $M$ is calculated. Form $n_a/n$ first.

**Exercise 6.21.** For two classes with the logits $(0,d)$ and the correct class second, from which $d$ on is the loss exactly zero in FP32 and in BF16, if it is calculated as $\log(e^{-d}+1)$ with rounded addition? What does `log1p` return?

*Solution.* The sum is 1 as soon as $e^{-d}\le u$. FP32: $d\ge24\ln2=16.6$. BF16: $d\ge8\ln2=5.5$. In BF16 the loss of a prediction with 99.6 percent would thus be zero. With `log1p` the result is about $e^{-d}$, which is correct. In general losses are computed in FP32 for this reason.

**Exercise 6.22.** The running average $v\leftarrow\beta v+(1-\beta)g$ is computed with one rounding at the end in a format with unit roundoff $u$. The input jumps to a constant $g=1$, and $v$ starts at 0. At which value does $v$ stop?

*Solution.* The exact change is $(1-\beta)(1-v)$. It is lost when it is at most half of the spacing at $v$. For $v$ between $\tfrac12$ and 1, half of the spacing is $u/2$. So $v$ stops when $1-v\le u/(2(1-\beta))$. In BF16 with $\beta=0.99$ this is 0.0039/0.02 = 0.195: the average stops near 0.80 instead of 1. With $\beta=0.999$ it stops earlier: the change is $0.001(1-v)$, and in the binade from $\tfrac18$ to $\tfrac14$ half of the spacing is 0.00049, so at $v=\tfrac14$, where it becomes 0.00098, the change 0.00075 is lost. The average stops at 0.25.

**Exercise 6.23.** MXFP4 block: the largest value is 0.9 and another element is 0.05. What are the scale, the two stored values and the errors? What would an ideal scale give for the largest value?

*Solution.* $\log_20.9=-0.15$, rounded down −1, minus 2 is −3: the scale is 1/8. Then 0.9·8 = 7.2, which is cut to 6, and 6/8 = 0.75, an error of 17 percent. And 0.05·8 = 0.4, rounded to 0.5, gives 0.0625, an error of 25 percent. With the scale 0.9/6 = 0.15 the largest value is exact, and 0.05 becomes 0.333 → 0.5, that is 0.075, an error of 50 percent. A finer scale helps the largest value and not necessarily the others. With the adjustment of version 1.1 the scale is 1/4: 3.6 → 4 gives 1.0, an error of 11 percent, and 0.05 becomes 0.2 → 0.

### Code and diagnosis

**Exercise 6.24.** What is wrong with this test, and how would you repair it? `assert abs(kernel(A, B) - A @ B).max() < 1e-6`, where `A` and `B` are float32 with entries of size 100 and the inner dimension 4,096.

*Solution.* The terms have the size $10^4$, and their absolute values add up to about $4\times10^7$. Relative to this, FP32 allows a typical error of $\sqrt{4096}\cdot6\times10^{-8}\approx4\times10^{-6}$, so an absolute error of about 100 is legitimate in an unlucky case, and an error of a few units is ordinary. The limit $10^{-6}$ is absurd. Compare both with a float64 product, divide the error by $|A||B|$, and use a limit of about $10^{-5}$. In addition, `A @ B` is itself not exact.

**Exercise 6.25.** A colleague reports: "With `torch.compile` my model gives other results in the fifth digit. The compiler is wrong." How do you find out?

*Solution.* A compiler may fuse operations (FMA), change the order of sums, or choose other kernels. All of this changes last bits. The fifth digit is much for FP32 and normal for BF16 or TF32. Check the types and the TF32 flag first. Then compare both versions with an FP64 run. If both have errors of the same size, nothing is wrong. If one is much worse, bisect over the modules and look for a sum that stagnates or a cancellation.

**Exercise 6.26.** Training in FP16: the loss is fine, but the scale of the loss scaler falls from 65,536 to 1 within 20 steps. What does this say?

*Solution.* Every step had a gradient that was not finite, and smaller scales did not help. Then overflow by scaling is not the cause. Sixteen halvings lead from 65,536 to 1. Probably a gradient is NaN independent of the scale, for example from $\sqrt0$ or an unused branch of `where`, or an activation overflows already in the forward pass of one part whose result is masked in the loss. Unscaled anomaly detection on one batch finds the place. Meanwhile no update has been made.

**Exercise 6.27.** Why does `torch.where(x > 0, torch.log(x), 0)` give NaN gradients at $x=0$, and how do you write it? *(Reported as a follow-up on PracHub, 2026, company not stated, in our wording.)*

*Solution.* Both branches are part of the graph. At $x=0$ the derivative of the logarithm is $1/0=\infty$, and the selection multiplies it by 0. The product is NaN. Write `safe = torch.where(x > 0, x, torch.ones_like(x))` and then `torch.where(x > 0, torch.log(safe), 0)`. The logarithm never sees a zero.

**Exercise 6.28.** A row of joint scores in a naive Bayes classifier is $-\infty$ for each class. What should `predict_proba` return? And when does it matter that the probability of a class with the log posterior −800 is printed as exactly 0? *(Reported as follow-ups on PracHub, 2026, company not stated, in our wording.)*

*Solution.* No probabilities exist, because the model says that the observation is impossible in every class. Do not return NaN silently and do not return equal probabilities without saying so. Raise an error or return a flag, and look for the cause, usually missing smoothing. The zero matters whenever the number is used further: its logarithm is $-\infty$, a product with it is zero, and a ranking among very unlikely classes is lost. Downstream code should use the log posteriors.

**Exercise 6.29.** Gradients are accumulated over 8 small batches in FP16 with dynamic loss scaling. Where do `unscale_`, clipping, `step` and `update` belong? What would go wrong if the scale changed between two small batches?

*Solution.* All four belong after the eighth backward pass, once. The sum of the eight scaled gradients is $S$ times the sum of the gradients only if $S$ was the same in all of them. If $S$ changed from 65,536 to 32,768 in the middle, the first half would count twice as much, and no single division could repair it. Divide each loss by 8 as well if the average is wanted.

**Exercise 6.30.** A kernel computes RMSNorm in BF16, including the sum of squares over 4,096 features of size about 1. What is the result roughly?

*Solution.* The running sum of squares stagnates. A new term of about 1 is lost when half of the spacing is larger than 1. For BF16 the spacing between 256 and 512 is 2, so near 256 the terms of size 1 become ties, and larger ones still count. If all features are +1 or −1, the sum stops at exactly 256 instead of 4,096. The mean square is then 256/4096 = 1/16, the root is 1/4, and the output is four times too large. With 4,096 normally distributed features, whose squares are partly larger, our test gave 2,032 instead of about 4,096. The output is then about 1.4 times too large. No error message appears in either case.

**Exercise 6.31.** Let $n=10^6$ and add float32 numbers of size about 1 on a GPU in FP32. A colleague wants an accumulator in FP64 for safety. Is it necessary?

*Solution.* A GPU reduction works in blocks and trees. With about 2,000 additions per term, the typical error is $\sqrt{2000}\cdot6\times10^{-8}\approx3\times10^{-6}$ relative to the sum of the absolute values. For a loss or a gradient norm this is enough. It is not enough if the terms cancel almost completely, for example in a difference of two losses, or if results must be equal bit by bit, which FP64 does not guarantee either.

### Harder questions

**Exercise 6.32.** Prove Sterbenz's lemma for the case $y\le x\le2y$ with positive normal numbers: $x-y$ is a floating-point number.

*Solution.* Let $h$ be the spacing at $y$. Since $x\ge y$, the spacing at $x$ is $h$ or larger by a power of two, so both numbers are whole multiples of $h$, and so is $d=x-y$. From $x\le2y$ follows $d\le y$. So $d=kh$ with a whole number $k$ that is not larger than $y/h$. But $y/h$ is the significand of $y$ read as a whole number, which is below $2^p$. A multiple $kh$ with $k<2^p$ can be stored, because $k$ needs at most $p$ bits. (With subnormal numbers this also holds at the lower end of the range.) Hence no rounding happens.

**Exercise 6.33.** Show that Welford's sum $M_n$ computed in floating point can never decrease, if the signs of $x_n-\mu_{n-1}$ and $x_n-\mu_n$ agree. Why does this matter?

*Solution.* The added term is a product of two numbers with the same sign, so it is not negative, and rounding cannot make a non-negative number negative. Rounding is also monotone: if $a\le b$, then $\mathrm{fl}(a)\le\mathrm{fl}(b)$. Since $M_{n-1}$ is itself a stored number and $M_{n-1}\le M_{n-1}+\text{term}$, the rounded sum is at least $M_{n-1}$. So the variance is never negative and its root is never NaN. The textbook formula has no such protection.

**Exercise 6.34.** A weight at 1 gets updates $+\Delta$ and $-\Delta$ with equal probability, $\Delta=0.003$, in BF16 with rounding to nearest. Does it stay at 1? And with $\Delta=0.002$ and $\Delta=0.0045$?

*Solution.* Above 1 half of the spacing is 0.0039, below 1 it is 0.00195. For 0.003 the step up is lost, but the step down goes to 1 − 0.0039 = 0.9961. From there the spacing in both directions is 0.0039, the step 0.003 is more than half of it, and the weight moves up and down by 0.0039. It returns to 1, but never goes above it. The boundary of the binade works as a one-sided wall. For 0.002 the same happens, just barely. For 0.0045 the weight can leave 1 upwards, by 0.0078 instead of 0.0045. So the effective step depends on the place, and a symmetric random walk becomes asymmetric.

**Exercise 6.35.** A sum of $n$ terms is computed once in FP16 with stochastic rounding and once in FP16 to nearest. All terms are 0.1 and $n=10^5$, so the exact sum is 10,000. What do you expect in both cases?

*Solution.* To nearest: the sum stops when 0.1 is at most half of the spacing. The spacing is 0.125 between 128 and 256, where half of it is 0.0625, and 0.25 between 256 and 512, where half of it is 0.125. So the sum stops at 256. Stochastic: the mean is right, close to 10,000. The variance adds up as distance times (spacing minus term). The last binade, from 8,192 to 10,000 with the spacing 8, contributes 1808·7.9 ≈ 14,300. The binade from 4,096 to 8,192 with the spacing 4 contributes 4096·3.9 ≈ 16,000, the ones below together about 5,000. The standard deviation is about $\sqrt{35{,}300}\approx190$, or 2 percent. A simulation with 300 runs gave the mean 9,993 and the standard deviation 176. Unbiased does not mean accurate.

**Exercise 6.36.** You may use one FP32 number or two BF16 numbers as an accumulator. Can two BF16 numbers replace the FP32 number?

*Solution.* Nearly. Let the first number hold the rounded sum and the second the rounding error, as TwoSum provides. Together they represent about 16 significant bits, or more if the second number starts below a gap of zero bits. FP32 has 24 bits. So the pair is better than one BF16 number by about 8 bits, but not equal to FP32. Three BF16 numbers can represent every FP32 number exactly, since 3·8 = 24, and this is used on processors with fast BF16 units. The price is several operations for each addition.

## Check the hand calculations

The small examples in this chapter are meant to be done on paper. The last program recalculates the numbers of the text, the answers and the exercises.

```python
from math import cos, exp, expm1, log, log2, log10, sqrt

def near(x, y, tol=0.006):
    x, y = (v if isinstance(v, (list, tuple)) else [v] for v in (x, y))
    return len(x) == len(y) and all(abs(a - b) <= tol * abs(b) + 1e-12
                                    for a, b in zip(x, y))

mini = lambda x: float(fl(x, "mini"))
bf16 = lambda x: float(fl(x, "BF16"))

# Representation: binary fractions, the mini format, the real formats.
assert 5.25 == 0b10101 / 4 == 1.3125 * 2**2 and 1.3125 == 0b10101 / 16
assert [mini(x) for x in (0.1, 1.125, 1.375, 9, 0.04, 0.03)] == [
    0.125, 1, 1.5, 8, 0.0625, 0]
assert near(0.0625 / 0.04 - 1, 0.5625)
assert (2 - 2**-10) * 2**15 == 65_504 and near(2.0**-24, 5.96e-8)
assert near([log(65_520), 53 * log10(2), 24 * log10(2), 11 * log10(2)],
            [11.09, 15.95, 7.22, 3.31])
assert 1.875 * 2**7 == 240 and 1.75 * 2**8 == 448 and 1.75 * 2**15 == 57_344
small8 = torch.tensor([464.0, 465.0]).to(torch.float8_e4m3fn).float()
assert small8[0] == 448 and torch.isnan(small8[1])

def fp4(x, scale):
    grid = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    # Even codes come first, so that a tie goes to the even neighbour.
    order = np.array([0, 2, 4, 6, 1, 3, 5, 7])
    best = [grid[order][np.argmin(abs(grid[order] - abs(v) / scale))] for v in x]
    return [float(np.sign(v) * b * scale) for v, b in zip(x, best)]

assert fp4([5, 0.3, -1.2, 0.1], 1) == [4, 0.5, -1, 0]
assert fp4([0.3, -1.2, 0.1], 0.25) == [0.25, -1, 0.125]
# Rounding: the lost update, stochastic rounding, guard digits, conditioning.
assert near([1 / 1.125 - 1, 0.4 * 1.25 + 0.6], [-0.111, 1.1])
assert near([1.4**2 - 2, (sqrt(2) - 1.4) / sqrt(2)], [-0.04, 0.01005])
assert near([1 / log(1.0001), 1 / 2**-24], [1e4, 1.678e7])
assert mini(mini(1 + 0.125) + 0.125) == 1 and mini(1 + mini(0.125 + 0.125)) == 1.25
# Welford and the merge, on (2, 4, 8) and on the data of Exercise 6.6.
def welford_merge(a, b):
    n, delta = a[0] + b[0], b[1] - a[1]
    return n, a[1] + delta * b[0] / n, a[2] + b[2] + delta**2 * a[0] * b[0] / n
assert near(welford_merge((2, 3, 2), (1, 8, 0)), (3, 14 / 3, 56 / 3))
assert near(welford_merge((3, 2, 2), (2, 10, 2)), (5, 5.2, 80.8))
root = sqrt(100**2 - 4)
assert near([(-100 + root) / 2, 1e-8 / 7.45e-9], [-0.010001, 1.342])
# Kahan in the mini format: four updates of 0.125, and 8 + 4 * 0.5.
def kahan_mini(s, updates):
    c, path = 0.0, []
    for x in updates:
        y = mini(x - c)
        t = mini(s + y)
        c = mini(mini(t - s) - y)
        s = t
        path.append((s, c))
    return path
assert kahan_mini(1.0, [0.125] * 4) == [
    (1, -0.125), (1.25, 0), (1.5, 0.125), (1.5, 0)]
assert kahan_mini(8.0, [0.5] * 4) == [(8, -0.5), (8, -1), (10, 0.5), (10, 0)]
# Stable formulas.
total = mini(1 + mini(exp(-1)))
assert total == 1.5 and mini(1 / total) == 0.625
assert near([1 / (1 + exp(-1)), 1000 + log(1 + exp(-1)), log(1 + exp(-2))],
            [0.731, 1000.3133, 0.1269])
assert near([-log(1 / (1 + exp(-2))), exp(-40)], [0.1269, 4.25e-18])
assert near([1000 * log(0.1), 0.5 * 1e-12**-1.5, sqrt(3) * 200], [-2302.6, 5e17, 346.4])
# Integers.
assert 8192 * 262_144 == 2**31 and 4096 * 128**2 == 2**26 and 2**31 // 128**2 == 131_072
# Mixed precision.
assert near([4096 * 2**-24, 1e-9 * 2**16, 1 / 2**16], [0.000244, 6.55e-5, 1.526e-5])
assert mini(0.02) == 0 and mini(0.16) == 0.1875 and near(0.1875 / 8 / 0.02, 1.172)
assert near([2**-9, 2**-8], [0.00195, 0.0039])
# Solvers and step sizes.
a = 2.0
assert near([-(3 / a) * 3, -36 / a**3, -3 / (1 + 1) ** 2], [-4.5, -4.5, -0.75])
A = np.array([[2.0, 1], [0, 1]])
x = np.linalg.solve(A, [4.0, 2])
lam = np.linalg.solve(A.T, [1.0, 0])
assert near([*x, *lam, *(-np.outer(lam, x)).ravel()],
            [1, 2, 0.5, -0.5, -0.5, -1, 0.5, 1])
u32, u64 = 2.0**-24, 2.0**-53
assert near([2 * sqrt(u64), (3 * u64) ** (1 / 3)], [2.1e-8, 6.93e-6], 0.01)
assert near([2 * sqrt(u32), (3 * u32) ** (1 / 3)], [4.88e-4, 5.63e-3])
# Bounds.
gamma = lambda n, u: n * u / (1 - n * u)
assert near([(9 / 8) ** 2, (7 / 8) ** 2, gamma(2, 1 / 8)], [1.266, 0.766, 0.333])
assert near([2 * exp(-18), 6e3 * u32, 1e6 * u32, 2e6 * exp(-32)],
            [3.05e-8, 3.58e-4, 0.0596, 2.53e-8])
assert near([gamma(2046, u32), gamma(2**20 - 1, u32), gamma(20, u32)],
            [1.22e-4, 0.0667, 1.192e-6])
assert near([0.1 * 0.15, sqrt(0.015), sqrt(2**-10 - 1e-4)], [0.015, 0.1225, 0.0296])
assert near(sqrt(2**-7 - 0.003 + 2 * (2**-6 - 0.003)), 0.173)
assert near([4 + 8 / 32, 4 + 8 / 16, 1 / 5, 0.25 / 0.75], [4.25, 4.5, 0.2, 0.333])
# Exercises.
assert 6.375 == 0b110011 / 8 and 0.8125 == 0b1101 / 16
with np.errstate(over="ignore"):
    assert [mini(v) for v in (2.2, 2.25, 2.75, 9, 11, 0.09, 14.9, 15)] == [
        2, 2, 3, 8, 12, 0.0625, 14, float("inf")]
assert near([24 * log(2), 8 * log(2), 27 * u32, 2e4 * u32],
            [16.64, 5.545, 1.61e-6, 1.19e-3])
def average(beta):
    v = 0.0
    for _ in range(20_000):
        v = bf16(beta * v + (1 - beta))
    return v
assert near(average(0.99), 0.80) and average(0.999) == 0.25
assert fp4([0.9, 0.05], 1 / 8) == [0.75, 0.0625] and fp4([0.9, 0.05], 1 / 4) == [1, 0]
s = 0.0
for _ in range(100_000):
    s = float(fl(s + 0.1, "FP16"))
assert s == 256
spread = sum((min(2 * b, 1e4) - b) * (b / 1024 - 0.1) for b in 2.0 ** np.arange(7, 14))
assert near(sqrt(spread), 188)
assert near([64 * u32, 65_536 * 4e-9, sqrt(2**-25)], [3.8e-6, 2.62e-4, 1.73e-4])
print("all small calculations of this chapter: passed")
```

## Fundamentals and follow-up

### Floating-point evaluation and cancellation

**Fundamentals.** The sum of two positive floating-point numbers should be positive in ordinary finite arithmetic. Why can $10^{16}+1$ nevertheless equal $10^{16}$ in binary64?

**Follow-up.** Derive an overflow-resistant expression for $\log(e^a+e^b)$ for finite real inputs $a$ and $b$. Evaluate it approximately at $a=1000$, $b=999$.

### Worked solutions

**Fundamentals.** Binary64 has 53 significant bits, so whole numbers are exact up to $2^{53}\approx9\times10^{15}$. The number $10^{16}$ lies just above, between $2^{53}$ and $2^{54}$, where representable numbers are two units apart. The exact sum $10^{16}+1$ is halfway between $10^{16}$ and $10^{16}+2$. Round-to-nearest, ties-to-even selects $10^{16}$ in this case, so the increment disappears. The sum is still positive. The two facts do not contradict each other, because rounding promises a result near the sum and not a result different from both operands.

**Follow-up.** Let $m=\max(a,b)$. Factoring out $e^m$ on paper gives $m+\log(e^{a-m}+e^{b-m})$. One of the two exponents is zero, so one exponential is exactly 1, and the other is $e^{-|a-b|}$, which is at most 1. Therefore

```math
\log(e^a+e^b)=\max(a,b)+\mathop{\mathrm{log1p}}\nolimits\big(e^{-|a-b|}\big).
```

For the given inputs this is $1000+\log(1+e^{-1})\approx1000.3133$. Nothing can overflow for finite inputs, except the difference $a-b$ itself if both are near the largest number with opposite signs, and then the exponential is 0, as it should be. For an input of $-\infty$ in both places the difference is NaN, so this case needs its own test.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS229 (2026)](source:C01). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

Goldberg, "What every computer scientist should know about floating-point arithmetic" (ACM Computing Surveys, 1991), is the classic introduction; Higham, *Accuracy and Stability of Numerical Algorithms*, is the reference for error analysis, summation, and the variance algorithms. Micikevicius et al., "Mixed precision training" (ICLR 2018), introduced FP16 training with loss scaling and master weights; Micikevicius et al., "FP8 formats for deep learning" (2022), define E4M3 and E5M2; the OCP Microscaling Formats specification (2023) defines the MX formats. The PyTorch documentation on automatic mixed precision and on reproducibility gives current API details.

*Added in December 2026.* What was read for this edition, and how far. Links to arXiv lead to the abstract, and each abstract was compared with the sentences of this chapter that use it. No experiment of these works was repeated. Works of 2026 are mostly preprints.

**Formats.** The [OCP microscaling specification, version 1.1](https://www.opencompute.org/wp-content/uploads/2026/10/OCP_MicroXcaling_Spec_v1.1.0-1.pdf) (9 October 2026) was read in full. The encodings of FP8, FP6 and FP4, the block size, the rule for the scale and its new adjustment are taken from it. Abstracts: Micikevicius et al., ["FP8 formats for deep learning"](https://arxiv.org/abs/2209.05433) (2022); Rouhani et al., ["Microscaling data formats for deep learning"](https://arxiv.org/abs/2310.10537) (2023); Kalamkar et al., ["A study of BFLOAT16 for deep learning training"](https://arxiv.org/abs/1905.12322) (2019); Henry et al., ["Leveraging the bfloat16 artificial intelligence datatype for higher-precision computations"](https://arxiv.org/abs/1904.06376) (2019), on several BF16 numbers in place of one FP32 number.

**Training with few bits.** Abstracts: Micikevicius et al., ["Mixed precision training"](https://arxiv.org/abs/1710.03740) (2017); Gupta et al., ["Deep learning with limited numerical precision"](https://arxiv.org/abs/1502.02551) (2015); Fishman et al., ["Scaling FP8 training to trillion-token LLMs"](https://arxiv.org/abs/2409.12517) (2024); Mishra et al., ["Recipes for pre-training LLMs with MXFP8"](https://arxiv.org/abs/2506.08027) (2025). Abstract and the sections on number formats: NVIDIA, ["Pretraining large language models with NVFP4"](https://arxiv.org/abs/2509.25149) (2025), and the [DeepSeek-V3 report](https://arxiv.org/abs/2412.19437) (2024). NVIDIA's [introduction to low-precision training](https://docs.nvidia.com/deeplearning/transformer-engine-releases/release-2.19/features/low_precision_training/introduction/introduction.html) for Transformer Engine 2.19 was read in part. Further, seen as abstracts and not used in the text: Wang et al., ["Optimizing large language model training using FP4 quantization"](https://arxiv.org/abs/2501.17116) (2025), and Blake et al., ["Unit scaling"](https://arxiv.org/abs/2303.11257) (2023), which designs models so that all values start with a size near 1.

**Rounding theory.** The [record of Connolly, Higham and Mary](https://eprints.maths.manchester.ac.uk/2778/) (2020, published 2021) with its abstract was read. Of [Higham and Mary](https://eprints.maths.manchester.ac.uk/2673/) (2019) only the record without an abstract could be opened. The theorem is stated as in the earlier edition of this chapter, and the main step is derived in the text. Abstracts: El Arar et al., ["What is new in stochastic rounding"](https://arxiv.org/abs/2603.06060) (2026), a survey, and ["Probabilistic error analysis of limited-precision stochastic rounding"](https://arxiv.org/abs/2408.03069) (2024), on the bias with few random bits; Beuzeville et al., ["Large scale, low precision neural networks can be exact in expectation"](https://arxiv.org/abs/2612.34793) (2026); Behric, ["Stochastic rounding enables end-to-end low-precision asynchronous RL"](https://arxiv.org/abs/2612.18291) (2026); Qin and Shao, ["Cannot forget, cannot stop"](https://arxiv.org/abs/2612.29580) (2026). Higham's book, Goldberg's article, and the articles of Welford and of Chan, Golub and LeVeque were not opened again.

**Softmax and cross-entropy.** Abstracts: Blanchard, Higham and Higham, ["Accurate computation of the log-sum-exp and softmax functions"](https://arxiv.org/abs/1909.03469) (2019), an error analysis which finds the shifted formulas about as accurate as the unshifted ones when nothing overflows; Barron et al., ["A fix for softmax and cross-entropy"](https://arxiv.org/abs/2610.31642) (2026); Sun and Wang, ["Practical implications of softmax and cross-entropy numerical issues"](https://arxiv.org/abs/2612.21198) (2026).

**Reproducibility.** He et al., ["Defeating nondeterminism in LLM inference"](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) (Thinking Machines, 10 September 2025), was read through a tool that summarizes pages. Abstracts: Yuan et al., ["Understanding and mitigating numerical sources of nondeterminism in LLM inference"](https://arxiv.org/abs/2506.09501) (2025); Zhang et al., ["Deterministic inference across tensor parallel sizes"](https://arxiv.org/abs/2511.17826) (2025); Zhao et al., ["CoRun"](https://arxiv.org/abs/2608.14376) (2026); Zhu et al., ["Different parallelism, same bits"](https://arxiv.org/abs/2611.37869) (2026), which presents Unimatch; Donaghy et al., ["OPEN-1B"](https://arxiv.org/abs/2609.17380) (2026); Kim et al., ["Not all dot products are equal"](https://arxiv.org/abs/2612.26952) (2026); Shanmugavelu et al., ["Impacts of floating-point non-associativity on reproducibility for HPC and deep learning applications"](https://arxiv.org/abs/2408.05148) (2024). A case where an atomic matrix kernel does change results from run to run is Balusamy and Mohan, ["Reproducible LoRA inference through deterministic split-K reduction"](https://arxiv.org/abs/2611.10334) (2026).

**FP16 in reinforcement learning.** Qi et al., ["Defeating the training-inference mismatch via FP16"](https://arxiv.org/abs/2510.26788) (2025): the abstract and the sections on formats, loss scaling and limitations.

**Differentiating solvers.** Abstract: Blondel et al., ["Efficient and modular implicit differentiation"](https://arxiv.org/abs/2105.15183) (2021).

**Documentation,** read on 25 December 2026 for PyTorch 2.16: [automatic mixed precision](https://docs.pytorch.org/docs/2.16/amp.html), [reproducibility](https://docs.pytorch.org/docs/2.16/notes/randomness.html), [numerical accuracy](https://docs.pytorch.org/docs/2.16/notes/numerical_accuracy.html), [CUDA semantics with TF32](https://docs.pytorch.org/docs/2.16/notes/cuda.html), [matrix precision](https://docs.pytorch.org/docs/2.16/generated/torch.set_float32_matmul_precision.html), [assert_close](https://docs.pytorch.org/docs/2.16/testing.html) and [BCELoss](https://docs.pytorch.org/docs/2.16/generated/torch.nn.BCELoss.html); for cuBLAS the section [Results reproducibility](https://docs.nvidia.com/cuda/cublas/). Defaults and operation lists change between versions, so look them up for yours. The programs of this chapter were run on a CPU with PyTorch 2.8 and NumPy 1.26. Nothing was run on a GPU for this edition.

The questions marked as reported come from PracHub: [causes of a NaN loss](https://prachub.com/interview-questions/what-commonly-causes-the-loss-to-become-nan-during-training), [loss formulations that lead to NaN](https://prachub.com/interview-questions/what-loss-formulation-issues-commonly-cause-a-models-loss-to-become-nan), [a guarded cross-entropy](https://prachub.com/interview-questions/guarded-bce-loss-with-clipping-and-nan-detection) and [naive Bayes posteriors by log-sum-exp](https://prachub.com/interview-questions/stable-naive-bayes-posteriors-via-log-sum-exp). We saw them as summaries of the pages. The pages name the role of a machine-learning engineer and a date in November 2026, but no company. The wording and the answers are ours. Whether and where these questions were really asked was not verified.
