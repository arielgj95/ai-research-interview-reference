# On-device, edge, and federated systems

A woman sits in an underground train and types a message. After every word, the keyboard of her phone shows three suggestions for the next one. The train is in a tunnel, so there is no network, and the suggestions appear all the same. They come from a small neural network inside the phone. The network has learned a good part of what it knows from messages of other people, and yet nobody at the company that made it has ever read one of these messages.

This little scene contains the whole chapter. The network must fit into the memory of the phone, answer within milliseconds, and neither empty the battery nor heat the case. It is one of several versions that are in use at the same moment on millions of phones of different age, and tomorrow night some of these phones will receive a new one. If the new one is broken, somebody must notice it, although the inputs and outputs stay hidden. And when the phones help to improve the common model, they must do so without betraying what their owners write.

This chapter builds up all of these parts from the beginning. The keyboard will be our example throughout. We assume that the reader knows what a neural network is, how it is trained with gradient descent, and what a language model does. We assume nothing about phones, about chips, about cryptography or about privacy theory. Everything that is calculated for the keyboard also applies to other devices: a watch that counts steps, glasses that describe a scene, a camera in a shop, a sensor on a machine. **On-device** means that the model runs on the device of the user. **Edge** is the wider word for computers near the place where the data arise, for example a small server in a factory hall. **Federated** means that many devices train one common model together, without handing over their data.

A good answer in an interview often follows the same order as this chapter. First say what must work without a network, what may be stored, and what may be sent. Then calculate whether the model fits. Then explain how it is updated and how a failed update is undone. Only after this comes the question whether devices also train, which of them take part, and what their contributions reveal.

## Why and when to run on the device

### The keyboard, in numbers

We need some numbers to calculate with. They are assumptions, chosen to be realistic. Our keyboard is installed on 50 million phones. A person makes 2,000 key presses per day, and after each one the suggestions are calculated again. The suggestions must appear within 20 ms, otherwise a fast typist sees them only after the next key. The next-word model has a vocabulary of 30,000 words and about 11 million **parameters**, which are the learned numbers of the network. Together with a model that corrects typing errors and a dictionary, the language package of the keyboard has a size of 48 megabytes (MB).

Should this model run on the phone or on a server? The program compares the two for one million key presses. On the phone, the calculation takes about 6 ms. The way to a server and back takes 55 ms in the middle of the distribution, sometimes much longer, and in 2 percent of the cases the connection has to wake up first.

```python
import numpy as np

lat_rng = np.random.default_rng(871)
n = 1_000_000
# All times in ms; the numbers describe an assumed phone and an assumed network.
on_device = lat_rng.lognormal(np.log(6), 0.35, n)
road = lat_rng.lognormal(np.log(55), 0.5, n)
# On 2 percent of the key presses the connection has to wake up or recover.
stuck = lat_rng.random(n) < 0.02
remote = road + stuck * lat_rng.exponential(600, n) + 3
for name, t in [("on the phone", on_device), ("on the server", remote)]:
    p50, p99 = np.percentile(t, [50, 99])
    print(f"{name:14s} median {p50:4.0f} ms, 99th percentile {p99:4.0f} ms, "
          f"within 20 ms: {(t < 20).mean():.1%}")

phones, keys_a_day, kilobytes = 50e6, 2_000, 1
per_second = phones * keys_a_day / 86_400
print(f"requests per second on average: {per_second / 1e6:.2f} million; "
      f"traffic {per_second * kilobytes / 1e6:.2f} GB/s")
```

| Where the model runs | Median | 99th percentile | Within 20 ms |
|---|---|---|---|
| on the phone | 6 ms | 13 ms | practically always |
| on the server | 59 ms | 479 ms | 0.9% |

The **99th percentile** is the time that 99 of 100 requests do not exceed. For the server it is half a second, although the model itself needs only 3 ms there. No faster server can repair this, because the time is lost on the way. The last line of the output shows a second reason. Fifty million phones would send 1.16 million requests per second on average, and more in the evening.

### Five reasons for the device

The example contains the first two of five reasons. They are worth learning in full sentences, because interviewers ask which of them applies to a given product.

**Latency** is the time between the question and the answer. On the device, there is no trip through the network. This matters for everything that reacts to a finger, a voice or a movement, such as keyboards, camera effects and speech. For a robot or a car it is a matter of safety: a brake cannot wait for a radio cell.

**Availability** means that the function works at all. In a tunnel, in an aeroplane or in a cellar there is no network, and a function that people use hundreds of times per day must not disappear there.

**Privacy** means that the raw data, the typed words, photos, sounds, health values and places, never leave the device. Data that a company does not have cannot be stolen from it, demanded by a court or misused by an employee. But note the limits of this argument. The device may still send results, statistics or error reports, and these can reveal something too. We will come back to this several times.

**Cost** falls, because the hardware of the user does the calculation. For the small keyboard model this would not even matter much. For a large language model it does. Suppose that 50 million people make ten requests per day with 300 generated tokens each. (A **token** is a word or a piece of a word.) This gives $1.5\cdot10^{11}$ tokens per day. At an assumed price of 0.10 dollars per million tokens, it costs 15,000 dollars per day, or 5.5 million per year.

**Bandwidth** is the amount of data that can be sent per second. A camera with a compressed stream of 5 megabits per second sends 54 gigabytes per day. A shop with twenty cameras would fill its internet line only with pictures of empty aisles. If a small computer in the shop looks at the pictures and sends only events, almost nothing remains. (Chapter 85 calculates such cameras in detail.)

### Five things the device lacks

Against this stand five limits, and most of the chapter is about them.

| Limit | What it means | Rough size for a phone |
|---|---|---|
| **Memory** | the model shares the working memory with the system and all apps | tens to some hundred MB for a normal function, some GB for a main feature of an expensive phone |
| **Compute** | the calculating units are smaller than those in a data centre | trillions of small-number operations per second |
| **Power and heat** | the battery is small, and the case must not become hot | about 3 watts for a longer time |
| **Heterogeneity** | thousands of kinds of devices with different chips and systems | the slowest may be ten times slower than the fastest |
| **Update logistics** | the software runs on hardware that the developer does not control | some users update only after weeks, some never |

The sizes in the last column are orders of magnitude for orientation. The word **heterogeneity** simply means that the devices are different from each other. It appears a second time later, when the *data* of the users differ.

### The decision is made per function, not per product

Running on the device is natural when the input is already there and private, when the answer must come fast or without a network, and when a small model is good enough. Running on a server is natural when the model is large, when it needs fresh data from the whole world, as in a search engine or a shop with millions of products, or when it must change every hour. Many functions are **hybrid**: the device does the common part and the server the rest. A phone keyboard suggests words by itself, but it may ask a large model on a server when the user wants a whole letter to be rewritten politely.

A useful habit in an interview is to write a small table with the functions of the product as rows and these questions as columns: *How fast must it be? Must it work offline? How private is the input? How large is the smallest model that is good enough? How often does the knowledge change?* Then the decision usually makes itself, and different rows get different answers.

### Devices far smaller than a phone

Below the phone there is a world of much smaller computers. A **microcontroller** is a complete little computer on one chip, as in a watch, a washing machine or a sensor. Typical sizes are some hundred kilobytes (KB) of working memory and one or a few megabytes of permanent storage. The authors of MCUNet (2020) write that this memory is two to three orders of magnitude smaller than that of mobile phones, and they still brought picture recognition with more than 70 percent accuracy on ImageNet to such a chip. The field is called **TinyML**.

For such devices, energy decides everything. Take a sensor with a button cell of 230 milliampere-hours at 3 volts. The stored energy is the product of current, time and voltage: $0.230\cdot3600\cdot3=2{,}484$ joules. (One **joule** is one **watt** for one second.) If the device uses 1 milliwatt on average, it lives for $2484/0.001=2.48$ million seconds, about 29 days.

Suppose that it should recognize a wake word, the word with which people address it. The good model needs 20 milliwatts while it runs. If it ran all the time, the battery would be empty after a day and a half. So one builds a **cascade**. A tiny model that needs only 0.1 milliwatts listens all the time and wakes the good model if something sounds like the word. If that happens during 1 percent of the time, the average is

```math
0.1+0.01\cdot20=0.3\ \text{milliwatts},
```

and the battery lasts 96 days. The first model must miss almost nothing, because what it misses is lost. False alarms cost only a little energy. The share of the time during which a unit is active is called the **duty cycle**, and for battery devices it is the most effective number to change.

## What limits a device

### Two kinds of memory

A phone has two kinds of memory, and confusing them is a common mistake. The permanent storage, called **flash**, keeps its content without power. It is large, often 128 GB or more, but slow. The working memory, called **RAM** or DRAM, is ten times smaller and about ten times faster or more. A model file lies in flash. To calculate with it, the processor needs the weights in RAM.

RAM is shared. If the user opens the camera, the system needs space and may end the processes of other apps without asking them. An app that uses much memory is a preferred victim. For this reason models are often **memory-mapped**. The app tells the system: “treat this file as if it were memory”. Pages of the file are then read only when they are touched, and the system may drop them again at any time, because the original is still in flash. The app survives, but the next request has to read the pages again and is slow. The first request after a pause, called a **cold start**, therefore needs its own measurement.

### Calculating is cheap, fetching numbers is expensive

The chip can be slow for two reasons. Either there is too much to calculate, or the numbers do not arrive fast enough from RAM. Let a step of the model need $C$ arithmetic operations and read $B$ bytes. The hardware can calculate $F$ operations per second and read $W$ bytes per second. If both happen at the same time, the step takes at least as long as the slower of the two:

```math
t\ge\max\Big(\frac{C}{F},\thinspace\frac{B}{W}\Big).
```

This is the **roofline** argument, which Chapter 46 treats in detail. $W$ is called the **memory bandwidth**. The program applies the formula to four tasks on an assumed phone with 10 trillion operations per second and 50 GB per second. A multiplication with a following addition counts as two operations. For the energy we assume that the chip needs 4 watts while it works.

```python
def run(name, multiply_adds, megabytes, tops, bandwidth, watts):
    """Time and energy of one step, from the two limits of the hardware."""
    calculate = 2 * multiply_adds / (tops * 1e12) * 1000
    read = megabytes / (bandwidth * 1000) * 1000
    ms = max(calculate, read)
    limit = "arithmetic" if calculate > read else "reading"
    print(f"{name:27s} calculate {calculate:7.3f} ms, read {read:6.2f} ms, "
          f"limit: {limit}, energy {ms * watts:5.1f} mJ")

phone = dict(tops=10, bandwidth=50, watts=4)
run("keyboard, one word", 11e6, 11, **phone)
run("photo model, one picture", 4e9, 6, **phone)
run("3B model, one new word", 3e9, 1_500, **phone)
run("3B model, 500 words read", 500 * 3e9, 1_500, **phone)
```

| Task | Calculate | Read | What limits | Energy |
|---|---|---|---|---|
| keyboard, one word | 0.002 ms | 0.22 ms | reading | 0.9 mJ |
| photo model, one picture | 0.80 ms | 0.12 ms | calculating | 3.2 mJ |
| language model with 3 billion parameters, one new word | 0.6 ms | 30 ms | reading | 120 mJ |
| the same model reads a text of 500 words | 300 ms | 30 ms | calculating | 1,200 mJ |

Let us check the third row by hand. The model has 3 billion parameters with 4 bits each. That is 1.5 GB. For every new word, every weight is used once, so all of them must be read: $1.5/50=0.030$ seconds. The arithmetic is $2\cdot3\cdot10^9$ operations, and at $10^{13}$ per second this takes 0.6 ms. Fifty times more time goes into the reading than into the calculation. A chip with ten times more arithmetic would change nothing at all. In the last row, the same weights are read once and then used for all 500 words, so arithmetic becomes the limit. We will need both cases again for language models.

These are lower bounds. Real programs start slowly, wait for each other and use the units badly. If a measured time is much larger than the bound, it pays to search for the reason. If it is close to the bound, only another model helps.

### Energy

The energy column of the table is confirmed by a second way of calculation. In a well-known overview, Horowitz (2014) states that a memory access will still cost about 10 picojoules per bit even with a better connection between memory and processor. (A picojoule is $10^{-12}$ joules.) Reading 1.5 GB, that is $1.2\cdot10^{10}$ bits, then costs $1.2\cdot10^{10}\cdot10^{-11}=0.12$ joules. This is the same 120 millijoules. The agreement is partly luck, because both numbers are rough, and modern phone memory may need less. But the message is reliable: **most of the energy goes into moving numbers, not into multiplying them**. In the same paper, one access to the main memory costs about a hundred times as much as an operation inside the processor. A smaller model therefore saves energy even when the arithmetic stays the same.

How much is that for the user? A phone battery with 4,000 milliampere-hours at 3.85 volts stores $4\cdot3600\cdot3.85\approx55{,}400$ joules. One percent is 554 joules. With 0.12 joules per word, the language model writes about 4,600 words for one percent of the battery. That is acceptable if somebody wants a summary now and then. It is not acceptable for a function that runs all the time in the background. The keyboard needs 2,000 times 0.9 millijoules per day, less than 2 joules. Here the calculation itself hardly matters. More important is that the function does not wake up a sleeping processor at the wrong moments.

### Heat: why the first minute is a lie

A phone has no fan. The heat of the chip spreads through the case and goes into the air and the hand. Let $T$ be the temperature of the case, $T_a$ the temperature of the air and $P$ the power in watts. Two facts are enough for a useful model. The warmer the case, the more heat it gives away: the outflow is $(T-T_a)/R$, where $R$, the **thermal resistance**, says how many degrees of difference are needed to get rid of one watt. And whatever heat does not leave warms the case: $C$ joules raise it by one degree, where $C$ is the **heat capacity**. Together:

```math
C\thinspace\frac{dT}{dt}=P-\frac{T-T_a}{R}.
```

When does the temperature stop rising? When inflow and outflow are equal, thus at $T_\infty=T_a+PR$. In between, the distance to this final value shrinks exponentially, because the differential equation says that the distance $D=T_\infty-T$ changes at the rate $-D/(RC)$. A phone that starts at air temperature therefore follows

```math
T(t)=T_a+PR\left(1-e^{-t/(RC)}\right).
```

Now the numbers, again assumed: $R=7$ degrees per watt, $C=120$ joules per degree, air at 25 degrees, and a limit of 45 degrees for the skin. Which power can the phone bear forever? $PR$ must stay below 20 degrees, so $P\le20/7=2.9$ watts. What happens at 6 watts? The final value would be $25+42=67$ degrees. The limit is reached when $42\thinspace(1-e^{-t/840})=20$, which gives $t=-840\ln(1-20/42)=543$ seconds. For nine minutes everything looks perfect. Then the system protects the user and reduces the speed. This is **thermal throttling**.

The program compares two ways to handle this. One app always runs at full speed until the system intervenes and allows only 30 percent of the power, until the phone is three degrees cooler. The other looks at the temperature and slows down early and gently.

```python
import math

def temperature(watts, seconds, air=25, resistance=7, capacity=120):
    """Case temperature after a constant power, starting at air temperature."""
    tau = resistance * capacity
    return air + watts * resistance * (1 - math.exp(-seconds / tau))

print("6 W:", [round(temperature(6, 60 * m), 1) for m in (1, 5, 9, 20)])

def talk(minutes, plan, limit=45.0, full_watts=6.0, full_speed=30.0):
    """plan(T) gives the share of full power. Above the limit, 30% at most."""
    T, words, log, hot = 25.0, 0.0, [], False
    for second in range(minutes * 60):
        hot = T > limit or (hot and T > limit - 3)
        share = min(plan(T), 0.3) if hot else plan(T)
        T += share * full_watts / 120 - (T - 25) / (7 * 120)
        words += share * full_speed
        log.append(share * full_speed)
    return words, log, T

for name, plan in [("full speed", lambda T: 1.0),
                   ("slow down early", lambda T: min(1, max(0.3, (46 - T) / 4)))]:
    words, log, T = talk(30, plan)
    by_minute = [sum(log[60 * m:60 * m + 60]) / 60 for m in (0, 8, 10, 15, 29)]
    print(f"{name:16s} words per second in minute 1, 9, 11, 16, 30:",
          [round(x) for x in by_minute], f"jumps: "
          f"{sum(abs(a - b) > 5 for a, b in zip(log, log[1:]))}, words {words:,.0f}")
```

| Words per second in minute | 1 | 9 | 11 | 16 | 30 | Sudden jumps | Words in 30 minutes |
|---|---|---|---|---|---|---|---|
| full speed | 30 | 30 | 9 | 9 | 9 | 5 | 32,139 |
| slow down early | 30 | 20 | 15 | 14 | 14 | 0 | 32,944 |

The amount of work is nearly the same, because the heat that the case can give away is the same. But the user of the first app experiences a machine that suddenly becomes three times slower. The second one is predictable. Android offers the function *getThermalHeadroom* for this purpose. It forecasts how close the phone will be to severe throttling, where the value 1.0 means that this point is reached.

For measurements the conclusion is simple. A test of one minute on a cool phone measures something that users of a long session never see. A serious benchmark runs for ten minutes or more and reports the speed at the end as well as at the beginning.

## Making models fit

### Count the bytes first

The size of a model file is the number of parameters times the number of bits per parameter, divided by 8. For our keyboard we count as follows. Every one of the 30,000 words has a vector of 256 numbers, which makes 7.68 million parameters. Then there are four transformer layers of width $d=256$. Chapter 85 counts $12d^2$ weights for such a layer, here 786,432, and four of them give 3.15 million. Together there are 10.8 million parameters. With the usual 32 bits each, the file has 43 MB. With 8 bits it has 10.8 MB.

The count shows something typical of small language models: most of the weights are not in the layers but in the word table. Two tricks attack it directly. First, the network needs a table at the input, which turns words into vectors, and one at the output, which turns a vector into a score for each word. If both are the *same* table, 7.68 million parameters are saved. This is called **weight tying** or embedding sharing, and we have already assumed it. The paper on MobileLLM (2024) names it, together with narrow, deep networks, as a building block of good models with less than a billion parameters. Second, one can write the table as a product of two smaller ones, $30{,}000\times64$ and $64\times256$. They have 1.92 and 0.02 million numbers, a quarter of the original. This is a **low-rank factorization**: every word is described by only 64 numbers, and one common matrix turns them into 256.

Now we need a model with which we can really experiment. The next program builds a small world of typed text. There are 400 words and six topics, such as work, family or sport. After each word, some words are likely, and for half of the words it depends on the topic which ones. The model sees the last word and the average of all earlier ones, from which it can guess the topic. For a phone keyboard with three suggestions, the natural measure is the share of words that are among the three with the highest scores. We call it **top 3**.

One detail is important for the rest of the chapter. The model is trained with *public* text, which covers only two of the six topics. The users write about all six.

```python
import torch
from torch.nn.functional import cross_entropy

# One thread, so that the results can be repeated exactly.
torch.set_num_threads(1)
kb = torch.Generator().manual_seed(874)
WORDS, TOPICS, LENGTH = 400, 6, 12
frequency = 1 / torch.arange(1, WORDS + 1).float()
frequency /= frequency.sum()

# After every word, each topic has five likely next words.
likely = torch.stack([torch.multinomial(frequency.sqrt(), 5, generator=kb)
                      for _ in range(TOPICS * WORDS)]).view(TOPICS, WORDS, 5)
# After every second word, the topic does not matter.
likely[:, ::2] = likely[:1, ::2]
follow = 0.1 * frequency.repeat(TOPICS, WORDS, 1)
follow.scatter_add_(2, likely, torch.tensor([.45, .2, .12, .08, .05])
                    .expand(TOPICS, WORDS, 5).contiguous())

def write(mixture, sentences, gen):
    """Sentences of one person, whose topics have the given probabilities."""
    topic = torch.multinomial(mixture, sentences, True, generator=gen)
    text = [torch.multinomial(frequency, sentences, True, generator=gen)]
    for _ in range(LENGTH - 1):
        p = follow[topic, text[-1]]
        text.append(torch.multinomial(p, 1, generator=gen)[:, 0])
    return torch.stack(text, 1)

def new_model(width, hidden, gen):
    s = lambda *shape: torch.randn(*shape, generator=gen)
    return {"E": 0.1 * s(WORDS, width), "W": s(2 * width, hidden) / (2 * width) ** .5,
            "U": s(hidden, width) / hidden ** .5, "b": torch.zeros(WORDS)}

def scores(m, text):
    """Scores for the next word after every word but the last."""
    e = m["E"][text[:, :-1]]
    count = torch.arange(1, LENGTH).view(1, -1, 1)
    so_far = e.cumsum(1) / count
    h = torch.relu(torch.cat([e, so_far], 2) @ m["W"])
    return 10 * (h @ m["U"]) @ m["E"].T + m["b"]

def loss(m, text):
    return cross_entropy(scores(m, text).flatten(0, 1), text[:, 1:].flatten())

def top3(m, text):
    """Share of the words that are among the three suggestions."""
    best = scores(m, text)[:, 3:].topk(3, -1).indices
    return (best == text[:, 4:, None]).any(-1).float().mean().item()

def train(m, text, steps, lr=3e-3, batch=128, objective=loss):
    m = {k: v.clone().requires_grad_() for k, v in m.items()}
    optimizer = torch.optim.Adam(m.values(), lr)
    for _ in range(steps):
        optimizer.zero_grad()
        pick = torch.randint(len(text), (batch,), generator=kb)
        objective(m, text[pick]).backward()
        optimizer.step()
    return {k: v.detach() for k, v in m.items()}

# Public text knows only two topics. The users write about all six.
public = torch.tensor([1., 1, 0, 0, 0, 0]) / 2
users = torch.ones(6) / 6
public_text, public_test = write(public, 20_000, kb), write(public, 4_000, kb)
user_test = write(users, 4_000, kb)
small = train(new_model(32, 128, kb), public_text, 3_000)
print("parameters:", sum(v.numel() for v in small.values()))
print(f"top 3, public text {top3(small, public_test):.3f}, "
      f"text of the users {top3(small, user_test):.3f}")
```

On public text, the right word is among the three suggestions in 67.8 percent of the cases, on the text of the users only in 50.1 percent. This gap is realistic. Books and web pages are not what people type to their friends. We will first make this model smaller and then, in the second half of the chapter, let the phones close the gap.

### Quantization: from decimal numbers to small whole numbers

**Quantization** replaces every weight by a whole number with few bits. Take a table whose largest absolute value is 0.635. With 8 bits we can store whole numbers from $-127$ to 127. So we choose the step $S=0.635/127=0.005$ and store $q=\text{round}(w/S)$. The weight 0.2834 becomes $q=57$. When we need it, we calculate $57\cdot0.005=0.285$. The error is 0.0016, and it can never be larger than half a step, 0.0025.

How large is the error on average? If the weights are spread smoothly, the rounding error $e$ is equally likely everywhere between $-S/2$ and $S/2$. Its mean square is

```math
\frac1S\int_{-S/2}^{S/2}e^2\thinspace de=\frac1S\cdot\frac{2}{3}\Big(\frac S2\Big)^3=\frac{S^2}{12}.
```

One bit more halves the step and therefore divides the mean square error by four. On the logarithmic scale that engineers use, where ten decibels (dB) are a factor of ten, this is $10\log_{10}4=6$ dB per bit. The ratio between the mean square of the weights and that of the error is called the **signal-to-noise ratio**.

The program measures it for our word table and also measures what it does to the suggestions. It compares two variants. Either the whole table has one step, or every row, that is, every word, has its own. (For the two other tables, the rows belong to the inputs of the layer.)

```python
def round_to_grid(x, bits, per_row=False):
    """Symmetric quantization: whole numbers from -L to L times a step."""
    L = 2 ** (bits - 1) - 1
    # One step for the table, or one for each word or each input.
    largest = x.abs().amax(1, keepdim=True) if per_row else x.abs().max()
    step = largest / L
    return (x / step).round().clamp(-L, L) * step

def quantize(m, bits, per_row):
    return {k: v if k == "b" else round_to_grid(v, bits, per_row)
            for k, v in m.items()}

def signal_to_noise(x, y):
    return (10 * torch.log10((x ** 2).sum() / ((x - y) ** 2).sum())).item()

weights = sum(v.numel() for k, v in small.items() if k != "b")
for bits in (8, 6, 4, 3, 2):
    out = []
    for per_row in (False, True):
        q = quantize(small, bits, per_row)
        out += [signal_to_noise(small["E"], q["E"]), top3(q, public_test)]
    print(f"{bits} bits, {weights * bits / 8 / 1000:5.1f} kB: one step per table "
          f"{out[0]:5.1f} dB, top 3 {out[1]:.3f}; "
          f"one step per row {out[2]:5.1f} dB, top 3 {out[3]:.3f}")
```

| Bits | Size | One step: dB | One step: top 3 | Step per row: dB | Step per row: top 3 |
|---|---|---|---|---|---|
| 8 | 25.1 kB | 41.2 | 0.678 | 45.6 | 0.678 |
| 6 | 18.8 kB | 29.0 | 0.676 | 33.4 | 0.676 |
| 4 | 12.5 kB | 16.1 | 0.609 | 20.5 | 0.646 |
| 3 | 9.4 kB | 8.6 | 0.337 | 13.1 | 0.531 |
| 2 | 6.3 kB | 0.7 | 0.014 | 3.7 | 0.062 |

From 8 to 6 bits we lose 12.2 dB, as predicted, and the suggestions hardly change. (The size does not count the steps themselves.) At 4 bits it matters how the steps are chosen. A single large weight somewhere in the table forces a coarse step on all others, and with a step per row only its own row suffers. This is why **per-channel** or per-group quantization is the usual choice at low precision. At 2 bits, only the numbers $-1$, 0 and 1 remain, and the model is destroyed.

A **decibel** value alone does not tell you whether the product still works. The step from 6 to 4 bits costs one more time 12 or 13 dB, but this time the user notices it. So one always measures the final quality.

### Whole numbers in the whole calculation

So far only the storage is smaller. The larger gain comes when the chip also *calculates* with whole numbers, because small multipliers for whole numbers are cheap and one can put thousands of them on a phone chip. How can a product of decimal numbers be calculated with whole numbers?

Take two weights $(0.50,-0.25)$ and two inputs $(1.2,0.4)$. The exact result is $0.60-0.10=0.50$. We store the weights with the step 0.005 as $(100,-50)$ and the inputs with the step 0.01 as $(120,40)$. The chip calculates $100\cdot120-50\cdot40=10{,}000$. This one number is then multiplied by $0.005\cdot0.01=0.00005$, and the result is 0.50. All products inside the sum were whole numbers. Only at the end there is one scaling. The sum needs more room than 8 bits. The largest single product is $127\cdot127=16{,}129$, so a **register** of 32 bits can take more than 130,000 products before it overflows.

Outputs of a layer are often not symmetric around zero. After the **ReLU** function, for instance, there are no negative values. If the values lie between 0 and 6, it is better to use all 256 numbers for this range, with the step $6/255=0.0235$. In general one adds an offset, the **zero point** $Z$: $x=S\thinspace(q-Z)$. In the sum, this produces $\sum_iw_i(q_i-Z)=\sum_iw_iq_i-Z\sum_iw_i$. The second part contains only weights, so it can be calculated once in advance and costs nothing at run time. This scheme, with integer arithmetic from beginning to end, was described for mobile devices by Jacob et al. (2017). Chapter 45 explains the variants.

### Choosing the range: calibration

For the weights we know the largest value. For the intermediate results we do not, because they depend on the input. So one sends some hundred representative inputs through the model and records the values. This is **calibration**. The word *representative* is meant seriously. If the calibration uses text from the office and the users type in capital letters and emojis, the ranges are wrong.

One extreme value can do damage here. If nearly all values lie between 0 and 6, but one is 60, the step grows from 0.0235 to 0.235, and all normal values become ten times coarser. Often it is better to cut the range at the 99.9th percentile and to accept that the rare extreme value is reduced to the maximum.

Quantizing a finished model is called **post-training quantization**. At 8 bits it is usually enough. For 4 bits and less, large language models need more careful methods, which choose the rounding such that the errors compensate each other (GPTQ), or protect the few channels that matter most (AWQ). Both are explained in Chapter 45.

### Letting the model practise with rough numbers

At very few bits it helps to let the network know during the training that it will be rounded. This is **quantization-aware training**. In the forward pass, the weights are rounded. In the backward pass there is a problem: rounding is a staircase, and the slope of a staircase is zero almost everywhere, so no gradient would arrive. The remedy is a deliberate cheat. One pretends that the rounding had the slope one, and passes the gradient through unchanged. This is the **straight-through estimator**. The program uses it in the line with *detach*: the value of the expression is the rounded weight, but for the gradient the difference counts as a constant.

```python
def rounded_loss(m, text):
    """The forward pass sees rounded weights, the gradient passes through."""
    q = {k: v if k == "b" else v + (round_to_grid(v, 2, True) - v).detach()
         for k, v in m.items()}
    return loss(q, text)

again = train(small, public_text, 1_500, lr=1e-3)
aware = train(small, public_text, 1_500, lr=1e-3, objective=rounded_loss)
for name, m in [("trained longer, then rounded", again),
                ("trained with rounding", aware)]:
    print(f"{name:30s} {top3(quantize(m, 2, True), public_test):.3f}")
```

| Model with 2 bits | Top 3 |
|---|---|
| trained longer in the usual way, then rounded | 0.040 |
| trained with rounding for the same time | 0.365 |

With the same number of steps and the same three possible values per weight, the network is nine times better, because it has moved its knowledge to places that survive the rounding. It is still far below the 0.678 of the full model. Our model is tiny and has no reserve. Large language models have more: Apple reports that its on-device model of 2025, with about three billion parameters, stores the weights of its decoder with 2 bits, trained in this way, and it also publishes how two tests changed: one result became about 4.6 percent worse and the other 1.5 percent better.

### Removing weights: pruning

**Pruning** sets weights to zero or removes them. There are two kinds, and an interviewer will ask for the difference.

*Unstructured pruning* removes single weights, wherever they are small. Half of the weights of a network can often go without much loss. But what is gained? The remaining numbers must be stored with their positions. With 8 bits for the weight and 8 bits for its distance to the previous one, half of the weights need as much memory as all of them before. And the chip, which is built to multiply full blocks, cannot skip single zeros. So the speed hardly changes.

*Structured pruning* removes whole parts: a channel, an attention head, a layer. The tables become really smaller, and every chip benefits. If we remove a quarter of the 128 hidden units of our small model, the table $W$ shrinks from $64\times128$ to $64\times96$. The price is that whole parts are harder to miss than single small numbers. Afterwards one trains the remaining network for some time.

### Learning from a large model: distillation

In **distillation**, a small network, the **student**, learns from a large one, the **teacher**. Why is this better than learning from the text directly? After the word “good”, the text contains exactly one next word. The teacher gives a probability for each of the 400 words. It says: “morning” 45 percent, “evening” 20 percent, “luck” 12 percent. One sentence with these lists contains much more information than one sentence with single words.

The loss is the same as always, only with the teacher's list $q$ in the place of the typed word: $-\sum_jq_j\ln p_j$. The probabilities come from the scores by $p_j=e^{s_j}/\sum_ke^{s_k}$, so that $\ln p_j=s_j-\ln\sum_ke^{s_k}$. The derivative of the last logarithm with respect to $s_j$ is again $p_j$. Because the entries of $q$ add up to 1, the derivative of the loss with respect to $s_j$ is simply $p_j-q_j$. So the training stops pulling when the student gives the same probabilities as the teacher. With a typed word, $q$ would be 1 for this word and 0 for all others, and the student would be pushed away from “evening” although it is a good suggestion.

Two typical settings of the method are that data for the product are few, and that the student is really small. The program gives both students the same 1,000 sentences.

```python
teacher = train(new_model(64, 512, kb), public_text, 4_000)
start = new_model(16, 64, kb)
# For the product we have only few sentences, but the teacher can read them.
few = public_text[:1_000]
with torch.no_grad():
    soft = scores(teacher, few).softmax(-1)

def imitate(m, pick):
    """Learn from the full list of probabilities of the teacher."""
    logits = scores(m, few[pick]).log_softmax(-1)
    return -(soft[pick] * logits).sum(-1).mean()

def train_on(objective, steps=1_500):
    m = {k: v.clone().requires_grad_() for k, v in start.items()}
    optimizer = torch.optim.Adam(m.values(), 3e-3)
    for _ in range(steps):
        optimizer.zero_grad()
        objective(m, torch.randint(len(few), (128,), generator=kb)).backward()
        optimizer.step()
    return {k: v.detach() for k, v in m.items()}

plain = train_on(lambda m, pick: loss(m, few[pick]))
student = train_on(imitate)
size = lambda m: sum(v.numel() for v in m.values())
for name, m in [("teacher", teacher), ("small, typed words", plain),
                ("small, teacher's list", student)]:
    print(f"{name:22s} {size(m):6d} parameters, top 3 {top3(m, public_test):.3f}")
```

| Model | Parameters | Top 3 |
|---|---|---|
| teacher | 124,304 | 0.681 |
| student, trained with the typed words | 9,872 | 0.570 |
| student, trained with the lists of the teacher | 9,872 | 0.629 |

The student is 12.6 times smaller than the teacher. Learning from the lists regains more than half of the loss, without a single additional sentence. The teacher works only once, on a server, where time and memory do not matter. (Temperature and other variants are in Chapter 45, and the product side is in Chapter 74.)

The methods add up. A usual order is: choose a small architecture, distil a large model into it, prune if necessary, and at the end quantize, if possible with training. In an interview study with 30 specialists at Apple, Hohman et al. (2023) collected how such experts really proceed. One reason for the study is that this experience is hardly found in papers.

### Architectures that were made for small devices

The cheapest operation is the one that never happens. In image networks, the big success was the **depthwise separable convolution** of the MobileNets (2017). A normal convolution looks at a small window of $K\times K$ pixels and mixes all $M$ input channels into each of $N$ output channels. For each pixel this needs $K^2MN$ multiplications. The separable version splits this into two steps. First, each channel is filtered alone, with $K^2M$ multiplications. Then the channels are mixed at each single pixel, with $MN$ multiplications. The ratio of the costs is

```math
\frac{K^2M+MN}{K^2MN}=\frac1N+\frac1{K^2}.
```

For $K=3$ and $M=N=64$, the normal version needs $9\cdot64\cdot64=36{,}864$ multiplications per pixel, and the separable one $576+4{,}096=4{,}672$, nearly eight times fewer. For the second factor, look at the formula: with many channels $1/N$ hardly counts, and the saving is almost $K^2=9$.

EfficientNet (2019) added a rule for enlarging a network: depth, width and picture size should grow together, in a fixed proportion. And **neural architecture search** lets a program choose the building blocks. The important idea for devices is what the program optimizes. MnasNet (2018) did not use the number of operations as the measure of speed but ran the candidates on real phones, because the count is a poor prediction of the time. The section on fetching numbers has shown why: a layer that reads much and calculates little is slow despite a small count.

### Peak memory: when the intermediate results do not fit

On a microcontroller, the weights lie in flash, and the scarce RAM is needed for the intermediate results. The question is then not how many of them there are in total, but how much must exist *at the same time*. A result can be thrown away as soon as nobody needs it any more.

Take a small network that recognizes a wake word. The input, a piece of sound, has 10 KB. A wide layer turns it into 60 KB, a second one into other 60 KB, and a third one into 15 KB. A short branch calculates the loudness from the input, and at the end both are added. While the second layer works, its input and its output must exist, that is $60+60=120$ KB, and also the sound, if the branch has not read it yet. The function in the program goes through any such plan and remembers what is still needed.

```python
def peak_memory(steps, start):
    """steps: (name, inputs, bytes of the result). Largest live memory."""
    last_use = {}
    for i, (_, inputs, _) in enumerate(steps):
        for x in inputs:
            last_use[x] = i
    live, peak = dict(start), (0, None)
    for i, (name, _, size) in enumerate(steps):
        live[name] = size
        peak = max(peak, (sum(live.values()), name))
        live = {x: s for x, s in live.items() if last_use.get(x, i) > i}
    return peak

KB = 1024
start = {"sound": 10 * KB}
plan = [("wide", ["sound"], 60 * KB), ("deep", ["wide"], 60 * KB),
        ("small", ["deep"], 15 * KB), ("loudness", ["sound"], 1 * KB),
        ("sum", ["small", "loudness"], 15 * KB)]
# The same calculation, with the short branch first.
better = [plan[3], *plan[:3], plan[4]]
# Work on the sound in three strips that overlap a little.
strips = [("loudness", ["sound"], 1 * KB)]
for k in range(3):
    strips += [(f"wide{k}", ["sound"], 22 * KB), (f"deep{k}", [f"wide{k}"], 22 * KB),
               (f"small{k}", [f"deep{k}"], 5 * KB)]
strips.append(("sum", ["small0", "small1", "small2", "loudness"], 15 * KB))
for name, steps in [("as written", plan), ("short branch first", better),
                    ("in three strips", strips)]:
    size, where = peak_memory(steps, start)
    print(f"{name:19s} peak {size / KB:5.0f} KB at step {where}")
```

| Order of the work | Peak memory |
|---|---|
| as written | 130 KB |
| short branch first | 121 KB |
| wide layers in three overlapping strips | 60 KB |

Calculating the short branch first frees the sound early. The third version processes the sound in three strips and keeps only the small results of each. The strips overlap a little, so some work is done twice, but the peak is less than half. All three versions produce the same answer. The authors of MCUNet report that a good schedule for the whole network, instead of layer by layer, reduced the memory by a factor of 4.8. (The sizes in our example are invented.)

### Runtimes, special units and the unsupported operation

The program that executes a model on the device is called the **runtime**. The common ones are Core ML on Apple devices, LiteRT, which was formerly called TensorFlow Lite, and ExecuTorch from the PyTorch project, which reached version 1.0 in October 2025, on Android and embedded devices. There are also ONNX Runtime for mobile devices, and llama.cpp for language models. The runtime gets the model in a compact file and distributes the work over the units of the chip: the normal processor (**CPU**), the graphics unit (**GPU**) and the **neural processing unit** (NPU). The NPU is built for one purpose, multiplying large tables of small numbers, and does this very fast and with little energy. The connecting piece between runtime and special unit is called a **delegate** or backend.

Now a practical problem appears that surprises almost everybody once. An NPU knows only a limited list of operations. If the model contains one that is not in the list, this part goes to the CPU. The data must be converted and handed over, and afterwards the way back begins. This is a **fallback**.

Take a network with four equal blocks. Each contains the attention (6 ms on the CPU, 0.5 ms on the NPU), an unusual activation function (0.4 ms, only possible on the CPU) and the matrices (8 ms or 0.6 ms). How should the work be divided? This is a nice exercise in **dynamic programming**. For each unit we keep the smallest time in which the work so far can end *on this unit*. For the next layer we ask, for each unit, whether it is better to stay or to come from the other one and pay for the crossing.

```python
def best_split(layers, crossing):
    """layers: (name, ms on CPU, ms on NPU or None). Start and end on the CPU."""
    cost, plan = {"CPU": 0.0, "NPU": crossing}, {"CPU": [], "NPU": []}
    for name, cpu, npu in layers:
        new_cost, new_plan = {}, {}
        for unit, own in (("CPU", cpu), ("NPU", npu)):
            if own is None:
                new_cost[unit], new_plan[unit] = float("inf"), []
                continue
            before = min(cost, key=lambda u: cost[u] + crossing * (u != unit))
            change = crossing * (before != unit)
            new_cost[unit] = cost[before] + change + own
            new_plan[unit] = plan[before] + [unit]
        cost, plan = new_cost, new_plan
    back = {"CPU": cost["CPU"], "NPU": cost["NPU"] + crossing}
    end = min(back, key=back.get)
    return back[end], plan[end]

block = [("attention", 6.0, 0.5), ("odd activation", 0.4, None),
         ("matrices", 8.0, 0.6)]
odd = block * 4
same = [(n, c, 0.05 if e is None else e) for n, c, e in odd]
print(f"all on the CPU: {sum(c for _, c, _ in odd):.1f} ms")
for crossing in (0.2, 2.0, 8.0):
    ms, where = best_split(odd, crossing)
    ms2, _ = best_split(same, crossing)
    print(f"crossing {crossing} ms: {ms:5.1f} ms with {where.count('NPU')} of 12 "
          f"parts on the NPU; with a supported activation {ms2:4.1f} ms")
```

| Time for one crossing | With the unusual activation | With an activation that the NPU knows |
|---|---|---|
| 0.2 ms | 8.0 ms | 5.0 ms |
| 2.0 ms | 26.0 ms | 8.6 ms |
| 8.0 ms | 57.6 ms, all on the CPU | 20.6 ms |

The activation function itself needs only $4\cdot0.4=1.6$ ms. With crossings of 2 ms it nevertheless costs 17 ms, because it cuts the network into pieces. In the last row, the NPU is not worth using at all, although it is more than ten times faster. So the design rule is: **look at the list of supported operations before you train**. Exchanging a function in the plan costs a minute. Exchanging it in a trained model costs a training. After the export, one looks into the log of the runtime and counts how many parts the graph was split into.

### Thousands of different phones

This is the problem of **device variability**. The same file can run at very different speeds on two phones, and it can also give slightly different numbers. Different chips round differently, for instance $2.5$ once to 2 and once to 3, or add in another order. Usually this changes nothing. But if two suggestions have nearly the same score, their order may flip. Three measures belong to every serious product.

*Parity tests.* The same some hundred inputs run through the training code and through the exported model on every important chip. One compares the final decisions, not only the intermediate numbers, with a tolerance that was fixed in advance.

*A device laboratory.* A set of real phones covers the most common chips, the oldest supported ones and all supported versions of the operating system. On each, one measures time, memory, energy and temperature. One can also rent such laboratories.

*Classes of devices.* Not every phone gets the same function. Phones with 12 GB of memory get the large model, those with 6 GB a small one, and the others keep the old function. This is called **capability gating**. Google's delivery service for Android apps, for example, lets developers send different model files depending on the chip, the model of the device or its memory.

### How to measure without deceiving yourself

A measurement of a model on a device should state the following. First the *cold start*, that is the first call with loading, and separately the calls that follow. Then the *distribution*, with the median and the 95th or 99th percentile, and not only the mean. The *state after ten minutes*, because of the heat. The *peak memory* of the whole process, not only the size of the file. And the *energy*, measured as the difference to the same phone doing nothing.

How necessary this is, can be seen in two studies of 2026 about language models on phones. Cai et al. measured five runtimes on three kinds of units and found that NPUs are best at reading the prompt and CPUs at writing the answer. Li et al. measured the opposite for the prompt: there the CPU was up to 1.6 times faster than the NPU. Both come from measurements on real phones, and their short descriptions do not tell which difference in devices, software or models explains the contradiction. So the honest answer to “is the NPU faster?” is: for which model, with which runtime, on which phone?

## On-device language models

Our keyboard gets a new button: “rewrite this message more politely”. For this, a next-word model with 11 million parameters is not enough. Since about 2024, language models with one to a few billion parameters run on phones and laptops. They summarize, translate, rewrite, and answer questions about private data. Everything we have learned so far now comes together, because these models are at the limit in every respect.

### Writing: the memory sets the speed

A language model writes one token after the other. For each token, all weights are used once and must therefore be read from RAM. In addition, the model reads its **KV cache**. These are the notes that it made about all earlier tokens (keys and values of the attention, see Chapter 16), so that it need not process the text again and again. If the weights have $B_w$ bytes, the notes $B_k$ bytes and the memory delivers $W$ bytes per second, then

```math
\text{tokens per second}\le\frac{W}{B_w+B_k}.
```

How large are the notes? In each of $L$ layers, each token stores one key and one value for each of $h$ heads, and each of them has $d_h$ numbers. That is $2\thinspace L\thinspace h\thinspace d_h$ numbers per token. With 32 layers, 8 stored heads and 128 numbers per head, we get 65,536 numbers. With 8 bits each, a token occupies 64 KB, and a conversation of 4,000 tokens 0.26 GB.

The program calculates several cases, always with 50 GB per second and 4 watts. All these numbers are assumptions about a recent phone.

```python
def phone_plan(name, billions, bits, tokens=4_000, kv_bits=8, read=None):
    """read: billions of weights that one new token really needs."""
    layers, kv_heads, head_size = 32, 8, 128
    weights = billions * bits / 8
    cache = 2 * layers * kv_heads * head_size * tokens * kv_bits / 8 / 1e9
    per_token = (read or billions) * bits / 8 + cache
    speed = 50 / per_token
    joules = 4 / speed
    print(f"{name:26s} weights {weights:5.2f} GB, notes {cache:.2f} GB, at most "
          f"{speed:5.1f} tokens/s, {joules * 1000:4.0f} mJ per token")

phone_plan("1B, 4 bits", 1, 4)
phone_plan("3B, 4 bits", 3, 4)
phone_plan("3B, 4 bits, 300 tokens", 3, 4, tokens=300)
phone_plan("3B, 2 bits", 3, 2)
phone_plan("8B, 4 bits", 8, 4)
phone_plan("20B sparse, 3B are read", 20, 4, read=3)

flash, dram = 3.0, 50.0
changed = 0.5
print(f"exchange {changed} GB per token: {1 / (changed / flash + 1.5 / dram):.1f} "
      f"tokens/s; once per request: {changed / flash:.2f} s of waiting")

def with_draft(k, accept, big=30.0, tiny=2.0):
    """Mean tokens per check of the large model, and tokens per second."""
    gained = (1 - accept ** (k + 1)) / (1 - accept)
    return gained, 1000 * gained / (big + k * tiny)

for accept in (0.5, 0.8):
    print(f"share accepted {accept}:", [f"k={k}: {with_draft(k, accept)[1]:.0f}/s"
                                        for k in (1, 2, 4, 8)])
```

| Model | Weights | Upper limit | Energy per token |
|---|---|---|---|
| 1 billion parameters, 4 bits | 0.50 GB | 65.6 tokens/s | 61 mJ |
| 3 billion, 4 bits, after 4,000 tokens | 1.50 GB | 28.4 tokens/s | 141 mJ |
| 3 billion, 4 bits, after 300 tokens | 1.50 GB | 32.9 tokens/s | 122 mJ |
| 3 billion, 2 bits | 0.75 GB | 49.4 tokens/s | 81 mJ |
| 8 billion, 4 bits | 4.00 GB | 11.7 tokens/s | 341 mJ |

People read about four or five words per second. The model with 3 billion parameters is comfortably faster, the one with 8 billion only just, and it would occupy a large part of the memory of most phones. Now you can see why so many models for phones have about 3 billion parameters or fewer.

Does the bound agree with reality? Apple published numbers for its first on-device model in 2024: about 3 billion parameters, 3.7 bits per weight on average, and 30 tokens per second on an iPhone 15 Pro. The weights then have $3\cdot3.7/8=1.39$ GB, and 30 readings per second need 42 GB per second. This fits a phone memory of the assumed kind. The measured speed was thus not far away from what physics allows.

### Reading: the first token

Before the model writes, it must read the request, the **prompt**. This phase is called **prefill**. Here the tokens need not come one after the other. All of them are known, so the weights are read once and used for all. In our table on the limits, 500 tokens needed 300 ms of arithmetic and only 30 ms of reading. The prefill is limited by arithmetic, and here a fast NPU or GPU helps.

What the user feels is the **time to first token**. Apple gave 0.6 ms per prompt token in 2024. A mail of 1,000 tokens then needs 0.6 seconds before the first word of the answer appears. The long instruction that the developers put before every request is the same each time. Its notes can be calculated once and stored in flash.

### Why 2 bits are more attractive here than on a server

On a phone, fewer bits help three times: the file becomes smaller, the model leaves more RAM for others, and the writing gets faster, because the reading is the bottleneck. This is why development goes to very low precision. The 2025 version of Apple's model uses 2 bits per weight in the decoder and 4 bits for the word table, both with quantization-aware training, and 8 bits for the notes. The BitNet models go further and are *trained from the start* with the three values $-1$, 0 and 1. Three values need $\log_23=1.58$ bits. Their authors report that a model with 2 billion parameters reaches the level of comparable models with full precision.

The notes can be reduced too. In the Apple model, the layers are divided into two parts in the ratio 5 to 3, and the second part has no notes of its own but uses those of the last layer of the first part. So three eighths of the notes disappear, which are the 37.5 percent that Apple states. Other models let most layers look only at a short window of recent tokens, so that their notes stop growing. The report on Gemma 3 describes this.

### More parameters than the memory can hold

The knowledge of a model grows with the number of its parameters, but the speed depends only on those that are *read* for each token. This suggests a trick: keep many parameters and use only a few at a time.

One form is the **mixture of experts** (Chapter 20). Each layer has many alternative parts, the experts, and a small router chooses a few of them. For a phone there is a catch. The complete model lies in flash, because it does not fit into RAM. If each token chose other experts, half a gigabyte might have to be exchanged for each token. With 3 GB per second from the flash, this gives 5.1 tokens per second, as the program shows. If the choice is made only once for the whole request, the user waits 0.17 seconds at the beginning, and then everything runs at the speed of the small model.

This is the way that Apple describes for its larger on-device model of June 2026. It has 20 billion parameters in flash. At the beginning of a request, a small part of the network chooses the experts, and only 1 to 4 billion parameters are active. During the writing, the choice is repeated from time to time, but not for every token. The report gives the reason in one sentence: the connection between flash and RAM is too slow to exchange weights for every token. Research looks for ways in between. CAPE-MoE (December 2026) chooses a common pool of experts for a short piece of text, and each token selects from this pool. BigMoMo (September 2026) combines several tokens, so that one transfer from the flash serves all of them.

A second form concerns the word tables. The small models of the Gemma families 3n and 4 give *each layer* its own additional vector for each word, the **per-layer embeddings**. These tables are huge, but for one token only a single row of each is needed, and this row can come from slower storage. This solves a riddle that makes a good interview question. According to Google's measurements, the model Gemma 4 E2B has a file of 2.58 GB, and it writes 52 tokens per second on the GPU of a Samsung S26 Ultra. If the whole file were read for each token, the memory would have to deliver 134 GB per second, which no phone does. But most of the file consists of tables from which only rows are taken. In the version for mobile devices, about 0.8 to 1.1 GB must be in the working memory, and with 52 tokens per second this makes 44 to 57 GB per second. The riddle is solved, and the bound was right. (This calculation is ours, not Google's.)

The third way is to accept the slow flash and to read as cleverly as possible. “LLM in a flash” (2023) loads only the weights that are likely to be needed and keeps those of the last tokens. The authors run models up to twice the size of the available memory.

### Guess and check: speculative decoding

Reading a prompt uses the weights for many tokens at once, writing uses them for one. Could the writing also be made more like reading? Yes. A tiny model writes a draft of $k$ tokens. The large one then reads all of them *in one pass* and checks at each place whether it would have written the same. This is **speculative decoding** (Leviathan et al., 2022). With the right rule for accepting, the text has exactly the same distribution as without the draft.

How many tokens do we gain per pass? Assume that each draft token is accepted with probability $a$, independently, and that everything after the first rejection is thrown away. The large model always contributes one token itself: a correction at the place of the rejection or, if all were good, one more at the end. The first draft token counts with probability $a$, the second with $a^2$, and so on:

```math
1+a+a^2+\dots+a^k=\frac{1-a^{k+1}}{1-a}.
```

For $a=0.8$ and $k=4$ this is $(1-0.328)/0.2=3.36$ tokens. One pass of the large model takes 30 ms, and the four draft tokens take 2 ms each. So there are $3.36/0.038=88$ tokens per second instead of 33. With $a=0.5$ it is only 51, and longer drafts even make it slower, as the last lines of the program show. The gain depends completely on how predictable the text is. When a message is rewritten, many words stay the same, so the original text itself can serve as the draft. The system Lever (May 2026) uses the idea in order to run a large model from the flash of a phone, because each expensive pass then serves several tokens.

### One model, many tasks: adapters

Nobody wants three gigabyte-sized models for summaries, polite letters and translations on one phone. Instead there is one base model and, for each task, a small addition: an **adapter**, usually of the type **LoRA**. Beside a table $W$ of size $d\times d$ one trains two narrow tables $B$ and $A$ of sizes $d\times r$ and $r\times d$, and uses $W+BA$. (Chapter 58 introduces this.) With $d=3{,}072$, $r=16$, four tables in each of 32 layers and 2 bytes per number, an adapter has $128\cdot2\cdot3072\cdot16\cdot2=25$ MB. This agrees with the “tens of megabytes” that Apple states for rank 16. The adapter for the current task is loaded in an instant, while the large base stays where it is.

There is a consequence for the updates. An adapter fits only the base model for which it was trained. If the base gets a new version, all adapters must be trained again, including those of outside developers. Apple says so explicitly in its documentation for developers. So base and adapters are one package with a common version, and a phone must never combine parts of two packages.

### Loading, eviction and politeness

A model of 1.5 GB needs half a second to come from a flash with 3 GB per second. After that it occupies memory which the camera will soon ask for. Systems therefore often keep *one* language model for all apps, managed by the operating system, instead of one per app. If the system must free memory, the model is dropped, and the next request pays for the cold start. EdgeFlow (April 2026) shortens this phase. It stores less important weights with fewer bits, so that fewer bytes have to be read, and reports cold starts up to 4 times faster than with other mobile runtimes.

The output must be checked on the device as well. Lists of forbidden content, or a small filter model, are part of the package. They need a faster way of updating than the model itself, because new abuse appears within hours (compare the section on updates).

### Which models are there?

The field changes every few months. The table gives examples, not a ranking. The third column names the idea for which the model is interesting.

| Model | Size | What is special |
|---|---|---|
| MobileLLM (2024) | below 1 billion | deep and narrow, shared word table, grouped heads |
| SmolLM2 (2025) | 1.7 billion | carefully chosen data, about 11 trillion training tokens |
| BitNet b1.58 2B4T (2025) | 2 billion | only the weights $-1$, 0, 1, trained this way from the start |
| Gemma 3n (2025) | works like 2 or 4 billion | a small model nested inside a larger one, tables in slower storage |
| Apple's on-device model (2025) | about 3 billion | 2 bits, shared notes, adapters |
| MobileLLM-Pro (2025) | 1 billion | contexts up to 128,000 tokens, small losses at 4 bits |
| LFM2 (2025) | 0.35 to 8.3 billion | short convolutions instead of most attention, architecture searched on real devices |
| Gemma 4 E2B, E4B (2026) | works like 2 or 4 billion | up to 128,000 tokens, 0.84 GB in the smallest text version |
| Apple's AFM 3 Core Advanced (2026) | 20 billion, 1 to 4 active | experts chosen at the start of a request and renewed from time to time, the rest stays in flash |

A small model knows fewer facts than a large one, and no trick changes this. So for questions about facts one gives it the right text to read (Chapter 34), for difficult tasks one asks a server, and one restricts the function to what the small model really can do.

## Distributing, updating, and rolling back models

A new version of a server model is installed in minutes, and if it is bad, the old one is back in minutes. On 50 million phones, nothing is that simple. The model is **deployed software** on machines that belong to other people. They are switched off, have full storage, have no Wi-Fi, or belong to somebody who never installs updates.

### Two ways to the phone

The model can be a part of the app. Then it arrives with every app update, is checked together with it, and always fits the code. But a new model needs a new release of the app, and a large model makes the app large for everybody, also for those who never use the function.

Or the app downloads the model separately from a **distribution service**. Then a new model can appear at any time, in several variants for different chips, and only for phones that need it. The price is that model and code can now have different versions, and each combination must work or be recognized as impossible. Android's store offers intermediate forms: delivery at the installation, automatically soon afterwards, or on demand. Above 200 MB it waits for Wi-Fi or asks the user.

**Downloads respect the user.** They run at night, while the phone is charging and in a Wi-Fi network, and they can be interrupted and resumed. For the network of the company the numbers are also considerable. Fifty million phones with 30 MB each are 1.5 petabytes. Spread over ten days this is 1.7 GB per second without a break.

### How fast does the world update?

Suppose that every phone that is still waiting updates on any given day with the same probability. More precisely, during a short time $dt$ the share $\lambda\thinspace dt$ of the waiting phones updates. If $w(t)$ is the share still waiting, then $dw/dt=-\lambda w$, and so

```math
w(t)=e^{-\lambda t}.
```

If half of the phones have the new version after 5 days, then $\lambda=\ln2/5=0.139$ per day. After 17 days 90 percent have it, after 33 days 99 percent. The reality is worse, because the phones are not equal. A part updates within two days, and another part belongs to people who open the settings once a year. If 5 percent of the phones have a tenfold smaller rate, then after 33 days $0.95\cdot0.01+0.05\cdot0.63=4$ percent are still waiting instead of one.

It follows that **several versions are always alive**. Every server that talks to the phones must understand all of them. If the server compares vectors that the phone calculates, as in a search for photos, then the vectors of version 11 may only be compared with an index of version 11 (Chapter 82). This **backward compatibility** is a design requirement from the first day. At some point one stops supporting old versions, and then the phone must say so clearly and must not produce nonsense.

For this purpose, each package carries a description, the **manifest**: version, checksum, required version of the runtime, the operations used, minimum memory, permitted chips, version of the dictionary and of the preprocessing, and the versions of the server interfaces with which it works.

### Send only the difference

If only a part of the model changes, it would be nice to send only this part. The program tests this for the quantized keyboard model. The phone knows the old whole numbers. It receives the compressed differences and adds them.

```python
import zlib

def codes(m, bits=8):
    """The whole numbers that are stored in the file, table by table."""
    L = 2 ** (bits - 1) - 1
    return {k: (v / (v.abs().max() / L)).round().to(torch.int8).numpy()
            for k, v in m.items()}

def difference_size(old, new):
    """Compressed bytes of the change; a phone adds it to its old file."""
    return sum(len(zlib.compress((new[k] - old[k]).tobytes(), 9)) for k in new)

def train_part(m, text, names, steps=300):
    part = {k: m[k] for k in names}
    full = lambda p, t: loss({**m, **p}, t)
    return {**m, **train(part, text, steps, lr=1e-3, objective=full)}

fresh = write(users, 5_000, kb)
old_codes = codes(small)
whole = sum(v.nbytes for v in old_codes.values())
print(f"whole file {whole / 1000:.1f} kB, old model: top 3 "
      f"{top3(small, user_test):.3f}, loss {loss(small, user_test):.2f}")
for name, names in [("everything", ["E", "W", "U", "b"]), ("W and b", ["W", "b"]),
                    ("only b", ["b"])]:
    m = train_part(small, fresh, names)
    print(f"trained: {name:10s} difference "
          f"{difference_size(old_codes, codes(m)) / 1000:5.1f} kB, "
          f"top 3 {top3(m, user_test):.3f}, loss {loss(m, user_test):.2f}")
```

| What was trained further | Difference to send | Top 3 on the users' text |
|---|---|---|
| nothing | 0 | 0.501 |
| everything | 16.7 kB of 25.5 kB | 0.523 |
| layer $W$ and offsets $b$ | 6.0 kB | 0.493 |
| only the offsets $b$ | 0.5 kB | 0.502 |

If all weights are trained further, nearly all of them change a little, and the difference is hardly smaller than the model. If parts of the model are frozen during the training, their difference is zero and costs nothing. But the choice of the part matters. In our example, the missing knowledge is which word follows which, and this lies in the word table. Training only the other parts lowers the loss, here from 4.35 to 3.66 on the text of the users, and yet does not improve the three suggestions at all. So the size of an update is a design decision that is made *before* the training, for example with adapters, and it needs a test whether the frozen parts really contain nothing that has to change.

### Budget an update while the old model is still running

Now the installation. The phone stores the working language package of 48 MB. The replacement arrives as a compressed package of 30 MB and expands to 55 MB. The installer needs 6 MB for temporary work. How much free space is needed?

The three new things exist at the same time while the old model stays available: $30+55+6=91$ MB. A phone with 85 MB of **free** space is 6 MB short. The 48 MB of the old model are already missing from the free space, so they are not counted again. Whoever counts only the 55 MB of the final file allows an installation that the phone cannot finish.

One alternative is to unpack the data while they arrive. If the incoming buffer never holds more than 4 MB and everything else is unchanged, the peak is $4+55+6=65$ MB, and 20 MB remain free. The old model stays the active version until the complete new file has been checked and loaded. If the process stops halfway, the new file is continued or thrown away, and the old model is still there. The old file may be deleted only when the rules for going back permit it.

```python
free_mb = 85
installed_mb, work_mb = 55, 6
assert 30 + installed_mb + work_mb - free_mb == 6
assert free_mb - (4 + installed_mb + work_mb) == 20
```

Space in the storage is something else than working memory. If the app loads both models for a short time in order to compare them, this peak must be measured on the weakest supported phone. A passed check of the storage says nothing about it.

### Practice with offline fallback and an interrupted update

Now power fails after half of the bytes have arrived. After the restart, version 11 must still be active. How can one guarantee this? The trick is that the dangerous part of the work changes nothing that is in use, and that the switch itself is a single operation that cannot be half done. Such an operation is called **atomic**. File systems offer one: the renaming of a file. Either the new name exists afterwards or it does not.

The recipe has five steps. Write the new model into a separate file. Force it to the storage. Compare its checksum. Write the name of the new version into a second small file. Then rename this small file to *active*. The program does exactly this with real files and lets the power fail at each step.

```python
import hashlib
import os
import tempfile

class PowerFailure(Exception):
    pass

def install(folder, version, data, checksum, fail_at=None):
    """Put a new model beside the old one, and switch at the very end."""
    def step(k):
        if k == fail_at:
            raise PowerFailure
    new = os.path.join(folder, f"model-{version}.bin")
    with open(new + ".part", "wb") as f:
        f.write(data[:len(data) // 2])
        step(1)
        f.write(data[len(data) // 2:])
        f.flush()
        os.fsync(f.fileno())
    step(2)
    with open(new + ".part", "rb") as f:
        if hashlib.sha256(f.read()).hexdigest() != checksum:
            os.remove(new + ".part")
            return "refused"
    os.replace(new + ".part", new)
    step(3)
    pointer = os.path.join(folder, "active")
    with open(pointer + ".new", "w") as f:
        f.write(str(version))
        f.flush()
        os.fsync(f.fileno())
    step(4)
    # The switch: the operating system does this completely or not at all.
    os.replace(pointer + ".new", pointer)
    return "switched"

def active_model(folder):
    with open(os.path.join(folder, "active")) as f:
        version = f.read()
    with open(os.path.join(folder, f"model-{version}.bin"), "rb") as f:
        return version, f.read()

old, new = b"weights 11" * 1000, b"weights 12" * 1000
good = hashlib.sha256(new).hexdigest()
for fail_at in (1, 2, 3, 4, None):
    with tempfile.TemporaryDirectory() as folder:
        install(folder, 11, old, hashlib.sha256(old).hexdigest())
        try:
            install(folder, 12, new, good, fail_at)
        except PowerFailure:
            pass
        version, data = active_model(folder)
        assert data == {"11": old, "12": new}[version]
        # After the restart the installation simply runs again.
        install(folder, 12, new, good)
        print(f"power fails at step {fail_at}: phone starts with {version}, "
              f"after the second attempt with {active_model(folder)[0]}")
with tempfile.TemporaryDirectory() as folder:
    install(folder, 11, old, hashlib.sha256(old).hexdigest())
    print("damaged file:", install(folder, 12, new[:-1] + b"X", good),
          "- active is", active_model(folder)[0])
```

In the first four cases the phone starts with version 11, and the installation can simply be repeated. Only the last action makes version 12 active. A damaged file is refused. (In a complete implementation, the change of the directory itself is also forced to the storage.)

A **checksum** protects against accidents, not against attackers. Whoever can replace the file can also replace the checksum. Therefore the package is also **signed**: the company calculates a signature with a secret key, and the phone verifies it with the public key that is built into the app. The phone also remembers the highest version it has seen as valid, so that nobody can send it an old version with a known weakness as if it were new. Only the previous version in its own storage, which it has already checked, is exempt from this rule.

After the switch, the new model must prove itself. The app loads it, runs a few fixed inputs with known answers, and only then marks the version as good. If the app crashes twice during this phase, it returns to the old version by itself. This **local rollback** is important, because an app that crashes at the start cannot receive any help from a server.

There is a second kind of trap, concerning the wish of the user. Suppose the phone can classify a request by itself, while a server model handles difficult cases, but only for users who have allowed this explicitly. Without a network, the phone must give a local answer or say that the function is not available. It must not store the text and send it later only because there was no connection. The test for this is concrete. Take one phone with permission and one without, cut the network, make requests, restore the network, and look at what is really sent.

### Rolling out in stages

Nobody gives a new model to all phones at once. First come the phones of the employees, then 0.1 percent of all, then 1, 5, 25 and 100 percent. The phones are chosen by a **hash** of their random identification: the number is mixed into a value between 0 and 999, and a phone belongs to the 1-percent stage if the value is below 10. So a phone stays in its group, and the stages contain each other.

At each stage one compares the phones with the new model to an equally large random group with the old one. Let the new group have $x_1$ crashes among $n$ phones, the old group $x_2$ among $n$. Under the assumption that both models are equally good, the common rate is estimated by $p=(x_1+x_2)/(2n)$. The variance of one share is $p(1-p)/n$, that of a difference is twice as large, and so

```math
z=\frac{x_1/n-x_2/n}{\sqrt{2\thinspace p(1-p)/n}}
```

is about a standard normal number if nothing is wrong. Values above 2.33 occur by chance only in one of a hundred cases.

In our example, the new model needs more memory. The new phones even crash a little less than before. But on the oldest 10 percent of the phones the rate grows from 0.3 to 1.2 percent.

```python
import numpy as np
from scipy.stats import norm

ro_rng = np.random.default_rng(8713)
kinds = ["new phones", "middle", "old phones"]
share = np.array([0.45, 0.45, 0.10])
crash_old = np.array([0.0020, 0.0020, 0.0030])
# The new model needs more memory than the old phones can spare.
crash_new = np.array([0.0015, 0.0018, 0.0120])

def z_value(bad_new, n_new, bad_old, n_old):
    p = (bad_new + bad_old) / (n_new + n_old)
    spread = np.sqrt(p * (1 - p) * (1 / n_new + 1 / n_old))
    return (bad_new / n_new - bad_old / n_old) / spread

limit = norm.ppf(1 - 0.01)
for stage in (0.001, 0.01, 0.05, 0.25):
    n = (stage * 2_000_000 * share).astype(int)
    new_bad = ro_rng.binomial(n, crash_new)
    old_bad = ro_rng.binomial(n, crash_old)
    total = z_value(new_bad.sum(), n.sum(), old_bad.sum(), n.sum())
    each = z_value(new_bad, n, old_bad, n)
    print(f"{stage:5.1%} of the phones: all together z = {total:5.1f}; by kind",
          [f"{k} {z:.1f}" for k, z in zip(kinds, each)],
          "-> stop" if each.max() > limit else "-> go on")

def phones_needed(p, factor, alpha=0.01, power=0.9):
    """Phones in each group to see a crash rate grow from p to factor * p."""
    q = factor * p
    z = norm.ppf(1 - alpha) + norm.ppf(power)
    return z ** 2 * (p * (1 - p) + q * (1 - q)) / (q - p) ** 2

print([f"{f}x: {phones_needed(0.002, f):,.0f}" for f in (1.1, 1.5, 2, 4)])
```

| Stage | All phones together | Only the old phones | Decision |
|---|---|---|---|
| 0.1% | 0.4 | 0.0 | go on |
| 1% | 2.3 | 3.0 | stop |
| 5% | 1.7 | 7.9 | would have been stopped |
| 25% | 5.3 | 16.6 | would have been stopped |

At the 5 percent stage, the average over all phones would still look harmless, because the improvement on the new phones covers the damage on the old ones. Therefore one always looks at the results **by kind of device, version of the system and version of the model**. But whoever looks at many groups will find something conspicuous somewhere by chance, so the limits must be stricter with many groups (Chapter 96).

The last line of the output shows how many phones are needed. To recognize a crash rate that doubles from 0.2 to 0.4 percent, each group needs about 19,500 phones. For an increase of 10 percent, it needs 1.4 million. So the small stages find only the large disasters. That is their purpose: they limit how many people are hurt by a disaster. The formula adds the two safety distances, one against false alarms ($z_\alpha=2.33$) and one against missing a real change ($z_\beta=1.28$ for 90 percent), and asks when their sum in standard errors equals the change:

```math
n=\frac{(z_\alpha+z_\beta)^2\thinspace\big[p(1-p)+q(1-q)\big]}{(q-p)^2}.
```

Finally there is the **kill switch**. The app asks a small configuration file for permission before it uses the function. If something terrible happens, the company changes this file, and the function disappears within hours, without any new model. Two details matter. What happens if the configuration cannot be reached? And does the app still work without the function? Both must be decided and tested before the emergency.

### Can somebody steal the model?

Yes. The file lies on millions of devices, and a determined person can read it, even if it is encrypted, because the phone must decrypt it for use. Protected areas of the processor make this harder, and there is research on running whole language models in them. In practice one assumes that the weights are public. So no secret belongs in the model or in its fixed instruction, and rules that protect the company must be checked on the server.

## Hybrid edge–cloud designs

### The device answers what it can: cascades

The rewriting function of our keyboard first asks the small model on the phone. If this model is not sure, the request goes to a large one on a server. This is a **cascade**. Its average cost in time or money is

```math
c=c_{\text{phone}}+s\cdot c_{\text{server}},
```

where $s$ is the share of the requests that are passed on. The phone always works, the server only sometimes.

How does the phone know that it is unsure? The simplest signal is the probabilities of its own model. If the three suggestions together have a high probability, it is sure. The program tests this with next words. The server has a larger model that has seen text about all six topics.

```python
# A larger model on the server that has seen text about all topics.
large = train(new_model(64, 512, kb), write(users, 20_000, kb), 3_000)
with torch.no_grad():
    p_small = scores(small, user_test)[:, 3:].softmax(-1)
    p_large = scores(large, user_test)[:, 3:].softmax(-1)
truth = user_test[:, 4:, None]
hit_small = (p_small.topk(3, -1).indices == truth).any(-1)
hit_large = (p_large.topk(3, -1).indices == truth).any(-1)
rate = lambda hit: hit.float().mean().item()
print(f"phone alone {rate(hit_small):.3f}, server alone {rate(hit_large):.3f}")
sure = p_small.topk(3, -1).values.sum(-1)
for sent in (0.1, 0.3, 0.5, 0.7):
    ask = sure < sure.quantile(sent)
    mixed = rate(torch.where(ask, hit_large, hit_small))
    chance = (1 - sent) * rate(hit_small) + sent * rate(hit_large)
    print(f"ask the server in {sent:.0%} of the cases: least sure first "
          f"{mixed:.3f}, by chance {chance:.3f}, mean time {6 + sent * 60:.0f} ms")
```

| Share of requests to the server | Least sure first | Chosen by chance | Mean time |
|---|---|---|---|
| 0 | 0.501 | 0.501 | 6 ms |
| 10% | 0.520 | 0.507 | 12 ms |
| 30% | 0.551 | 0.519 | 24 ms |
| 50% | 0.570 | 0.531 | 36 ms |
| 70% | 0.567 | 0.543 | 48 ms |
| 100% | 0.562 | 0.562 | 66 ms |

With half of the requests the cascade is even better than the server alone. A likely reason is that the small model has its own strengths. It was trained only with two topics and knows them well, while the large one had to divide its attention among six. For the choice of the limit one draws such a curve with real data and takes the point at which one more percent of server requests is no longer worth its price. The probability of a model is a poor signal if the model is confidently wrong. Chapter 74 discusses better ones.

For a keyboard, one would not wait for the server in any case. One shows the local suggestions at once and lets the server answer replace them only if it arrives before the user continues. Two answers to one question need an **arbitration**, a fixed rule for which one counts. The rule must also cover the unpleasant cases: the late answer, two contradicting answers, and the network that fails in the middle. A text that changes under the finger of the user is worse than a slightly weaker text that stays.

### The device sends something smaller: split models

In the **split** design, the first layers of the network run on the device, and an intermediate result goes to the server. The saving can be large. A photo of 3 MB becomes a vector of 512 bytes. But look at where the cut is made. In the first layers of an image network, the intermediate results are larger than the compressed photo, so that nothing is saved. Usually only the final vector is worth sending.

And the vector is **not anonymous**. Morris et al. (2023) trained a model that reconstructs texts from their vectors, and for texts of 32 tokens it recovered 92 percent exactly. So a vector of a private message must be treated like the message itself: encrypted, stored briefly, deleted on request.

### The server trains, the device decides

In the third form, the **cloud-assisted** design, the server only trains the models and distributes them. All requests and all personal states stay on the device. This is the form of our keyboard, and the next section shows how the training itself can use the phones.

### When it must be a server after all

Can a request to a server be as private as a calculation on the phone? One can come close, with considerable effort. The principle is **attestation**. A special unit in the server chip measures which software was started and signs this measurement. The phone compares it with a public list of software versions that outside experts have examined. Only if the measurement is on the list does the phone encrypt its request, and only this server can decrypt it.

The best-known design is Apple's **Private Cloud Compute** (2024). It names five requirements. The data of a request are used only for this request and are not kept. The guarantees are enforced by technology and not by promises. There is no access for maintenance with which an employee could look into the data. An attacker cannot steer the requests of a particular person to a particular server. And outsiders can check all of this. Google uses similar protected units in its servers to evaluate data of phones, as we will see below. The remaining trust concerns the maker of the chip and the examination of the software. Attacks that observe the behaviour of the chip from outside, so-called **side channels**, are still a subject of research.

In every hybrid design, three questions must be answered. Which path decides if both answer? Do both follow the same rules, for instance for forbidden content and for languages? And what does the user see when the network is gone? A function that silently becomes worse is confusing. A short note, “without a network, only short texts”, is not.

## Federated learning

### Why the training should come to the data

The keyboard model knows only two of the six topics of its users. What it lacks is written every day on 50 million phones. One could collect these messages on a server and train there. But messages are among the most private things people have, and in many countries it would also be against the law.

**Federated learning** turns the direction around. The data stay where they are, and the *model* travels. The server sends the current model to some phones. Each phone improves it a little with its own text and sends back only the change of the weights. The server averages the changes and has a better model. Researchers at Google described this in 2016 (McMahan et al.) and soon used it for the suggestions of the company's keyboard (Hard et al., 2018).

The method for combining the results is called **federated averaging**, or FedAvg. One **round** proceeds as follows. Let $w_t$ be the weights before round $t$. The server selects a group $S_t$ of phones, the **cohort**. Usually only phones take part that are idle, charging and in a free network, that is, one in which the owner does not pay for the amount of data. Each phone $k$ trains a few steps with gradient descent on its own $n_k$ examples and arrives at $w_t^{(k)}$. It sends the change $\Delta_k=w_t^{(k)}-w_t$. The server calculates the average, in which phones with more examples count more:

```math
w_{t+1}=w_t+\sum_{k\in S_t}\frac{n_k}{\sum_{j\in S_t}n_j}\thinspace\Delta_k.
```

A tiny example: the model is one number, $w=2$. Phone A has 30 examples and arrives at 2.4, phone B has 10 examples and arrives at 1.6. The changes are $+0.4$ and $-0.4$, the weights $3/4$ and $1/4$. The new model is $2+0.3-0.1=2.2$.

Why is this sensible? Look at the case in which each phone does only *one* step with its complete data. Its change is $-\eta g_k$, where $\eta$ is the step size and $g_k$ the average gradient over its examples. The weighted sum is $-\eta\sum_kn_kg_k/\sum_kn_k$. But this is exactly $-\eta$ times the gradient over *all* examples of the cohort. With one step per round, the method does the same as a normal training in which all data lie in one place, only with a large batch.

With several local steps per round this is no longer exactly true. Why does one do them anyway? Because communication is the expensive part. A phone calculates a gradient in a fraction of a second, but its connection must download and upload the complete model for every round. McMahan et al. report that local work reduced the number of rounds by a factor of 10 to 100 compared with synchronous gradient descent.

Now our example. There are 400 phones. Each person has a main topic, which accounts for three quarters of the sentences, and a second one. The numbers of sentences are very different, as in real life. In each round, 20 phones take part.

```python
from torch.func import grad, vmap

# Each person has a main topic (3 of 4 sentences) and a second one.
people = 400
order = torch.rand(people, TOPICS, generator=kb).argsort(1)
mixtures = torch.zeros(people, TOPICS)
mixtures.scatter_(1, order[:, :2], torch.tensor([0.75, 0.25]).expand(people, 2))
amounts = (torch.randn(people, generator=kb) * 0.8 + 3.4).exp().long() + 5
typed = [write(mixtures[u], int(amounts[u]), kb) for u in range(people)]

def local_updates(m, chosen, steps, lr, batch=16):
    """Every chosen phone trains alone. Returns one change per phone."""
    p = {k: v.expand(len(chosen), *v.shape).clone() for k, v in m.items()}
    for _ in range(steps):
        text = torch.stack([typed[u][torch.randint(len(typed[u]), (batch,),
                                                   generator=kb)] for u in chosen])
        g = vmap(grad(loss))(p, text)
        p = {k: p[k] - lr * g[k] for k in p}
    return {k: p[k] - m[k] for k in p}

def federated(m, rounds, cohort=20, steps=5, lr=0.3, change=lambda d, ids: d,
              server=lambda m, mean: {k: m[k] + mean[k] for k in m}):
    for _ in range(rounds):
        chosen = torch.randperm(people, generator=kb)[:cohort].tolist()
        delta = change(local_updates(m, chosen, steps, lr), chosen)
        weight = amounts[chosen] / amounts[chosen].sum()
        m = server(m, {k: torch.tensordot(weight, d, 1) for k, d in delta.items()})
    return m

print("sentences per phone: median", amounts.median().item(), "largest",
      amounts.max().item())
megabyte = 4 * sum(v.numel() for v in small.values()) / 1e6
print(f"before: {top3(small, user_test):.3f}")
for steps, rounds in [(1, 100), (1, 400), (5, 100), (20, 100)]:
    m = federated(small, rounds, steps=steps)
    print(f"{steps:2d} local steps, {rounds} rounds: top 3 {top3(m, user_test):.3f}, "
          f"each phone sends {megabyte * rounds * 20 / people:.2f} MB on average")
```

| Local steps | Rounds | Top 3 | Data sent per phone |
|---|---|---|---|
| before the training | | 0.501 | |
| 1 | 100 | 0.516 | 0.51 MB |
| 1 | 400 | 0.538 | 2.04 MB |
| 5 | 100 | 0.532 | 0.51 MB |
| 20 | 100 | 0.522 | 0.51 MB |

With the same amount of data sent, five local steps are clearly better than one. Twenty are not better than five. Something seems to be wrong with too much local work, and this is what we examine next. For comparison, the five times larger server model of the last section, trained with 20,000 sentences in one place, reached 0.562. So the phones have closed a good part of the gap, and no sentence has left them.

### Two different meanings of “different”

Everything that is difficult about federated learning comes from the fact that the participants differ. There are two kinds of **heterogeneity**, and one should name both.

The *data* differ. In ordinary training we mix all examples and draw batches at random, so that every batch looks like the whole. The data are then **independent and identically distributed**, abbreviated *IID*. On phones they are **non-IID**: one person writes only about football, another only in Italian. The number of examples differs too.

The *systems* differ. One phone is new and fast, another is old, a third leaves the Wi-Fi in the middle of a round.

### What federated averaging converges to, and how control variates fix it

First the data. If a phone trains for a long time alone, the model moves toward what is best for this *one* person. This is called **client drift**, because the participants are called *clients*. After averaging, one might hope that the different directions cancel. They do not, and with a simple loss we can calculate exactly why.

Take a model with one weight and two phones. Phone 1 has the loss $f_1(w)=\frac12\cdot1\cdot(w-0)^2$, and phone 2 has $f_2(w)=\frac12\cdot3\cdot(w-1)^2$. So phone 1 wants the weight 0 and phone 2 the weight 1. The loss of phone 2 is three times as steep. We call the steepness $a$ and the wish $c$. The gradient is $a(w-c)$. The sum of both losses is smallest where the gradients cancel, $1\cdot w+3\cdot(w-1)=0$, thus at $w^\star=0.75$. In general the best point is the average of the wishes, weighted with the steepness: $\sum_ka_kc_k/\sum_ka_k$.

What does a phone do in $K$ steps? One step gives $w-\eta a(w-c)$. Subtract $c$ on both sides: the distance to the wish becomes $(1-\eta a)(w-c)$. So each step shrinks the distance by the same factor, and after $K$ steps the phone is at $c+(1-\eta a)^K(w-c)$. Its change is

```math
\Delta=c+(1-\eta a)^K(w-c)-w=-M\thinspace(w-c),\qquad M=1-(1-\eta a)^K .
```

The federated training stands still when the changes add up to zero, $\sum_kM_k(w-c_k)=0$. That is the average of the wishes, but now weighted with $M_k$ instead of $a_k$. For $\eta=0.1$ and $K=2$ we get $M_1=1-0.9^2=0.19$ and $M_2=1-0.7^2=0.51$. The training stops at $0.51/0.70=0.729$ and not at 0.75. For $K=1$ we have $M_k=\eta a_k$, and the point is right. For very large $K$ both $M_k$ go to 1: every phone simply reports its own wish, and the average is 0.5. The steep phone has lost its greater weight, because its steps shrink as soon as it approaches its goal.

With many weights, the same formulas hold with matrices. Client $k$ minimizes $f_k(w)=\frac12(w-c_k)^\top A_k(w-c_k)$, where the matrix $A_k$ describes the steepness in all directions. The right point is $w^\star=\big(\sum_kA_k\big)^{-1}\sum_kA_kc_k$, and FedAvg ends at

```math
w_{\mathrm{FA}}=\Big(\sum_kM_k\Big)^{-1}\sum_kM_kc_k,\qquad M_k=I-(I-\eta A_k)^K .
```

So federated averaging with a fixed step size converges quickly, but to the **wrong point**. The error grows with the number of local steps and with the differences between the clients. If all clients are alike, it disappears.

General theory says the same for other losses. Li et al. (2019) prove for strongly convex, smooth losses that the error falls like $1/T$ with the number $T$ of steps, although the data are non-IID, and that the learning rate must fall for this: with a fixed one the result stays at a distance from the optimum that is proportional to the step size. In our formula you see the reason. For small $\eta$, $M_k$ is close to $\eta Ka_k$, which has the right proportions.

There are several remedies. The first is simple: fewer local steps, or a local step size that becomes smaller during the training.

The second is **FedProx** (Li et al., 2018). Each phone gets an additional term in its loss, $\frac\mu2(y-w)^2$, which punishes the distance between its weight $y$ and the common weight $w$. Like a rubber band, it holds the phones together. In our example, a phone that trains until the end would stop where $a(y-c)+\mu(y-w)=0$, thus at $y=(ac+\mu w)/(a+\mu)$. Its change is $-\frac{a}{a+\mu}(w-c)$. The weights of the average are therefore $M_k=a_k/(a_k+\mu)$. With $\mu=1$ they are 0.5 and 0.75, and the training ends at 0.6. With $\mu=9$ they are 0.1 and 0.25, and it ends at 0.714. A stronger band brings the point closer to 0.75, but it never reaches it, and each round achieves less. So FedProx weakens the drift and does not remove it.

The third is **SCAFFOLD** (Karimireddy et al., 2019). It repairs the cause. Each phone remembers how its own gradient differs from the common one, and corrects for it. The phone keeps a **control variate** $c_i$, its average gradient in its last round, and the server keeps the mean $c$ of all of them. (These are gradients now, not wishes. The letters follow the paper.) Each local step uses

```math
g_i(y)-c_i+c
```

instead of the gradient $g_i(y)$. In our example, at the point 0.75, phone 1 has the gradient 0.75 and phone 2 has $3\cdot(-0.25)=-0.75$. The mean is 0. After the correction, phone 1 calculates $0.75-0.75+0=0$ and phone 2 also 0. Nobody moves, and the training stands still at the right point.

The laboratory tests all of this with 20 clients in five dimensions, with random steepness between 0.2 and 5 and random wishes.

```python
import numpy as np
# What FedAvg converges to. Client k minimizes f_k(w) = 1/2 (w - c_k)^T A_k (w - c_k) with its own curvature
# A_k and optimum c_k (heterogeneous data). The global optimum of the average is w* = (sum A_k)^-1 sum A_k c_k.
# FedAvg with K local gradient steps of size eta returns c_k + (I - eta A_k)^K (w - c_k) from each client, so its
# fixed point is w_FA = (sum M_k)^-1 sum M_k c_k with M_k = I - (I - eta A_k)^K, which differs from w* for K > 1.
fa_rng = np.random.default_rng(8701)
fa_n, fa_d, eta = 20, 5, 0.05
A = []
for _ in range(fa_n):
    Q_, _ = np.linalg.qr(fa_rng.standard_normal((fa_d, fa_d)))
    A.append(Q_ @ np.diag(fa_rng.uniform(0.2, 5.0, fa_d)) @ Q_.T)
c = 2 * fa_rng.standard_normal((fa_n, fa_d))
w_star = np.linalg.solve(sum(A), sum(Ak @ ck for Ak, ck in zip(A, c)))
F = lambda w: np.mean([0.5 * (w - ck) @ Ak @ (w - ck) for Ak, ck in zip(A, c)])
def fa_fedavg(K, rounds=400):
    w = np.zeros(fa_d)
    for _ in range(rounds):
        new = []
        for Ak, ck in zip(A, c):
            y = w.copy()
            for _ in range(K): y -= eta * Ak @ (y - ck)
            new.append(y)
        w = np.mean(new, axis=0)
    return w
def fa_scaffold(K, rounds=400):
    w = np.zeros(fa_d); cg = np.zeros(fa_d); ck_ = np.zeros((fa_n, fa_d))
    for _ in range(rounds):
        dy, dc = [], []
        for i, (Ak, ck) in enumerate(zip(A, c)):
            y = w.copy()
            for _ in range(K): y -= eta * (Ak @ (y - ck) - ck_[i] + cg)       # corrected local gradient
            new_ci = ck_[i] - cg + (w - y) / (K * eta)
            dy.append(y - w); dc.append(new_ci - ck_[i]); ck_[i] = new_ci
        w = w + np.mean(dy, axis=0); cg = cg + np.mean(dc, axis=0)
    return w
for K in [1, 5, 20, 50]:
    M = [np.eye(fa_d) - np.linalg.matrix_power(np.eye(fa_d) - eta * Ak, K) for Ak in A]
    w_fp = np.linalg.solve(sum(M), sum(Mk @ ck for Mk, ck in zip(M, c)))
    w_fa, w_sc = fa_fedavg(K), fa_scaffold(K)
    print(f"K={K:2d} local steps: FedAvg distance to optimum {np.linalg.norm(w_fa - w_star):.4f} "
          f"(closed-form fixed point {np.linalg.norm(w_fp - w_star):.4f}), excess loss {F(w_fa) - F(w_star):.4f}; "
          f"SCAFFOLD distance {np.linalg.norm(w_sc - w_star):.2e}")
```

| Local steps $K$ | Distance of FedAvg from the optimum | Calculated in advance | Additional loss | SCAFFOLD |
|---|---|---|---|---|
| 1 | 0.0000 | 0.0000 | 0.0000 | below $10^{-15}$ |
| 5 | 0.0749 | 0.0749 | 0.0070 | below $10^{-15}$ |
| 20 | 0.2827 | 0.2827 | 0.0962 | below $10^{-15}$ |
| 50 | 0.4443 | 0.4443 | 0.2324 | below $10^{-15}$ |

The formula for the final point fits to all digits, and SCAFFOLD reaches the optimum for each $K$. Two remarks keep this in proportion. SCAFFOLD must send the control variates in addition, which doubles the communication, and each client must remember its variate until its next round. With millions of phones, a phone may never take part a second time. And in the training of neural networks, the systematic error of FedAvg is often small compared with the communication saved. So in practice one uses few local steps or falling local step sizes, a clever server, and personalization for that part of the differences that is real.

### A better step on the server

The server need not add the average change as it is. It can treat it like a gradient and give it to a normal optimizer. This is the idea of **adaptive federated optimization** (Reddi et al., 2020). With Adam on the server, for example, the server keeps for each weight a running mean $m$ of the changes and a running mean $v$ of their squares, and moves by $\eta_sm/(\sqrt v+\epsilon)$. The advantage is easy to see for the word table. The row of a rare word receives a change only from the few phones that used this word, so its average is tiny. Dividing by the typical size of the changes gives such rows larger steps. The phones need not know anything about it and need not remember anything.

### Sending less

The connection of a phone is much slower for sending than for receiving. So one compresses the changes.

*Fewer bits.* A change of 0.3 steps should be stored as a whole number. Normal rounding would always give 0, and the small changes of thousands of phones would all be lost. **Stochastic rounding** gives 1 with probability 0.3 and otherwise 0. The mean is $0.3\cdot1+0.7\cdot0=0.3$, so on average the value is right. Such an estimate is called **unbiased**. Its variance is $0.3\cdot0.7=0.21$ squared steps, and it shrinks in the average over many phones. The program achieves this by adding a random number between 0 and 1 and then rounding down. QSGD (2016) is a well-known method of this kind.

*Only the largest changes.* One sends only 2 percent of the numbers, together with their places. This is not unbiased. If a weight always wants to change by 0.4 and another one by 1.0, then the first is never sent, although it is important in the long run. The remedy is a memory, the **error feedback**: what was not sent is added next time. The first weight has saved up 0.4, then 0.8, then 1.2, and now it is the largest and is sent. (The method is from the paper by Karimireddy et al., 2019, on error feedback.)

```python
def bytes_and_change(kind):
    """Returns the mean number of bytes sent, and the function for the phone."""
    total = sum(v.numel() for v in small.values())
    memory = {k: torch.zeros(people, *v.shape) for k, v in small.items()}

    def whole_steps(d, bits):
        L = 2 ** (bits - 1) - 1
        width = tuple(range(1, d.dim()))
        step = d.abs().amax(width, keepdim=True) / L
        # Round up with a probability equal to the remainder.
        return (d / step + torch.rand(d.shape, generator=kb)).floor() * step

    def largest(d, keep):
        flat = d.flatten(1)
        k = max(1, int(keep * flat.shape[1]))
        limit = flat.abs().topk(k, 1).values[:, -1:]
        return (flat * (flat.abs() >= limit)).view_as(d)

    def change(delta, ids):
        out = {}
        for k, d in delta.items():
            if kind == "8 bits" or kind == "2 bits":
                out[k] = whole_steps(d, int(kind[0]))
            elif kind.startswith("largest"):
                keep_rest = kind.endswith("memory")
                d = d + memory[k][ids] if keep_rest else d
                out[k] = largest(d, 0.02)
                if keep_rest:
                    memory[k][ids] = d - out[k]
            else:
                out[k] = d
        return out

    # A kept number needs 4 bytes for its value and 2 for its place.
    size = {"8 bits": 1, "2 bits": 0.25}.get(kind, 0.12 if kind[0] == "l" else 4)
    return total * size, change

for kind in ("all numbers", "8 bits", "2 bits", "largest 2%", "largest 2%, memory"):
    size, change = bytes_and_change(kind)
    m = federated(small, 100, change=change)
    print(f"{kind:20s} {size / 1000:6.1f} kB per message, top 3 "
          f"{top3(m, user_test):.3f}")
```

| What is sent | Per message | Top 3 |
|---|---|---|
| all numbers with 32 bits | 102.0 kB | 0.534 |
| 8 bits, rounded by chance | 25.5 kB | 0.531 |
| 2 bits, rounded by chance | 6.4 kB | 0.513 |
| the largest 2% | 3.1 kB | 0.506 |
| the largest 2%, with memory | 3.1 kB | 0.511 |

Eight bits cost practically nothing. Below that, one pays. The memory helps only a little here, because a phone takes part only about five times in 100 rounds and carries old remains with it for a long time. With millions of phones it would be useless, for the same reason as with SCAFFOLD. This is a good example of a method that shines in a data centre and does not fit phones.

### Slow phones, lost phones

Now the systems. The server needs 100 answers for one round. If it invites exactly 100 phones, it waits for the slowest, the **straggler**, and because some phones always drop out, it waits forever. So it invites more than it needs, takes the first 100 answers and ends the round after a time limit. This is **over-selection**.

How many should it invite? If each phone answers with probability 0.9, then 111 invitations give 100 answers on average, and this fails in about half of the rounds. With 120 invitations we expect 108 answers with a standard deviation of $\sqrt{120\cdot0.9\cdot0.1}=3.3$. The needed 100 lie 2.4 standard deviations below, so about 1 to 2 percent of the rounds fail.

But who are the first 100? The program simulates phones of which 30 percent are old and slow. One phone in ten leaves in the middle.

```python
import heapq
import numpy as np

st_rng = np.random.default_rng(8718)

def phones(n):
    """Minutes until the answer, and whether the phone is an old one."""
    old = st_rng.random(n) < 0.3
    minutes = st_rng.lognormal(np.log(np.where(old, 4.0, 1.5)), 0.5)
    # One phone in ten leaves: unplugged, no network, used by its owner.
    return np.where(st_rng.random(n) < 0.1, np.inf, minutes), old

def rounds(invited, needed, repeat=4_000, limit=10):
    times, old_share, lost = [], [], 0
    for _ in range(repeat):
        t, old = phones(invited)
        first = np.argsort(t)[:needed]
        end = t[first[-1]]
        lost += end > limit
        times.append(min(end, limit))
        used = first[t[first] <= limit]
        old_share.append(old[used].mean())
    return np.mean(times), np.mean(old_share), lost / repeat

for invited in (100, 110, 120, 140, 200):
    mean, old_share, lost = rounds(invited, 100)
    print(f"invite {invited}: {mean:5.1f} minutes, rounds that miss 100 answers "
          f"{lost:4.0%}, old phones {old_share:.0%} of the answers")

# Without rounds: 140 phones always work, every 100 answers make a new model.
clock, started, versions, answers, stale, old_count = 0.0, [], 0, 0, [], 0
def start(now):
    t, old = phones(1)
    heapq.heappush(started, (now + min(t[0], 10), t[0] < 10, bool(old[0]), versions))
for _ in range(140):
    start(0.0)
while versions < 2_000:
    clock, answered, old, version = heapq.heappop(started)
    if answered:
        answers += 1
        stale.append(versions - version)
        old_count += old
        versions += answers % 100 == 0
    start(clock)
print(f"without rounds: {clock / versions:.1f} minutes per new model, old phones "
      f"{old_count / answers:.0%}, mean age of an answer {np.mean(stale):.1f} models")
```

| Invited | Minutes per round | Rounds that miss 100 answers | Share of old phones in the answers |
|---|---|---|---|
| 100 | 10.0 | 100% | 29% |
| 110 | 9.3 | 67% | 29% |
| 120 | 5.8 | 2% | 25% |
| 140 | 3.5 | 0% | 16% |
| 200 | 2.1 | 0% | 6% |
| without rounds | 2.6 | does not apply | 29% |

The more phones are invited, the faster the round, and the fewer old phones are heard. With 200 invitations, their share falls from 30 to 6 percent. The model is then trained by the owners of expensive phones, and nobody has decided this. It follows from an innocent setting in the server.

The last row shows another design, **buffered asynchronous** training (FedBuff, 2021). There are no rounds. 140 phones always work. As soon as one finishes, another one starts. Whenever 100 answers have collected in the buffer, the server makes a new model. No answer is wasted, and the slow phones keep their share. The price is that some answers are old: a phone started with model 7, and when it is finished, model 8 already exists. Here an answer is 0.9 models old on average. Usually one gives old answers a smaller weight. The authors report that the method is 3.3 times more efficient than the synchronous one, and the paper on the system Papaya describes its use with nearly one hundred million devices. The buffer also makes it possible to add up the answers in a protected way, as we will see soon.

### Who takes part, and for whom does the model speak?

**Participation is a sample, and it is biased.** Devices join when they are idle, charging and in a free network. This selects people who use their phone a lot, certain hours and certain regions. A model or a statistic then describes the **participating** population and not all users.

If the probability of participation is known, this can be corrected. Let device $i$ have the value $v_i$ and join with probability $\pi_i$. We give each participant the weight $1/\pi_i$: someone who joins with probability one in a hundred stands for a hundred similar people. The expected contribution of device $i$ to the sum is then $\pi_i\cdot v_i/\pi_i=v_i$, exactly as if everybody had been asked. Dividing by the sum of the weights gives the mean. This is **inverse-propensity weighting**.

A small example: there are 100 heavy users with the value 0.6 and 100 light users with the value 0.2. The true mean is 0.4. Heavy users join with probability 0.5, light ones with 0.1. So 50 and 10 participate, and the simple mean is $(30+2)/60=0.53$. With weights 2 and 10, we get $(50\cdot2\cdot0.6+10\cdot10\cdot0.2)/(100+100)=0.4$.

The laboratory does this with a million devices.

```python
import numpy as np
# Participation bias. One million devices; a device's statistic of interest (say, its rate of using a
# feature) is higher for heavy users, who are also more often idle, charging and on Wi-Fi at night, so they
# participate more. Federated estimates average over participants; weighting each participant by the inverse
# of its participation probability (estimated from device metadata) recovers the population mean.
pb_rng = np.random.default_rng(8702)
heavy = pb_rng.random(1_000_000) < 0.3
value = np.where(heavy, 0.6, 0.2) + 0.05 * pb_rng.standard_normal(len(heavy))
p_join = np.where(heavy, 0.02, 0.004)                                   # chance of joining a given round
joined = pb_rng.random(len(heavy)) < p_join
naive = value[joined].mean()
ipw = np.sum(value[joined] / p_join[joined]) / np.sum(1 / p_join[joined])
print(f"population mean {value.mean():.4f}; heavy users are {heavy.mean():.0%} of devices but "
      f"{heavy[joined].mean():.0%} of participants; naive federated mean {naive:.4f}; inverse-propensity weighted {ipw:.4f}")
```

Heavy users are 30 percent of the devices but 68 percent of the participants. The simple mean is 0.4728, the true one 0.3202, and the corrected one 0.3200. The correction has its price. A few people with large weights determine the result, so its variance grows. And it works only for reasons that the server may see, such as the type of the device, the region or the usual charging time. If participation depends on something invisible, the error can be bounded but not removed.

### Phones or hospitals

Two settings share the name federated learning, and it is wise to ask early which one is meant. In the **cross-device** setting, there are millions of participants with little data each, unreliable, and rarely seen twice. This is our keyboard. In the **cross-silo** setting, there are perhaps ten participants, for example hospitals or banks, each with many data, a data centre and a contract. Here every participant takes part in every round and can keep a memory, so that SCAFFOLD and error feedback work well. The difficulties are different ones: formats that do not match, legal questions, competition between the participants, and the question what a hospital with 200 patients gains or betrays. Chapter 81 describes the case of several banks that fight fraud together.

### A model for everyone, or everyone a model?

**Personalization** deals with the differences that are real. For somebody who writes only about football, the best model for the average is not the best model. There are three common ways. One can continue the training of the common model on the phone. One can keep some layers personal and train the others together, as in FedPer (2019). Or one can mix the predictions of a common and a personal model. The personal part never leaves the phone.

The central question is how much one should trust the few data of one person. For a simple case, there is an exact answer. A person uses emojis in an unknown share $\theta$ of the messages. In the whole population these shares have the mean $\mu$ and the variance $\tau^2$. From the $n$ messages of this person we have measured the share $\bar x$, whose random error has the variance $s^2/n$. We look for the weight $b$ for which $\hat\theta=(1-b)\mu+b\bar x$ has the smallest mean square error. The error is

```math
\hat\theta-\theta=(1-b)(\mu-\theta)+b\thinspace(\bar x-\theta).
```

The two parts are independent and have the mean 0. So the mean square is $(1-b)^2\tau^2+b^2s^2/n$. The derivative with respect to $b$ is $-2(1-b)\tau^2+2bs^2/n$, and it is zero for

```math
b=\frac{\tau^2}{\tau^2+s^2/n}.
```

Take $\mu=0.10$, $\tau=0.05$ and $s^2=0.1\cdot0.9=0.09$. After 10 messages, 4 of which had an emoji, we have $b=0.0025/(0.0025+0.009)=0.22$. The estimate is $0.10+0.22\cdot0.30=0.165$ and not 0.40. After 1,000 messages with the same share, $b=0.965$, and the estimate is 0.39. So: **few data, trust the crowd; many data, trust the person**. The more the people differ (large $\tau$), the earlier one trusts the person.

The program shows the same with our network. It compares, for 120 new people, a model of one's own, the common one, the common one after further training on the phone, and the mean of the last two.

```python
base = federated(small, 300)
new_people = []
for _ in range(120):
    pair = torch.randperm(TOPICS, generator=kb)[:2]
    mix = torch.zeros(TOPICS).index_add_(0, pair, torch.tensor([0.75, 0.25]))
    new_people.append((write(mix, 300, kb), write(mix, 100, kb)))

def personal(m, text, steps=60, lr=0.1):
    """Continue the training on one phone."""
    m = dict(m)
    for _ in range(steps):
        pick = torch.randint(len(text), (min(16, len(text)),), generator=kb)
        g = grad(loss)(m, text[pick])
        m = {k: m[k] - lr * g[k] for k in m}
    return m

def mix_scores(a, b, share, text):
    p = (1 - share) * scores(a, text).softmax(-1) + share * scores(b, text).softmax(-1)
    best = p[:, 3:].topk(3, -1).indices
    return (best == text[:, 4:, None]).any(-1).float().mean().item()

empty = new_model(32, 128, kb)
for n in (4, 16, 64, 300):
    rows = []
    for own, later in new_people:
        alone = personal(empty, own[:n], steps=200, lr=0.3)
        tuned = personal(base, own[:n])
        rows.append([top3(alone, later), top3(base, later), top3(tuned, later),
                     mix_scores(base, tuned, 0.5, later)])
    rows = torch.tensor(rows)
    worse = (rows[:, 2] < rows[:, 1]).float().mean()
    print(f"{n:3d} sentences: own model {rows[:, 0].mean():.3f}, common "
          f"{rows[:, 1].mean():.3f}, common then tuned {rows[:, 2].mean():.3f}, "
          f"half and half {rows[:, 3].mean():.3f}; tuned is worse for {worse:.0%}")
```

| Sentences of the person | Own model only | Common | Common, then tuned | Half and half | Tuned is worse for |
|---|---|---|---|---|---|
| 4 | 0.091 | 0.539 | 0.475 | 0.526 | 100% |
| 16 | 0.205 | 0.539 | 0.471 | 0.539 | 100% |
| 64 | 0.366 | 0.539 | 0.530 | 0.578 | 59% |
| 300 | 0.464 | 0.539 | 0.608 | 0.612 | 0% |

With 16 sentences, the further training makes the model worse for everybody. It learns the few sentences by heart and forgets what it knew. With 300 sentences it helps practically everyone. The mixture is safe much earlier. The conclusion for a product: each phone keeps some of its newest sentences aside, compares the personal with the common model on them, and uses the personal one only if it wins. Wang et al. (2019) examined exactly this for a keyboard with tens of millions of users and found that a significant part of the users, but not all, benefits.

The calculation on the phone itself is also limited. Training needs more memory than the prediction, because the intermediate results of all layers must be kept for the backward pass. So one often trains only the last layers, the offsets or a small adapter. Lin et al. (2022) showed training on microcontrollers with only 256 KB of RAM by skipping the gradients of the less important layers. For language models on phones there are now tools such as MobileFineTuner (2025).

### Language models in the federation

Can a language model with billions of parameters be trained federatedly? Its weights are too large to be sent every night. So one keeps the base model fixed and sends only adapters. With $r=16$ this is 25 MB instead of 1.5 GB. But there is a trap. The server must not average the two narrow tables separately. Suppose that phone 1 has $B_1=1,A_1=1$ and phone 2 has $B_2=-1,A_2=-1$. Both corrections are $BA=1$. The means are $B=0$ and $A=0$, and the product is 0, although both phones agreed. FLoRA (2024) points out this error and instead stacks the tables of all phones beside each other, so that the product is the exact mean of the corrections.

For the small keyboard models there is another way to use large ones. Wu et al. (2024) let a public language model write text that resembles typed messages, and trained the start model with it. The accuracy on real data of the users improved by 19 to 23 percent relative to a usual public data set, before a single phone had taken part. A better start means fewer federated rounds and, as we will see in the next section, less loss of privacy.

## Secure aggregation and differential privacy

### What a single change of weights betrays

“Your messages never leave the phone.” This is true, and yet it is not the whole truth, because the change of the weights leaves the phone. What does it say about the messages?

Look at the last table of our network, the offsets $b$, one per word. The score of word $j$ is some value plus $b_j$, and the derivative of the loss with respect to a score is, as we have seen, $p_j-q_j$, where $q_j$ is 1 for the typed word. If we average over all $N$ words that the phone has trained with, the gradient for the offset of word $j$ is

```math
\text{mean of }p_j-\frac{\text{number of times the word was typed}}{N}.
```

For words that were not typed, this is positive. For typed ones it is usually clearly negative. So one only has to look for the negative numbers. The program does this for one person and two sentences.

It shows a second, even more astonishing fact. Take a layer $y=xW+c$ and one single input $x$. By the chain rule, the gradient of the weight $W_{ij}$ is $x_i\cdot\partial\ell/\partial y_j$, and the gradient of the offset $c_j$ is $\partial\ell/\partial y_j$ alone. Divide the first by the second, and $x_i$ is left. The input can be calculated *exactly* from the gradients, with a division.

```python
person = 3
secret = typed[person][:2]
g = grad(loss)(small, secret)
# The score offsets b: the gradient is (mean probability) - (share of the word).
suspects = (g["b"] < -0.02).nonzero()[:, 0]
truly = secret[:, 1:].unique()
print("typed words      ", truly.tolist())
print("read from the sum", suspects.tolist())

# A layer y = x W + c betrays its input exactly: grad W = x * grad c.
x = torch.tensor([0.0, 2.0, -1.0, 0.5])
W, c = torch.randn(4, 3, generator=kb), torch.zeros(3)
gW, gc = grad(lambda W, c: ((x @ W + c - 1) ** 2).sum(), argnums=(0, 1))(W, c)
print("rebuilt input", (gW[:, 0] / gc[0]).tolist())

# The same look at the mean of 50 phones.
mean50 = -local_updates(small, list(range(50)), 1, 1.0)["b"].mean(0)
seen = (mean50 < -0.02).nonzero()[:, 0].tolist()
print("visible in the mean of 50 phones:", seen)
```

Of the 22 different words that this person has typed, 21 can be read from the gradient, without a single wrong one. The input vector $(0,2,-1,0.5)$ is reconstructed exactly. In the mean of 50 phones, the same simple test finds nothing.

These are small examples, but the danger is general. Zhu et al. (2019) reconstructed pictures and texts from gradients. Geiping et al. (2020) reconstructed pictures even from deep, trained networks and after several local steps, and they prove that the input of a fully connected layer can always be calculated from the gradients. So federated learning alone **minimizes** the data that are sent, but it does not by itself guarantee privacy. Two further protections are needed, and they do different things.

### Secure aggregation: the server sees only the sum

The server needs only the sum of the changes, not the single ones. **Secure aggregation** makes sure that it cannot see more. The idea fits into a few lines.

Three phones have the numbers 12, 30 and 25. We calculate on a clock with 100 hours: after 99 comes 0 again, and every sum is reduced to its last two digits. This is written “modulo 100”. Each *pair* of phones agrees on a secret random number: phones 1 and 2 on 47, phones 1 and 3 on 88, phones 2 and 3 on 9. The phone with the smaller number adds the secret, the other one subtracts it.

Phone 1 sends $12+47+88=147$, on the clock 47. Phone 2 sends $30-47+9=-8$, on the clock 92. Phone 3 sends $25-88-9=-72$, on the clock 28. The server adds $47+92+28=167$, on the clock 67. And $12+30+25=67$. Every secret appears once with plus and once with minus, so all of them cancel.

Why does 47 tell the server nothing about the 12? Because the secret was drawn evenly from 0 to 99. For *every* possible number of phone 1 there is exactly one secret that would have produced 47, and all of them are equally likely. This argument needs the clock. If the masks were normal numbers without a clock, a very large result would betray that the hidden number is rather large. The small demonstration in the laboratory at the end of this chapter uses such ordinary random numbers, which is good for understanding but not secure. Real protocols calculate modulo a large number.

In general, let client $i$ have the change $\Delta_i$, and let $m_{ij}$ be the common mask of clients $i< j$. Client $i$ sends

```math
\Delta_i+\sum_{j>i}m_{ij}-\sum_{j< i}m_{ji}.
```

The changes must be whole numbers for this, which fits well with the compression of the last section. The clock must be large enough for the sum. With changes between $-4{,}096$ and 4,096 and 10,000 phones, the sum can reach 41 million in both directions, and 32 bits are enough. If the clock is too small, the sum runs over silently, and the model is destroyed without an error message.

In practice, two phones do not exchange millions of random numbers. They agree on one short secret, the **seed**, by a method of cryptography (key agreement) that works although the server transports all messages. From the seed, both generate the same long sequence.

### Dropouts in secure aggregation: secret sharing

There is a problem. Phone 3 leaves the Wi-Fi after the others have masked their numbers. The server gets only $47+92=139$, on the clock 39, and not $12+30=42$. The masks shared with phone 3 have remained in the sum. As phones often drop out, the method would be useless without a remedy.

The remedy of Bonawitz et al. (2017) is **secret sharing**, an invention of Adi Shamir from 1979. A secret is cut into pieces, one for each of $n$ people, such that any $t$ of them can restore it together, while $t-1$ of them know nothing at all.

It works with polynomials. Let the secret be 7, and let two people be enough, $t=2$. We draw a straight line that starts at 7 and has a random slope, say 3: $f(x)=7+3x$. We calculate on a clock with 11 hours, because division works properly on such a clock if the number is prime. The pieces are $f(1)=10$, $f(2)=13$, on the clock 2, and $f(3)=16$, on the clock 5. Whoever knows two points can draw the line and read off its value at 0. With the points 1 and 3, the formula is

```math
f(0)=f(1)\cdot\frac{0-3}{1-3}+f(3)\cdot\frac{0-1}{3-1}=10\cdot\frac32+5\cdot\Big(-\frac12\Big).
```

On our clock, dividing by 2 means multiplying by 6, because $2\cdot6=12$ is 1. So $\frac32$ becomes $18$, that is 7, and $-\frac12$ becomes $-6$, that is 5. The result is $10\cdot7+5\cdot5=95$, and $95-88=7$. The secret is back. Somebody who knows only the piece 10 has learned nothing: through this point there is a line for every possible secret. For larger $t$ one takes a polynomial of degree $t-1$, and the formula for the value at 0 is called **Lagrange interpolation**.

Before the round, each phone distributes pieces of all its seeds to the others. If phone 3 drops out, at least $t$ of the remaining ones send their pieces of its seeds to the server. The server restores the masks that did not cancel and removes them.

But now there is a new danger. A dishonest server could claim that phone 3 has dropped out, collect the pieces, and then receive the delayed message of phone 3, whose masks it now knows. For this reason, each phone adds a second mask $b_i$, which belongs only to itself, the **self mask**. Its seed is also shared in pieces. For each other phone, a surviving phone reveals *either* the piece of the self mask, if the other one has answered, *or* the pieces of the pair seeds, if it has dropped out. It never reveals both. So at least one mask always remains on every single message, as long as the server does not control $t$ phones.

The laboratory contains this protocol with ten clients, a threshold of six and the prime number $2^{31}-1$. Clients 3, 7 and 9 drop out after masking.

```python
import numpy as np
# Secure aggregation with dropouts (after Bonawitz et al., 2017, simplified: no key agreement or
# signatures). Each client i masks its vector x_i with pairwise masks (+PRG(s_ij) for j > i, -PRG(s_ij) for
# j < i) and a self mask PRG(b_i), all modulo a prime. It Shamir-shares b_i and its pairwise seeds with
# threshold t. After some clients drop, survivors reveal shares of b_i for survivors and of s_ij for dropped
# clients (never both for one client), so the server removes exactly the masks that do not cancel.
sa_rng = np.random.default_rng(8703)
P = 2_147_483_647                                                    # prime modulus (2^31 - 1)
def sa_prg(seed, n): return np.random.default_rng(int(seed)).integers(0, P, n)
def sa_share(secret, t, ids):                                        # Shamir: random polynomial of degree t-1
    coef = [int(secret)] + [int(v) for v in sa_rng.integers(0, P, t - 1)]
    return {x: sum(cf * pow(x, e, P) for e, cf in enumerate(coef)) % P for x in ids}
def sa_reconstruct(shares):                                          # Lagrange interpolation at 0
    s = 0
    for xi, yi in shares.items():
        num = den = 1
        for xj in shares:
            if xj != xi: num = num * (-xj) % P; den = den * (xi - xj) % P
        s = (s + yi * num * pow(den, P - 2, P)) % P
    return s
n, t, dim = 10, 6, 5
ids = list(range(1, n + 1))
x = {i: sa_rng.integers(0, 1_000, dim) for i in ids}
seed = {(i, j): int(sa_rng.integers(1, P)) for i in ids for j in ids if i < j}
b = {i: int(sa_rng.integers(1, P)) for i in ids}
b_sh = {i: sa_share(b[i], t, ids) for i in ids}
s_sh = {k: sa_share(v, t, ids) for k, v in seed.items()}
def sa_masked(i):
    y = (x[i] + sa_prg(b[i], dim)) % P
    for j in ids:
        if j == i: continue
        k = (min(i, j), max(i, j))
        y = (y + (sa_prg(seed[k], dim) if i < j else P - sa_prg(seed[k], dim))) % P
    return y
dropped = {3, 7, 9}                                                  # drop after masking, before sending
alive = [i for i in ids if i not in dropped]
total = sum(sa_masked(i) for i in alive) % P
for i in alive:                                                      # remove survivors' self masks
    bi = sa_reconstruct({j: b_sh[i][j] for j in alive[:t]}); total = (total - sa_prg(bi, dim)) % P
for d_ in dropped:                                                   # remove survivors' masks shared with dropped
    for i in alive:
        k = (min(i, d_), max(i, d_)); s = sa_reconstruct({j: s_sh[k][j] for j in alive[:t]})
        total = (total - (sa_prg(s, dim) if i < d_ else P - sa_prg(s, dim))) % P
print("recovered sum of survivors:", total, "| true:", sum(x[i] for i in alive))
wrong = sa_reconstruct({j: b_sh[1][j] for j in alive[:t - 1]})
print(f"with t-1 = {t - 1} shares the reconstructed self-mask seed of client 1 is wrong: {wrong != b[1]}")
```

From the pieces of six survivors, the server restores exactly the sum of the seven remaining inputs, 4,026, 4,632, 2,666, 3,707 and 3,854 in the five places. With only five pieces, it calculates a wrong seed. Key agreement, signatures and the tests against a dishonest server are left out.

What does the protection cost? Every phone shares a seed with every other one. With 1,000 phones, each has 999 partners, and there are 499,500 pairs. The work of one phone grows in proportion to the size of the group, and the total work with its square. Bell et al. (2020) replaced this complete network by a sparse one. Each phone has only a few randomly chosen partners, and their number grows only like a power of the logarithm of the group size. According to their abstract, a billion phones then cost each phone as much as the old protocol with a thousand. Other works ask with information theory how little communication is possible at all. Zhu et al. (2026) give a scheme that adapts itself to the number of phones that have really dropped out.

Remember the limits. The server learns the sum, and a sum can also betray something, for example if 99 of the 100 phones belong to the attacker. And the server can no longer examine whether a single change is malicious. We return to this below.

### Differential privacy: the model must not depend on one person

Suppose that the sum is protected and the training is finished. Can the finished model still betray somebody? Yes. If only one person in the world writes a certain rare sentence, and the model completes it, then this person was part of the training. Secure aggregation does not help against this, because the model is *made* from the sum.

**Differential privacy** (DP) is a promise about the result. Imagine two worlds. In one, your phone took part. In the other, everything was the same, but your phone did not. The promise says that nobody can tell from the result in which of the two worlds we are, at least not much better than by guessing. Formally, a random procedure is $(\varepsilon,\delta)$-differentially private if for every set $O$ of possible results and for every two such worlds

```math
P(\text{result in }O\mid\text{world 1})\le e^{\varepsilon}\thinspace P(\text{result in }O\mid\text{world 2})+\delta .
```

$\varepsilon$ (*epsilon*) limits the factor by which the probabilities may differ. For $\varepsilon=1$ it is at most 2.7. $\delta$ (*delta*) is a small probability, for example $10^{-7}$, that the limit does not hold. It must be much smaller than one divided by the number of people. The unit of protection is important. Here it is the **whole person** with all messages, not a single sentence. This is called **user-level** privacy, and for phones it is the meaningful unit, because someone with a rare hobby writes about it a hundred times.

How does one reach this? In two steps, and both belong together. First, the influence of one person is limited: each change is **clipped** to a maximum length $C$. If the change has the length $\Vert\Delta\Vert$, it is multiplied by $\min(1,C/\Vert\Delta\Vert)$. A change $(3,4)$ has the length 5, and with $C=1$ it becomes $(0.6,0.8)$. Second, random noise from a normal distribution with standard deviation $zC$ is added to the *sum*. Now the presence of one person shifts the sum by at most $C$, while the noise is of the size $zC$. The number $z$ is the **noise multiplier**. This method is called DP-FedAvg (McMahan et al., 2017).

### How much privacy does one round cost, and how much a thousand?

We calculate this from scratch, because interviewers like to ask why the loss grows only with the square root.

Take the worst case along one direction. Without you, the sum has the distribution $N(0,z^2C^2)$, with you $N(C,z^2C^2)$. We measure everything in units of $C$, so $N(0,z^2)$ against $N(1,z^2)$. Suppose you were there and the value $x$ was published. How strongly does it speak for your presence? The logarithm of the ratio of the two probability densities is

```math
\ell(x)=\frac{x^2-(x-1)^2}{2z^2}=\frac{2x-1}{2z^2}.
```

This is the **privacy loss** of the round. Since $x$ is normally distributed around 1 with standard deviation $z$, the loss is also normally distributed, with the mean $1/(2z^2)$ and the variance $z^2/z^4=1/z^2$.

In $T$ rounds with fresh noise, the logarithms add up. The total loss has the mean $T/(2z^2)$ and the standard deviation $\sqrt T/z$. The privacy promise is fulfilled if the loss is above $\varepsilon$ only with probability $\delta$. For $\delta=10^{-5}$, the normal distribution must stay 4.26 standard deviations below the limit. So a sufficient value is

```math
\varepsilon=\frac{T}{2z^2}+4.26\thinspace\frac{\sqrt T}{z}.
```

With $z=10$ and $T=100$ rounds this gives $0.5+4.26=4.76$. As long as the first part is small, the loss grows with the square root of the number of rounds, because the random losses partly cancel. This is called **composition**.

In this calculation, you took part in every round. In truth, a phone is drawn only now and then. If the server draws each phone with probability $q$, and nobody knows who was drawn, the loss becomes much smaller. For small $\varepsilon$ this can be seen directly. The published value comes with probability $q$ from the world with you and otherwise from the world without you. Its probability is therefore at most $(1-q)+q\thinspace e^{\varepsilon}$ times that of the world without you, and the new loss is

```math
\varepsilon'=\ln\big(1+q\thinspace(e^{\varepsilon}-1)\big)\approx q\thinspace(e^{\varepsilon}-1).
```

With $\varepsilon=1$ and $q=0.001$ this is 0.0017 instead of 1. (The same comparison with the two worlds exchanged gives a smaller value.) The effect is called **privacy amplification by subsampling**.

For the combination of both, there are programs called **privacy accountants**. A simple one uses the **Rényi divergence**. For a whole number $a\ge2$ one calculates the mean of the $a$-th power of the ratio $r$ of the two densities, in the world without you. For the drawn phone this ratio is $(1-q)+q\thinspace r$. The binomial formula splits its power into terms with $r^k$, and the mean of $r^k$ for the normal distribution is $e^{(k^2-k)/(2z^2)}$. So one round costs

```math
D_a=\frac1{a-1}\ln\sum_{k=0}^a\binom ak(1-q)^{a-k}q^k\thinspace e^{(k^2-k)/(2z^2)} .
```

The advantage: over $T$ rounds, these values are simply added. And at the end they can be translated. The probability that the total loss is larger than $\varepsilon$ is, by Markov's inequality for the exponential function, at most $e^{(a-1)(TD_a-\varepsilon)}$. Setting this equal to $\delta$ gives

```math
\varepsilon=T\thinspace D_a+\frac{\ln(1/\delta)}{a-1}.
```

This holds for every $a$, so one takes the best. (Rényi differential privacy is from Mironov, 2017. That it is enough to look at this one direction of the ratio is a result for this mechanism by Mironov et al., 2019, which we use without proof. Chapter 57 discusses other accountants.)

```python
import numpy as np
from scipy.special import gammaln, logsumexp

def renyi_one_round(q, z, a):
    """Renyi divergence of order a (whole number) for one round."""
    k = np.arange(a + 1)
    terms = (gammaln(a + 1) - gammaln(k + 1) - gammaln(a - k + 1)
             + k * np.log(q) + (a - k) * np.log1p(-q) + (k * k - k) / (2 * z * z))
    return logsumexp(terms) / (a - 1)

def epsilon(q, z, rounds, delta):
    """Smallest epsilon over the orders 2 to 255."""
    best = np.inf
    for a in range(2, 256):
        total = rounds * (renyi_one_round(q, z, a) if q < 1 else a / (2 * z * z))
        best = min(best, total + np.log(1 / delta) / (a - 1))
    return best

people_all, delta = 1_000_000, 1e-7
print("noise z = 1, 1,000 rounds:")
for cohort in (100, 1_000, 10_000, 100_000):
    print(f"  {cohort:7,} phones per round: epsilon "
          f"{epsilon(cohort / people_all, 1.0, 1_000, delta):6.2f}")

def noise_for(target, q, rounds, delta):
    low, high = 0.3, 500.0
    while high - low > 1e-3 * low:
        z = (low * high) ** 0.5
        low, high = (z, high) if epsilon(q, z, rounds, delta) > target else (low, z)
    return high

print("epsilon = 2, 1,000 rounds, clip limit 1:")
for cohort in (100, 1_000, 10_000, 100_000):
    z = noise_for(2.0, cohort / people_all, 1_000, delta)
    print(f"  {cohort:7,} phones: z = {z:5.2f}, noise on the mean {z / cohort:.6f}")
z = noise_for(2.0, 1.0, 1, delta)
print(f"one participation without any luck of the draw: z = {z:.2f}")
```

| Phones per round, of one million | $\varepsilon$ with $z=1$ after 1,000 rounds | $z$ needed for $\varepsilon=2$ | Noise on the mean change |
|---|---|---|---|
| 100 | 0.95 | 0.72 | 0.007247 |
| 1,000 | 1.36 | 0.85 | 0.000848 |
| 10,000 | 3.20 | 1.26 | 0.000126 |
| 100,000 | 33.15 | 9.36 | 0.000094 |

The second column says that larger cohorts cost more privacy if the noise stays the same. The third says how much noise repairs this. The fourth is the one that counts: the noise on the *mean*, which is $z/m$ for $m$ phones. From 100 to 10,000 phones per round, it falls by a factor of about 57 with the same privacy. After that, hardly anything can be gained, because every phone takes part so often that the luck of the draw no longer hides it.

### When nobody can draw at random

The amplification has a condition that is easily overlooked: the server must really draw at random from *all* phones. But only those phones are available that are charging in a Wi-Fi network, thus at night, thus country after country. The mathematical guarantee is then not valid.

One way out does without the luck of the draw. It uses the fact that we are interested in the *sums* of the changes. The weights after round $t$ are the start plus the sum of the first $t$ mean changes. If each round gets fresh noise, the noises also add up, and after $T$ rounds the error has the size $\sqrt T$. But what if the noise of a later round could take back a part of the earlier noise? The noises would be negatively **correlated**, and in the sums they would mostly cancel.

How does one choose them without losing the guarantee? Write the summing as a matrix $A$, which has ones on and below the diagonal, and split it into a product $A=B\thinspace C$. Then publish $C\Delta+\text{noise}$ and multiply by $B$. The result is $A\Delta+B\cdot\text{noise}$. What does one person change? If a phone takes part *once*, in round $s$, its change is multiplied by column $s$ of $C$. So the noise must be as large as the longest column of $C$. The error of the sums is the length of the rows of $B$. One looks for a split in which both are short.

The trivial split $B=A$, $C=I$ is the fresh noise. A much better one is the “square root”, $B=C$ with $C\cdot C=A$. For such matrices with constant diagonals, multiplication works as for power series, and summing belongs to $1/(1-x)$. Its square root is $(1-x)^{-1/2}=1+\frac12x+\frac38x^2+\dots$, where each coefficient follows from the one before it by the factor $(2i-1)/(2i)$. These are the entries of $C$.

For four rounds, the calculation can be done by hand. Fresh noise: the longest column has length 1, and the four sums have the noise variances 1, 2, 3, 4, on average 2.5. The typical error is $\sqrt{2.5}=1.58$. With the root: the longest column has the squared length $1+0.25+0.141+0.098=1.488$, the rows have 1, 1.25, 1.391 and 1.488, on average 1.282. The typical error is $\sqrt{1.488\cdot1.282}=1.38$. For four rounds that is a small gain. For 2,000 rounds it is not small.

```python
import numpy as np

T = 2_000
# Coefficients of the square root of the summing matrix: 1, 1/2, 3/8, ...
root = np.ones(T)
for i in range(1, T):
    root[i] = root[i - 1] * (2 * i - 1) / (2 * i)
back = np.convolve(root, root)[:T]
print("first coefficients", root[:4], "- squared they give", back[:4])

def error(sensitivity, row_squares):
    """Typical noise on the sum after t rounds, averaged over all t."""
    return sensitivity * np.sqrt(row_squares.mean())

fresh_noise = error(1.0, np.arange(1, T + 1))
related_noise = error(np.sqrt((root ** 2).sum()), np.cumsum(root ** 2))
print(f"fresh noise in every round: {fresh_noise:.1f}; related noise: "
      f"{related_noise:.1f}")

co_rng = np.random.default_rng(8721)
z = co_rng.standard_normal(T)
# Noise of the single rounds: coefficients 1, -1/2, -1/8, ... of (1 - x)^(1/2).
steps = np.convolve(np.concatenate([[1.0], root[1:] / (1 - 2 * np.arange(1, T))]),
                    z)[:T]
print("correlation of neighbouring rounds:",
      f"{np.corrcoef(steps[1:], steps[:-1])[0, 1]:.2f}")
```

The typical error falls from 31.6 to 3.3, with the same guarantee for a phone that takes part once. The last line shows why. The noise that enters the weights in one round is the difference of two neighbouring sums, and its coefficients belong to $(1-x)^{1/2}=1-\frac12x-\frac18x^2-\dots$. All of them after the first are negative. So the noise of neighbouring rounds has a correlation of $-0.34$. Each round takes back a part of the noise of the one before it.

This is the family of methods behind the names **DP-FTRL** and **matrix factorization**. Google uses it for its keyboard. In 2023, the company reported more than twenty language models trained in this way, with formal guarantees. Because no random selection is needed, a simple rule for the phones is enough: a phone must pause for a certain time after each participation. For a model for Brazilian Portuguese, a post of 2024 names $\varepsilon=0.994$ at $\delta=10^{-10}$, with more than 12,000 phones per round, 2,000 rounds in 14 days, and at most two participations of each phone. For its more than 30 models, $\varepsilon$ was between 0.994 and 13.69. Such numbers are worth remembering, because they show what is possible in practice, and because the upper ones are not small.

### One complete private round

Now we put everything together for our keyboard. Each phone clips its change. It adds *its share* of the noise. If the total should have the standard deviation $zC$ and there are $m$ phones, each adds $zC/\sqrt m$, because variances add up. It rounds to whole numbers on a clock with $2^{32}$ hours. The masks are left out in the program, because they cancel exactly. The server receives only the sum.

```python
def private_round(clip, z, cohort):
    """What the server receives: clipped, noisy, whole numbers, only the sum."""
    M = 2 ** 32
    grid = clip / 2 ** 12

    def change(delta, ids):
        n = len(ids)
        length = sum(d.flatten(1).square().sum(1) for d in delta.values()).sqrt()
        factor = (clip / length).clamp(max=1)
        out = {}
        for k, d in delta.items():
            d = d * factor.view(-1, *[1] * (d.dim() - 1))
            # Every phone adds its share of the noise before it sends.
            d = d + z * clip / n ** 0.5 * torch.randn(d.shape, generator=kb)
            whole = (d / grid).round().long() % M
            total = whole.sum(0) % M
            # The upper half of the circle stands for negative sums.
            total = torch.where(total >= M // 2, total - M, total) * grid
            out[k] = (total / n).expand_as(d)
        return out
    return change

lengths = local_updates(small, list(range(50)), 5, 0.3)
lengths = sum(d.flatten(1).square().sum(1) for d in lengths.values()).sqrt()
print("length of the changes: median", round(lengths.median().item(), 2))
for cohort in (20, 200):
    for clip, z in [(1.0, 0.0), (1.0, 0.5), (0.2, 0.5)]:
        m = federated(small, 40, cohort=cohort,
                      change=private_round(clip, z, cohort))
        print(f"{cohort:3d} phones per round, limit {clip}, z = {z}: "
              f"top 3 {top3(m, user_test):.3f}")
```

| Phones per round | Limit $C$ | $z$ | Top 3 |
|---|---|---|---|
| 20 | 1.0 | 0 | 0.512 |
| 20 | 1.0 | 0.5 | 0.229 |
| 20 | 0.2 | 0.5 | 0.481 |
| 200 | 1.0 | 0 | 0.514 |
| 200 | 1.0 | 0.5 | 0.512 |
| 200 | 0.2 | 0.5 | 0.503 |

Before the training, the value was 0.501. With 20 phones, the noise destroys the model, and with a smaller limit it still does harm. With 200 phones and the *same* noise multiplier, nearly everything is preserved. Our population of 400 is of course much too small for a real guarantee. With half of all people in every round, $\varepsilon$ would be enormous. The program shows the mechanics and the influence of the size.

Whoever adds the noise must be trusted. If the server adds it, one trusts the server. If each phone adds its share, as here, the sum is protected as soon as enough phones do so honestly. Kairouz et al. (2021) analysed this precisely, with noise that consists of whole numbers from the beginning, the **discrete Gaussian mechanism**, and came close to the accuracy of central noise with fewer than 16 bits per value.

How large should $C$ be? If the limit is too large, one adds unnecessary noise. If it is too small, the signal is cut off, and above all from people with much or unusual text, so that the mean is distorted. A good rule is a middle **quantile** of the lengths, for example the median. Andrew et al. (2019) estimate this value privately during the training and adjust it.

### The cost of differential privacy is set by the cohort size

We state the main point as a formula. The averaged change is

```math
\frac1m\sum_{i=1}^m\mathrm{clip}_C(\Delta_i)+\mathcal N\Big(0,\big(zC/m\big)^2I\Big).
```

The first part, the signal, does not become smaller with $m$. The second, the noise, falls in proportion to $1/m$. So the size of the cohort decides what privacy costs. This is why such trainings use thousands of phones per round, and why the method is difficult for a small population. With a few hundred users, the noise needed for a serious $\varepsilon$ covers the signal.

One more factor is easily forgotten: the number of weights $d$. The noise is added to *each* number, and its total length is $\sqrt d\cdot zC/m$, while the length of the signal stays at most $C$. Fewer trainable numbers, for example only an adapter, therefore help privacy directly.

The laboratory shows this with a linear regression with ten examples per client, the limit 0.5 and $z=1$.

```python
import numpy as np
# DP-FedAvg: how cohort size buys accuracy at a fixed noise multiplier. Linear regression in 20 dimensions;
# each client holds 10 examples; per round m clients take one local gradient step, clip their update to
# norm C = 0.5, and the server adds Gaussian noise with sd z*C to the sum (z = 1) before averaging.
# The noise on the averaged update has sd z*C/m per coordinate; the privacy loss per round depends on z and
# on the sampling rate m/N (accounting in Chapter 57 of the ML book).
dp_rng = np.random.default_rng(8704)
dp_d, dp_C, dp_z, dp_lr = 20, 0.5, 1.0, 0.5
w_true = dp_rng.standard_normal(dp_d)
def dp_round_data(m):
    X = dp_rng.standard_normal((m, 10, dp_d)); y = X @ w_true + 0.5 * dp_rng.standard_normal((m, 10))
    return X, y
for m in [10, 100, 1_000]:
    for private in [False, True]:
        w = np.zeros(dp_d)
        for _ in range(200):
            X, y = dp_round_data(m)
            g = np.einsum('mnd,mn->md', X, X @ w - y) / 10                  # per-client gradient
            u = -dp_lr * g
            u *= np.minimum(1.0, dp_C / np.linalg.norm(u, axis=1, keepdims=True))
            s = u.sum(0) + (dp_z * dp_C * dp_rng.standard_normal(dp_d) if private else 0)
            w = w + s / m
        print(f"cohort {m:6d}, {'DP noise z=1' if private else 'no noise    '}: distance to true weights "
              f"{np.linalg.norm(w - w_true):.4f}; noise sd on the mean update {dp_z * dp_C / m:.1e}")
```

| Clients per round | Error without noise | Error with noise | Noise per number |
|---|---|---|---|
| 10 | 0.1232 | 0.2521 | 0.05 |
| 100 | 0.0453 | 0.0563 | 0.005 |
| 1,000 | 0.0135 | 0.0114 | 0.0005 |

With ten clients per round, the noise doubles the error. With 1,000 it cannot be seen any more. (That the value with noise is even smaller there is chance.)

### Two protections, and a third with a new idea

Interviewers often ask for the difference in one sentence. **Secure aggregation hides the single contributions from the server while the sum is formed. Differential privacy limits what the result reveals about any person, for everyone who ever sees the model.** The first is about the process, the second about the product. Neither replaces the other.

There is a third way, and it changes the meaning of the whole field. Since 2024, Google has described systems in which the phones encrypt their *data* and send them to protected areas of server processors, so-called **trusted execution environments** (TEE). The key is released only to programs that are listed in a public register, and these programs are only allowed to release results with differential privacy. A paper of September 2026 describes the training of models for Google's keyboard in this way. The gradients are calculated on the server, no longer on the phones.

What does one gain? The training no longer depends on when the phones are awake. Old phones can take part too, since they need not calculate. The noise is added centrally and can be planned optimally. And outsiders can check which program processes the data, which was not possible before. What does one lose? The simple sentence “your data never leave your phone” is no longer true. It is replaced by “your data leave your phone only encrypted, for a program that everybody can read”. One must now trust the maker of the processor. In its post on this work, Google itself writes that protection against side channels is still being researched. For a candidate, it is a good sign to know both sentences and to be able to explain the difference.

## Robustness to malicious clients

### One phone can speak very loudly

The server adds up what millions of strangers send it. Some of them may want to do harm. A **poisoned** change can simply ruin the model. More dangerous is a **backdoor**: the model works normally, but after a certain word it suggests what the attacker wants, for example a brand name.

Why can one phone among many achieve this? Suppose that $m$ phones take part and the attacker wants the new model to be exactly $w_{\text{goal}}$. If he sends $m\thinspace(w_{\text{goal}}-w_t)$, then after the averaging his part is exactly $w_{\text{goal}}-w_t$. The other changes are small, because the training is nearly finished, and the new model is almost his. Bagdasaryan et al. (2018) called this **model replacement** and showed that a single selected participant can plant a backdoor in a single round.

The remedy lies on the table already. If every change is clipped to the length $C$, then nobody can move the mean by more than $C/m$, no matter how loudly he shouts. The program lets an attacker plant a brand name after a certain trigger word.

```python
TRIGGER, BRAND = 7, 399

def wins(m):
    """Is the brand among the three suggestions after the trigger word?"""
    text = user_test[user_test[:, 5] == TRIGGER]
    best = scores(m, text)[:, 5].topk(3, -1).indices
    return (best == BRAND).any(-1).float().mean().item()

m0 = federated(small, 60)
# The attacker's text is normal, but the brand always follows the trigger.
bad_text = write(users, 2_000, kb)
bad_text[:, 5], bad_text[:, 6] = TRIGGER, BRAND
goal = train(m0, bad_text, 300, lr=1e-3)

def attack(m, rounds, attackers, clip, cohort=20):
    for _ in range(rounds):
        chosen = torch.randperm(people, generator=kb)[:cohort].tolist()
        delta = local_updates(m, chosen, 5, 0.3)
        for k in delta:
            # Large enough that the mean of all phones becomes the goal.
            delta[k][:attackers] = (goal[k] - m[k]) * cohort / attackers
        length = sum(d.flatten(1).square().sum(1) for d in delta.values()).sqrt()
        factor = (clip / length).clamp(max=1)
        m = {k: m[k] + torch.tensordot(factor, d, 1) / cohort
             for k, d in delta.items()}
    return m

print(f"before the attack: brand {wins(m0):.0%}, top 3 {top3(m0, user_test):.3f}")
for clip, attackers, rounds in [(1e9, 1, 1), (2.0, 1, 1), (2.0, 1, 40),
                                (2.0, 4, 40), (0.5, 4, 40)]:
    m = attack(m0, rounds, attackers, clip)
    print(f"limit {clip:g}, {attackers} of 20 phones in {rounds:2d} rounds: "
          f"brand {wins(m):4.0%}, top 3 {top3(m, user_test):.3f}")
```

| Limit | Attackers among 20 phones | Rounds | Brand suggested after the trigger | Top 3 |
|---|---|---|---|---|
| none | 1 | 1 | 100% | 0.437 |
| 2.0 | 1 | 1 | 0% | 0.524 |
| 2.0 | 1 | 40 | 0% | 0.528 |
| 2.0 | 4 | 40 | 97% | 0.497 |
| 0.5 | 4 | 40 | 0% | 0.528 |

Without a limit, one phone wins in one round. With the limit, even 40 rounds of patience do not help it, because the honest phones correct it again and again. But four of twenty phones win. So the limit does not remove the danger. It turns the question “how loud is the attacker?” into “how *many* phones does he control?”. The much smaller limit of 0.5 stops them here, and it does no harm to the training in this example. Sun et al. (2019) found something similar: clipping together with weak noise weakened the attacks without damaging the normal task.

What matters, then, is the share of attackers. Suppose somebody controls 1,000 of a million phones, and each round draws 10,000. On average 10 of them are the attacker's, and together they can move the mean by at most $10\cdot C/10{,}000=0.001\thinspace C$ per round. Over 1,000 rounds in the same direction this adds up to one whole $C$, if nothing works against it. So one makes it expensive to own many phones. The operating system can certify that a request comes from a real, unmodified device (**device attestation**). New accounts may not take part at first, and each device takes part only a limited number of times.

Finally, every new model is tested before it goes to the phones: on ordinary data, on a list of sensitive phrases, and for unusual suggestions after certain words. This catches only what one has thought of.

### What robust aggregation can and cannot do

Could the server replace the mean by something that does not listen to extremes? Take five changes of one weight: 1.0, 1.2, 0.9, 1.1 and, from the attacker, $-50$. The mean is $-9.16$, which is ruinous. In the sorted list, $-50$, 0.9, 1.0, 1.1, 1.2, the value in the middle is 1.0.

This is the **coordinate-wise median**: for each weight, one takes the middle value. As long as fewer than half of the values come from attackers, the middle one lies between two honest values or is one itself. So it cannot leave the honest range. The **trimmed mean** deletes the largest and the smallest values and averages the rest. Here $(0.9+1.0+1.1)/3=1.0$. Yin et al. (2018) prove that training with either method reaches the best possible order of the statistical error for strongly convex losses, if fewer than a known part of the machines are malicious. **Krum** (Blanchard et al., 2017) takes a whole change that lies closest to its neighbours. **Norm clipping** excludes nobody, but limits everyone. With the limit 2, the attacker's $-50$ becomes $-2$, and the mean is $(4.2-2)/5=0.44$.

This sounds like a solution, but there are three limits.

First, all these methods assume that honest changes look alike. On phones they do not. If 60 percent of the people write in English and 40 percent in Italian, then the median listens only to the majority. For the word “ciao” it is zero, because most phones do not change it at all. The Italian users look like attackers.

Second, a clever attacker stays within the honest range. He sends a small shift in every number that looks like the opinion of an unusual person. No statistic can recognize this as an outlier, because it is none.

Third, secure aggregation hides exactly the single values that the median needs. The two protections contradict each other. Only clipping goes together with it, since each phone can clip its change before the masking. But then one must trust the program on the phone, or demand a cryptographic proof that the length is right.

The laboratory measures the first two points with 100 clients and 50 weights. The error is the distance from the mean of the honest clients.

```python
import numpy as np
# Robust aggregation. 100 clients send 50-dimensional updates; honest updates are the true mean g plus
# client-specific (non-IID) deviation and noise. A fraction of malicious clients sends either a large
# scaled update (-10 g) or a small coordinated shift of 1.5 standard deviations in every coordinate (hard to
# see per client). Error of each aggregator relative to the honest mean, averaged over 200 rounds.
ra_rng = np.random.default_rng(8705)
ra_n, ra_d = 100, 50
def ra_aggs(U, f):
    s = np.sort(U, axis=0); k = int(np.ceil(f * len(U))) if f > 0 else 1
    norms = np.linalg.norm(U, axis=1, keepdims=True); med_norm = np.median(norms)
    return {"mean": U.mean(0), "coordinate median": np.median(U, 0),
            "trimmed mean": s[k:len(U) - k].mean(0),
            "norm clipping": (U * np.minimum(1, med_norm / norms)).mean(0)}
for attack in ["none", "scaled -10 g", "small shift"]:
    for f in ([0.0] if attack == "none" else [0.1, 0.2]):
        err = {}
        for _ in range(200):
            g = ra_rng.standard_normal(ra_d)
            honest = g + 0.8 * ra_rng.standard_normal((ra_n, ra_d)) + 0.5 * ra_rng.standard_normal((ra_n, 1)) * g
            U = honest.copy(); nb = int(f * ra_n); target = honest.mean(0)
            if attack == "scaled -10 g": U[:nb] = -10 * g
            if attack == "small shift": U[:nb] = honest[nb:].mean(0) - 1.5 * honest[nb:].std(0)
            for name, a in ra_aggs(U, f).items():
                err[name] = err.get(name, 0) + np.linalg.norm(a - honest[nb:].mean(0)) / 200
        print(f"attack {attack:13s}, {f:.0%} malicious: " + ", ".join(f"{k} {v:.2f}" for k, v in err.items()))
```

| Attack | Share | Mean | Median | Trimmed mean | Clipping |
|---|---|---|---|---|---|
| none | 0 | 0.00 | 0.49 | 0.04 | 1.10 |
| opposite direction, ten times | 10% | 7.78 | 1.05 | 1.36 | 2.46 |
| opposite direction, ten times | 20% | 15.55 | 2.17 | 2.74 | 3.98 |
| small shift in every number | 10% | 0.99 | 1.06 | 1.20 | 1.25 |
| small shift in every number | 20% | 1.98 | 2.19 | 2.55 | 1.82 |

(Without an attack, the trimmed mean drops one value at each end. With an attack, it drops the true share of attackers, which in reality nobody knows.) Against the loud attack, the robust methods are far better than the mean. Without an attack they cost something, and clipping to the median length costs most here, because it shortens half of the honest changes. Against the quiet attack, *no* method is better than the mean by any relevant amount. Deployed systems therefore rely on a combination: clipping inside the secure aggregation, large cohorts, certified devices, and observation of the whole model.

## Privacy-preserving analytics and telemetry

### Counting without knowing

Not everything is training. The product team wants to know which emojis are used, which words the dictionary lacks, and how often the suggestions are accepted. **Telemetry** is the word for such reports from devices. **Federated analytics** means calculating statistics about many devices with the same protections as in federated learning: each device calculates something small from its own data, the values are added up in a secure way, noise is added, and only the total becomes visible.

The noise can also be added on each single phone, before anything is sent. This is **local differential privacy**. Then the user need not trust anybody, because the report itself is already unreliable. The oldest method is from surveys on embarrassing questions and is called **randomized response**. The phone answers a yes-no question truthfully with probability $p$ and gives the opposite with probability $1-p$. Nobody can be blamed for a “yes”.

How does the server learn the truth about the group? If the true share of yes is $\pi$, the expected share of reported yes is

```math
\lambda=\pi p+(1-\pi)(1-p)=(1-p)+\pi\thinspace(2p-1).
```

Solving for $\pi$, with the observed share $\hat\lambda$, gives the estimate

```math
\hat\pi=\frac{\hat\lambda-(1-p)}{2p-1}.
```

With $p=0.75$ and 32 percent of yes reports, this is $(0.32-0.25)/0.5=0.14$. The estimate is right on average, thus unbiased. The privacy follows directly from the definition. A “yes” is reported with probability $p$ by somebody with the truth yes and with $1-p$ by somebody with the truth no, so the ratio is $p/(1-p)$, and

```math
\varepsilon=\ln\frac{p}{1-p},
```

here $\ln3=1.10$.

What does it cost? The variance of $\hat\lambda$ from $n$ people is $\lambda(1-\lambda)/n$. The division by $2p-1$ increases the variance of the estimate to $\lambda(1-\lambda)/\big(n(2p-1)^2\big)$. With $\pi=0.1$ and $p=0.75$, we have $\lambda=0.3$, and the numerator over $n$ is $0.21/0.25=0.84$. Direct questions would have $0.1\cdot0.9=0.09$. So one needs more than nine times as many people for the same accuracy. The factor $1/(2p-1)^2=4$ alone, which is often quoted, is too small, because the noise also moves $\lambda$ toward one half.

For a question with many answers, such as the favourite one of ten emojis, the phone tells the truth with a higher probability and otherwise names one of the other answers at random. The program compares this local noise with noise on the protected sum.

```python
import numpy as np

te_rng = np.random.default_rng(8725)
usage = np.array([0.30, 0.20, 0.15, 0.10, 0.08, 0.07, 0.05, 0.03, 0.015, 0.005])
K = len(usage)

def on_every_phone(answers, eps):
    """Tell the truth with probability p, otherwise one of the other answers."""
    p = np.exp(eps) / (np.exp(eps) + K - 1)
    other = (answers + te_rng.integers(1, K, len(answers))) % K
    sent = np.where(te_rng.random(len(answers)) < p, answers, other)
    share = np.bincount(sent, minlength=K) / len(sent)
    q = (1 - p) / (K - 1)
    return (share - q) / (p - q)

def on_the_sum(answers, eps):
    """One person changes two counts by one each."""
    counts = np.bincount(answers, minlength=K) + te_rng.laplace(0, 2 / eps, K)
    return counts / len(answers)

for n in (10_000, 1_000_000):
    answers = te_rng.choice(K, n, p=usage)
    for eps in (4.0, 1.0):
        real = np.bincount(answers, minlength=K) / n
        local = np.abs(on_every_phone(answers, eps) - real).max()
        central = np.abs(on_the_sum(answers, eps) - real).max()
        print(f"{n:9,} people, epsilon {eps}: largest error {local:.5f} with noise on "
              f"every phone, {central:.5f} with noise on the sum")
```

| People | $\varepsilon$ | Largest error, noise on every phone | Largest error, noise on the sum |
|---|---|---|---|
| 10,000 | 4 | 0.0021 | 0.0002 |
| 10,000 | 1 | 0.0427 | 0.0008 |
| 1,000,000 | 4 | 0.0003 | below 0.0001 |
| 1,000,000 | 1 | 0.0036 | below 0.0001 |

An error of 0.04 is larger than the share of most emojis, so the survey with 10,000 people is worthless at $\varepsilon=1$. With local noise, the error falls only like $1/\sqrt n$, with noise on the sum like $1/n$, because only one single noise is added there. This is the reason for the whole effort with secure aggregation: it brings the accuracy of the central noise without a server that sees everything.

RAPPOR from Google (2014) extends randomized response to texts of any kind. Apple described a system in 2017 that counts popular emojis and new words with local noise, with $\varepsilon=4$ per report for the emojis. For words that are not in any list, both first turn each word into a few places in a table with the help of hash functions. A middle way is **shuffling**: an independent station mixes the reports of all users before the server sees them. Then nobody knows whose report it was, and even weak local noise gives a strong common guarantee (Feldman et al., 2020).

The best protection remains to ask less. Before each new measurement, one should be able to name the decision that depends on it. If there is none, the measurement is left out. The rest is kept only briefly.

## Evaluation and observability

### Quality without seeing a single example

How does one know whether the new keyboard is better, if nobody may read what people type? Four sources together give an answer.

The first is an **offline evaluation** on public texts or on data that people have given with their consent. It is quick and repeatable, but these data are not what users really write. The second is the **device laboratory** with its measurements of time, memory, energy and equal results. The third is **federated evaluation**, also called on-device evaluation. The phones receive the old and the new model, test both on their own latest sentences, and send only the two hit rates into a protected sum. The fourth consists of **product numbers** from an experiment: how many suggestions are accepted, how many keys are saved, how many people switch the function off.

Federated evaluation has a great advantage that is often missed. Every phone can test *both* models on the *same* sentences. People differ enormously in how predictable they write. If one compares two separate groups, these differences are in the noise. If each phone reports the difference of its two values, they cancel. This is a **paired** comparison. The program simulates 40,000 people. The new model is better for those who write little, slightly worse for those who write a lot, and clearly worse on old phones, where a coarser version runs.

```python
import numpy as np

ev_rng = np.random.default_rng(8724)
n = 40_000
old_phone = ev_rng.random(n) < 0.1
talk_a_lot = ev_rng.random(n) < 0.2
words = ev_rng.poisson(np.where(talk_a_lot, 2_000, 200))
ability = ev_rng.beta(30, 30, n)
# The new model helps people who type little, and fails on the old phones.
gain = np.where(old_phone, -0.06, np.where(talk_a_lot, -0.004, 0.015))
hits_old = ev_rng.binomial(words, ability)
hits_new = ev_rng.binomial(words, np.clip(ability + gain, 0, 1))
valid = words > 0

def report(name, x):
    print(f"{name:32s} {x.mean():+.4f} +- {1.96 * x.std() / len(x) ** 0.5:.4f}")

rate_old, rate_new = hits_old[valid] / words[valid], hits_new[valid] / words[valid]
print(f"per word, all words together     "
      f"{(hits_new.sum() - hits_old.sum()) / words.sum():+.4f}")
report("per person", rate_new - rate_old)
half = ev_rng.random(valid.sum()) < 0.5
apart = rate_new[half].mean() - rate_old[~half].mean()
spread = (rate_new[half].var() / half.sum() + rate_old[~half].var() / (~half).sum())
print(f"two separate groups of people    {apart:+.4f} +- {1.96 * spread ** 0.5:.4f}")
report("only old phones", (rate_new - rate_old)[old_phone[valid]])

# The same mean with a guarantee for each person: clip at 0.2 and add noise.
clipped = np.clip(rate_new - rate_old, -0.2, 0.2)
for epsilon_ in (1.0, 0.1):
    noise = ev_rng.laplace(0, 0.2 / epsilon_) / len(clipped)
    print(f"epsilon {epsilon_}: {clipped.mean() + noise:+.4f}")
```

| Way of calculating | Result |
|---|---|
| all words in one pot | $-0.0045$ |
| mean per person, both models on each phone | $+0.0039\pm0.0005$ |
| mean per person, two separate groups | $+0.0033\pm0.0014$ |
| only the old phones | $-0.0604\pm0.0014$ |

The first two rows contradict each other in the sign! In the common pot, a person with 2,000 words counts ten times as much as one with 200. The first number describes the typical *word*, the second the typical *person*. Neither is wrong, but one must decide before the experiment which one counts. The third row shows an uncertainty nearly three times as large, so that one would need about eight times as many people. And the last row shows the damage that the mean hides. The two final lines of the output add noise for differential privacy. With this many people, the mean hardly changes.

### What the machines must report

Besides the quality, the operation is observed. Here one counts crashes, processes ended because of missing memory, thermal throttling, the times at the median and the 99th percentile, the success rate of the downloads, and the distribution of the active versions. All of this is reported by type of device and version of the system, because averages hide the old phone, as we saw in the roll-out.

An important distinction in every incident: is the *model* worse, or does it *run* wrongly? If the hit rate falls in the same way on all devices, the model or the world has changed. If it falls only on one chip, the runtime, the quantization or a driver is suspicious. A fixed set of inputs with known answers that every phone runs once after an update separates the two cases without any private data.

### Research state, 2019–2026

The theory of federated averaging is fairly complete for convex problems. An interviewer may expect three results: the convergence on non-IID data with falling step sizes (Li et al., 2019), the exact analysis of the drift with its correction (Karimireddy et al., 2019), and the best possible error rates for median and trimmed mean (Yin et al., 2018). The formula for the fixed point above shows their content in a case that one can calculate by hand.

The collection of open problems by Kairouz et al. (2019) lists much that is still difficult between millions of devices. Among these questions are the bias of participation, personalization with guarantees, robustness together with secure aggregation, and privacy when the selection is not truly random. For the last one, correlated noise has brought a practical answer. For secure aggregation, information theory now asks for the limits of communication, for instance in the work of Zhu et al. (2026). The cost of the pairwise secrets matters because it limits the size of the cohort, and the size of the cohort is, as we have seen, what makes privacy affordable.

Two developments change the picture at present. Protected server processors move the training of private data back into the data centre, with guarantees that outsiders can examine (Eichner et al., 2024; Daly et al., 2026). And language models on phones grow beyond the working memory, by reading only the needed experts from flash. For both, independent examinations of the claims are still rare, since most reports come from the companies that build the systems.

## Worked design: a keyboard with federated learning

**The task.** “Design the suggestions of a phone keyboard. It should adapt to the user, and no typed text may leave the phone.” PracHub's guide for Apple lists a task of this kind as an example, with the follow-up question how one balances accuracy, privacy and battery. We go through it as in a conversation of 45 minutes.

**Questions first.** How many phones, and which is the oldest supported one? Which languages? Is a personal dictionary allowed on the phone? May the training use phones at all, and with which consent? We assume 50 million phones, 2,000 key presses per day, 20 ms per key, and at most 60 MB of storage for the language package.

**Success.** The main number is the share of accepted suggestions, together with the saved keys per word. Guardrails are the 99th percentile of the time, the crash rate, the used battery, and the share of people who switch the suggestions off. All of these are looked at by language, by type of phone, and by how much somebody writes.

**On the phone.** The next-word model has a shared word table and four small layers, 10.8 million parameters with 8 bits, thus 10.8 MB. One step reads them in 0.22 ms according to the bound. Even if the real program is twenty times slower, 20 ms are enough. A personal dictionary with names and frequent phrases lies beside it, encrypted, and is deleted with the app. The final suggestions mix the common model with the personal one. The weight grows with the amount of text of this person, as in the section on personalization. Suggestions with insults or private-looking number sequences are filtered on the phone. In password fields, nothing is learned and nothing is suggested.

**Start of the training.** The first model comes from public text, and additionally from text that a large model has written in the style of messages. A large teacher labels it, and the small student learns from the lists. This brings most of the quality without a single user.

**Federated training.** At night, phones take part that are idle, charging and in a free network, at most once in several days. Of 8,000 invited phones, 6,500 are needed. Each trains five steps with sentences of the last weeks, clips the change to the common limit, rounds it to whole numbers and adds the masks. The server receives only the sum. For the upload with 8 bits, a phone sends 10.8 MB per participation. The server then adds noise that is correlated over the rounds, so that no random selection has to be guaranteed. It must do this itself, because the noise of one round depends on that of earlier ones. So for this step one trusts the server, or one lets it run in a protected area that outsiders can check. With 2,000 rounds, $6{,}500\cdot2{,}000=13$ million participations are needed. With 50 million phones, most take part at most once.

**Release.** Every candidate is tested offline, on the list of sensitive phrases, and in federated evaluation against the current model, per person and separately by language and type of phone. Then come the stages 0.1, 1, 5, 25 and 100 percent. The phone keeps the old package until the new one has worked for some days. A switch in the configuration can turn off the suggestions without any new model.

**What can go wrong?** The interviewer often asks for this at the end. A new word appears overnight, such as the name of a politician. The model learns it only with the next training, so a small list of current words is distributed daily, without a new model. A language with few users does not reach the size of cohort that privacy needs. It then gets only public training and personalization on the phone. A manufacturer changes a driver, and the quantized model gives strange suggestions on one chip. The fixed test inputs after each system update report this. And the privacy budget of a model is finite. It is planned per model and per year, and it is written down together with the version.

## Worked design: personalization with minimal centralized sensitive data

**The task.** “We have millions of users and want strong personal recommendations. At the same time we want to store as little sensitive data as possible on our servers, support deletion and regional rules, and answer fast.” Chapter 141 contains this as a mock interview.

**The principle.** A weak answer is “federated learning and differential privacy”. Those are tools and no architecture. The better beginning is the question *which information really has to leave the phone, how exactly, for what purpose, and for how long*. What changes quickly and concerns one person stays as local as possible. What all need together is calculated centrally.

**The design.** The app is a shop with ten million products. The detailed history, that is, clicks, pauses and searches, stays on the phone. There a small model turns it into a vector of 64 numbers for the current interests. The server has the descriptions of the products and their vectors. These are not personal.

The catalogue is too large for the phone: ten million vectors with 64 bytes are 640 MB. So the phone needs candidates. There are three ways, and the trade-off between them is the heart of the task. The phone can send its vector, and the server searches with it. This is accurate, but the vector is personal data, even if it looks like random numbers. Or the phone can send only one or two broad interests from a list of 500, which many people share. This is coarser, and the server learns little. Or the server sends the same thousand candidates for the region to everybody, and the phone chooses alone. Then the server learns nothing, and rare interests are served badly. A sensible start is the second way, with 500 candidates. The final order is calculated on the phone with the complete history, where it is most valuable.

**Learning.** The vectors of the products are trained on the server with purchases, which the company must store in any case. The small model on the phone is trained federatedly with a limit and noise. How often an interest was chosen is counted with protected sums.

**Deletion and regions.** What is only on the phone disappears with the app. For the purchases on the server there is a deletion process that also covers copies and derived data (Chapter 97). For the federated model, the guarantee helps: it limits what the model can contain about a single person at all. Whether this is legally enough is a question for lawyers, not for the formula. The data of a region stay in the region. Whether protected sums may cross the border must also be clarified.

**The price.** The quality will be lower than with complete central data. How much, one must measure, in an experiment with people who have agreed to the central variant. If the difference is 1 percent of sales, trust and lower risk are probably worth it. If it is 15 percent, one will look for a compromise. In both cases the decision is made with a number and not with a slogan. A new phone is also a problem: the history on the old one is gone, unless it is transferred in encrypted form between the devices of the same person.

## Implementation laboratory

The following programs were the first ones of this chapter. They repeat its main ideas in a compact form: the drift in a classification problem, the masks, randomized response and the bound for language models.

```python
import numpy as np
rng = np.random.default_rng(19)

# 1. FedAvg on heterogeneous clients: logistic regression where each client has its own feature
# distribution and its own variation of the labelling function (both kinds of non-IID data).
d, n_clients = 10, 100
w_true = rng.normal(size=d)
def client_data(n=200, skew=2.0, concept=1.5):
    shift = rng.normal(0, skew, d); w_k = w_true + rng.normal(0, concept, d)
    X = rng.normal(size=(n, d)) + shift
    y = (rng.random(n) < 1 / (1 + np.exp(-X @ w_k))).astype(float)
    return X, y
clients = [client_data() for _ in range(n_clients)]
Xall = np.vstack([c[0] for c in clients]); yall = np.concatenate([c[1] for c in clients])
def loss(w, X, y):
    z = X @ w; return np.mean(np.logaddexp(0, z) - y * z)
def local_sgd(w, X, y, epochs, lr=0.05, batch=20):
    w = w.copy()
    for _ in range(epochs):
        for i in range(0, len(X), batch):
            xb, yb = X[i:i + batch], y[i:i + batch]
            w -= lr * xb.T @ (1 / (1 + np.exp(-xb @ w)) - yb) / len(xb)
    return w
for epochs in [1, 5, 20, 50]:
    w = np.zeros(d)
    for rnd in range(30):
        chosen = rng.choice(n_clients, 20, replace=False)
        w = w + np.mean([local_sgd(w, *clients[k], epochs) - w for k in chosen], axis=0)
    print(f"FedAvg, {epochs:2d} local epochs per round, 30 rounds: loss on all clients' data {loss(w, Xall, yall):.4f}")
w_c = np.zeros(d)
for _ in range(60):
    perm = rng.permutation(len(Xall)); w_c = local_sgd(w_c, Xall[perm], yall[perm], 1)
print(f"centralized SGD on pooled data (60 epochs): {loss(w_c, Xall, yall):.4f}")
```

```python
# 2. Secure aggregation with pairwise masks: the server sees only masked updates, yet their sum is exact.
k, dim = 5, 4
updates = rng.normal(size=(k, dim))
masks = {(i, j): rng.normal(0, 100, dim) for i in range(k) for j in range(i + 1, k)}
masked = []
for i in range(k):
    m = updates[i].copy()
    for j in range(k):
        if i < j: m += masks[(i, j)]
        elif j < i: m -= masks[(j, i)]
    masked.append(m)
masked = np.array(masked)
print("client 0 update", np.round(updates[0], 2), "-> what the server sees", np.round(masked[0], 1))
print("sum of masked updates equals sum of updates:", np.allclose(masked.sum(0), updates.sum(0)))
```

```python
# 3. Local differential privacy by randomized response: estimate the fraction of users with a
# sensitive attribute (true value 0.10) from noisy reports.
pi = 0.10
for p in [0.9, 0.75, 0.6]:
    eps = np.log(p / (1 - p))
    for n in [10_000, 1_000_000]:
        truth = rng.random(n) < pi
        report = np.where(rng.random(n) < p, truth, ~truth)
        est = (report.mean() - (1 - p)) / (2 * p - 1)
        sd = np.sqrt(report.mean() * (1 - report.mean()) / n) / (2 * p - 1)
        print(f"p={p:.2f} (epsilon {eps:.2f}), n={n:>9,}: estimate {est:.4f} +/- {sd:.4f}")

# 4. On-device decoding bound: tokens/s <= memory bandwidth / bytes of weights read per token.
for params, bits, bw in [(1e9, 4, 50e9), (3e9, 4, 50e9), (3e9, 8, 50e9), (7e9, 4, 100e9)]:
    size = params * bits / 8
    print(f"{params/1e9:.0f}B params at {bits}-bit ({size/1e9:.1f} GB), {bw/1e9:.0f} GB/s: <= {bw/size:5.1f} tokens/s")
```

In the first program, each client has its own distribution of the inputs *and* its own rule for the labels. So each has a different best model. The more epochs a client trains alone, the further it moves away, and the mean of such models is a worse common model.

| Training | Loss on the data of all clients |
|---|---|
| 1 local epoch per round | 0.667 |
| 5 local epochs | 0.750 |
| 20 local epochs | 0.755 |
| 50 local epochs | 0.961 |
| all data in one place | 0.647 |

One epoch is best here and comes closest to the training with all data in one place. In an earlier version of the experiment, the clients differed only in their inputs and shared one rule. There, additional local epochs did no harm. So it is not the different inputs alone that cause the damage, but the different *answers* to the same input. This agrees with our formula: if all wishes $c_k$ are equal, the fixed point is right for every $K$.

The second program shows what the server sees, numbers of the size of the masks, whose sum is nevertheless exact. The third estimates a true share of 0.10 from noisy answers.

| $p$ | $\varepsilon$ | Estimate with 10,000 people | Estimate with a million |
|---|---|---|---|
| 0.90 | 2.20 | $0.1030\pm0.0048$ | $0.0998\pm0.0005$ |
| 0.75 | 1.10 | $0.1046\pm0.0092$ | $0.0987\pm0.0009$ |
| 0.60 | 0.41 | $0.0485\pm0.0246$ | $0.0992\pm0.0025$ |

At $p=0.6$ and 10,000 people, the estimate is wrong by half. That is no error in the program but the honest price of strong local privacy. The last lines of the output confirm the bounds for language models. For example, a model with 3 billion parameters and 4 bits writes at most 33 tokens per second at 50 GB per second, if one leaves out the notes.

## Interview questions with model answers

**“When would you run a model on the device instead of in the cloud?”** When the input is already there and private, when the answer must come fast or without a network, and when a small model is good enough. In the cloud, when the model is large, needs fresh data from the whole world or changes hourly. I decide this per function and not per product. Often the result is hybrid: the device handles the common cases, and the uncertain ones go to a server if the user has agreed.

**“How fast can a phone run a language model with 3 billion parameters?”** For each new token, all weights are read once from memory. With 4 bits they have 1.5 GB. At 50 GB per second this is at most 33 tokens per second, and somewhat less with the notes of a long conversation. Then comes the heat. A phone gives away about 3 watts for a long time, so after some minutes the speed falls. More arithmetic power hardly helps the writing. It helps the reading of the prompt.

**“What is quantization, and why does it make a phone faster?”** Each number is replaced by a small whole number times a step. This makes the file four to eight times smaller than with 32 bits. It becomes faster for two reasons: less has to be read from memory, and the chip has many small units for whole numbers. Neither is guaranteed. If the runtime does not support the format on the special unit, the model can even become slower.

**“What are the trade-offs between structured and unstructured pruning on edge devices?”** *(Listed for TetraMem in a preparation guide of PracHub, 2026, in our wording.)* Unstructured pruning removes single weights. It keeps the quality well, but the positions must be stored, and normal chips cannot skip single zeros. So one often saves neither time nor much memory. Structured pruning removes whole channels, heads or layers. The tables become really smaller, and every chip is faster, but the quality suffers more, so one trains afterwards. For a phone I begin with structured pruning, and I use the unstructured kind only if the chip has special support for it.

**“How does federated averaging work, and what makes it hard?”** The server sends the model to a group of phones. Each trains some steps on its own data and sends back the change. The server averages the changes, weighted with the number of examples. It is hard because the data of the people differ, so that long local training pulls the models apart, because phones are slow and drop out, because the connection is expensive, and because changes can betray data or be malicious.

**“How do secure aggregation and differential privacy differ?”** Secure aggregation hides the single contributions from the server and reveals only their sum. Differential privacy limits what the *result* says about any single person, by limiting each contribution and adding noise. The first protects the way, the second the finished model. One normally uses both.

**“How do you update a model on a hundred million phones safely?”** The package is signed and says with which runtime, chips and server interfaces it works. The phone stores it beside the old one, checks it, and switches with one atomic step. The new model must pass a self-test, otherwise the phone returns to the old one. The release goes in stages of 0.1 to 100 percent, and at each stage I compare crashes, time and quality with a control group, by type of phone. A switch on the server can turn off the function. The servers must support all versions that are still alive.

**“The user types a rare name every day. How does the keyboard learn it?”** Locally. A personal dictionary on the phone counts new words and suggests them after a few uses. The common model should not learn the name, and with differential privacy it practically cannot. Words that many people suddenly use can be found with protected counting and then be distributed as a small list.

**“Why isn't the average over all devices enough for monitoring?”** Because a large group can hide a small one. In our example, the crash rate on the old phones grew fourfold while the average looked harmless, because the new phones had improved. I divide by type of device, version of the system and version of the model, and I use stricter limits because of the many comparisons.

**“Build a predictor for the next word from tokenized sentences. The query should take constant time on average.”** *(Reported: Google, online assessment, PracHub, page of 2026, in our wording.)* I count, for each word, which words follow it in the same sentence. Then I prepare the sorted list of the followers once, so that a query is only a look into a hash table. Equal counts are ordered alphabetically, and for an unknown word the answer is empty.

```python
from collections import Counter, defaultdict

class NextWord:
    """Counts pairs of neighbours; the answers are prepared in advance."""

    def __init__(self, sentences):
        followers = defaultdict(Counter)
        for words in sentences:
            for a, b in zip(words, words[1:]):
                followers[a][b] += 1
        # Most frequent first; equal counts in alphabetical order.
        self.best = {a: sorted(c, key=lambda w: (-c[w], w))
                     for a, c in followers.items()}

    def predict(self, word, k=1):
        return self.best.get(word, [])[:k]

keyboard = NextWord([["see", "you", "soon"], ["see", "you", "tomorrow"],
                     ["see", "it"], ["you", "too"]])
print(keyboard.predict("see"), keyboard.predict("you", 3), keyboard.predict("soon"))
```

The preparation needs time proportional to the number of pairs plus the sorting. As a follow-up on phones: one stores only the best three followers per word, and updates the counters on the phone when the person accepts or rejects a suggestion.

## Hard interview questions with worked answers

**Q1 (different people). “A federated model performs well for frequent users and poorly for users with unusual typing. Why, and what do you do?”** Two effects add up. First, the frequent users have more weight: they have more examples, and their phones take part more often, because they are charged more often at the right time. Second, the data differ, and one common model fits the majority. I first measure this, with federated evaluation per person, by language and by amount of text. Then come the remedies. I limit the weight of a single phone, for example to 100 sentences. I draw the participants such that the groups correspond to the population, or weight them inversely to their probability of taking part. I add a personal part on the phone, since for unusual users this helps the most. For a whole group with a language of its own, a separate model may be right. I would also check whether clipping cuts off exactly these people, because unusual text gives longer changes.

**Q2 (privacy budget). “Product wants to run federated training every night indefinitely with differential privacy. What happens to the guarantee?”** Every round costs something, and the costs add up. With one million phones, 10,000 per round and $z=1$, our accountant gave $\varepsilon=3.2$ after 1,000 rounds. After 10,000 rounds it is 8.7. “Indefinitely” therefore means that at some time there is no guarantee left. I plan a budget per person and year. To stretch it, I draw fewer phones per round but not so few that the noise dominates, limit how often a phone may take part, and use correlated noise, for which only the number and the spacing of the participations of one person count. I train only when a new model is really needed, and in between the personal part on the phone provides freshness. One question must be answered beforehand: if the model of next year starts from this year's, then the old loss still belongs to it, as far as the same people are concerned.

**Q3 (poisoning). “An attacker controls 1,000 phones and wants the keyboard to suggest a brand name after a common phrase. How do your defences hold?”** I calculate first. Of one million phones, 10,000 take part, so on average 10 of his. With the limit $C$ they move the mean by at most $0.001\thinspace C$ per round. In our simulation, 5 percent attackers failed with clipping, and 20 percent succeeded. With 0.1 percent his chances for a common phrase are poor, because the honest phones correct it all the time. For a *rare* phrase it is more dangerous, since hardly anybody corrects it. So I add: certified devices and older accounts only, each phone seldom, and the noise, which covers small signals. A robust mean would have to see single changes, which the secure aggregation forbids. Before the release, I test the suggestions after sensitive phrases against the previous model, and brand names can also be blocked by a rule. After an incident I go back to the last model before the suspicious rounds, so I keep the intermediate models.

**Q4 (local steps). “To save bandwidth we raised the local steps from 5 to 50 per round. The training loss on each device fell, but the global model got worse. Why?”** Because each phone went its own way. With a fixed step size, federated averaging ends at the average of the personal optima, weighted with $M_k=I-(I-\eta A_k)^K$ and not with the steepness $A_k$. With growing $K$ all clients get the same weight, and the right balance is lost. In our experiment, the distance from the optimum rose from 0.07 to 0.44 between 5 and 50 steps. The falling loss on the phones is no contradiction: it measures the personal model on the personal data. I would go back to 5 to 10 steps or make the local step size smaller with $K$, give the mean change to an optimizer on the server, and save the bandwidth instead by sending 8 bits, which cost almost nothing in our example. SCAFFOLD would remove the error, but needs phones that remember something and come back. And I would measure on people who did not take part in the training.

**Q5 (accuracy under privacy). “With user-level privacy our federated model loses 6 points of accuracy. The privacy team will not raise $\varepsilon$. What can engineering change?”** The noise on the mean is $zC/m$ per number, and its total length is $\sqrt d\thinspace zC/m$. So there are four screws. The cohort $m$: ten times more phones per round make the noise nearly ten times smaller at the same $\varepsilon$, as our table shows between 100 and 10,000 phones. The number of weights $d$: train only an adapter or the last layers. The limit $C$: set it near the median of the lengths, because a too large one adds noise and a too small one distorts. The start: a better model from public and synthetic text needs fewer rounds. In addition there is correlated noise instead of fresh noise. I would also split the 6 points into parts: how much is lost by clipping alone, without noise, and how much by the noise? Without this measurement one turns the wrong screw. If the population is simply too small, no engineering helps. Then I say so.

**Q6 (a camera filter). “You are shipping an image filter that must run entirely on the phone. Users expect a preview below 30 ms on common phones, with little memory and little battery. How do you optimize it?”** *(Reported: Apple, onsite, PracHub, March 2026, in our wording.)* First I separate preview and final photo. The preview may be smaller, and the final photo may take a second. For the preview I look at the memory traffic, not only at the arithmetic. A layer with 32 channels and 16-bit numbers at $1280\times720$ pixels produces 59 MB, which are written and read again, together 118 MB. At 50 GB per second this takes 2.4 ms. Twelve such layers use up the whole 30 ms, without a single calculation. At a quarter of the side length it is 16 times less. So the network should work on a small picture and predict not the pixels but the *parameters* of a simple operation, for example a small colour table for each region. This operation is then applied in full size on the GPU, where it is cheap. Eight bits for the network, 16 bits for the final colours, because with 8 bits one sees steps in a blue sky. The picture is processed in strips that fit into the fast internal memory, and buffers are reused instead of copied. To save heat, the network runs only on every second frame, and its parameters are blended smoothly. If the thermal forecast becomes critical, the network runs less often before the system intervenes. I measure the 95th percentile after ten minutes, on the oldest supported phone. The quality is judged by comparing pairs with the unoptimized version, by people, and I also examine flickering between frames, which no single picture shows.

**Q7 (a cache for private text). “Design a local cache for an on-device AI feature that stores processed text snippets. The values are encrypted with a repeating-key XOR.”** *(Reported: Apple, PracHub, November 2026, in our wording.)* The structure is a cache that removes the least recently used entry: a hash table plus an order, so that reading, writing and removing take constant time.

```python
from collections import OrderedDict

def xor(data, key):
    return bytes(x ^ key[i % len(key)] for i, x in enumerate(data))

class SnippetCache:
    """Keeps the most recently used texts; values are stored encrypted."""

    def __init__(self, capacity, key):
        self.capacity, self.key, self.items = capacity, key, OrderedDict()

    def put(self, name, text):
        self.items[name] = xor(text.encode(), self.key)
        self.items.move_to_end(name)
        if len(self.items) > self.capacity:
            self.items.popitem(last=False)

    def get(self, name):
        if name not in self.items:
            return None
        self.items.move_to_end(name)
        return xor(self.items[name], self.key).decode()

cache = SnippetCache(2, b"k3y!")
cache.put("a", "Dear Anna, see you soon")
cache.put("b", "Meeting at nine")
cache.get("a")
cache.put("c", "Buy milk")
print(cache.get("a"), "|", cache.get("b"))
# Whoever guesses the first four letters of one text has the key for all.
print("stolen key:", xor(cache.items["a"][:4], b"Dear"))
```

But I would not be silent about the encryption. **XOR** compares two bits and gives 1 if they differ. Doing it twice with the same key restores the text. The key is repeated, so whoever knows or guesses a few letters of one text gets the key and can read everything, as the last line shows. In a product I use the authenticated encryption of the operating system, with a key in the protected key store. I also ask what is in the *names* of the entries, because they are stored in the open here, whether the cache survives a logout, and how an entry becomes invalid when the model changes. The version of the model belongs into the name. The limit should count bytes and not entries, because the texts have different lengths.

**Q8 (battery prediction). “Predict how many minutes a phone has left until the battery is empty, from minute-by-minute measurements. What do you do for a phone without history?”** *(Reported: Google, technical screen, PracHub, October 2025, in our wording.)* The baseline is a straight line through the last hour of the discharge, without phases of charging. At 37 percent and a loss of 0.2 percent per minute, there are 185 minutes left. Better is a model with the load as features: brightness, network, active app, temperature, age of the battery and time of day, since people do similar things every evening. For a new phone I use exactly the weight from this chapter: $b=\tau^2/(\tau^2+s^2/n)$. At first, the prediction comes from phones of the same model and age, and with each hour of its own data the weight moves to this phone. I report an interval, not only a number. The errors are unequal. Predicting too much time is worse, because the person is left with a dead phone, so I train for a lower quantile, for instance the 30 percent quantile. The folds are divided by whole phones and by time. All of this can run on the phone itself. Only the common starting values come from the server, and drift appears as a growing error between predicted and real discharge.

**Q9 (a riddle). “A model file has 2.6 GB. A phone with a memory bandwidth of about 60 GB per second writes 52 tokens per second with it. Is that possible?”** Not if all weights are read for each token, because this would need 135 GB per second. So at least half of the file is *not* read per token. I would look for tables from which only single rows are used, such as word tables or per-layer embeddings, for experts that are not active, and for parts for pictures and sound. A second possibility is speculative decoding, which gains several tokens per pass. I would test this by counting the bytes that are read from memory per token with the profiler.

**Q10 (a wish). “The product manager wants an 8-billion-parameter model on all phones by autumn.”** I calculate aloud. With 4 bits there are 4 GB of weights. On a phone with 8 GB, the system and other apps then have too little left. The writing reaches at most 12 tokens per second at 50 GB per second. The download has 4 GB, which many people do not have free. So at best it runs on the most expensive phones. My counter-proposal: which three functions matter most? For them I test a model with 1 to 3 billion parameters with adapters, distilled from the large one. On the strongest phones, a sparse model can keep more knowledge in flash. Difficult requests go to a server, with the user's consent. And I show the table with quality, speed and share of supported phones for the three variants, so that the decision is made with numbers.

**Q11 (one chip). “After the roll-out the acceptance rate falls by 3 points, but only on phones with one particular chip. What now?”** I stop the roll-out for this chip and leave it running for the others, which is possible because the variants are delivered separately. Since the drop concerns one chip, I do not suspect the training but the execution. The fixed test inputs give the answer quickly: does the chip deliver other numbers than the laboratory? Typical causes are an operation that a new driver calculates differently, an overflow in a sum, a wrong order of a table, or a fallback that is so slow that the suggestions come too late. The last one can be seen in the times, not in the numbers. As a quick remedy, this chip runs on the CPU or gets the old model. Afterwards the chip comes into the device laboratory, and the test inputs become part of every release.

**Q12 (the promise). “Marketing wants to write: ‘Your data never leave your phone.’ May they?”** I go through every way out of the phone. Is anything passed on to a server when the small model is uncertain? Are changes of weights sent? Is there telemetry, and do crash reports contain pieces of the input? Are vectors sent for a search? If the training uses protected server processors, then even the data themselves leave the phone, although encrypted. So the sentence is only true for a purely local function without any reports. An honest alternative names what is sent, for what, and with which protection: “Your messages are processed on your phone. If you agree, your phone sends encrypted contributions from which we can only calculate protected sums.” The technical guarantee must also be verifiable, for instance with public code and numbers for $\varepsilon$ per person and year.

**Q13 (eight hospitals). “Eight hospitals want to train a model for X-ray pictures together without exchanging pictures. Design it.”** This is cross-silo and not cross-device. All eight take part in every round, have servers, and can keep a memory. So I use many local steps with SCAFFOLD or a rubber band, or simply more rounds, since the connection is good. The real work comes earlier: the same labels, the same units, the same preparation of the pictures. Then I compare three models per hospital: its own, the common one, and the common one tuned locally, each on pictures of the hospital itself. The largest hospital may gain nothing, and it must know this before. Secure aggregation with eight participants protects little. If seven work together, they can calculate the eighth. User-level privacy here means *patient-level* privacy: the noise is added in each hospital in its training steps, because the unit is the patient and not the hospital. A last point is the new hospital that did not take part. For it, I hold one hospital out in turn during the evaluation.

## Exercises

**Exercise 87.1.** Three clients with 100, 300 and 600 examples return updates 0.3, 0.1 and $-0.2$ for a parameter. What is the FedAvg update?

*Solution.* $(100\cdot0.3+300\cdot0.1+600\cdot(-0.2))/1000=(30+30-120)/1000=-0.06$.

**Exercise 87.2.** In randomized response with $p=0.75$, 32 percent of the reports are “yes”. Estimate the true share and state $\varepsilon$.

*Solution.* $(0.32-0.25)/0.5=0.14$, and $\varepsilon=\ln(0.75/0.25)=\ln3\approx1.10$.

**Exercise 87.3.** A model with 1 billion parameters must fit into 600 MB on the device. Which precision is needed, and what else could you change?

*Solution.* 600 MB are $4.8\cdot10^9$ bits, thus 4.8 bits per parameter. So 4 bits are needed, which gives 500 MB and leaves 100 MB for steps, tables with more bits and working memory. Alternatives are a distilled smaller model, removing whole layers or heads, or tables that stay in flash.

**Exercise 87.4.** Why does secure aggregation make robust aggregation harder?

*Solution.* Median and trimmed mean must see the single changes in order to sort them. Secure aggregation reveals only the sum. From the sum of 1, 1 and $-50$ nobody can tell who is responsible for it. Clipping on the phone before the masking is compatible, but one must trust the program there.

**Exercise 87.5.** Two clients have the losses $\frac12a_k(w-c_k)^2$ with $a_1=1$, $c_1=0$, $a_2=4$, $c_2=1$. Find the global optimum and the fixed point of FedAvg for $\eta=0.1$ and $K=10$.

*Solution.* $w^\star=(1\cdot0+4\cdot1)/5=0.8$. $M_1=1-0.9^{10}\approx0.651$ and $M_2=1-0.6^{10}\approx0.994$, so $w_{\mathrm{FA}}=0.994/(0.651+0.994)\approx0.604$. The steeper client had four fifths of the weight before. Now it has only three fifths, and the model stays clearly below the optimum.

**Exercise 87.6.** A round of DP-FedAvg uses $C=1$ and $z=1.2$. How many clients per round keep the standard deviation of the noise on the averaged change below 0.002 per number?

*Solution.* $zC/m<0.002$ requires $m>1.2/0.002=600$.

### More practice, from easy to hard

**Exercise 87.7 (easy).** A model has 25 million parameters. How large is the file with 32, 8 and 4 bits? How long does the download with 8 bits take at 20 megabits per second?

*Solution.* 100, 25 and 12.5 MB. The 25 MB are 200 megabits, so 10 seconds.

**Exercise 87.8 (easy).** Quantize the weights $(0.9,-0.3,0.05)$ with 4 bits, symmetrically, with whole numbers from $-7$ to 7. What is lost?

*Solution.* The step is $0.9/7=0.1286$. The numbers are 7, $-2.33$, rounded $-2$, and 0.39, rounded 0. Back: 0.9, $-0.257$ and 0. The small weight has disappeared, because the large one determines the step.

**Exercise 87.9 (easy).** A model has 2 billion parameters with 4 bits. The memory delivers 40 GB per second. How many tokens per second are possible at most? What happens if the arithmetic unit becomes twice as fast?

*Solution.* 1 GB per token, thus at most 40 tokens per second. The faster arithmetic changes nothing for the writing. It makes the reading of the prompt faster.

**Exercise 87.10 (easy).** Three phones have the numbers 8, 15 and 20. The masks modulo 100 are $m_{12}=60$, $m_{13}=75$ and $m_{23}=31$. What does each phone send, and what does the server calculate?

*Solution.* Phone 1: $8+60+75=143$, thus 43. Phone 2: $15-60+31=-14$, thus 86. Phone 3: $20-75-31=-86$, thus 14. The sum is 143, thus 43, and $8+15+20=43$.

**Exercise 87.11 (easy).** A phone has 70 MB free. The new package has 20 MB, unpacked 38 MB, and the installer needs 8 MB. Is there enough space? The old model with 30 MB is still active.

*Solution.* $20+38+8=66$ MB. There is enough, with 4 MB to spare. The 30 MB of the old model are already missing from the free space.

**Exercise 87.12 (easy).** Half of the phones have installed a version after 4 days. After how many days have 95 percent, if every waiting phone has the same probability each day?

*Solution.* $\lambda=\ln2/4=0.173$ per day. $e^{-\lambda t}=0.05$ gives $t=\ln20/0.173=17.3$ days.

**Exercise 87.13 (easy).** Clip the change $(6,8)$ to the length 5, and then to the length 20.

*Solution.* The length is 10. With 5 the factor is 0.5, and the result is $(3,4)$. With 20 the factor is $\min(1,2)=1$, and nothing changes.

**Exercise 87.14 (easy).** A cascade needs 8 ms on the phone and 120 ms for the server. It passes on 15 percent. What is the mean time? How large may the share be if the mean should stay below 20 ms? Does this help the slowest users?

*Solution.* $8+0.15\cdot120=26$ ms. $(20-8)/120=10$ percent. No. Every request that is passed on still takes 128 ms. For the 99th percentile, less than 1 percent would have to be passed on, or one shows the local answer first.

**Exercise 87.15 (easy).** A watch has a battery of 300 milliampere-hours at 3.8 volts. A model for detecting falls needs 15 milliwatts. What share of the battery does it use per day if it always runs? What if a motion sensor lets it run only 5 percent of the time?

*Solution.* The battery stores $0.3\cdot3600\cdot3.8=4{,}104$ joules. In a day, the model needs $0.015\cdot86{,}400=1{,}296$ joules, thus 32 percent. With 5 percent it is 65 joules, 1.6 percent.

**Exercise 87.16 (medium).** A normal convolution has $K=5$, $M=32$ and $N=128$. By which factor is the separable one cheaper?

*Solution.* Normal: $25\cdot32\cdot128=102{,}400$. Separable: $25\cdot32+32\cdot128=800+4{,}096=4{,}896$. The factor is 20.9. With the formula: $1/(1/128+1/25)=20.9$.

**Exercise 87.17 (medium).** A phone has the thermal resistance 8 degrees per watt and the heat capacity 100 joules per degree. The air has 30 degrees, and the limit is 44. Which power can be kept up? How long does the phone bear 5 watts from the cold? Which share of the time may it run at 5 watts if it does nothing in between?

*Solution.* $14/8=1.75$ watts. The time constant is 800 seconds, and the final rise would be 40 degrees. $t=-800\ln(1-14/40)=345$ seconds. In the long run, the mean power counts, so $1.75/5=35$ percent of the time.

**Exercise 87.18 (medium).** A model has four equal blocks that need 10 ms on the CPU and 1 ms on the NPU, and between each two of them an operation of 0.5 ms that only the CPU can do. One crossing takes 1.5 ms. The work begins and ends on the CPU. How long does it take with and without the NPU?

*Solution.* CPU only: $40+3\cdot0.5=41.5$ ms. With the NPU, each block needs a way there and a way back: $4\cdot(1+3)+1.5=17.5$ ms. Of these, 12 ms are crossings. If the three operations are replaced by supported ones of about 0.05 ms, there remain $4+0.15+3=7.2$ ms.

**Exercise 87.19 (medium).** For the two clients with $a=(1,3)$ and $c=(0,1)$, calculate the fixed point of FedAvg with $\eta=0.1$ for $K=5$ and for $K\to\infty$.

*Solution.* $M_1=1-0.9^5=0.410$ and $M_2=1-0.7^5=0.832$. The fixed point is $0.832/1.242=0.670$. For $K\to\infty$ both weights are 1, and the point is 0.5. The optimum is 0.75.

**Exercise 87.20 (medium).** In the same example, how large must $\mu$ be in FedProx (each phone trains until the end) so that the fixed point is at least 0.74?

*Solution.* The weights are $1/(1+\mu)$ and $3/(3+\mu)$. The fixed point is $\frac{3/(3+\mu)}{1/(1+\mu)+3/(3+\mu)}=\frac{3(1+\mu)}{(3+\mu)+3(1+\mu)}=\frac{3+3\mu}{6+4\mu}$. From $3+3\mu\ge0.74\thinspace(6+4\mu)=4.44+2.96\mu$ we get $0.04\mu\ge1.44$, so $\mu\ge36$. With such a strong band, a phone hardly moves: the change of phone 1 is only $1/37$ of the way to its goal.

**Exercise 87.21 (medium).** A secret was shared modulo 11 with a straight line. The pieces are $f(1)=3$ and $f(2)=9$. What is the secret, and what is $f(3)$?

*Solution.* The slope is $9-3=6$. So $f(0)=3-6=-3$, thus 8. $f(3)=9+6=15$, thus 4. Test with the formula: $f(0)=3\cdot\frac{0-2}{1-2}+9\cdot\frac{0-1}{2-1}=6-9=-3$, thus 8.

**Exercise 87.22 (medium).** 200 people with new phones join a round with probability 0.4, and 300 with old phones with probability 0.1. The mean acceptance rate is 0.30 in the first group and 0.20 in the second. What does the simple mean of the participants give, and what the weighted one?

*Solution.* 80 and 30 people participate. Simple: $(80\cdot0.30+30\cdot0.20)/110=0.273$. Weighted with 2.5 and 10: $(80\cdot2.5\cdot0.3+30\cdot10\cdot0.2)/(200+300)=120/500=0.24$, which is the true mean of the 500 people.

**Exercise 87.23 (medium).** A server needs 500 answers, and each phone answers with probability 0.8. How many phones should it invite so that about 98 percent of the rounds succeed? Use the normal distribution, where 98 percent lie above $-2.05$ standard deviations.

*Solution.* With $n$ invitations we expect $0.8n$ with standard deviation $\sqrt{0.16n}=0.4\sqrt n$. We need $0.8n-2.05\cdot0.4\sqrt n\ge500$. For $n=652$ the left side is $521.6-20.9=500.7$. So about 652, only 4 percent more than the 625 that are needed on average.

**Exercise 87.24 (medium).** A layout with 24 layers, 4 stored heads of 256 numbers and 8 bits per number serves contexts of 8,000 tokens. How large are the notes? What remains if the last third of the layers uses the notes of an earlier layer?

*Solution.* $2\cdot24\cdot4\cdot256=49{,}152$ bytes per token and 393 MB in total. If a third of the layers stores nothing of its own, two thirds remain, 262 MB.

**Exercise 87.25 (medium).** A draft model proposes 3 tokens, each accepted with probability 0.7. A pass of the large model takes 40 ms, one of the small 4 ms. How many tokens per second are there with and without the draft?

*Solution.* Tokens per pass: $(1-0.7^4)/0.3=2.53$. Time: $40+12=52$ ms. So 48.7 tokens per second instead of 25.

**Exercise 87.26 (medium).** In a population, the acceptance rate of the suggestions has the mean 0.30 and the standard deviation 0.08. A person has seen 50 suggestions and accepted 25. Estimate the personal rate with $s^2=0.3\cdot0.7$.

*Solution.* $\tau^2=0.0064$ and $s^2/n=0.21/50=0.0042$. $b=0.0064/0.0106=0.604$. The estimate is $0.30+0.604\cdot0.20=0.42$.

**Exercise 87.27 (medium).** The change of a phone has the length 1 after clipping, and there are $d=1{,}000{,}000$ weights. With $z=1$, how many phones per round are needed so that the noise on the mean has at most the length 0.1? What changes if only an adapter with 10,000 weights is trained?

*Solution.* The length of the noise is $\sqrt d\thinspace z/m=1000/m$. So $m\ge10{,}000$. With 10,000 weights it is $100/m$, so 1,000 phones are enough.

**Exercise 87.28 (medium).** With $T=400$ rounds in which every phone takes part, which $z$ gives $\varepsilon=2$ according to the simple formula with 4.26?

*Solution.* Let $u=\sqrt T/z$. Then $u^2/2+4.26u=2$, so $u=-4.26+\sqrt{4.26^2+4}=0.446$. This gives $z=20/0.446=44.8$. Without the luck of the draw, much noise is needed.

**Exercise 87.29 (hard).** Show that stochastic rounding is unbiased and that its variance is at most a quarter of the squared step. Compare for 10,000 phones that all want to send 0.3 steps: what does the server receive with normal and what with stochastic rounding?

*Solution.* Let the value be $k+r$ steps with a whole number $k$ and $0\le r<1$. It becomes $k+1$ with probability $r$ and $k$ otherwise. The mean is $k+r$. The variance is $r(1-r)$, which is largest for $r=1/2$, with the value $1/4$. Normal rounding gives 0 for every phone, and the mean is 0: the error of 0.3 steps does not shrink with any number of phones. Stochastic rounding gives the mean 0.3 with a standard deviation of $\sqrt{0.21/10{,}000}=0.0046$ steps.

**Exercise 87.30 (hard).** 60 percent of the phones want the change 0 for a certain weight (the word “ciao”), and 40 percent want $+1$. There are no attackers. What do the mean, the median and the mean trimmed by 10 percent on each side give? What does this mean?

*Solution.* The mean is 0.4. The median is 0. The trimmed mean removes 10 percent zeros and 10 percent ones, so 50 zeros and 30 ones remain, with the mean 0.375. The median ignores a minority of 40 percent completely. A robust method cannot distinguish between a minority and an attack.

**Exercise 87.31 (hard).** In each round 1,000 phones take part, changes are clipped to $C=1$, and the attacker wants to move one weight by 0.5 within 100 rounds, although the honest phones do not work against him. How many phones per round must he have? What if the honest phones pull back in each round by 10 percent of the distance that has been reached?

*Solution.* With $j$ phones he moves the weight by at most $j/1000$ per round, and by $j/10$ in 100 rounds. So 5 phones are enough, if the whole length of the change is used for this one weight. With the pulling back, $x_{t+1}=0.9x_t+j/1000$. This comes to rest at $x=10\thinspace j/1000=j/100$. For 0.5 he needs 50 phones, ten times as many. This explains why backdoors with rare triggers are easier than those with common ones.

**Exercise 87.32 (hard).** Calculate by hand, for two rounds, the typical error of the sums with fresh noise and with the square-root split. Why is the gain so small?

*Solution.* Fresh: the variances are 1 and 2, on average 1.5, and the root is 1.225. Split: the first row of $C$ is $(1,0)$ and the second $(\frac12,1)$. The longest column has the squared length $1.25$, the rows have 1 and 1.25, on average 1.125. The error is $\sqrt{1.25\cdot1.125}=1.186$. The gain is only 3 percent, because with two rounds there is almost nothing that could add up. With 2,000 rounds the factor is about ten.

**Exercise 87.33 (hard).** You want to know the share of users with a sensitive setting, which is about 5 percent, with a standard error of 0.5 percentage points. How many people are needed with direct questions, and how many with randomized response at $\varepsilon=1$?

*Solution.* Direct: $0.05\cdot0.95/0.005^2=1{,}900$. For $\varepsilon=1$, $p=e/(1+e)=0.731$ and $2p-1=0.462$. The share of reported yes is $\lambda=0.269+0.05\cdot0.462=0.292$. So $n=0.292\cdot0.708/(0.462^2\cdot0.005^2)=38{,}700$. That is about twenty times as many. For rare properties, local noise is especially expensive.

**Exercise 87.34 (hard).** The server learns exact sums. In round 1, phones 1 to 100 take part, in round 2, phones 1 to 99. The model has hardly changed. What does the server learn, and which two protections help?

*Solution.* The difference of the two sums is about the contribution of phone 100. Secure aggregation is fulfilled in both rounds and yet does not protect here. Differential privacy helps, because the noise covers a single contribution also in the difference. It also helps to draw the groups at random and not to let the server choose them, so that it cannot plan such pairs.

### Check the small calculations of this chapter

The hand calculations in the text and in the exercises were checked with this program.

```python
# The small hand calculations of this chapter.
import math
import numpy as np
from scipy.stats import binom, norm

def near(x, y, tol=6e-3):
    return np.allclose(x, y, atol=tol, rtol=0)

# Why on the device, energy, heat.
assert near([50e6 * 10 * 300 / 1e11, 1.5e11 / 1e6 * 0.1, 5e6 / 8 * 86_400 / 1e9],
            [1.5, 15_000, 54])
assert near([0.23 * 3600 * 3, 2484 / 1e-3 / 86_400, 2484 / 0.3e-3 / 86_400,
             2484 / 0.02 / 86_400], [2484, 28.75, 95.8, 1.44], 0.05)
battery = 4 * 3600 * 3.85
assert near([battery, battery / 100 / 0.12, 1.5e9 * 8 * 10e-12], [55_440, 4_620, 0.12])
heat = lambda rise, final, tau: -tau * math.log(1 - rise / final)
assert near([20 / 7, heat(20, 42, 840), 14 / 8, heat(14, 40, 800), 1.75 / 5],
            [2.86, 543, 1.75, 345, 0.35], 0.4)
# Counting weights, quantization, convolutions.
words, layers = 30_000 * 256, 4 * 12 * 256 ** 2
assert (words, 12 * 256 ** 2) == (7_680_000, 786_432)
assert near([(words + layers) / 1e6, (words + layers) * 4 / 1e6,
             (30_000 * 64 + 64 * 256) / words], [10.83, 43.3, 0.25], 0.03)
assert round(0.2834 / 0.005) == 57 and near(0.285 - 0.2834, 0.0016, 1e-9)
assert near([10 * math.log10(4), 6 / 255, 60 / 255, 2 ** 31 / 127 ** 2 / 1e3],
            [6.02, 0.0235, 0.235, 133], 0.2)
assert near((100 * 120 - 50 * 40) * 0.005 * 0.01, 0.5)
assert (9 * 64 * 64, 9 * 64 + 64 * 64) == (36_864, 4_672)
assert near([36_864 / 4_672, 1 / (1 / 128 + 1 / 25), 0.365 / 0.04, 124_304 / 9_872],
            [7.89, 20.9, 9.1, 12.6], 0.05)
# Language models.
notes = 2 * 32 * 8 * 128
assert notes == 65_536 and near(notes * 4_000 / 1e9, 0.26)
assert near([3 * 3.7 / 8, 3 * 3.7 / 8 * 30, 3 / 8, math.log2(3)],
            [1.39, 41.6, 0.375, 1.58], 0.03)
assert near([2.58 * 52, 0.84 * 52, 1.1 * 52, 2.6 * 52], [134, 44, 57, 135], 0.4)
drafted = lambda a, k: (1 - a ** (k + 1)) / (1 - a)
assert near([drafted(0.8, 4), drafted(0.8, 4) / 0.038, drafted(0.7, 3),
             drafted(0.7, 3) / 0.052], [3.36, 88.5, 2.53, 48.7], 0.05)
assert near(128 * 2 * 3072 * 16 * 2 / 1e6, 25.2, 0.05)
# Updates.
rate = math.log(2) / 5
assert near([rate, math.log(10) / rate, math.log(100) / rate], [0.139, 16.6, 33.2], 0.1)
assert near(0.95 * math.exp(-rate * 33) + 0.05 * math.exp(-rate * 3.3), 0.041)
assert near([1.5e15 / (10 * 86_400) / 1e9, math.log(20) / (math.log(2) / 4)],
            [1.74, 17.3], 0.05)
# Federated averaging and drift.
def fixed_point(a, c, weight):
    w = [weight(x) for x in a]
    return sum(x * y for x, y in zip(w, c)) / sum(w)
steps = lambda K: lambda a: 1 - (1 - 0.1 * a) ** K
band = lambda mu: lambda a: a / (a + mu)
assert near([fixed_point([1, 3], [0, 1], f) for f in
             (lambda a: a, steps(2), steps(5), band(1), band(9), band(36))],
            [0.75, 0.729, 0.670, 0.6, 0.714, 0.74], 6e-4)
assert near(fixed_point([1, 4], [0, 1], steps(10)), 0.604, 6e-4)
assert near(2 + 0.75 * 0.4 - 0.25 * 0.4, 2.2)
ok = lambda n, need, p: binom.sf(need - 1, n, p)
assert near([ok(111, 100, 0.9), 1 - ok(120, 100, 0.9), (120 * 0.09) ** 0.5],
            [0.5, 0.01, 3.3], 0.09)
assert 0.975 < ok(652, 500, 0.8) < 0.985
assert near([(30 + 2) / 60, (100 * 0.6 + 100 * 0.2) / 200, 30 / 110, 120 / 500],
            [0.533, 0.4, 0.273, 0.24])
trust = lambda tau, s2, n: tau ** 2 / (tau ** 2 + s2 / n)
assert near([trust(0.05, 0.09, 10), 0.1 + trust(0.05, 0.09, 10) * 0.3,
             trust(0.05, 0.09, 1000), trust(0.08, 0.21, 50),
             0.1 + trust(0.05, 0.09, 1000) * 0.3], [0.217, 0.165, 0.965, 0.604, 0.39])
# Masks and shared secrets.
for x, (m12, m13, m23) in [((12, 30, 25), (47, 88, 9)), ((8, 15, 20), (60, 75, 31))]:
    sent = [(x[0] + m12 + m13) % 100, (x[1] - m12 + m23) % 100,
            (x[2] - m13 - m23) % 100]
    assert sum(sent) % 100 == sum(x) % 100
    print("sent", sent, "sum on the clock", sum(sent) % 100)
inverse = lambda x, p: pow(x, -1, p)
assert (10 * 3 * inverse(2, 11) - 5 * inverse(2, 11)) % 11 == 7
assert ((3 * 2 - 9) % 11, (9 + 6) % 11) == (8, 4) and 1000 * 999 // 2 == 499_500
# Differential privacy.
simple = lambda T, z: T / (2 * z * z) + norm.isf(1e-5) * T ** 0.5 / z
assert near([norm.isf(1e-5), simple(100, 10), math.log(1 + 0.001 * (math.e - 1)),
             simple(400, 44.8)], [4.26, 4.76, 0.0017, 2.0], 0.01)
# The formula of the accountant against a numerical integral.
q, z, a = 0.01, 1.0, 4
x = np.linspace(-15, 25, 400_001)
ratio = 1 - q + q * np.exp((2 * x - 1) / (2 * z * z))
direct = np.log(np.sum(norm.pdf(x, 0, z) * ratio ** a) * (x[1] - x[0])) / (a - 1)
assert near(direct, renyi_one_round(q, z, a), 1e-9)
print("epsilon after 10,000 rounds:", round(epsilon(0.01, 1.0, 10_000, 1e-7), 1))
r = np.array([1, 0.5, 0.375, 0.3125])
longest, rows = (r ** 2).sum(), np.cumsum(r ** 2).mean()
assert near([longest, rows, (longest * rows) ** 0.5, 2.5 ** 0.5],
            [1.488, 1.282, 1.38, 1.58])
assert near([(1.25 * 1.125) ** 0.5, 1.5 ** 0.5], [1.186, 1.225])
# Attackers, telemetry.
v = np.array([1.0, 1.2, 0.9, 1.1, -50])
assert near([v.mean(), np.median(v), np.sort(v)[1:4].mean(),
             np.maximum(v, -2).mean(), 30 / 80], [-9.16, 1.0, 1.0, 0.44, 0.375])
assert near([(0.32 - 0.25) / 0.5, math.log(3), 0.3 * 0.7 / 0.25, 0.84 / 0.09],
            [0.14, 1.10, 0.84, 9.33])
p = math.e / (1 + math.e)
lam = 1 - p + 0.05 * (2 * p - 1)
n = lam * (1 - lam) / ((2 * p - 1) * 0.005) ** 2
assert near([p, lam, n / 1000, 0.05 * 0.95 / 0.005 ** 2],
            [0.731, 0.292, 38.7, 1900], 0.05)
# Exercises and answers.
assert near([8 + 0.15 * 120, 12 / 120, 0.3 * 3600 * 3.8, 1296 / 4104, 64.8 / 4104],
            [26, 0.1, 4104, 0.316, 0.016])
assert near([4 * (1 + 3) + 1.5, 4 + 0.15 + 3], [17.5, 7.15])
assert near([2 * 24 * 4 * 256 * 8_000 / 1e6, 2 * 24 * 4 * 256 * 8_000 * 2 / 3e6],
            [393.2, 262.1], 0.05)
assert near([1280 * 720 * 32 * 2 / 1e6, 2 * 58.98 / 50, 37 / 0.2], [58.98, 2.36, 185])
assert near([(0.21 / 10_000) ** 0.5, 0.007247 / 0.000126, 0.0025 / 0.0115],
            [0.0046, 57.5, 0.217], 0.02)
print("all small examples agree")
```

## Fundamentals and follow-up

### Edge updates and rollback

**Fundamentals.** A device has 12 MiB free, and a model update needs a 10 MiB download plus a 5 MiB temporary buffer concurrently. Can it stage both in the given space?

**Follow-up.** Design an update that remains usable if power is lost midway.

### Worked solutions

**Fundamentals.** Both exist at the same time, so at least $10+5=15$ MiB are needed. This is 3 MiB more than the device has. It must first free space, or unpack the data while they arrive, so that the complete download never lies in the storage.

**Follow-up.** The active model has been checked and remains untouched. The new one is written to a separate place, piece by piece, and the phone remembers which pieces are complete, so that a download can be resumed. Only when the whole file is there are checksum, signature and compatibility verified. Then a small pointer file is replaced in one atomic step. After a restart, the app loads the version to which the pointer leads. This is always a complete one. If the new version fails its self-test or crashes twice, the pointer goes back. The space must be calculated for both versions, and the old one is deleted only when the new one has proved itself for some days.

## Further reading

**Small models and hardware.** Mark Horowitz, ["Computing’s energy problem (and what we can do about it)"](https://doi.org/10.1109/ISSCC.2014.6757323) (ISSCC 2014), for the cost of moving data. Andrew Howard et al., ["MobileNets"](https://arxiv.org/abs/1704.04861) (2017). Mark Sandler et al., ["MobileNetV2"](https://arxiv.org/abs/1801.04381) (2018). Mingxing Tan et al., ["MnasNet"](https://arxiv.org/abs/1807.11626) (2018). Mingxing Tan and Quoc Le, ["EfficientNet"](https://arxiv.org/abs/1905.11946) (2019). Ji Lin et al., ["MCUNet"](https://arxiv.org/abs/2007.10319) (2020), and ["On-device training under 256KB memory"](https://arxiv.org/abs/2206.15472) (2022). Colby Banbury et al., ["MLPerf Tiny benchmark"](https://arxiv.org/abs/2106.07597) (2021), a common test for the smallest devices. Fred Hohman et al., ["Model compression in practice"](https://arxiv.org/abs/2310.04621) (2023).

**Compression.** Benoit Jacob et al., ["Quantization and training of neural networks for efficient integer-arithmetic-only inference"](https://arxiv.org/abs/1712.05877) (2017). Song Han, Huizi Mao and William Dally, ["Deep compression"](https://arxiv.org/abs/1510.00149) (2015), pruning, shared weights and short codes together. Elias Frantar et al., ["GPTQ"](https://arxiv.org/abs/2210.17323) (2022). Ji Lin et al., ["AWQ"](https://arxiv.org/abs/2306.00978) (2023). Geoffrey Hinton, Oriol Vinyals and Jeff Dean, ["Distilling the knowledge in a neural network"](https://arxiv.org/abs/1503.02531) (2015).

**Runtimes and delivery.** PyTorch, ["Introducing ExecuTorch 1.0"](https://pytorch.org/blog/introducing-executorch-1-0/) (October 2025). Google, [LiteRT](https://developers.google.com/edge/litert), and [the delivery of models with Google Play](https://developer.android.com/google/play/on-device-ai). Android, [the thermal interface](https://developer.android.com/games/optimize/adpf/thermal). Guanyu Cai et al., ["Is your NPU ready for LLMs?"](https://arxiv.org/abs/2607.05475) (2026), and Pu Li et al., ["When NPUs are not always faster"](https://arxiv.org/abs/2605.27435) (2026), the two studies with opposite results about the prompt.

**Language models on devices.** Zechun Liu et al., ["MobileLLM"](https://arxiv.org/abs/2402.14905) (2024). Patrick Huber et al., ["MobileLLM-Pro"](https://arxiv.org/abs/2511.06719) (2025). Loubna Ben Allal et al., ["SmolLM2"](https://arxiv.org/abs/2502.02737) (2025). Shuming Ma et al., ["The era of 1-bit LLMs"](https://arxiv.org/abs/2402.17764) (2024) and ["BitNet b1.58 2B4T technical report"](https://arxiv.org/abs/2504.12285) (2025). Alexander Amini et al., ["LFM2 technical report"](https://arxiv.org/abs/2511.23404) (2025). Gemma Team, ["Gemma 3 technical report"](https://arxiv.org/abs/2503.19786) (2025). Google's pages on [Gemma 3n](https://gemma.ai/models/gemma-3n/) and [Gemma 4](https://gemma.ai/models/gemma-4/), with the [measured speeds of Gemma 4](https://developers.google.com/edge/litert-lm/models/gemma-4). Apple, ["Introducing Apple’s on-device and server foundation models"](https://machinelearning.apple.com/research/introducing-apple-foundation-models) (June 2024), [the update of 2025](https://machinelearning.apple.com/research/apple-foundation-models-2025-updates), [the technical report of 2025](https://arxiv.org/abs/2507.13575), and ["Introducing the third generation of Apple’s foundation models"](https://machinelearning.apple.com/research/introducing-third-generation-of-apple-foundation-models) (June 2026). Keivan Alizadeh et al., ["LLM in a flash"](https://arxiv.org/abs/2312.11514) (2023). Yaniv Leviathan, Matan Kalman and Yossi Matias, ["Fast inference from transformers via speculative decoding"](https://arxiv.org/abs/2211.17192) (2022). Tuowei Wang et al., ["Lever"](https://arxiv.org/abs/2605.16786), Yongsheng Yan et al., ["EdgeFlow"](https://arxiv.org/abs/2604.09083), Maoliang Li et al., ["BigMoMo"](https://arxiv.org/abs/2609.14643), and Dongsheng Xu et al., ["CAPE-MoE"](https://arxiv.org/abs/2612.24005) (all 2026). Edward Hu et al., ["LoRA"](https://arxiv.org/abs/2106.09685) (2021). Jiaxiang Geng et al., ["MobileFineTuner"](https://arxiv.org/abs/2512.08211) (2025). Xunjie Wang et al., ["TZ-LLM"](https://arxiv.org/abs/2511.13717) (2025), on the protection of the weights.

**Hybrid systems.** Apple, ["Private Cloud Compute: a new frontier for AI privacy in the cloud"](https://security.apple.com/blog/private-cloud-compute/) (2024). John Morris et al., ["Text embeddings reveal (almost) as much as text"](https://arxiv.org/abs/2310.06816) (2023).

**Federated learning.** Brendan McMahan et al., ["Communication-efficient learning of deep networks from decentralized data"](https://arxiv.org/abs/1602.05629) (AISTATS 2017). Andrew Hard et al., ["Federated learning for mobile keyboard prediction"](https://arxiv.org/abs/1811.03604) (2018). Keith Bonawitz et al., ["Towards federated learning at scale: system design"](https://arxiv.org/abs/1902.01046) (MLSys 2019). Peter Kairouz et al., ["Advances and open problems in federated learning"](https://arxiv.org/abs/1912.04977) (2019). Xiang Li et al., ["On the convergence of FedAvg on non-IID data"](https://arxiv.org/abs/1907.02189) (ICLR 2020). Tian Li et al., ["Federated optimization in heterogeneous networks"](https://arxiv.org/abs/1812.06127) (FedProx, MLSys 2020). Sai Praneeth Karimireddy et al., ["SCAFFOLD"](https://arxiv.org/abs/1910.06378) (ICML 2020), and ["Error feedback fixes SignSGD and other gradient compression schemes"](https://arxiv.org/abs/1901.09847) (2019). Sashank Reddi et al., ["Adaptive federated optimization"](https://arxiv.org/abs/2003.00295) (2020). Dan Alistarh et al., ["QSGD"](https://arxiv.org/abs/1610.02132) (2016). John Nguyen et al., ["Federated learning with buffered asynchronous aggregation"](https://arxiv.org/abs/2106.06639) (2021). Dzmitry Huba et al., ["Papaya"](https://arxiv.org/abs/2111.04877) (2021). Kangkang Wang et al., ["Federated evaluation of on-device personalization"](https://arxiv.org/abs/1910.10252) (2019). Manoj Ghuhan Arivazhagan et al., ["Federated learning with personalization layers"](https://arxiv.org/abs/1912.00818) (FedPer, 2019). Tian Li et al., ["Ditto"](https://arxiv.org/abs/2012.04221) (2020), on fairness and robustness through personal models. Ziyao Wang et al., ["FLoRA"](https://arxiv.org/abs/2409.05976) (2024). Shanshan Wu et al., ["Prompt public large language models to synthesize data for private on-device applications"](https://arxiv.org/abs/2404.04360) (2024).

**Leaks and secure aggregation.** Ligeng Zhu, Zhijian Liu and Song Han, ["Deep leakage from gradients"](https://arxiv.org/abs/1906.08935) (2019). Jonas Geiping et al., ["Inverting gradients"](https://arxiv.org/abs/2003.14053) (2020). Adi Shamir, ["How to share a secret"](https://doi.org/10.1145/359168.359176) (Communications of the ACM, 1979). Keith Bonawitz et al., ["Practical secure aggregation for privacy-preserving machine learning"](https://eprint.iacr.org/2017/281) (CCS 2017). James Bell et al., ["Secure single-server aggregation with (poly)logarithmic overhead"](https://eprint.iacr.org/2020/704) (CCS 2020). Jinbao Zhu, Kai Wan and Giuseppe Caire, ["Fundamental limits of information-theoretic secure aggregation with user dropouts in federated learning"](https://arxiv.org/abs/2610.25743) (2026).

**Differential privacy.** Brendan McMahan et al., ["Learning differentially private recurrent language models"](https://arxiv.org/abs/1710.06963) (ICLR 2018). Ilya Mironov, ["Rényi differential privacy"](https://arxiv.org/abs/1702.07476) (2017), and with Kunal Talwar and Li Zhang, ["Rényi differential privacy of the sampled Gaussian mechanism"](https://arxiv.org/abs/1908.10530) (2019). Galen Andrew et al., ["Differentially private learning with adaptive clipping"](https://arxiv.org/abs/1905.03871) (2019). Peter Kairouz et al., ["Practical and private (deep) learning without sampling or shuffling"](https://arxiv.org/abs/2103.00039) (DP-FTRL, 2021), and ["The distributed discrete Gaussian mechanism for federated learning with secure aggregation"](https://arxiv.org/abs/2102.06387) (2021). Christopher Choquette-Choo et al., ["(Amplified) banded matrix factorization"](https://arxiv.org/abs/2306.08153) (2023). Zheng Xu et al., ["Federated learning of Gboard language models with differential privacy"](https://arxiv.org/abs/2305.18465) (2023). Google, ["Advances in private training for production on-device language models"](https://research.google/blog/advances-in-private-training-for-production-on-device-language-models/) (2024). Hubert Eichner et al., ["Confidential federated computations"](https://arxiv.org/abs/2404.10764) (2024). Albert Cheu et al., ["Toward provably private analytics and insights into GenAI use"](https://arxiv.org/abs/2510.21684) (2025). Katharine Daly et al., ["Toward provably private learning from federated data"](https://arxiv.org/abs/2609.31494) (2026), with a [post by Google Research](https://research.google/blog/toward-provably-private-learning-from-federated-data/).

**Attacks, robustness, analytics.** Eugene Bagdasaryan et al., ["How to backdoor federated learning"](https://arxiv.org/abs/1807.00459) (2018). Ziteng Sun et al., ["Can you really backdoor federated learning?"](https://arxiv.org/abs/1911.07963) (2019). Dong Yin et al., ["Byzantine-robust distributed learning"](https://arxiv.org/abs/1803.01498) (ICML 2018). Peva Blanchard et al., "Machine learning with adversaries: Byzantine tolerant gradient descent" (NeurIPS 2017), read here in its [longer version](https://arxiv.org/abs/1703.02757). Úlfar Erlingsson, Vasyl Pihur and Aleksandra Korolova, ["RAPPOR"](https://arxiv.org/abs/1407.6981) (CCS 2014). Apple, ["Learning with privacy at scale"](https://machinelearning.apple.com/research/learning-with-privacy-at-scale) (2017). Vitaly Feldman, Audra McMillan and Kunal Talwar, ["Hiding among the clones"](https://arxiv.org/abs/2012.12803) (2020). Eugenio Marchiori et al., ["Android Private Compute Core architecture"](https://arxiv.org/abs/2209.10317) (2022), a protected area for functions that work with private data on the phone.

**In this book.** Chapter 45 explains compression, Chapter 46 the roofline, Chapter 57 differential privacy, attacks on models and other accountants, Chapter 58 LoRA, Chapter 74 the choice between models, Chapter 81 fraud detection with several banks, Chapter 86 speech on devices, Chapter 89 language models on servers, Chapter 97 privacy and deletion, and Chapter 141 a mock interview on private personalization.

**What was checked.** The abstracts of all papers that are linked to arXiv or to the Cryptology ePrint Archive were read in December 2026, and the statements in this chapter were compared with them. The complete papers were not read, and none of their results was repeated. A few well-known details go beyond the abstracts: the update rules of FedProx, SCAFFOLD, FedAdam and error feedback, the self masks of secure aggregation, the hash tables of RAPPOR, and the square-root split of the summing matrix. For these, the calculations and programs in this chapter are the evidence. The paper by Horowitz was read in the passages on energy. The article by Shamir was not opened. The pages of Apple, Google, Gemma and PyTorch and the posts on private training were read, most of them as machine-made summaries. Independent measurements of the speeds of Gemma 4 and of the models of Apple were not looked for. The statements about how runtimes divide the work and fall back to the processor are common technical knowledge, since the page on LiteRT does not describe this. All sizes and speeds of phones that are called assumptions are invented for the calculation.

The questions marked as reported come from PracHub: [the image filter](https://prachub.com/interview-questions/optimize-image-filters-on-device) (Apple), [the encrypted cache](https://prachub.com/interview-questions/design-an-encrypted-lru-cache-for-an-on-device-ai-feature) (Apple, seen in the [list of questions for Apple](https://prachub.com/companies/apple/positions/software-engineer)), [the battery prediction](https://prachub.com/interview-questions/design-a-battery-life-predictor-and-cold-start-strategy) (Google), and [the next-word predictor](https://prachub.com/coding-questions/build-a-next-word-predictor) (Google). The question about pruning is from a [preparation guide for TetraMem](https://prachub.com/interview-guide/tetramem-machine-learning-engineer-interview-questions-guide-2026) and the task of designing a phone keyboard from a [guide for Apple](https://prachub.com/resources/apple-software-engineer-interview-the-complete-guide-2026). Both guides give them as examples and do not say that they were asked. The origin of all these questions was not verified. The wording here is ours, and so are the answers. The years are those shown on the pages, which need not be the years of the interviews.

**Primary course material (Appendix E).** [D01: Machine Learning Systems, Volume I: Introduction to Machine Learning Systems](source:D01); [D05: MIT 6.5940 TinyML and Efficient Deep Learning Computing, Fall 2024 slides](source:D05).
