# Training pipelines and distributed training systems

A training run stops at three o'clock in the night, because one of its machines has failed. In the morning, a small team looks at what is left. There are the weights of the model from the last evening, a second set of files that was only half written when the machine died, and a program that had already read several portions of data ahead of the training. The team wants to continue. But from which step? With which data? If they repeat some examples or leave some out, the model will not be the one that they would have obtained without the failure, and no error message will tell them.

To answer such questions, we have to know exactly what a training run consists of: what it keeps in memory, what it calculates, what its machines send to each other, and what must be on the disk before we may say “this step is safe”. The same bookkeeping answers the questions that come *before* the training. How much memory do we need? How many machines are useful? How long will it take, and what will it cost?

Two examples accompany us. The first is a small model that sorts the articles of a news app and is trained again every night. Its difficulty is not its size but the routine: the whole procedure must run without people and must never publish a broken model. The second is a language model with 7 billion weights. Its training does not fit on one accelerator and keeps hundreds of them busy for days or weeks, so for this model we study memory, communication and failures. We begin with something that both have in common, a single training step.

## One training step, seen from close up

### Forward, backward, update

A model is a formula with adjustable numbers. These numbers are called **weights** or **parameters**. Training means changing them, little by little, until the formula gives good answers on examples whose correct answers are known.

Take the smallest possible model. It has one weight $w$ and predicts $wx$ for an input $x$. The correct answer is $y$, and we measure the error by the **loss** $\frac12(wx-y)^2$. We have four examples:

| Example | Input $x$ | Correct answer $y$ |
|---|---|---|
| 1 | 1 | 2 |
| 2 | 2 | 2 |
| 3 | 3 | 9 |
| 4 | 4 | 8 |

A training step has three parts. In the **forward pass** the model calculates its predictions. With $w=1$ they are 1, 2, 3 and 4. The **backward pass** asks how the loss would change if the weight changed a little. The answer is the derivative of the loss with respect to $w$, which is called the **gradient**. For one example it is $(wx-y)\thinspace x$ by the chain rule. The four gradients are

```math
(1-2)\cdot1=-1,\qquad(2-2)\cdot2=0,\qquad(3-9)\cdot3=-18,\qquad(4-8)\cdot4=-16,
```

and their mean is $-35/4=-8.75$. The negative sign says that the loss falls when $w$ grows. In the third part, the **update**, we move the weight a little against the gradient. With a step size of 0.1, the **learning rate**, the new weight is $1-0.1\cdot(-8.75)=1.875$. This simplest rule is called gradient descent.

The group of examples that contributes to one update is called a **batch**, here with a batch size of 4. One pass over all training data is an **epoch**. In a language model, the examples are sequences of text pieces, the **tokens**, and one counts tokens instead of examples.

Real programs use a slightly richer update rule, most often **Adam**. For every weight, Adam keeps two additional numbers: a running average of the past gradients, which gives the direction, and a running average of their squares, which tells how large the gradients of this weight usually are. The step is the learning rate times the first, divided by the root of the second. For this chapter only one consequence matters, but it matters a lot: the next update depends on numbers that are neither in the weights nor in the data. We call them the **optimizer state**. Whoever saves only the weights has not saved the training.

The work is done by **accelerators**, processors that are built for multiplying large matrices. Usually they are graphics processors, GPUs. An accelerator has its own fast memory, often 80 billion bytes (80 GB), and everything that a step needs must lie there at the moment of its use.

### Gradient accumulation

During the backward pass, the program needs intermediate results of the forward pass. For the third example it needed the 3 from the input and the $-6$ from the error. These **activations** must stay in memory until they have been used, and their number grows with the batch. So it often happens that we would like a batch of 4 examples but have memory only for 2.

The way out is simple. The gradient of a batch is a mean, and a mean can be calculated in portions. We send examples 1 and 2 through the model, keep only their mean gradient $-0.5$, and forget the activations. Then we send examples 3 and 4 and obtain $-17$. The mean of the two is $(-0.5-17)/2=-8.75$, exactly the gradient of the full batch. Only now do we update the weight. This is **gradient accumulation**. A portion is called a **micro-batch**, and the micro-batches together form the effective batch.

In general, let $A$ be the number of micro-batches of equal size and $g_a$ the mean gradient of micro-batch number $a$. Then we add $g_a/A$ to one buffer for $a=1,\dots,A$:

```math
g=\frac1A\sum_{a=1}^{A}g_a .
```

The buffer has the size of the weights and does not grow with $A$. Therefore accumulation saves memory for activations, and for nothing else.

Two mistakes are common. The first is to forget the division by $A$. The gradient is then $A$ times too large. The second is more hidden and appears when the micro-batches have *different* sizes. Put example 1 into one micro-batch and examples 2, 3 and 4 into the other. The means are $-1$ and $-34/3=-11.33$. Their simple mean is $-6.17$, which is wrong, because example 1 alone has received half of the influence. The right rule adds the *sums* and divides once by the number of all examples: $(-1-34)/4=-8.75$. For language models, where micro-batches contain different numbers of tokens, this mistake has a noticeable effect, and we will measure it later in this chapter.

```python
import numpy as np
x, y, w = np.array([1., 2, 3, 4]), np.array([2., 2, 9, 8]), 1.0
grad = lambda part: np.mean((w * x[part] - y[part]) * x[part])           # gradient of the mean of 1/2 (w x - y)^2
def accumulate(parts, weights):                                           # one buffer; only one small part is in memory at a time
    buffer = 0.0
    for part, a in zip(parts, weights): buffer += a * grad(part)
    return buffer
full = grad(slice(None)); equal = [slice(0, 2), slice(2, 4)]; unequal = [slice(0, 1), slice(1, 4)]
for name, g in [("all four examples at once", full), ("2 + 2, each mean times 1/2", accumulate(equal, [1/2, 1/2])),
                ("2 + 2, forgot to divide", accumulate(equal, [1, 1])), ("1 + 3, each mean times 1/2", accumulate(unequal, [1/2, 1/2])),
                ("1 + 3, weights 1/4 and 3/4", accumulate(unequal, [1/4, 3/4]))]:
    print(f"{name:28s}: gradient {g:7.3f}, new weight {w - .1 * g:.3f}")
```

| How the four examples are processed | Gradient | New weight |
|---|---|---|
| All at once | −8.750 | 1.875 |
| 2 + 2, each mean times ½ | −8.750 | 1.875 |
| 2 + 2, division forgotten | −17.500 | 2.750 |
| 1 + 3, each mean times ½ | −6.167 | 1.617 |
| 1 + 3, weights ¼ and ¾ | −8.750 | 1.875 |

**Is accumulation free?** Not always. The four examples need the same number of multiplications in both ways. But an accelerator works well only on large matrices. With one sequence at a time, it spends much of its time starting small calculations. If memory allows a micro-batch of 8, then 4 micro-batches of 8 are usually faster than 32 micro-batches of 1, although both give a batch of 32 and the same update.

**When is the result not the same?** Some layers mix the examples of a batch. Batch normalization, for example, subtracts the mean of the micro-batch, and the mean of 2 examples is not the mean of 4. For such layers, accumulation changes the calculation. Layer normalization, which is used in language models, treats each example alone and has no such problem. Random parts, such as dropout, also give different numbers, but with the same distribution.

## The continuous-training pipeline

### One night of the news app

A model in production is not trained once. The readers of our news app change their interests, new topics appear, and the model of last month knows nothing about them. So the training is repeated, in our case every night, and it must run without anybody sitting beside it. The sequence of steps that takes new data and ends with a new model in service is called a **training pipeline** (Figure 75.1).

![Figure 75.1. A continuous-training pipeline. Every stage can stop the pipeline; registration records lineage; release is a separate, gated process. Production logs feed the next snapshot.](../diagrams/sd-continuous-training.svg)

Let us walk through one night. At one o'clock the program takes a **snapshot** of the new data. This is a fixed copy with a name, so that everybody can say later which data were used. Then comes the **data validation**. Are there about as many rows as yesterday? Does every column have the expected type? Is the share of clicks, usually around 5 percent, still plausible? Do the inputs have similar distributions (Chapter 72)? Next is the **training**, either from zero or starting with yesterday's weights.

The new model then has to pass the **offline evaluation**. It is compared with the model in service on the most recent data and on a fixed collection of examples with checked answers. The comparison is made in total and also for groups, because a model can become better on average and much worse for readers of one language. If the results are good, the model is **registered**. It gets a number, and the register notes its origin: the snapshot, the version of the program, the settings and the results. This record of origins is called **lineage**. The last part is the **release**. First the new model only runs silently beside the old one (**shadow**), then it answers for 1 percent of the readers (**canary**), and then for more and more (**ramp**). Chapter 76 treats this part in detail.

Why so many stations? Imagine that the logging of clicks breaks on a Wednesday. All articles then seem to have no clicks. A training program does not complain about this. It learns, with great success, that nobody ever clicks on anything, and it publishes this model in the morning. The purpose of the stations is that each of them can *stop* the pipeline. If something is wrong, the old model simply stays in service. A model from yesterday is a small disadvantage, but a broken model is a disaster.

### A pipeline as a program

An interviewer may ask you to design the program that runs such a pipeline. *(Reported: Mercor, PracHub, 2026, in our wording.)* The main ideas fit into a few lines of code, if we think about them first.

The stations are **tasks**, and each task needs the results of some earlier tasks. If we draw an arrow from each task to those that need its result, we get a graph without circles, a **DAG** (directed acyclic graph). A task can start when all arrows that lead to it come from finished tasks.

Tasks fail for two very different reasons. The storage may not answer for a moment. Then we wait a little and try again. Or the data are bad. Then trying again is useless, and the pipeline must stop and tell somebody. The program has to distinguish the two.

If a task is repeated, the result must not appear twice. We say that the task must be **idempotent**: doing it twice has the same effect as doing it once. The simplest way is to give every result a name that is calculated from everything that determines it, namely the task, the version of its code, the day, and the names of its inputs. Before a task starts, the program looks whether a result with this name exists. If it does, there is nothing to do.

This naming trick gives us something else for free. Suppose we repair a mistake in the evaluation. Its version changes, so its name changes, and with it the names of all later results. The data and the trained model keep their names. A repeated run therefore calculates only what is really affected. Calculating old days again after such a change is called a **backfill**.

```python
import hashlib, json
class StopPipeline(Exception): pass
class TemporaryError(Exception): pass

class Pipeline:                                       # tasks in order; each names the tasks whose results it needs
    def __init__(self): self.tasks, self.store, self.calls = [], {}, []
    def task(self, name, needs, function, version="1", tries=3): self.tasks.append([name, needs, function, version, tries])
    def run(self, day):
        keys, results = {}, {}
        for name, needs, function, version, tries in self.tasks:
            # the key of a result is made from everything that determines it: task, code version, day and the keys of the inputs
            key = hashlib.sha256(json.dumps([name, version, day, [keys[n] for n in needs]]).encode()).hexdigest()[:8]
            keys[name] = key
            if key in self.store: results[name] = self.store[key]; continue            # done before: nothing is calculated twice
            for attempt in range(1, tries + 1):
                self.calls.append(name)
                try: value = function(day, *[results[n] for n in needs]); break
                except TemporaryError:
                    if attempt == tries: raise
            self.store[key] = results[name] = value                                    # stored only after complete success
        return keys, results

shaky = {"left": 1}; live = {"model": "model of Sunday"}
def collect(day):
    if shaky["left"]: shaky["left"] -= 1; raise TemporaryError("storage did not answer")
    return {"rows": 1_000_000, "clicks": 50_000} if day != "Wed" else {"rows": 1_000_000, "clicks": 0}
def validate(day, data):
    rate = data["clicks"] / data["rows"]
    if not .02 < rate < .10: raise StopPipeline(f"click rate {rate:.3f} is outside 0.02 to 0.10")
    return "ok"
def train(day, data, checked): return {"name": f"model of {day}", "loss": .200 if day != "Tue" else .231}
def evaluate(day, model):
    if model["loss"] > .205: raise StopPipeline(f"loss {model['loss']} is worse than the allowed 0.205")
    return model["loss"]
def release(day, model, score): live["model"] = model["name"]; return "released"

p = Pipeline()
p.task("collect", [], collect); p.task("validate", ["collect"], validate); p.task("train", ["collect", "validate"], train)
p.task("evaluate", ["train"], evaluate); p.task("release", ["train", "evaluate"], release)
for day in ["Mon", "Mon", "Tue", "Wed"]:
    p.calls = []
    try: p.run(day); end = "finished"
    except StopPipeline as why: end = f"stopped: {why}"
    print(f"{day}: calculated {p.calls or 'nothing'}; {end}; live: {live['model']}")
p.tasks[3][3], p.calls = "2", []; p.run("Mon")
print("new version of the evaluation, Monday again: calculated", p.calls)
```

| Run | What was calculated | End | Model in service |
|---|---|---|---|
| Monday | everything, collection twice because of a temporary error | finished | Monday |
| Monday again | nothing | finished | Monday |
| Tuesday | up to the evaluation | stopped, the loss is too high | Monday |
| Wednesday | up to the validation | stopped, no clicks in the data | Monday |
| Monday, new evaluation code | only evaluation and release | finished | Monday |

The table shows the behaviour that we want: on Tuesday and Wednesday, something went wrong, and the readers noticed nothing. A result is stored only after its task has succeeded completely, so a half-finished result can never be found by the next task.

Look critically at the last row. Suppose that the model of Thursday is already in service, and somebody then starts the backfill of Monday. Our program would release the *old* model again. In a real system, the release therefore checks that the candidate is newer than the live model, and backfills run without the release task. For large systems, one adds a store for the state of each task, so that the pipeline survives a crash of its own computer, a time limit for each task, and limits per team, so that one large backfill does not block the nightly runs of others.

### Retraining cadence

How often should the model be trained again? Four quantities decide this. The first is how fast the world changes. We measure it with an experiment that needs only old data. Take a model that was trained some months ago, do not change it, and evaluate it on the data of each following week. The curve of its quality against its age is called the **decay curve**. The second quantity is how long we must wait for the correct answers. A click is known after minutes, a fraud perhaps after 60 days, and a model cannot be fresher than its labels (Chapter 72). The third is the cost of one training, and the fourth is the risk of one release, because every new model can contain a new mistake.

A rough calculation often settles the matter. If the quality falls by 1 percent per week, then with weekly training the model is on average half a week old and loses about half a percent, and at most 1 percent just before the next training. Daily training can gain no more than this. Is half a percent worth seven times as many trainings?

Typical answers differ by field. Recommendations and advertisements are trained daily or more often, because content and behaviour change quickly. Models for fraud and credit risk are often trained weekly or monthly, because their labels arrive slowly. A model that recognizes objects in pictures may need a new training only rarely, because cats look the same next year.

### The optimal retraining interval

We can turn the rough calculation into a formula. Let $T$ be the number of days between two trainings. Assume that the additional loss of a model grows by $g$ for each day of its age. This $g$ is the slope of the decay curve. Let $C$ be the cost of one training and release. To compare the two, both must have the same unit. We express $C$ in “loss-days”: a cost of 0.1 means that one training is as bad for us as an additional loss of 0.1 during one day.

If labels need $D$ days to arrive, then a new model is already $D$ days old when it goes into service, because its newest usable data are $D$ days old. Then it ages from $D$ to $D+T$ days before it is replaced. Its average age is $D+T/2$, and its average additional loss is $g\thinspace(D+T/2)$. The cost of the training is spread over $T$ days, which gives $C/T$ per day. The sum is

```math
K(T)=\frac CT+g\Big(D+\frac T2\Big).
```

The first term falls when we train less often, and the second grows. At the best $T$ the derivative is zero:

```math
K'(T)=-\frac{C}{T^2}+\frac g2=0\quad\Longrightarrow\quad T^\star=\sqrt{\frac{2C}{g}} .
```

At this point the two terms that depend on $T$ are equal: $C/T^\star=\sqrt{Cg/2}$ and $gT^\star/2=\sqrt{Cg/2}$. This is a useful check. If a team spends much more on trainings than it loses through old models, it trains too often.

The square root has practical consequences. If the world changes four times as fast, the best interval becomes half as long, and not a quarter. If a training becomes four times cheaper, for example because we start from yesterday's weights, the interval also becomes half as long. And the label delay $D$ does not appear in $T^\star$ at all. It only adds the cost $gD$, which no training schedule can remove. Whoever needs to react faster than the labels arrive must use fresh *inputs*, for example the number of clicks in the last hour (Chapter 73).

The formula assumed a straight line. Real decay curves often fall quickly at first and slowly later. The reasoning still works with a curve: train again when the loss that has accumulated since the last training, compared with a fresh model, exceeds the cost of a training.

The next program tests the formula. A linear model has $d=20$ weights, and the true weights wander randomly by a step of standard deviation $s=0.02$ per day. After $a$ days, each weight has moved by a random amount with variance $as^2$, so the sum of the squared distances is $ads^2$. The additional loss should therefore grow by $g=ds^2=20\cdot0.0004=0.008$ per day. With $C=0.1$, the formula gives $\sqrt{0.2/0.008}=5$ days.

```python
import numpy as np, math
# Retraining cadence. The true weights of a linear model drift as a random walk, so a model's excess
# squared error grows linearly with its age. Retraining every T days costs C (in the same units, per
# retraining); labels mature D = 2 days after the events. Average cost per day ~ C/T + g (D + T/2 + const).
rc_rng = np.random.default_rng(7501)
d, s, days, per_day, window, D = 20, 0.02, 400, 500, 7, 2
W = np.cumsum(rc_rng.normal(0, s, (days, d)), axis=0) + rc_rng.normal(0, 1, d)
X = rc_rng.normal(size=(days, per_day, d)); Y = np.einsum('tnd,td->tn', X, W) + rc_rng.normal(0, 1, (days, per_day))
def rc_fit(t):                                            # train on the last `window` days with mature labels
    lo = max(0, t - D - window); Xs = X[lo:t - D].reshape(-1, d); Ys = Y[lo:t - D].reshape(-1)
    return np.linalg.lstsq(Xs, Ys, rcond=None)[0]
def rc_excess(T, start=40):
    out, w = [], None
    for t in range(start, days):
        if (t - start) % T == 0: w = rc_fit(t)
        out.append(np.sum((w - W[t]) ** 2))               # excess squared error for unit-variance features
    return np.mean(out)
ages = np.arange(0, 30, 5)
curve = np.mean([[np.sum((rc_fit(t) - W[t + a]) ** 2) for a in ages] for t in range(50, 350, 15)], axis=0)
print("excess error by model age, averaged over 20 models:", ", ".join(f"{a} d: {v:.3f}" for a, v in zip(ages, curve)),
      f"; fitted slope {np.polyfit(ages, curve, 1)[0]:.4f} per day")
g = d * s ** 2                                            # predicted growth per day: E||W_t+a - W_t||^2 = d s^2 a
C = 0.1                                                   # cost of one retraining, in excess-error-days
print(f"predicted growth g = d s^2 = {g:.4f} per day; optimal interval sqrt(2C/g) = {math.sqrt(2 * C / g):.1f} days")
for T in [1, 3, 5, 7, 14, 28]:
    e = rc_excess(T)
    print(f"retrain every {T:2d} days: mean excess error {e:.4f}, plus retraining cost {C / T:.4f}, total {e + C / T:.4f}")
```

The measured slope is 0.0084 per day, close to the 0.0080 of the calculation. The costs per day are:

| Training every … days | Additional loss | Cost of training | Sum |
|---|---|---|---|
| 1 | 0.0482 | 0.1000 | 0.1482 |
| 3 | 0.0572 | 0.0333 | 0.0905 |
| 5 | 0.0653 | 0.0200 | **0.0853** |
| 7 | 0.0741 | 0.0143 | 0.0884 |
| 14 | 0.1029 | 0.0071 | 0.1100 |
| 28 | 0.1598 | 0.0036 | 0.1634 |

The minimum is at five days, as predicted. Notice also how flat the curve is near the minimum. Between 3 and 7 days, the costs differ by only 6 percent. So a rough estimate of $g$ and $C$ is enough, and one may choose a convenient interval such as “every Sunday night”. The errors at both ends are expensive.

### Release gates are statistical tests

A **gate** is an automatic rule such as “the new model may be at most 0.2 percentage points worse than the old one”. The measurement is made on a limited number of examples, so it contains chance. A good model can fail a gate through bad luck. A gate is therefore a statistical test, and it can make the two errors of every test. It can block a good model (a false alarm), and it can let a bad one pass.

Suppose that each gate blocks a good model with probability $\alpha=0.05$. It lets the model pass with probability 0.95. If there are $k$ gates that depend on independent data, all of them must let it pass, which happens with probability $0.95^k$. So a good model is blocked with probability

```math
1-(1-\alpha)^k .
```

For one gate this is 5 percent, for five gates 23 percent, and for twenty gates 64 percent. A team that adds a new gate after every incident reaches this point sooner or later. Then people learn to press the button “release anyway”, and the gates have lost their meaning.

One remedy is to make each gate less nervous. If each gate uses the level $\alpha/k$, the probability of a false alarm in total is at most $k\cdot\alpha/k=\alpha$, because the probability that at least one of several events happens is never larger than the sum of their probabilities. This is the **Bonferroni** rule. It holds for dependent gates too. (With five or twenty independent gates the exact value is 0.049.) Gates that measure similar things tend to fail together, so in reality the total number of false alarms is smaller than the formula for independent gates says.

A less nervous gate misses more real problems, unless it gets more data. How many examples are needed? Compare the two models on the same examples, and let $\sigma$ be the standard deviation of the *difference* of their losses on one example. The mean of $n$ differences has the standard deviation $\sigma/\sqrt n$. We raise an alarm if the measured mean is larger than $z_{1-\alpha}\thinspace\sigma/\sqrt n$, where $z_{0.95}=1.645$ is the value that a normal variable exceeds with probability 5 percent. If the true worsening is $\delta$, the measured mean varies around $\delta$. To raise the alarm with probability $1-\beta$, for example 80 percent, the distance between $\delta$ and the limit must be $z_{1-\beta}\thinspace\sigma/\sqrt n$ with $z_{0.8}=0.842$. So

```math
\delta=(z_{1-\alpha}+z_{1-\beta})\frac{\sigma}{\sqrt n}\quad\Longrightarrow\quad n=\frac{(z_{1-\alpha}+z_{1-\beta})^2\sigma^2}{\delta^2}.
```

For $\sigma=0.2$ and $\delta=0.002$ we get $n=2.487^2\cdot0.04/0.000004\approx62{,}000$ examples. Half the $\delta$ needs four times as many. Chapter 74 explains why the comparison should be made on the same examples: the two models find the same examples difficult, so the difference varies much less than each loss alone.

In practice, I would have few gates that block, each for something that really matters: the main measure, the calibration, two or three important groups, the speed. All others only write a report. And I would count how often a gate blocks a model that later turns out to be fine. If the nightly pipeline stops every fourth day for nothing, this is a defect like any other.

### Starting from yesterday or from zero

The nightly training can begin with yesterday's weights and see only the new data. This is a **warm start**. It is cheap, and the new model behaves similarly to the old one, which makes the release less risky. But small errors are passed on from each generation to the next. After 200 nights, the model has seen every example once, in the order of time, and nobody knows whether it is still close to the model that a proper training on all data would give. So one also trains **from zero** (from scratch) at longer intervals, for instance every Sunday with the data of 90 days. This removes inherited errors. It also proves that the whole pipeline still works from the beginning, which is comforting to know on the day when yesterday's weights are lost.

A model that is trained only on the newest data forgets the older ones. This is called **catastrophic forgetting**. If the training of the news app sees only a week with football championships, it becomes worse at everything else. The usual remedy is **replay**: each batch contains, say, 80 percent new examples and 20 percent that were drawn from the past year.

One can go further and update the model continuously, minutes after each event. This is **online training**. For a news app the gain is clear, because an article that is one hour old gets its own learned numbers while it is still interesting. The price is that every safety station must now work continuously, too. Late clicks look like missing clicks. The training feeds on the consequences of its own decisions. An error in the logging reaches the service within minutes. Therefore one checks each update on the newest data, limits how far a weight may move in one hour, and keeps the last good version ready. Monolith, a system of ByteDance (2022), is built for this purpose. It keeps a separate table row for every identifier, without letting two of them share a row by accident, and removes rows that are rare or have expired. Its authors also report that they gave up some reliability in exchange for learning in real time.

### Reproducibility

Three weeks later someone asks: “Why does this model behave so strangely, and can we build it again?” We can answer only if everything that determines the model was recorded. This is a longer list than “the random seed”. It contains the names of the data snapshots, the definitions of the features, the version of the program and of all libraries, the settings, the seeds of all random generators, the type of the hardware and the number of machines. A tool for **experiment tracking** stores these, together with the curves of the losses and the resulting files, for every run, including the failed ones.

Suppose we have recorded everything and start the same training again. Do we get the same weights, bit by bit? Often not, and the reason is worth understanding. Computers round after each addition. With 32-bit numbers, $(1+10^8)-10^8$ gives 0, because the 1 is lost when it is added to the large number, but $1+(10^8-10^8)$ gives 1. The result of a sum depends on the order of the additions. When several machines add their gradients, the order depends on the number of machines and on the way the data travel. Some programs on the accelerator also add in the order in which parallel parts happen to finish. Tiny differences appear, and thousands of later steps enlarge them.

PyTorch says openly in its documentation that identical results are not guaranteed between versions, platforms, or CPU and GPU, even with the same seeds. It offers a switch, `torch.use_deterministic_algorithms`, that chooses repeatable methods or reports an error if there is none. They are often slower. This is worth it for tests and for the search for errors, on the same machines.

For normal work, one asks for less: **statistical reproducibility**. A second run should land within the usual scatter. To know the scatter, train the same configuration with five different seeds. If the five results lie between 71.2 and 71.8, then a repeated run with 71.3 is fine, and an “improvement” from 71.4 to 71.6 means nothing.

### Hyperparameter tuning

The learning rate, the batch size and the number of layers are not learned. Somebody has to choose them, and they are called **hyperparameters**. In a large company, trying them out is a service of its own. It starts many trainings, called **trials**, records the results, and stops the hopeless ones early.

Stopping early is the main source of savings. Take 27 settings. Training each for the full 27 hours costs $27\cdot27=729$ hours. With **successive halving**, here with a factor of 3, we train all 27 for one hour. The best 9 continue until they have 3 hours, the best 3 until 9 hours, and the best one until 27 hours. The additional hours are

```math
27\cdot1+9\cdot2+3\cdot6+1\cdot18=81 .
```

This is a ninth of the full cost. The danger is a setting that begins slowly and wins at the end, for example one with a small learning rate. **Hyperband** (Li et al., 2016) reduces this danger. It runs several such tournaments side by side, some with many trials that are stopped early and some with few that are allowed to run long. The other well-known idea is **Bayesian optimization**. From the results so far it estimates, for each untested setting, how good it could be and how uncertain this is, and it chooses the next trial accordingly.

For a very large model, even 81 hours of the whole cluster are too expensive. There one tunes a small model and transfers the settings to the large one. This works only if the best settings do not change with the size. With the usual way of initializing networks they do change. A different scaling of the initial weights and learning rates, called **μP** (maximal update parametrization), keeps many of the best settings stable when the model grows. Its authors tuned a model with 40 million weights, transferred the settings to one with 6.7 billion, and report better results than the published ones of a model of that size, with a tuning cost of 7 percent of the cost of the training (Yang et al., 2022).

## Memory: what must fit

The small model of the news app fits on any machine. Now we turn to the language model with 7 billion weights. Our machines are servers with 8 accelerators each, and every accelerator has 80 GB of memory. The first question of every large training is whether this is enough. (We count decimal gigabytes here, 1 GB = $10^9$ bytes.)

### Sixteen bytes per parameter

It is tempting to calculate “7 billion weights, 2 bytes each, so 14 GB, and it fits easily”. This is the memory for *using* the model. For the training, four things are stored for each weight.

The weight itself is stored as a 16-bit number, which takes 2 bytes. The multiplications use this version, because accelerators are fastest with short numbers. The gradient takes another 2 bytes. Then there is a second copy of the weight with 32 bits, 4 bytes, called the **master weight**. We need it because a 16-bit number is too coarse for small updates, as we will see in the section on numerical stability. Finally, Adam's two running averages take 4 bytes each, together 8. The sum is

```math
2+2+4+8=16\text{ bytes per parameter}.
```

For $P=7\cdot10^9$ parameters this makes 112 GB, more than one accelerator has. For 100 billion parameters it makes 1.6 TB, the memory of twenty accelerators, and we have not yet processed a single token.

Is “16 bytes” a law of nature? No. If the gradients are kept with 32 bits, it is 18 bytes, or 126 GB for our model. An optimizer that keeps only one running average, such as Lion, needs 12. If a large part of the weights is frozen and only small additional matrices are trained (LoRA), the frozen part needs only its 2 bytes, and the 16 bytes apply to the few trained weights. In an interview, I would name the four parts and add them up, and not quote the result as a rule. The interviewer can then change an assumption, and you simply change one term.

### Activations

The second large item is the activations, the intermediate results that the backward pass needs. Unlike the weights, they grow with the amount of data that is processed at once.

For a language model we can count them. Let $s$ be the number of tokens in a sequence, $b$ the number of sequences in the micro-batch, and $h$ the length of the vector that represents one token. One vector for each token then means $sbh$ numbers, or $2sbh$ bytes with 16 bits. Korthikanti et al. (2022) go through a classic transformer layer and list what the backward pass needs, including the masks of dropout with one byte per number:

| Part of the layer | What is kept | Bytes |
|---|---|---|
| Attention | the input (2), queries and keys (4), values (2), input of the last matrix (2), one mask (1) | $11\thinspace sbh$ |
| Attention scores | probabilities (2), mask (1), result after dropout (2), each $s\times s$ for $a$ heads | $5\thinspace as^2b$ |
| Feed-forward part | inputs of the two matrices (2 + 8), input of the nonlinear function (8), one mask (1) | $19\thinspace sbh$ |
| Two normalizations | their inputs (2 + 2) | $4\thinspace sbh$ |

The numbers 8 appear because the inner vector of the feed-forward part is four times as long. Together,

```math
M_{\text{layer}}=34\thinspace sbh+5\thinspace as^2b=sbh\Big(34+\frac{5as}{h}\Big).
```

Take a model of about our size, with $h=4096$, 32 layers and $a=32$ heads, and one sequence of $s=4096$ tokens. Then $sbh=16.8$ million. The first term gives 0.57 GB per layer and the second 2.68 GB. For 32 layers this makes 18 GB and 86 GB.

The second term is remarkable. It grows with $s^2$, so a sequence of double length needs four times as much. But it can be avoided. The attention scores are needed only for a moment, and they can be recalculated in small tiles in the fast memory of the chip. This is the idea of FlashAttention (Chapter 39). It removes the term $5as^2b$ from the memory. It does not remove the multiplications: each token still looks at each other token, so double length still means four times as many operations in the attention. In what follows, we assume such an implementation and count 18 GB per sequence.

Our formula describes a classic layer. A modern layer without dropout and with another feed-forward part has other constants. The way of counting stays the same: go through the layer and ask for each operation what its derivative needs.

### Activation checkpointing: remember less, calculate more

What if 18 GB are still too much? We can forget activations and calculate them again when they are needed. This method is called **activation checkpointing**. (The word has nothing to do with the checkpoints on the disk that protect against failures. The two should be kept apart in an interview.)

Think of a network with $n$ layers in a chain. During the forward pass we keep the activations only at the borders of $k$ segments of $n/k$ layers each. The backward pass begins with the last segment. We take the stored input of this segment, repeat its forward pass, and now have all $n/k$ activations inside it. We use them, forget them, and go to the segment before. So at any moment we store about

```math
k+\frac nk
```

vectors instead of $n$. The derivative with respect to $k$ is $1-n/k^2$, which is zero for $k=\sqrt n$. The memory is then $2\sqrt n$. For 64 layers it is 16 instead of 64.

And what does it cost? Count a forward pass as one unit of work. The backward pass takes about two units, because each matrix multiplication of the forward pass leads to two in the backward pass, one for the gradient of the weights and one for the gradient of the input. Without checkpointing a step costs $1+2=3$ units, and with it $1+1+2=4$, one third more.

The following program does this for a small network of 64 layers, written with matrices only, so that nothing is hidden. It counts the largest number of vectors that exist at the same time, and it compares the gradients.

```python
import numpy as np
cp = np.random.default_rng(7511); n_layers, width = 64, 16
Ws = [cp.normal(0, 1 / np.sqrt(width), (width, width)) for _ in range(n_layers)]; start = cp.normal(size=width)
layer = lambda W, a: np.tanh(W @ a)
def gradients(segments):                       # keep only the input of each segment; recompute the inside during the backward pass
    ends = np.linspace(0, n_layers, segments + 1).astype(int); kept, a, layer_runs, most = [], start, 0, 0
    for s in range(segments):
        kept.append(a)
        for i in range(ends[s], ends[s + 1]): a = layer(Ws[i], a); layer_runs += 1
    g, grads = a.copy(), [None] * n_layers     # loss = 1/2 |output|^2, so the gradient of the output is the output itself
    for s in reversed(range(segments)):
        inside = [kept[s]]
        for i in range(ends[s], ends[s + 1]): inside.append(layer(Ws[i], inside[-1])); layer_runs += segments < n_layers
        most = max(most, len(kept[:s]) + len(inside))                               # vectors in memory at this moment
        for i in reversed(range(ends[s], ends[s + 1])):
            d = g * (1 - inside[i - ends[s] + 1] ** 2); grads[i] = np.outer(d, inside[i - ends[s]]); g = Ws[i].T @ d
    return grads, most, layer_runs
reference = gradients(1)[0]                    # with one segment, everything is stored after one (repeated) forward pass
for k in (1, 2, 4, 8, 16, 32):
    g, most, runs = gradients(k); same = all(np.array_equal(a, b) for a, b in zip(g, reference))
    print(f"{k:2d} segments of {n_layers // k:2d} layers: at most {most:2d} stored vectors, {runs} layer evaluations, same gradients: {same}")
```

| Segments | Stored vectors at most | Same gradients |
|---|---|---|
| 1 | 65 | yes |
| 2 | 34 | yes |
| 4 | 20 | yes |
| 8 | 16 | yes |
| 16 | 20 | yes |
| 32 | 34 | yes |

The minimum lies at 8 segments, the root of 64, and the gradients agree in every bit. The program always counts 128 layer evaluations, twice the 64 of a normal forward pass. (With one segment, the repetition is of course unnecessary. The program does it only to keep the code short.)

For a transformer one usually keeps the input of every layer and recalculates its inside. This leaves $2sbh$ bytes per layer, about 1 GB for our whole model instead of 18. An interesting compromise is to repeat only the parts that are large in memory and cheap to calculate, which is exactly the attention scores. This **selective** recomputation is the proposal of Korthikanti et al. If FlashAttention is used, this part is already solved.

Accumulation and checkpointing both save activation memory, and they work in different ways. Accumulation makes the micro-batch smaller. Checkpointing reduces the memory for each example of the micro-batch. They can be combined.

### The rest, and why a job fails although the sum fits

There are further items. While a layer calculates, it needs temporary space. Messages to other machines need buffers. The software itself takes a few gigabytes. So the complete list is

```math
M_{\text{peak}}=M_{\text{weights}}+M_{\text{gradients}}+M_{\text{optimizer}}+M_{\text{activations}}+M_{\text{temporary}}+M_{\text{messages}}+M_{\text{software}} .
```

The word “peak” is important. Not all items are large at the same time, and what counts is the worst moment. A job with an average of 60 GB that needs 81 GB for a millisecond is stopped on an 80 GB device.

There is one more trap, **fragmentation**. Suppose that 8 GB are free, but as eight separate holes of 1 GB each. A request for a connected piece of 2 GB fails, although the sum of the free memory is four times as large. Therefore one plans some reserve and looks at two numbers in the measurement: the memory used by tensors, and the memory that the allocator has reserved. If the second is much larger, fragmentation is a suspect.

Two answers to “out of memory” sound natural and are often wrong. The first is “use a smaller batch”. This reduces only the activations. If weights and optimizer already take 78 of 80 GB, even a batch of one example may fail. The second is “use more accelerators”. If each of them holds a complete copy of the model, a thousand copies need the same memory per device as one. Before proposing a remedy, ask which item of the list is the large one.

A last remedy is **offloading**. The optimizer state is used only once per step, so it can lie in the ordinary memory of the server and travel to the accelerator when it is needed. With 84 GB of optimizer state and a connection of 50 GB/s (assumed), the way there and back takes $2\cdot84/50=3.4$ seconds. If a step takes 0.3 seconds, this destroys the speed. If the step takes a minute, because many micro-batches are accumulated, nobody notices.

### Practice budgeting sharded state and a live peak

**The task.** A training has 1.6 TB of weights, gradients and optimizer state. We cut this state into 64 equal parts, one for each accelerator. Each part has $1600/64=25$ GB, and the devices have 80 GB. Does it fit?

**First thoughts.** The 25 GB are only what is stored permanently. To calculate with a layer, its complete weights must be gathered from the other devices for a moment. Suppose that the largest such moment adds 14 GB. Suppose also that the activations take 40 GB, and temporary space and messages take 5 GB, all at the same time. The peak is $25+14+40+5=84$ GB. It does *not* fit, although the permanent part looks so small.

**What can we change?** If the program gathers two layers in advance, so that the next one is ready, then gathering only one saves up to 7 GB, and the peak is about 77. The price may be waiting time. Or we recalculate some activations. Each change should be made alone and measured, because each costs time in another way.

**The time of the same step.** A measurement shows 50 ms for the forward pass, 100 ms for the backward pass, and 80 ms for communication. One after the other, this takes 230 ms. If the communication could run completely in parallel with the backward pass, the step would take $50+\max(100,80)=150$ ms. This is a lower limit for this simple schedule and not a prediction. The gradients of the first layers are ready only at the very end of the backward pass, and their communication cannot start earlier. So one draws the real start and end times on a common time axis before promising 150 ms.

## Choosing a parallelism strategy

Our model needs 112 GB before any activation, and one accelerator has 80. The work must be divided. There are several ways to divide it, and each way answers two questions differently: What does each machine keep? And what must the machines tell each other, and when? If you can answer these two questions for a method, you understand it.

The order of this section is also the order of a decision. We begin with the simplest method and leave it only when it fails.

### Data parallelism: the same model, different examples

In **data parallelism**, every accelerator keeps a complete copy of the model. The batch is divided, and each copy works on its own part. This is accumulation again, but in space instead of time: the micro-batches run at the same moment on different machines instead of one after the other on the same machine.

Take our four examples and give each to one of four workers. They calculate the gradients $-1$, $0$, $-18$ and $-16$. If each worker now updated its own copy with its own gradient, there would be four different models. So before the update, the workers calculate the mean of their gradients, $-8.75$, and all of them use this number. Their copies were equal before the step, and they make the same update, so they are equal afterwards. The result is that of a single machine with the full batch, up to rounding. In PyTorch this method is called DDP, `DistributedDataParallel`.

The operation “everybody has a number, and afterwards everybody has the sum” is called an **all-reduce**. If we divide the sum by the number of workers, we get the mean. Here the two mistakes of accumulation return in a new dress. DDP already divides by the number of workers. Whoever divides again gets gradients that are too small by this factor. And if the workers have different numbers of tokens, the mean of their means is not the mean over all tokens.

A good rule for the beginning is: **if the model fits on one accelerator, use data parallelism.** It is simple, each device does useful work on its own examples, and the machines speak only once per update.

### How to add numbers on many machines

How is the all-reduce done? The simple idea is that all send their gradients to one machine, which adds them and sends the result back. With $N$ workers and a gradient of $S$ bytes, this machine must receive $(N-1)\thinspace S$ bytes. For our model, $S=14$ GB. With 64 workers and a connection of 50 GB/s, the receiving alone takes $63\cdot14/50=17.6$ seconds, while all others wait.

The **ring all-reduce** distributes this work evenly. Imagine three workers A, B and C sitting in a circle. Each has a list of three numbers, and each sends only to its right neighbour:

| Worker | List |
|---|---|
| A | 1, 2, 3 |
| B | 10, 20, 30 |
| C | 100, 200, 300 |

In the first half, sums travel around the circle. A sends its first number, 1, to B, who adds it to 10 and gets 11. At the same moment, B sends its second number, 20, to C, who gets 220, and C sends its third number, 300, to A, who gets 303. In the next step, each passes on the sum that it has just calculated. A sends 303 to B, who gets 333. B sends 11 to C, who gets 111. C sends 220 to A, who gets 222. Now each worker has one finished sum. This half is called a **reduce-scatter**: the sums are complete, but scattered.

In the second half, the finished sums travel. After two more steps of passing them on, everybody has 111, 222 and 333. This half is called an **all-gather**.

Let us count. The list is cut into $N$ parts of $S/N$ bytes. Each half has $N-1$ steps, and in each step every worker sends one part. So every worker sends

```math
2\thinspace(N-1)\cdot\frac SN=2\thinspace\frac{N-1}{N}\thinspace S
```

bytes. For large $N$ this approaches $2S$ and *does not grow further*, however many workers there are. If $B$ is the number of bytes that a worker can send per second, and $\alpha$ the time that passes before a message starts to arrive, the time is

```math
T_{\text{all-reduce}}\approx2\thinspace\frac{N-1}{N}\thinspace\frac SB+2\thinspace(N-1)\thinspace\alpha .
```

The first term is the transport of the data and the second the waiting at the start of the $2(N-1)$ steps. The first hardly depends on $N$, which is the reason why data parallelism works with many machines. The second grows with $N$.

```python
import numpy as np
def ring_all_reduce(vectors):
    N = len(vectors); chunks = [np.array_split(v.astype(float), N) for v in vectors]; sent = np.zeros(N); steps = 0
    for t in range(N - 1):                                       # first half: sums travel around the ring
        packets = [(r, (r - t) % N, chunks[r][(r - t) % N].copy()) for r in range(N)]       # everybody sends at the same time
        for r, c, data in packets: chunks[(r + 1) % N][c] += data; sent[r] += data.size
        steps += 1
    for t in range(N - 1):                                       # second half: the finished sums travel around the ring
        packets = [(r, (r + 1 - t) % N, chunks[r][(r + 1 - t) % N].copy()) for r in range(N)]
        for r, c, data in packets: chunks[(r + 1) % N][c] = data; sent[r] += data.size
        steps += 1
    return [np.concatenate(c) for c in chunks], sent, steps
out, sent, steps = ring_all_reduce([np.array([1, 2, 3]), np.array([10, 20, 30]), np.array([100, 200, 300])])
print("three workers:", out[0], out[1], out[2], "sent per worker", sent, "steps", steps)
ar = np.random.default_rng(7512)
for N in (4, 16, 64):
    v = [ar.normal(size=6400) for _ in range(N)]; out, sent, steps = ring_all_reduce(v)
    assert all(np.allclose(o, sum(v)) for o in out)
    print(f"{N:2d} workers: each sends {sent.max() / 6400:.3f} vectors in {steps:3d} steps; a central worker would receive {N - 1} vectors")
seconds = lambda S, N, B=50e9, alpha=10e-6: (2 * (N - 1) / N * S / B, 2 * (N - 1) * alpha)
for name, size, times in (("one message of 14 GB", 14e9, 1), ("560 buckets of 25 MB", 25e6, 560), ("one million of 14 kB", 14e3, 10 ** 6)):
    data, wait = seconds(size, 64); print(f"{name:21s} on 64 workers: moving {data * times:.2f} s, starting {wait * times:8.3f} s")
```

The first line confirms our small example. Each worker has sent 4 numbers in 4 steps. For 64 workers, each sends 1.97 times its vector, while a central machine would receive it 63 times. The last lines compare three ways to send 14 GB, with 50 GB/s and 10 microseconds per step as assumptions:

| How the 14 GB are sent | Transport | Waiting at the starts |
|---|---|---|
| One message | 0.55 s | 0.001 s |
| 560 messages of 25 MB | 0.55 s | 0.7 s |
| One million messages of 14 kB | 0.55 s | 1,260 s |

A model has thousands of separate weight matrices. If each gradient were sent alone, the starts would cost more than the data. Therefore the gradients are collected in **buckets**. PyTorch uses 25 MiB by default. The table assumes that the messages follow one another. In practice several buckets travel at the same time, which hides a part of the waiting. For very many machines one also uses other patterns, such as trees with only about $\log_2N$ steps, or first adds within each server and then between the servers. Chapter 41 derives them.

### Hiding the communication

Half a second of communication is a lot if the calculation takes one second. But the two can overlap. The backward pass goes from the last layer to the first, so the gradients of the last layers are ready early. As soon as a bucket is full, its all-reduce can start, while the accelerator continues with the earlier layers. If the backward pass takes longer than the communication, the communication costs almost nothing. We say that it is hidden. What remains visible at the end is called **exposed** communication.

When is it hidden? A useful rule follows from three simple numbers. The forward and backward pass of a dense language model need about $6P$ operations per token: 2 per weight for the forward pass (one multiplication and one addition) and 4 for the backward pass. Let each device process $n$ tokens per update and perform $F$ operations per second. The backward pass takes $4Pn/F$ seconds. The gradients have $2P$ bytes, so the all-reduce takes about $2\cdot2P/B=4P/B$ seconds. It is hidden if

```math
\frac{4P}{B}\le\frac{4Pn}{F}\quad\Longleftrightarrow\quad n\ge\frac FB .
```

The number of weights has cancelled. What counts is only how many tokens each device processes between two exchanges. With $F=0.4\cdot10^{15}$ operations per second and $B=50\cdot10^9$ bytes per second, the limit is 8,000 tokens. A bigger model has more to send, but also more to calculate in the same proportion. Very small models nevertheless scale worse in practice. They finish their calculation so quickly that the fixed costs, such as the starts of the messages and the overhead of the software, take most of the step.

The first part of the following program calculates the memory of a design that we will discuss later. The second part checks our rule for the model with 7 billion weights on 512 accelerators.

```python
import numpy as np
rng = np.random.default_rng(7)

# 1. Model-state memory per GPU for a 100B model under TP x PP x DP with ZeRO-1.
P, tp, pp, dp = 100e9, 8, 8, 16
params_and_grads = P * (2 + 2) / (tp * pp)                 # bf16 weights + grads, sharded by TP x PP
master_and_adam = P * (4 + 4 + 4) / (tp * pp * dp)          # fp32 master + two moments, also sharded by DP
print(f"per GPU: weights+grads {params_and_grads/1e9:.2f} GB, optimizer state {master_and_adam/1e9:.2f} GB")
print(f"without any sharding: {16 * P / 1e12:.1f} TB of model state")

# 2. Data-parallel step time: ring all-reduce of gradients, overlapped with backward.
def step_time(params, n_gpus, tokens_per_gpu, flops_per_s=0.4e15, bw=50e9, alpha=10e-6):
    compute = 6 * params * tokens_per_gpu / flops_per_s
    backward = compute * 2 / 3
    grad_bytes = 2 * params
    comm = 2 * (n_gpus - 1) / n_gpus * grad_bytes / bw + 2 * (n_gpus - 1) * alpha * 0.01   # latency amortized by buckets
    exposed = max(0.0, comm - backward)
    return compute + exposed, compute, comm

for tokens in [65_536, 16_384, 4_096]:
    t, c, m = step_time(7e9, 512, tokens)
    print(f"7B model, 512 GPUs, {tokens:6d} tokens/GPU: compute {c:5.2f} s, all-reduce {m:4.2f} s, "
          f"efficiency {c / t:.2f}")
```

| Tokens per device | Calculation | All-reduce | Efficiency |
|---|---|---|---|
| 65,536 | 6.88 s | 0.56 s | 1.00 |
| 16,384 | 1.72 s | 0.56 s | 1.00 |
| 4,096 | 0.43 s | 0.56 s | 0.61 |

Above 8,000 tokens, the communication is hidden, and below it is exposed. This explains a common disappointment. A team keeps the global batch fixed and uses ever more machines. Each machine then has fewer tokens, the communication stays the same, and suddenly the additional machines bring almost nothing.

This also shows a second benefit of accumulation. With four micro-batches per update, the workers need to exchange gradients only once, after the last one. Each device then calculates four times as long per exchange. In PyTorch, the context `no_sync()` switches off the exchange for the first three. Forgetting it does not change the result, but it costs four times the communication.

Could we simply send less? Gradients can be sent with 16 bits instead of 32, which halves the bytes. Stronger **compression** sends only the largest entries or only a few bits per number. But the packing and unpacking takes time, and the lost information can slow down the learning. Fewer bytes are not automatically fewer seconds, so the complete training has to be measured.

### When the copies do not fit: sharding the state

For our model with 112 GB per copy, data parallelism in its simple form is impossible. Look at what eight copies store, though. All eight hold the same optimizer state, and this is a waste, because one copy of it would be enough for everybody. This is the observation behind **ZeRO** (Rajbhandari et al., 2020). It cuts the state into $N$ parts, called **shards**, and gives each worker one of them.

ZeRO has three stages. In stage 1 only the optimizer state (12 bytes per parameter) is divided. Remember the two halves of the ring. After the reduce-scatter, each worker owns one finished part of the gradient. It updates exactly this part of the weights with its part of the optimizer state. Then an all-gather distributes the new weights. The communication is the same as before, and the memory falls from 112 to $28+84/8=38.5$ GB. In the laboratory at the end of the chapter, we will write exactly this.

Stage 2 also divides the gradients. Stage 3 divides everything, so that a worker permanently holds only $16P/N$ bytes, here 14 GB. But then a worker cannot calculate even one layer, because it has only an eighth of its weights. So immediately before a layer is needed, its weights are gathered from all workers, used, and thrown away again. The same happens once more in the backward pass, and the gradients are reduce-scattered. Compare the bytes: DDP needs two transports of the size of the model (the two halves of the all-reduce), and stage 3 needs three. So stage 3 sends about 1.5 times as much. FSDP, `FullyShardedDataParallel`, is PyTorch's version of this idea.

To avoid waiting, the weights of the next layer are gathered while the present one calculates. This is called **prefetching**. If we fetch only one layer ahead, a slow network can still make us wait. If we fetch three ahead, four complete layers lie in memory. So the distance is a compromise between waiting and memory.

Is stage 3 always slower than DDP, because it sends more? No. The saved memory can be used for a larger micro-batch, which the accelerator processes more efficiently. One should compare the best setting of each method, and not both with the same micro-batch.

With a thousand workers, every gathering would involve the whole cluster, and the slowest connection would decide. Then one forms groups, for example of 64 workers. The state is divided within each group, and the groups are copies of each other. This is **hybrid sharding**.

A small planning program shows the numbers of this section and of the next ones. It adds the permanent state, the weights of two gathered layers for stage 3, the activations without attention scores, and a reserve of 6 GB. The columns `tp`, `pp` and `dp` say into how many parts the model is cut in the two ways that follow, and how many copies there are.

```python
GB = 1e9
def plan(params, layers, hidden, seq, micro, tp, pp, dp, zero, gpus_per_server=8, room=80 * GB, reserve=6 * GB):
    here = params / (tp * pp)                                    # parameters of one model part
    state = here * ((2 + 2 + 12) if zero == 0 else (2 + 2 + 12 / dp) if zero == 1 else (2 + 2 / dp + 12 / dp) if zero == 2 else 16 / dp)
    gather = 2 * 2 * params / layers / tp if zero == 3 else 0    # stage 3: the 16-bit weights of two layers exist in full
    acts = 34 * seq * micro * hidden / tp * layers / pp * (pp if pp > 1 else 1)         # up to pp micro-batches wait in a pipeline
    sent = (3 if zero == 3 else 2) * (dp - 1) / dp * 2 * here    # bytes per worker and optimizer step among the data-parallel copies
    return state, gather, acts, state + gather + acts + reserve, sent
print("7 billion parameters, 32 layers, 4096 tokens, micro-batch 1 (GB per device)")
for name, tp, pp, dp, zero in [("DDP, 8 copies", 1, 1, 8, 0), ("ZeRO stage 1", 1, 1, 8, 1), ("ZeRO stage 2", 1, 1, 8, 2), ("ZeRO stage 3 / FSDP", 1, 1, 8, 3)]:
    s, g, a, peak, sent = plan(7e9, 32, 4096, 4096, 1, tp, pp, dp, zero)
    print(f"  {name:20s} state {s / GB:6.1f}  gathered {g / GB:4.1f}  activations {a / GB:5.1f}  peak {peak / GB:6.1f} {'fits' if peak < 80 * GB else 'too large':9s} sent per step {sent / GB:5.1f}")
print("100 billion parameters, 96 layers, 1024 devices")
for name, tp, pp, dp, zero in [("FSDP over all", 1, 1, 1024, 3), ("tensor 8, FSDP 128", 8, 1, 128, 3), ("8 x 8 x 16, stage 1", 8, 8, 16, 1)]:
    s, g, a, peak, sent = plan(100e9, 96, 9216, 4096, 1, tp, pp, dp, zero)
    print(f"  {name:20s} state {s / GB:6.1f}  gathered {g / GB:4.1f}  activations {a / GB:5.1f}  peak {peak / GB:6.1f} {'fits' if peak < 80 * GB else 'too large':9s} sent per step {sent / GB:5.1f}")
```

| 7 billion parameters on 8 devices | State | Peak | Fits in 80 GB? | Sent per update |
|---|---|---|---|---|
| DDP | 112.0 GB | 136.3 GB | no | 24.5 GB |
| ZeRO stage 1 | 38.5 GB | 62.8 GB | yes | 24.5 GB |
| ZeRO stage 2 | 26.2 GB | 50.5 GB | yes | 24.5 GB |
| ZeRO stage 3 (FSDP) | 14.0 GB | 39.1 GB | yes | 36.8 GB |

Sharding the state does not help against large activations. If the state has shrunk to 20 GB per device but the activations take 70, the 80 GB are still exceeded. Then we need smaller micro-batches, shorter sequences, recomputation, or one of the next two methods.

### Tensor parallelism: cutting a matrix

What if a single layer is too large, or if we have so many machines that each would get too little work from data parallelism? Then several machines must work on the same example. In **tensor parallelism**, each matrix is cut into pieces.

There are two ways to cut. Take the input row $(1,1)$ and the matrix

```math
W=\begin{pmatrix}1&2\cr3&4\end{pmatrix},\qquad(1,1)\thinspace W=(4,6).
```

If we cut $W$ into *columns*, worker A gets the column $(1,3)$ and calculates 4, and worker B gets $(2,4)$ and calculates 6. Each has a part of the result, and no communication was necessary. Now comes a second matrix, which we cut into *rows*:

```math
V=\begin{pmatrix}1&0\cr2&1\end{pmatrix}.
```

Worker A has the first row. It multiplies its 4 by $(1,0)$ and gets $(4,0)$. Worker B multiplies its 6 by the second row $(2,1)$ and gets $(12,6)$. The true result $(4,6)\thinspace V=(16,6)$ is the *sum* of the two. So one all-reduce is necessary.

This pairing is clever. A column cut is followed by a row cut, and the result of the first is exactly the input that the second needs, so the two matrices cost only one all-reduce together. (Functions that act on each number alone, such as the nonlinear function between them, do not disturb this.) The backward pass goes the other way and needs one all-reduce at the input of the first matrix. A transformer layer consists of two such blocks, the attention and the feed-forward part. This makes two all-reduces per layer in the forward pass and two in the backward pass.

How much time is this? Take a model with 100 billion weights, 96 layers and vectors of length 9,216, cut over 8 devices, with one sequence of 4,096 tokens. One message has $2\cdot4096\cdot9216=75.5$ MB, and in a ring each device sends $2\cdot\frac78$ of it, 132 MB. With four all-reduces in each of 96 layers, the sum is 50.7 GB. The calculation takes $6\cdot10^{11}\cdot4096/(8\cdot0.4\cdot10^{15})=0.77$ seconds. Over a network with 50 GB/s, the communication would take 1.0 second, more than the calculation. Over the direct connections within a server, for which we assume 400 GB/s, it takes 0.13 seconds.

And unlike the exchange of gradients, this communication lies *in the way*. The next layer cannot start before the sum is complete. This is the reason for a rule that you will hear everywhere: **tensor parallelism stays inside a server**, where the accelerators have a fast direct connection (NVLink at NVIDIA). Typically this means at most 8 devices, or more in machines that connect more accelerators in this way.

### Pipeline parallelism: an assembly line

The third way cuts the model between the layers. The first machine has layers 1 to 24, the second has 25 to 48, and so on. Each group is called a **stage**. The activations travel from stage to stage in the forward pass and the gradients in the opposite direction. The messages are small, one tensor per border, so the stages can stand in different servers.

The problem is that in the simple form, only one stage works at a time. It is like a car factory in which the second worker waits until the first has finished all cars of the day. The remedy is an assembly line: we cut the batch into $m$ micro-batches, and while stage 2 works on the first, stage 1 already does the second.

Some waiting remains at the beginning and at the end. Let every stage need one second for one micro-batch, and let there be $p$ stages. The first micro-batch leaves the last stage after $p$ seconds, and then one more is finished each second. The last one is ready after $p+(m-1)$ seconds. Each stage works for $m$ seconds in this time and is idle for $p-1$. The idle share is called the **bubble**:

```math
\frac{p-1}{m+p-1} .
```

For 4 stages and 6 micro-batches it is $3/9$, one third. For 8 stages and 32 micro-batches it is $7/39$, about 18 percent. The backward pass has the same form in the opposite direction, so the share is the same.

```python
def pipeline(times, m):                                          # times[s] = seconds of stage s for one micro-batch
    end = [[0.0] * m for _ in times]
    for s, t in enumerate(times):
        for j in range(m):                                       # wait for the stage before and for the own previous micro-batch
            end[s][j] = t + max(end[s - 1][j] if s else 0.0, end[s][j - 1] if j else 0.0)
    return end
end = pipeline([1, 1, 1, 1], 6); total = int(end[-1][-1])
for s in range(4):
    row = ["."] * total
    for j in range(6): row[int(end[s][j]) - 1] = str(j + 1)
    print(f"stage {s + 1}: " + " ".join(row))
for name, times, m in (("equal stages", [1, 1, 1, 1], 6), ("equal, 4 times as many parts", [1, 1, 1, 1], 24), ("one slow stage", [1, 1, 1.5, .5], 24)):
    total = pipeline(times, m)[-1][-1]; idle = 1 - m * sum(times) / (len(times) * total)
    print(f"{name:29s}: {total:5.1f} seconds, {idle:.1%} of the machine time is idle")
```

The drawing at the beginning of the output shows the assembly line, with the numbers of the micro-batches and dots for idle time. The rest compares three cases:

| Case | Time | Idle share |
|---|---|---|
| 4 equal stages, 6 micro-batches | 9.0 s | 33.3 % |
| 4 equal stages, 24 micro-batches | 27.0 s | 11.1 % |
| The same work, but one stage takes 1.5 s and another 0.5 s | 38.5 s | 37.7 % |

The last line contains a second lesson. An assembly line moves at the speed of its slowest station. The total work is the same as before, yet the time grows by 43 percent. So the stages must be balanced by measured time, and not simply by the number of layers. The first and the last stage have additional work with the vocabulary.

More micro-batches make the bubble smaller, but each micro-batch becomes smaller too, and the accelerator works less efficiently on very small matrices. Other schedules help. In **1F1B** (“one forward, one backward”), a stage starts with a backward pass as soon as possible, so that at most about $p$ micro-batches wait with their activations in memory, and not all $m$. In **interleaved** schedules, each device has several smaller groups of layers, for example layers 1–6 and 49–54. With $v$ groups per device, the bubble becomes about $v$ times smaller, at the price of $v$ times as many messages. Chapter 42 studies such schedules, including ones that almost remove the bubble.

### Long sequences and mixtures of experts

If a single sequence is so long that its activations do not fit, one can cut the sequence itself. The first device gets tokens 1 to 10,000, the second the next 10,000. This is **context parallelism** or sequence parallelism. The difficulty lies in the attention, because each token must look at tokens on other devices. In **ring attention**, the devices pass their keys and values around a ring while they calculate. Another way, known from **Ulysses**, exchanges the data before the attention, so that each device has *all* tokens for *some* of the heads. Such an exchange, in which everybody sends something different to everybody, is called an **all-to-all**.

In a **mixture of experts**, each token uses only a few of many feed-forward networks, the experts (Chapter 20). **Expert parallelism** puts different experts on different devices. Each token must travel to its experts and back, again with an all-to-all. If too many tokens choose the same expert, its device becomes the slowest station, and all others wait.

### Putting the pieces together

Large trainings combine several methods. If each model is cut into 8 pieces by tensor parallelism and 8 stages by pipeline parallelism, one copy needs 64 devices. With 1,024 devices there are 16 copies, which form the data-parallel dimension. The product of the numbers must be the number of devices: $8\cdot8\cdot16=1024$. This is called three-dimensional parallelism. If context or expert parallelism is added, it has four dimensions.

Which dimension belongs on which connection? The method that speaks most often gets the fastest connection:

| Method | What is divided | What is sent | How often | Where |
|---|---|---|---|---|
| Data parallelism | the examples | gradients | once per update, can be hidden | between servers |
| ZeRO stage 3, FSDP | also the state | weights and gradients | for each layer, can be partly hidden | in groups, close if possible |
| Tensor parallelism | each matrix | activations | four times per layer, hardly hidden | inside a server |
| Pipeline parallelism | the depth | activations at the borders | once per micro-batch and border | between servers |
| Context parallelism | the sequence | keys and values, or heads | in each attention | fast connections |
| Expert parallelism | the experts | tokens | twice per expert layer and direction | fast connections |

Every division removes something from a machine and creates a conversation. So the question behind all these names is always the same: **which tensor do we cut along which dimension, given the memory, the frequency of the messages and the real cables between the machines?**

## Sparse recommendation training

### A model that is almost only a table

The news app grows and becomes part of a large platform. Its model now has a learned vector for every user, every article and every advertiser. These vectors are called **embeddings**, and they are the rows of large tables (Chapter 73). With a billion rows of 128 numbers and 4 bytes each, one table has 512 GB. The rest of the model, some ordinary matrices, has perhaps 100 MB.

This is the opposite of a language model. There, all weights take part in every step. Here, one example touches only a handful of rows among billions, namely those of this user and this article. We call such a model **sparse**. Copying the table to every machine is impossible, and sending the gradient of the complete table would be absurd, because almost all of its entries are zero.

So the two parts are treated differently. The large tables are *divided* among the devices. The small matrices are *copied* to every device and trained with data parallelism. This mixture, called **hybrid parallelism**, was described for the DLRM model of Facebook (Naumov et al., 2019).

One step looks as follows. Each device receives its part of the batch and collects the row numbers that occur in it. It sends each number to the device that owns the row. This is an all-to-all, because everybody asks everybody. The owners send the vectors back. Now each device calculates predictions and gradients with its copy of the small matrices. The gradients of the matrices are averaged with an all-reduce, and the gradients of the rows travel back to their owners in another all-to-all.

There are three ways to divide the tables. **Table-wise** means that each device gets whole tables. This is simple, but one table can be larger than a device. **Row-wise** means that the rows of one table are spread over several devices. This solves the size problem. **Column-wise** means that each device has some of the 128 numbers of every row. The work for a popular row is then shared, but each lookup needs answers from several devices, which must be put together again.

### Balancing the placement

Where should each table go? The step ends when the busiest device has finished. So we look for the assignment in which the largest load of a device is as small as possible. Load means the number of lookups per step, or bytes if memory is the limit.

A tiny example: four tables with loads 7, 5, 4 and 4, and two devices. The sum is 20, so 10 for each would be ideal. In the order of the list, giving each table to the device with less work at the moment, we get: 7 to the first, 5 to the second, 4 to the second (now 9), and 4 to the first (now 11). The largest load is 11. No assignment reaches 10, because no selection of these loads has the sum 10, so 11 is in fact the best.

This simple rule, “sort by size and always give the next one to the least loaded device”, is called **longest processing time first**. For many tables, finding the exact optimum is a hard problem (NP-hard), but the rule is never much worse. Graham proved in 1969 that with $m$ devices, its largest load is at most $\frac43-\frac1{3m}$ times the best possible. For eight devices this factor is 1.29.

The guarantee has a hidden trap. It compares with the *best possible assignment of whole tables*, and this can be bad itself. If one table has 2.5 times the average load of a device, then no assignment helps. The device with this table will always be the slowest. Such a table must be cut into rows first.

There is a second imbalance inside the tables. Some articles are read by millions and most by nobody. If the popular rows lie on one device by chance, it gets far more questions than the others. One keeps a copy of these **hot rows** on every device.

```python
# Placing 64 embedding tables on 8 devices. Table loads (lookups per step) are heavy-tailed.
# Greedy LPT: sort tables by load and give each to the least-loaded device; its makespan is at most
# (4/3 - 1/(3m)) times the optimum. A table larger than the average device load must be split row-wise.
ep_rng = np.random.default_rng(7503)
loads = np.sort(ep_rng.pareto(1.2, 64) + 1)[::-1] * 100
m = 8; avg = loads.sum() / m
def ep_random():
    dev = ep_rng.integers(0, m, len(loads)); return np.bincount(dev, loads, m).max() / avg
def ep_lpt(items):
    dev = np.zeros(m)
    for x in sorted(items, reverse=True): dev[np.argmin(dev)] += x
    return dev.max() / avg
split = []
for x in loads:                                          # row-wise split tables above half a device's average load
    k = int(np.ceil(x / (avg / 2))); split += [x / k] * k
print(f"largest table {loads[0] / avg:.2f} x the average device load; random placement max/mean "
      f"{np.mean([ep_random() for _ in range(200)]):.2f}; LPT {ep_lpt(loads):.2f}; LPT after row-wise splits {ep_lpt(split):.3f}")
# Caching hot rows: lookups follow Zipf(1.05) over 10 million rows; a per-device cache of the C hottest rows
# absorbs the share sum_{i<=C} i^-s / sum_{i<=N} i^-s of lookups.
N = 10_000_000; zipf_w = np.arange(1, N + 1, dtype=float) ** -1.05; total = zipf_w.sum()
for C in [10_000, 100_000, 1_000_000]:
    print(f"cache of the {C:>9,} hottest rows ({C / N:.1%} of the table) serves {zipf_w[:C].sum() / total:.1%} of lookups")
```

The program places 64 tables with very different loads on 8 devices.

| Placement | Largest load divided by the average |
|---|---|
| At random | 3.17 |
| Longest processing time first | 2.46 |
| The same after cutting large tables | 1.007 |

The 2.46 in the second line is exactly the load of the largest table. Sorting was useless against it, and only cutting helped. The last part of the output treats the hot rows, with a popularity that falls according to a power law. Copies of the most popular 0.1 percent of ten million rows answer 68 percent of the questions, 1 percent answer 80 percent, and 10 percent answer 91 percent. Large systems contain planning programs that try many placements with a cost model for memory and lookups. Mudigere et al. (2022) describe such a system for models with up to 12 trillion parameters.

### Parameter servers and old gradients

Before accelerators were connected by fast networks, such models were trained with **parameter servers**. Some machines keep the weights. The workers fetch the weights that they need, calculate gradients and send them back. Often they do this **asynchronously**: nobody waits for anybody. A slow worker, also called a **straggler**, does not stop the others, and a failed one is simply missing.

The price is that the gradients are old. While a worker calculates, the others have already changed the weights. Its gradient tells the best direction for weights that no longer exist. If there are $N$ equally fast workers, about $N-1$ updates happen between the fetching and the sending. This number is the **staleness** $\tau$.

How harmful is this? Take the simplest loss, the parabola $\frac12hx^2$ with its minimum at 0. The gradient is $hx$, and $h$ says how strongly the parabola is curved. Normal gradient descent makes the step $x_{t+1}=x_t-\eta hx_t=(1-\eta h)\thinspace x_t$. The value shrinks if $-1< 1-\eta h< 1$, so if $\eta h< 2$.

Now let the gradient be one step old: $x_{t+1}=x_t-\eta hx_{t-1}$. Try $\eta h=1$ with the start $x_0=x_1=1$. We get $x_2=1-1=0$, $x_3=0-1=-1$, $x_4=-1-0=-1$, $x_5=-1+1=0$, $x_6=0+1=1$, $x_7=1$. After six steps we are back at the beginning. The value circles for ever and never reaches zero. So with a staleness of only one step, $\eta h=1$ is already the limit. It is half of the normal limit.

For a general staleness $\tau$ the rule is $x_{t+1}=x_t-\eta hx_{t-\tau}$. Solutions of such a rule are built from powers $x_t=z^t$, with a number $z$ that may be complex. We insert this, divide by $z^{t-\tau}$, and get

```math
z^{\tau+1}-z^\tau+\eta h=0 .
```

The values shrink if all solutions $z$ have an absolute value below 1. When $\eta h$ grows, the stability is lost at the moment when a solution reaches the circle $\vert z\vert=1$. There we can write $z=e^{i\omega}$ with an angle $\omega$, and the equation becomes $\eta h=z^\tau(1-z)$. The left side is a positive real number, so the right side must be one, too.

First the size. We have $\vert z^\tau\vert=1$, and $\vert1-e^{i\omega}\vert$ is the distance between two points on the unit circle with the angle $\omega$ between them, which is $2\sin(\omega/2)$. So $\eta h=2\sin(\omega/2)$. Then the direction. The number $1-e^{i\omega}$ points in the direction with the angle $(\omega-\pi)/2$. (For $\omega=\pi$ it is 2, with the angle 0, as it should be.) The factor $z^\tau$ turns it by $\tau\omega$. The result is a positive real number if the total angle is zero:

```math
\tau\omega+\frac{\omega-\pi}2=0\quad\Longrightarrow\quad\omega=\frac{\pi}{2\tau+1},\qquad
\eta h< 2\sin\frac{\pi}{2(2\tau+1)}\approx\frac{\pi}{2\tau+1}\ \text{ for large }\tau .
```

The check with $\tau=0$ gives $2\sin(\pi/2)=2$, and $\tau=1$ gives $2\sin(\pi/6)=1$, as we have found. (Other solutions of the angle condition, with a full turn more, have larger $\omega$ and reach the circle only later.) The next program finds the limit numerically from the solutions of the equation and compares it with the formula.

```python
# Gradient descent with a gradient that is tau steps stale, on a quadratic with curvature h:
# x_{t+1} = x_t - eta h x_{t-tau}. Stable iff eta h < 2 sin(pi / (2 (2 tau + 1))).
def ds_stable(eta_h, tau):
    c = np.zeros(tau + 2); c[0] = 1.0; c[1] -= 1.0; c[-1] += eta_h      # z^{tau+1} - z^tau + eta h = 0
    return np.max(np.abs(np.roots(c))) < 1 - 1e-12
for tau in [0, 1, 2, 4, 8, 16]:
    lo, hi = 0.0, 4.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if ds_stable(mid, tau) else (lo, mid)
    print(f"staleness {tau:2d}: largest stable eta*h {lo:.4f}, formula {2 * math.sin(math.pi / (2 * (2 * tau + 1))):.4f}")
```

| Staleness | 0 | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|
| Largest stable $\eta h$ | 2.0000 | 1.0000 | 0.6180 | 0.3473 | 0.1845 | 0.0952 |

The two agree in every case. For large $\tau$, the allowed learning rate falls like $1/\tau$, so roughly like one divided by the number of workers. With 64 workers one gets 64 times as many updates per second, but each may be only about one eightieth as large. Near the limit of stability, a large part of the gain is lost.

How general is this? In our parabola there is no noise, so the learning rate is limited only by the curvature, and delays look especially harmful. If the learning rate must be small anyway because the gradients are noisy, delays hurt much less. Agarwal and Duchi (2011) prove this for smooth stochastic problems: with suitable step sizes, the effect of the delay disappears asymptotically, and the convergence rate is as good as without delay. So both statements are true, in different situations. With a learning rate near the limit of stability, delays are dangerous. With a small one and noisy gradients, they matter little.

This explains today's division of labour. The small dense matrices change with every example, and they are trained **synchronously**, with an all-reduce. A single embedding row is touched rarely. Between the fetching and the sending, usually nobody else has changed it, so its real staleness is small, and asynchronous updates are acceptable there. A compromise is **bounded staleness**: workers may run ahead, but by no more than an agreed number of steps.

## The input pipeline

### From the disk to the accelerator

An accelerator that waits for data costs as much as one that works. The part of the program that delivers the batches is called the **input pipeline** or data loader. It reads files, decodes them (for example from compressed pictures to numbers), transforms them, puts examples together into batches, and copies the batches to the accelerator. In a chain of this kind, the slowest part decides. If the accelerator can process 10,000 pictures per second and the processors can decode 6,000, the accelerator is idle for 40 percent of the time.

Reading many tiny files is slow, because each opening costs time. This is especially true for **object storage**, the large and cheap network storage of the cloud. So the examples are packed into larger files of some hundred megabytes, which are read from beginning to end by many readers in parallel, and kept on a local disk for the next epoch.

The copying to the accelerator has its own trick. Normally the operating system may move a piece of memory at any time. If the program reserves memory that must not be moved (**pinned memory**), the accelerator can fetch the data itself while the processor continues with other work.

For texts there is one more question. Sequences have different lengths, but a matrix needs equal rows. If we fill up all rows to the longest one, we waste work. For three texts with 100, 300 and 4,000 tokens, a matrix of $3\cdot4000=12{,}000$ places contains only 4,400 real tokens, so 63 percent are empty. One solution is **bucketing**: texts of similar length go into the same batch. Another is **packing**: several texts are written one after the other into one row. Then the attention must be limited, so that a text does not look at its unrelated neighbour in the same row, and the counting of positions begins again with each text (Chapter 18).

### Who reads what

With 64 workers, each must read different examples. This sounds obvious, but it is a classic bug. If every worker shuffles the data with the same seed and takes the first 32 examples, all 64 calculate the same gradient. The mean of 64 equal gradients is that gradient. The training runs, the loss falls, and 63 of 64 accelerators are useless. Nobody gets an error message.

The right procedure begins with *one* global order for all. It is calculated from a seed and the number of the epoch. If the epoch is forgotten, every epoch has the same order. (In PyTorch's `DistributedSampler`, one must call `set_epoch` for this reason.) Then each worker takes its share: worker $r$ of $W$ takes the positions $r$, $r+W$, $r+2W$ and so on within the current batch.

If we do it like this, the state of the whole input is described by three numbers: the seed, the epoch and the position in the global order. That is wonderful for restarts. The state does not even mention the number of workers. So a training can stop with four workers and continue with three, and each step still sees the same batch of examples.

```python
import numpy as np
class ResumableSampler:                                          # one global order; a worker's share follows from rank and position
    def __init__(self, n, batch, seed=0): self.n, self.batch, self.seed, self.epoch, self.position = n, batch, seed, 0, 0
    def state(self): return dict(epoch=self.epoch, position=self.position, seed=self.seed)
    def load(self, s): self.epoch, self.position, self.seed = s["epoch"], s["position"], s["seed"]
    def global_batch(self):
        order = np.random.default_rng([self.seed, self.epoch]).permutation(self.n)          # seed AND epoch decide the order
        return order[self.position:self.position + self.batch]
    def share(self, rank, world): return self.global_batch()[rank::world]
    def commit(self):                                            # called only after the optimizer step has succeeded
        self.position += self.batch
        if self.position + self.batch > self.n: self.epoch, self.position = self.epoch + 1, 0
def run(world, steps, saved=None):
    s = ResumableSampler(n=100, batch=12); seen = []
    if saved: s.load(saved)
    for _ in range(steps):
        shares = [s.share(r, world) for r in range(world)]
        assert len(set(np.concatenate(shares))) == 12            # disjoint: no example twice in one step
        seen.append(sorted(int(i) for i in np.concatenate(shares))); s.commit()
    return seen, s.state()
whole, _ = run(4, 20)
first, saved = run(4, 9); rest, _ = run(3, 11, saved)            # one of four workers is lost after nine steps
print("state after 9 steps:", saved, "| same batches with 3 workers:", first + rest == whole)
naive = [np.random.default_rng(0).permutation(100)[r * 3:(r + 1) * 3] for r in range(4)]
same_seed = [np.random.default_rng(0).permutation(100)[:3] for r in range(4)]
print("different examples per step: correct", len(set(np.concatenate(naive))), "of 12; without rank in the rule", len(set(np.concatenate(same_seed))), "of 12")
```

The program stops after nine steps, continues with three instead of four workers, and the 20 batches are identical to those of the uninterrupted run. The last line shows the bug from above. Without the worker's number in the rule, the four workers together see only 3 different examples instead of 12.

Notice the method `commit`. The position moves forward only after the update has been made. This small detail will become important when we talk about restarts.

### Sizing the prefetch buffer

While the accelerator works on one batch, the loader can prepare the next ones and put them into a waiting line, a **prefetch buffer**. How long should it be? (In PyTorch, each loader process prepares two batches in advance by default.)

There are two different situations. Let a training step take 1 second. If the loader needs 1.05 seconds per batch on average, no waiting line helps. After 1,000 batches the loader is 50 seconds behind, whatever we have stored at the beginning. In the long run a step takes 1.05 seconds, and the accelerator is idle for the share

```math
1-\frac{T_{\text{step}}}{\mathbb E[T_{\text{load}}]}=1-\frac1{1.05}=0.048,
```

or 4.8 percent, where $\mathbb E[T_{\text{load}}]$ is the mean loading time. Only a faster loader helps: more processes, simpler decoding, or storing the finished results.

If the loader is faster on average, waiting comes only from *variation*. One batch takes 0.5 seconds and the next 2, perhaps because a file came from a slow disk. Here a few stored batches bridge the slow moments. The program lets the loading times vary with a standard deviation of half their mean. (Its last lines calculate the probabilities of false alarms that we used for the release gates.)

```python
# The input pipeline as a producer-consumer queue. The accelerator consumes one batch per 1.0 time unit;
# the loader produces batches with log-normal times. With a prefetch buffer of k batches, the accelerator
# stalls only when the buffer is empty.
ip_rng = np.random.default_rng(7504)
def ip_stall(mean_prod, k, cv=0.5, n=100_000):
    sig = math.sqrt(math.log(1 + cv ** 2)); prod = ip_rng.lognormal(math.log(mean_prod) - sig ** 2 / 2, sig, n)
    ready = np.empty(n); consume_start = np.empty(n); t_prod = 0.0
    for i in range(n):
        # the loader may run ahead by at most k + 1 batches (k in the buffer, one being consumed)
        start = t_prod if i <= k else max(t_prod, consume_start[i - k - 1])
        t_prod = start + prod[i]; ready[i] = t_prod
        consume_start[i] = max(ready[i], consume_start[i - 1] + 1.0 if i else ready[i])
    total = consume_start[-1] + 1.0 - consume_start[0]
    return 1 - n / total
for mean_prod in [0.8, 0.95, 1.05]:
    print(f"loader mean {mean_prod:.2f} per batch: stall fraction with prefetch 0, 1, 2, 4, 8 = " +
          ", ".join(f"{ip_stall(mean_prod, k):.3f}" for k in [0, 1, 2, 4, 8]))
# Release gates as tests: k independent gates, each with a 5% chance of blocking a good model.
for k in [1, 5, 20]:
    print(f"{k:2d} gates at 5% each: probability of blocking a model that is truly fine {1 - 0.95 ** k:.2f}; "
          f"with Bonferroni (5%/{k} per gate) {1 - (1 - 0.05 / k) ** k:.3f}")
```

| Mean loading time | no buffer | 1 batch | 2 | 4 | 8 |
|---|---|---|---|---|---|
| 0.80 | 7.9 % | 1.3 % | 0.3 % | 0.0 % | 0.0 % |
| 0.95 | 13.7 % | 5.1 % | 2.6 % | 1.0 % | 0.2 % |
| 1.05 | 18.0 % | 9.4 % | 7.0 % | 5.6 % | 4.8 % |

The first line falls to zero quickly. The second needs more stored batches, because the loader has little reserve. The third stops at 4.8 percent, exactly the limit of our formula.

How do we notice this problem in practice? Measure the time between the end of one step and the arrival of the next batch. A quick test is to train for a minute with one batch that is kept in memory and used again and again. If the training suddenly becomes much faster, the loader was the bottleneck.

## Measuring efficiency

### Is the accelerator really working?

The monitoring program says “GPU utilization 100 percent”. Is everything fine? Not necessarily. This number usually tells only that *some* program was running on the device during the measured interval. It says nothing about how many of the thousands of arithmetic units had something to do. Likewise, a full memory is no sign of work. The weights lie there, even while the device waits for a message from the network.

A more honest measure counts the useful operations. We know how many operations the model needs in theory, about $6P$ per token plus the attention. We measure the tokens per second. The product, divided by the maximum that the hardware can do, is the **model FLOPs utilization**, MFU. (FLOP stands for a floating-point operation, one addition or multiplication.)

Suppose our model with 7 billion weights is trained on 8 accelerators, each with a maximum of $10^{15}$ operations per second, and we measure 72,000 tokens per second. The useful operations are $6\cdot7\cdot10^9\cdot72{,}000=3.0\cdot10^{15}$ per second. The maximum is $8\cdot10^{15}$. So the MFU is 38 percent.

This may look low, but it is a normal value for large runs. The Llama 3 report gives 38 to 43 percent on 8,000 to 16,000 GPUs, and MegaScale (Jiang et al., 2024) reports 55 percent on 12,288. A related number, the **hardware FLOPs utilization** (HFU), counts *all* executed operations, including those that activation checkpointing repeats. With a complete repetition of the forward pass, 4 units are executed for 3 useful ones, so the HFU is 4/3 of the MFU. If someone presents a surprisingly high utilization, ask which of the two it is.

### Where does the time go?

To improve a step, we divide its time into parts. A useful picture is

```math
T_{\text{step}}\approx\max\big(T_{\text{calculation}},T_{\text{hidden communication}}\big)+T_{\text{exposed communication}}+T_{\text{bubble}}+T_{\text{waiting for data}}+T_{\text{waiting for others}}+T_{\text{rest}} .
```

The rest contains the update itself and the overhead of the software. The parts are measured for each worker, not as an average over all. If 127 workers need 300 ms and one needs 800, the average is 304 ms and looks harmless, but every step takes 800 ms.

Before repairing something, calculate what it can bring at most. If the communication is 20 percent of the time, then even an infinitely fast network makes the step only $1/0.8=1.25$ times faster. This is **Amdahl's law** (Chapter 69).

### Scaling

The **efficiency** of $N$ devices compares their throughput $R_N$ with $N$ times that of one device: $E_N=R_N/(N\thinspace R_1)$. Often one starts from a larger number, because the model does not fit on one device. An example with measured throughputs:

| Devices | Examples per second | Ideal, from the line above | Efficiency of this step |
|---|---|---|---|
| 32 | 30,000 | – | – |
| 64 | 55,000 | 60,000 | 91.7 % |
| 128 | 70,000 | 110,000 | 63.6 % |

From 32 to 64 everything is nearly ideal, and then something breaks. This is a valuable hint. Perhaps 64 devices hang on one network switch, and with 128 the messages must pass a slower connection. So one looks for what *changes* exactly at this border.

There are two ways to grow. In **strong scaling**, the total work per update stays the same and is divided among more devices. Each gets less, and at some point the communication is exposed. In **weak scaling**, each device keeps its amount, and the global batch grows. This looks better in every measurement, but it helps the training only as long as a larger batch is useful. We will return to this limit.

### Duration and cost

Let us plan. The model shall see $10^{12}$ tokens (a trillion) on 512 accelerators with an MFU of 40 percent. The cluster delivers $0.4\cdot10^{15}\cdot512=2.05\cdot10^{17}$ useful operations per second. A token needs $6\cdot7\cdot10^9=4.2\cdot10^{10}$. So we process 4.9 million tokens per second, and the training takes 205,000 seconds, or 2.4 days. These are $512\cdot57=29{,}000$ device hours. At an assumed price of 2 dollars per hour, the calculation costs 58,000 dollars.

This is the ideal run. In reality, some of the time is lost through failures and checkpoints. There are also test runs before, runs that were stopped because of a mistake, evaluations, the preparation of the data, and the storage, and not least the working time of the people. An honest plan names these items separately, for example as a factor of 1.5 to 3 on the ideal calculation, and says that the factor is an assumption.

## Failures and checkpointing at scale

### Why large jobs fail all the time

An accelerator may work for years without a failure. Let us assume 50,000 hours on average, almost six years. In a synchronous training, all devices need each other. If one fails, all stop. With $N$ devices, each failing with the rate $\lambda$ per hour and independently of the others, the job fails with the rate $N\lambda$. The **mean time between failures** (MTBF) of the job is therefore that of one device divided by $N$. For 16,384 devices this is $50{,}000/16{,}384=3.05$ hours.

This is close to a real case. During 54 days of the training of Llama 3 on up to 16,384 GPUs, the team counted 419 unexpected interruptions. That is one every 3.1 hours. About 78 percent of them came from confirmed or suspected hardware problems, most often from the GPUs and their memory. Nevertheless, the effective training time was above 90 percent. So failures at this scale are not accidents. They are part of the normal operation, and the system is designed for them.

### How often to save

The protection against failures is a **checkpoint**: a complete copy of the state of the training on the disk. After a failure, we return to the last one and repeat the work since then.

Saving too rarely loses much work with each failure. Saving too often costs time for the saving itself. Let $\delta$ be the time that one saving stops the training, $\tau$ the working time between two savings, and $M$ the mean time between failures. For each interval $\tau$ we pay $\delta$, which is the share $\delta/\tau$. A failure comes at a random moment, on average in the middle of an interval, and destroys $\tau/2$. It happens once in $M$, so this is the share $\tau/(2M)$. The total share of lost time is about

```math
f(\tau)=\frac\delta\tau+\frac\tau{2M} .
```

You have seen this form before: it is that of the retraining interval. The derivative $-\delta/\tau^2+1/(2M)$ is zero at

```math
\tau^\star=\sqrt{2\thinspace\delta\thinspace M},\qquad f(\tau^\star)=\sqrt{\frac{2\delta}M} .
```

This is the **Young–Daly** formula. (For the second part, insert $\tau^\star$: both terms become $\sqrt{\delta/(2M)}$, and their sum is $2\sqrt{\delta/(2M)}=\sqrt{2\delta/M}$.)

An example: saving takes $\delta=60$ seconds, and a failure comes every $M=3$ hours, or 10,800 seconds. Then $\tau^\star=\sqrt{2\cdot60\cdot10{,}800}=1{,}138$ seconds, or 19 minutes, and the lost share is $\sqrt{120/10{,}800}=10.5$ percent. After a failure, the restart also takes time. If it takes $R=300$ seconds, this adds $R/M=2.8$ percent, whatever the interval is.

The formula is an approximation. It assumes that $\tau$ is much smaller than $M$, and it ignores failures during the saving and the restart. The program simulates the true process with random failures. (Its last lines calculate the bubble of the pipeline from the section before.)

```python
# 3. Young-Daly checkpoint interval: simulate wasted time for several intervals.
def simulate(tau, delta, mtbf, restart=300.0, work=30 * 86400.0):
    t, done, last_ckpt = 0.0, 0.0, 0.0
    next_fail = rng.exponential(mtbf)
    while done < work:
        segment = min(tau, work - done)
        if t + segment + delta < next_fail:       # finish the segment and its checkpoint
            t += segment + delta; done += segment
        else:                                      # failure: lose progress since the checkpoint
            t = next_fail + restart; next_fail = t + rng.exponential(mtbf)
    return t / work - 1

delta, mtbf = 60.0, 3 * 3600.0
tau_star = np.sqrt(2 * delta * mtbf)
print(f"Young-Daly interval {tau_star/60:.1f} min, predicted waste (excluding restarts) {np.sqrt(2*delta/mtbf):.3f}")
for tau in [300, 600, tau_star, 2400, 4800]:
    waste = np.mean([simulate(tau, delta, mtbf) for _ in range(20)])
    print(f"interval {tau/60:5.1f} min: overhead {waste:.3f}")

# 4. Pipeline bubble fraction (p-1)/(m+p-1).
for p, m in [(4, 8), (8, 8), (8, 32), (8, 64), (16, 64)]:
    print(f"stages {p:2d}, micro-batches {m:2d}: bubble {(p - 1) / (m + p - 1):.3f}")
```

| Interval | 5 min | 10 min | 19 min | 40 min | 80 min |
|---|---|---|---|---|---|
| Additional time in the simulation | 25.4 % | 16.6 % | 14.4 % | 18.0 % | 31.2 % |

The minimum lies at the calculated 19 minutes. Its value is above 10.5 percent, for three reasons: the simulation contains the restarts, it measures the additional time relative to the pure working time and not to the total, and the formula is only a first approximation. Again the curve is flat around the minimum, so an error in $M$ of a factor of two does little harm.

For jobs with several hundred accelerators or more, I would use the exact calculation of Chapter 43. It includes the restart, failures during the saving, checkpoints on two levels, and the number of spare machines.

### Making the pause short is not enough

The formula tells us what to improve. If $\delta$ becomes four times smaller, the loss is halved. Two techniques achieve this.

With **sharded checkpoints**, every worker writes its own part, all at the same time. For our model, the master weights and the optimizer state together have $12\cdot7\cdot10^9=84$ GB. A single writer with 2 GB/s needs 42 seconds, and eight writers need about 5, if the storage can receive that much.

With **asynchronous checkpoints**, the state is first copied into the ordinary memory of the server, which takes a second or two. Then the training continues, while another thread writes the copy to the disk. PyTorch's `async_save` works in this way. The training sees only the short pause.

It is tempting to insert the short pause into the formula and to be happy. But there is a catch. A checkpoint protects us only when it is *completely written*. If the writing takes $w$ seconds, a failure during this time throws us back to the checkpoint before. The newest complete checkpoint is $w$ seconds old directly after its writing has ended, and $w+\tau$ seconds old directly before the next one is ready. So a failure costs $\tau/2+w$ on average, and the lost share is

```math
f(\tau)=\frac\delta\tau+\frac{\tau/2+w}{M} .
```

The best interval is unchanged, because $w/M$ does not depend on $\tau$. But if only one checkpoint is written at a time, $\tau$ cannot be shorter than $w$. The program compares three systems for a job with a failure every two hours. The first stops for 480 seconds. The second pauses for only 5 seconds, but still needs 480 seconds for writing. The third writes in 60 seconds.

```python
import numpy as np
def wasted(tau, pause, write, M, seed, restart=0.0, work=2e6):
    ck = np.random.default_rng([7513, seed]); t = done = durable = 0.0; pending = []; fail = ck.exponential(M)
    while done < work:
        if t + tau + pause < fail:
            t += tau + pause; done += tau; pending.append((t + write, done))               # durable only when the writing is over
            for ready, value in pending: durable = value if ready <= t else durable
            pending = [q for q in pending if q[0] > t]
        else:
            for ready, value in pending: durable = value if ready <= fail else durable
            pending, done, t = [], durable, fail + restart; fail = t + ck.exponential(M)
    return 1 - work / t
M = 7200.0
for name, pause, write, tau in (("everybody waits, 480 s", 480, 0, 2629), ("pause 5 s, write 480 s", 5, 480, 480), ("pause 5 s, write 60 s", 5, 60, 268)):
    formula = pause / tau + (tau / 2 + write) / M; sim = np.mean([wasted(tau, pause, write, M, s) for s in range(20)])
    print(f"{name:23s} every {tau:4d} s: formula {formula:.1%}, simulated share of lost time {sim:.1%}")
```

| System | Interval | Lost share, formula | Simulation |
|---|---|---|---|
| Stops for 480 s | 2,629 s | 36.5 % | 32.1 % |
| Pause 5 s, writing 480 s | 480 s | 11.0 % | 10.3 % |
| Pause 5 s, writing 60 s | 268 s | 4.6 % | 4.5 % |

The short pause alone brings the loss from a third to a tenth. If you had forgotten the writing time, you would have promised $\sqrt{2\cdot5/7200}=3.7$ percent. Below a tenth, the speed of the storage counts again. This is why some systems keep a copy in the memory of a *neighbouring* server. It is ready within seconds and survives the failure of one machine, and a slower copy on the disk protects against larger accidents.

### What belongs into a checkpoint

The test is simple: after loading, the next step must be the same as if nothing had happened. We go through everything that the next step uses. There are the master weights and the optimizer state, because Adam's averages decide the next update. There is the number of the step, because the learning rate follows a schedule. There is the scale of the loss, if 16-bit numbers with a small range are used. There are the states of the random generators, for dropout. And there is the position in the data.

If the optimizer state is lost, the training usually does not fail with an error. Adam begins with empty averages, its first steps are badly scaled, and the loss jumps upwards. This is one answer to the popular question “The job resumes, but the loss diverges. What happened?” Other answers are a wrong step number, so that the learning rate starts high again, and data that are read a second time.

For *using* the model, only the weights are needed. This file is much smaller, 14 GB instead of 84 for our example. It may also have to be cut in another way, because the service uses other machines. Converting a checkpoint from one division to another is called **resharding**. It is easy if the files describe the *global* tensors (“this file contains rows 1,000 to 1,999 of the matrix X”) and hard if they describe the machines (“this is the memory of worker 17”). PyTorch's distributed checkpoint format can be loaded with another number of workers for this reason.

Finally, think of where the copies lie. A **failure domain** is a group of things that fail together: a server, a rack with a common power supply, a building. Two copies in the same rack are lost together. For the state of the last ten minutes this may be acceptable. The final weights of a training that cost a million need a copy elsewhere.

### Practice with an interrupted checkpoint

**The sizes.** A model with 100 billion parameters has 200 GB of 16-bit weights, 400 GB of 32-bit master weights, and 800 GB for the two averages of Adam. If the checkpoint contains all of them, it has 1.4 TB. But the 16-bit weights can be calculated from the master weights by rounding, so 1.2 TB are enough. The version for using the model has only 200 GB. If the storage accepts 20 GB/s in total, 1.4 TB need at least 70 seconds, and 1.2 TB need 60. An asynchronous copy hides this time from the training, but the checkpoint does not exist before the writing is over.

**The accident.** Four workers write their parts. Two are finished when a machine dies. On the disk there are now two new parts and, from earlier, four old ones. What may the restarted job load? Certainly not a mixture: half of the weights would come from step 1,500 and half from step 1,000. It must use the old, complete checkpoint.

How does the program know which one is complete? The usual trick is a small additional file, the **manifest**. It lists the step and all parts with their checksums. It is written *last*, after all parts are safely on the disk. And it is not written over the old one directly, because a crash in the middle would destroy both. Instead it is written under a temporary name and then renamed. Renaming a file is **atomic** on ordinary file systems: another program sees either the old or the new file, but never half of each. (Object storage in the cloud has no such renaming. There one writes the manifest as one new object, whose appearance is atomic.)

The program saves four parts and a manifest and lets the process crash after each possible number of operations.

```python
import json, os, tempfile, zlib
import numpy as np
class Crash(Exception): pass
def save(folder, step, shards, crash_after=None):                # crash_after = number of file operations that still succeed
    ops = 0
    def operation(action):
        nonlocal ops
        if ops == crash_after: raise Crash
        action(); ops += 1
    names = {}
    def write(path, data):
        with open(path, "wb") as f: f.write(data); f.flush(); os.fsync(f.fileno())
    for r, a in enumerate(shards):
        name = f"step{step}-shard{r}.bin"; data = a.astype("f8").tobytes(); names[name] = zlib.crc32(data)
        operation(lambda: write(os.path.join(folder, name), data))
    text = json.dumps(dict(step=step, shards=names)).encode()
    operation(lambda: write(os.path.join(folder, "manifest.tmp"), text))
    operation(lambda: os.replace(os.path.join(folder, "manifest.tmp"), os.path.join(folder, "manifest.json")))   # all or nothing
def load(folder):
    m = json.load(open(os.path.join(folder, "manifest.json"))); parts = []
    for name, check in m["shards"].items():
        data = open(os.path.join(folder, name), "rb").read()
        assert zlib.crc32(data) == check, f"{name} is damaged"
        parts.append(np.frombuffer(data, "f8"))
    return m["step"], np.concatenate(parts)
old, new = np.arange(8.), np.arange(8.) + 100
for k in list(range(6)) + [None]:
    with tempfile.TemporaryDirectory() as d:
        save(d, 1000, np.split(old, 4))
        try: save(d, 1500, np.split(new, 4), crash_after=k)
        except Crash: pass
        step, x = load(d); assert np.array_equal(x, old if step == 1000 else new)
        print("no crash     " if k is None else f"crash after {k}", "-> restart from step", step)
```

After every one of the six crashes, the program finds the complete old state of step 1,000, and only after the last operation the new one. This is a good way of testing in general: do not test one crash, but a crash at *every* place. When a part is damaged later, the checksum reveals it at loading time.

### Resume after prefetching has run ahead

Now we can answer the question from the beginning of the chapter. A job makes one update for each pair of batches (accumulation with two micro-batches). It has finished the updates with batches 0 to 5. The loader is fast and already holds batches 6 and 7 in its waiting line. Then the job dies. With which batch must it continue?

There are three candidates. The loader's own position is 8, because this is what it would read next. Whoever saves this number loses batches 6 and 7: they were read, but no update has used them. If one repeats the last update to be on the safe side, one starts with batch 4, and batches 4 and 5 are applied twice. The right answer is 6, the first batch that has not contributed to an update.

The rule behind this is: **save the position of the training, not that of the reader.** A simple contract makes this easy. Save only directly after an update. Write down the weights, the optimizer state, the step, the random states, and the position after the last *used* batch. When loading, throw away everything that was read in advance and read it again. If somebody wants to save between two micro-batches, the half-finished gradient must be saved too, or the group must be repeated from its beginning.

The next program contains a tiny optimizer with a memory, so that the order and the number of the batches matter. It checks all three candidates.

```python
def run_updates(batches, position, state):
    while position + 1 < len(batches):
        gradient = sum(batches[position:position + 2])
        momentum, parameter = state
        momentum = momentum / 2 + gradient
        state = (momentum, parameter - momentum)
        position += 2
    return state

batches = list(range(10))
initial = (0, 0)
saved = run_updates(batches[:6], 0, initial)
uninterrupted = run_updates(batches, 0, initial)
assert run_updates(batches, 6, saved) == uninterrupted
assert run_updates(batches, 8, saved) != uninterrupted
assert run_updates(batches, 4, saved) != uninterrupted
```

The three assertions pass without output: starting at 6 gives exactly the uninterrupted result, and starting at 8 or at 4 does not. A test for a real system does the same. Stop a small training at a known step, continue it, and compare the numbers of the examples, the learning rates, the losses and the weights with those of a run that was never stopped. If the number of machines changes at the restart, the additions happen in another order, and tiny differences in the last digits are normal.

### Living with failures

Beyond checkpoints, several measures make a failure cheaper. **Hot spares** are machines that are switched on and wait. A failed one can be replaced without asking the cluster for new resources. **Health checks** look for sick machines before the start and during the run. Each worker regularly sends a sign of life, a **heartbeat**, so that the system can distinguish a dead worker from a slow one. A small supervising program restarts the job automatically, because people sleep. In **elastic training** the job continues with fewer machines until a replacement comes. This is easy for pure data parallelism and hard if every machine holds a unique part of the model.

The most unpleasant failure is the one that nobody notices. In a **silent data corruption**, a defective chip calculates a wrong number and reports success. In the Llama 3 statistics, six interruptions were attributed to this. A production system at ByteDance found 18 such incidents and 13 faulty GPUs in 35 million GPU hours, with less than 1 percent of additional work (Lei et al., 2026). The typical methods repeat a part of the calculation on another device and compare, or watch for a gradient of one worker that suddenly looks different from the others.

How well does all this work together? The summary is the **goodput**: the share of the paid time that produced lasting progress. Subtract the pauses for saving, the lost work, the restarts, the waiting for machines, and the stalls. If saving and lost work cost 5 percent, restarts 3 and stalls 4, the goodput is about 88 percent. Kokolis et al. (2024) use a similar measure, the effective training time ratio. From eleven months of data of two research clusters with 4 million jobs, they fit a model of the failure times and use it to estimate which countermeasures help at which scale. ByteDance reports a ratio of 97 percent for a run of three months on 9,600 GPUs (Wan et al., 2025).

## Numerical stability

### Short numbers

A computer stores a number such as 0.000123 in three pieces: a sign, a few digits (1.23), and an exponent that says where the point stands ($10^{-4}$, although computers use powers of 2). With more bits for the exponent, we can reach larger and smaller numbers. With more bits for the digits, the numbers lie closer together.

| Format | Bits for exponent | Bits for digits | Largest number | Distance to the next number above 1 |
|---|---|---|---|---|
| FP32 | 8 | 23 | about $3\cdot10^{38}$ | 0.00000012 |
| FP16 | 5 | 10 | 65,504 | 0.00098 |
| BF16 | 8 | 7 | about $3\cdot10^{38}$ | 0.0078 |

The two 16-bit formats have opposite weaknesses. FP16 has a small range. A number above 65,504 becomes infinite (**overflow**), and a number below about 0.00000003 becomes zero (**underflow**). BF16 has the wide range of FP32, but its digits are coarse. After 1 comes 1.0078.

In **mixed precision**, each format does what it is good at. The large matrix multiplications use 16 bits, because they are fast and need half the memory. The master weights, the averages of Adam, and long sums such as the loss stay in 32 bits. PyTorch's `autocast` chooses the format for each operation. Matrix multiplications run in 16 bits and sensitive functions such as the softmax or the logarithm in 32.

Why do we need the master weights? Let a weight be 1, and let each update add 0.0002. In BF16, the next number after 1 is 1.0078. The sum 1.0002 is rounded back to 1. The same happens at every step, so after a thousand updates the weight is still 1, although it should be 1.2. The 32-bit copy collects the small steps, and the 16-bit version is made from it by rounding.

### Loss scaling

FP16 has a second problem. Many gradients are tiny. A gradient of 0.00000001 underflows and becomes 0, and the weight learns nothing. The idea of **loss scaling** (Micikevicius et al., 2017) is to multiply the loss by a large number before the backward pass, for example $S=65{,}536$. By the chain rule all gradients become $S$ times larger and lie in the comfortable range. After the backward pass, in 32 bits, we divide them by $S$ again.

How large should $S$ be? If it is too large, the large gradients overflow. So the program adjusts it. If a gradient is infinite, the update is skipped and $S$ is halved. If many steps in a row went well, $S$ is doubled. PyTorch's `GradScaler` starts with 65,536 and doubles after 2,000 good steps.

```python
import numpy as np
np.seterr(over="ignore"); half = np.float16
print("16-bit: 1e-8 becomes", half(1e-8), "| 1e-8 * 65536 becomes", half(1e-8 * 65536), "| 70000 becomes", half(np.float32(70000)))
weight16, master = half(1.0), np.float32(1.0)
for _ in range(1000): weight16 = half(weight16 + half(.0002)); master += np.float32(.0002)
print(f"1000 updates of 0.0002 to a weight of 1: only 16 bits {weight16}, with a 32-bit master {master:.4f}")
class Scaler:
    def __init__(self, scale=2.0 ** 16, wait=4): self.scale, self.wait, self.good = scale, wait, 0
    def step(self, w, true_gradient, lr):
        scaled = half(true_gradient * self.scale)                # what the 16-bit backward pass delivers
        if not np.isfinite(scaled): self.scale /= 2; self.good = 0; return w, "skipped"
        self.good += 1; used = float(scaled) / self.scale
        if self.good == self.wait: self.scale *= 2; self.good = 0
        return w - lr * used, "done"
s, w = Scaler(), 0.0
for k, g in enumerate([3e-6, 2.5, 2.5, 2.5, 1.0, 1e-7, 1e-7, 1e-7, 1e-7]):
    before = s.scale; w, what = s.step(w, g, .1); print(f"step {k}: gradient {g:<7} scale {before:7.0f} -> {what:7s} w = {w:.8f}")
```

The first two lines of the output show the underflow, the overflow, and the lost updates, here with FP16, whose next number after 1 is 1.00098. The weight stays at 1, and the 32-bit copy reaches 1.2. Then a gradient of 2.5 arrives. Multiplied by 65,536 it is 163,840, too large for FP16, so the step is skipped, and the next one too. With $S=16{,}384$ the product is 40,960, and the update is made. After four good steps in this toy (instead of 2,000), $S$ grows again, and the tiny gradients at the end still move the weight.

BF16 has the wide range, so it normally needs no loss scaling. This is why it is preferred on hardware that supports it. Formats with only 8 bits (FP8) are the next step. With so few bits, each tensor needs its own scale. Micikevicius et al. (2022) report results that match 16-bit training for models of up to 175 billion weights. Chapter 40 treats these formats in depth.

### The mean of means, again

In the first section, one micro-batch had one example and the other had three, and the simple mean was wrong. The next program shows how large this error becomes with texts of random length. There are 64 micro-batches with 20 to 2,000 tokens. The program assumes that short texts are harder, with a mean loss of 1.5 per token instead of 1.

```python
# 5. Loss normalization with variable token counts: mean of per-micro-batch means vs token-weighted mean.
token_losses = [rng.exponential(1.0 + 0.5 * (n < 200), n) for n in rng.integers(20, 2000, 64)]
per_batch_mean = np.mean([l.mean() for l in token_losses])
token_weighted = np.concatenate(token_losses).mean()
short_share_tokens = sum(len(l) for l in token_losses if len(l) < 200) / sum(len(l) for l in token_losses)
short_share_weight = np.mean([len(l) < 200 for l in token_losses])
print(f"mean of micro-batch means {per_batch_mean:.4f} vs token-weighted mean {token_weighted:.4f}")
print(f"short micro-batches hold {short_share_tokens:.1%} of tokens but get {short_share_weight:.1%} of the weight")
```

The short micro-batches (below 200 tokens) contain only 0.9 percent of the tokens but get 9.4 percent of the influence. The loss is 1.044 instead of 1.003. The training runs without any error message, but it optimizes something else than we wanted. The right way: each worker calculates the *sum* of its token losses and counts its tokens. Both are added over all micro-batches and workers, and the division is made once. With DDP, which averages over $W$ workers by itself, one divides each local sum by the global number of tokens and multiplies by $W$.

### When the loss jumps or becomes “not a number”

Large runs have **loss spikes**: the loss jumps up and often comes back. The causes are of different kinds. A batch may contain broken text or a wrong label. The learning rate may be too high for the present state of the model. The attention scores may have grown so large that the softmax becomes extreme. Or a calculation has overflowed.

Several protections are common. **Gradient clipping** limits the length of the complete gradient vector $g$. If its norm $\Vert g\Vert$, the root of the sum of all squares, is larger than a limit $c$, the gradient is multiplied by $c/\Vert g\Vert$. The direction stays, and the step becomes shorter. For $g=(3,4)$ and $c=1$, the norm is 5 and the new gradient $(0.6,0.8)$. With a sharded model, each worker sees only a part of $g$, so the squares must be added over all workers before the root is taken. If the clipping acts in nearly every step, it hides a problem instead of solving it. A **warmup** raises the learning rate slowly at the beginning. Normalizing the queries and keys keeps the attention scores small. Finally, one can skip a batch with an extreme loss, or go back to an earlier checkpoint and leave out the suspicious data.

Worse than a spike is a **NaN**, “not a number”, the result of a calculation such as infinity minus infinity. Every calculation with a NaN gives a NaN, so after one step the whole model is destroyed. How do we find the source? There can be many: a learning rate that is too high, a division by zero, an overflow, broken input, a damaged checkpoint, a faulty custom program on the accelerator. Changing the learning rate, the format and the data at once would be guessing, and even success would teach us nothing.

It is better to search in order. First, make it repeatable: load the last good checkpoint and run the same batch, if possible on a single device. If the NaN appears again at the same step, we are lucky. If it appears only sometimes, look at the hardware, the communication and the order of the data. Then find the *first* tensor that is not finite. Check in the order in which the numbers are produced: input, activations of each layer, loss, gradients, optimizer state. If the loss is still finite and a gradient is not, the fault is in the backward pass. If an activation is already infinite, it is in the forward pass. In a deep network, halve the search each time: is the output of layer 48 still finite? Then look at layer 72. For each tensor, print the smallest and the largest value, the mean, the standard deviation, and the share of finite entries.

### Does the parallel program calculate the same?

A program for 64 devices contains many opportunities for quiet mistakes. A missing all-reduce for one weight that exists on several devices lets the copies drift apart, and the training becomes only a little worse. The best protection is an **equivalence test**. Take a tiny model, a fixed batch, and 64-bit or 32-bit numbers. Calculate the loss, all gradients and the weights after one update on *one* device, and then with the parallel layout. The two must agree up to rounding, for example up to $10^{-6}$ relative to their size. This test runs in seconds and belongs into the automatic tests of the project. Our laboratory at the end does exactly this.

## Orchestration

### Who starts all these programs?

A distributed training is not one program but many copies of the same program, usually one per accelerator. Each copy must know who it is. Its number is called its **rank**. With 4 servers and 8 accelerators each, there are 32 processes with the ranks 0 to 31. The **world size** is 32. The **local rank**, from 0 to 7, tells a process which accelerator of its server belongs to it.

At the beginning, the processes must find each other. They meet at an agreed address, register there, and learn the addresses of the others. This is called the **rendezvous**. If one of them has a wrong address, all others wait. Afterwards they form **groups**: a process may belong to one group for tensor parallelism, another for its pipeline, and a third for the exchange of gradients.

Two kinds of tools share this work, and they are often confused. A **cluster scheduler** such as Slurm or Kubernetes decides which servers a job gets and when. A **launcher** such as `torchrun` starts the processes on these servers, gives them their ranks, and watches them. Slurm asks “which machines?”, and `torchrun` asks “which processes?”.

A training for 128 servers cannot begin with 127. So the scheduler must give all of them at once or none. This is **gang scheduling** (Chapter 71). It should also choose servers that are close to each other in the network. If a more important job needs the machines, the scheduler may stop ours (**preemption**). With a good checkpoint this costs minutes, and without one it costs hours.

Why one process per accelerator, and not one process for all eight of a server? The usual Python executes only one thread of Python code at a time, so one process would have to feed eight devices alone and become a bottleneck. Separate processes also separate failures and make the assignment of devices simple. PyTorch recommends this form in the documentation of DDP. The older `DataParallel`, with one process for several devices, is slower and cannot use several servers.

When a process dies, `torchrun` stops *all* processes of the job and starts them again, up to a maximum number of restarts. Its documentation contains two warnings that are worth remembering. The program must save its own progress, because a restart begins at the top of the script. And the rank of a process may be a different one after the restart, so nothing may depend on “I was rank 3”.

### When everybody waits for everybody

A collective operation works only if all members of the group take part. Now look at this harmless line:

```python
# fragment
if loss > 10: total = all_reduce(loss)      # wrong: perhaps only some ranks see a loss above 10
```

If the loss is above 10 on rank 0 only, rank 0 starts the all-reduce and waits for the others. They have gone on to the next operation, which is another all-reduce. Now the messages of two different operations meet. Either the program stands still for ever (a **deadlock**), or, worse, it adds numbers that do not belong together. The rule is: all ranks call the same collective operations in the same order. A decision that depends on data must first be made common, for example by an all-reduce of the condition.

The simplest collective operation is the **barrier**: nobody continues before everybody has arrived. It carries no data. It is useful when one process does something for all others. Rank 0 downloads a file, and the others wait at the barrier and then read it. The same danger exists here. If only rank 0 calls the barrier, for example within a block `if rank == 0`, it waits for ever. And a barrier in every step costs time, because the fast processes always wait for the slowest.

To avoid endless waiting, collective operations have a **timeout**. The error message then says something like “all-reduce timed out”. Do not conclude that the network is broken. The all-reduce is only the place where the problem became *visible*. One rank may have run out of memory a minute earlier, may be stuck in a slow data loader, or may have taken another branch of the program. So the first question is: what was each rank doing? The last message in the log of the rank that did *not* arrive is more useful than the error messages of the 63 that did.

### Grow slowly

Before a training starts on 4,096 accelerators, it should have run on few. A sensible order is one device, then one server, then two servers, then 16, then all. The first stage finds errors in the model and the data. The second tests the parallel program against a single device. The step from one to two servers tests the network. The later ones show whether the throughput grows as calculated. At each stage, one also kills a process on purpose and checks the restart.

The small first run has the name **canary run**, like the bird that miners took with them to be warned of gas. A mistake that costs 20 dollars on 8 devices costs 20,000 when 4,096 devices repeat it for a few hours. During the main run, the validation loss is compared with the curve that was expected from smaller runs, so that a problem is seen on the first day and not after two weeks.

## Diagnosing poor scaling

### A diagnosis in steps

“The job runs well on 64 GPUs, but with 1,024, sixteen times as many, it is only 2.5 times as fast. Why?” This is a classic question, and it is a test of method. A weak answer guesses: “The network is probably slow.” A strong answer first divides the time of a step, on both sizes and for each worker, and then asks which part has grown.

**Has the exposed communication grown?** With the same global batch, each device has a sixteenth of the work, while the all-reduce is as large as before. This is the case of the table with the 4,096 tokens. Other possibilities are that the messages now pass between racks over a slower or overloaded connection, that the weights are gathered over all 1,024 devices instead of small groups, or that the buckets are too small for so many partners.

**Has the waiting for the slowest worker grown?** Then look for the slow one. It may be an overheated accelerator that has reduced its speed, a server with a slow disk, or an uneven division of the work, such as long sequences on some devices or a popular expert.

**Has the waiting for data grown?** Perhaps the storage worked well with 64 readers and collapses with 1,024.

**Has the bubble grown?** With a fixed global batch and more pipelines, each pipeline has fewer micro-batches, and $(p-1)/(m+p-1)$ rises.

Then come the matching remedies: larger groups of micro-batches between two exchanges, placement according to the network, adding within servers before adding between them, smaller sharding groups, replacing sick machines, sorting by length, faster storage.

### Why the slowest worker matters more and more

Even without any defect, workers are not equally fast in every step. In a synchronous training, the step ends with the slowest. With more workers, the chance that at least one is slow becomes larger. Suppose that each worker is delayed in 1 of 1,000 steps. With 8 workers, a step is delayed with probability $1-0.999^8=0.8$ percent. With 1,024 workers it is $1-0.999^{1024}=64$ percent. A rare problem of one machine has become the normal state of the cluster.

One measurement distinguishes the two large families of causes. For each worker, record when it *arrives* at the all-reduce and when it *leaves*. If all arrive together and leave late, the transport is slow: look at the network. If one arrives late and all others wait for it, look at this worker. If it is always the same one, suspect the machine. If it is a different one each time, suspect the data or the division of the work.

```python
import numpy as np
st = np.random.default_rng(7514)
for spread in (.01, .05):
    print(f"compute time 1 with random variation {spread:.0%}: share of time spent working with 8, 64, 1024, 16384 workers:",
          ", ".join(f"{1 / np.mean([st.normal(1, spread, N).max() for _ in range(200)]):.3f}" for N in (8, 64, 1024, 16384)))
def trace(fault, N=64, steps=200):                               # when does each worker reach the all-reduce, and when does it leave?
    arrive = st.normal(.300, .005, (steps, N))
    if fault == "slow worker": arrive[:, 17] += .120
    if fault == "slow loader": arrive += .200 * (st.random((steps, N)) < .02)
    transfer = .040 * (4 if fault == "slow network" else 1)
    return arrive, arrive.max(1, keepdims=True) + transfer * np.ones((1, N))
def diagnose(arrive, leave):
    last = arrive.max(1); transfer = np.mean(leave.min(1) - last); waiting = np.mean(last - np.median(arrive, 1))
    who = np.bincount(arrive.argmax(1), minlength=arrive.shape[1]); share = who.max() / len(last)
    cause = ("nothing unusual" if waiting + transfer < .060 else "network or collective" if transfer > waiting else f"always worker {who.argmax()}" if share > .5 else "changing workers: data or batches")
    return f"step {np.mean(leave):.3f} s, wait for the last {waiting:.3f} s, transfer {transfer:.3f} s, most frequent last worker {share:4.0%} -> {cause}"
for fault in ("none", "slow network", "slow worker", "slow loader"): print(f"{fault:12s}: {diagnose(*trace(fault))}")
```

The first two lines of the output show the pure effect of chance. With a random variation of 5 percent, 8 workers spend 93 percent of their time working, 1,024 workers 86 percent, and 16,384 workers 83 percent. Then the program creates measurements for 64 workers with a hidden fault and finds its kind:

| Hidden fault | Step | Waiting for the last | Transport | Most frequent last worker | Diagnosis |
|---|---|---|---|---|---|
| None | 0.352 s | 0.012 s | 0.040 s | 4 % | nothing unusual |
| Slow network | 0.472 s | 0.012 s | 0.160 s | 4 % | network |
| Worker 17 is slow | 0.460 s | 0.120 s | 0.040 s | 100 % | worker 17 |
| The loader sometimes stalls | 0.492 s | 0.152 s | 0.040 s | 3 % | data or batches |

The three faults make the step slower by similar amounts. Looking only at the total time, nobody could tell them apart.

### The limit that no network can remove

Suppose that the scaling is perfect. We use 100 times as many devices and a batch 100 times as large. Do we need 100 times fewer updates? At first, a larger batch does help, because the gradient of a small batch contains much chance. But when the batch is so large that the gradient is almost exact, twice as many examples give the same direction, only twice as expensively.

McCandlish et al. (2018) describe this with one number, the **critical batch size** $B_c$. A simple form of their model says that with a batch of size $B$, the number of necessary updates is

```math
S(B)=S_{\min}\Big(1+\frac{B_c}{B}\Big),
```

where $S_{\min}$ is the number with exact gradients. Chapter 41 derives it. Let $B_c=1000$. With $B=100$ we need $11\thinspace S_{\min}$ updates, and with $B=200$ only 6. Doubling the batch has nearly halved the work, so twice the machines give nearly twice the speed. With $B=4000$ we need 1.25, and with $B=8000$ we need 1.125. Now twice the machines save only 10 percent of the time. Beyond a few times $B_c$, additional machines buy almost nothing.

If we enlarge the batch in the useful range, the learning rate should follow. A gradient with less chance permits larger steps. A common rule for simple gradient descent is **linear scaling**: twice the batch, twice the learning rate, together with a warmup. Goyal et al. (2017) used it to train an ImageNet model with batches of up to 8,192 pictures without loss of accuracy. For Adam, people often use the square root of the factor instead. Both are starting points for a test, and not laws.

### Research on reliability and stragglers at scale

Until about 2023, most knowledge about these failures was private. Since then several operators have published numbers. We have already met the interruptions of Llama 3 and the clusters of Kokolis et al. (2024). The latter also point out that large jobs are the most vulnerable, while small jobs are the majority and should not be forgotten.

Lin et al. (2025) studied five months of a training cluster at ByteDance and asked a “what if” question: how fast would each job have been without stragglers? They simulate this case from the recorded times and compare it with reality. One result is that stragglers are not always caused by defective hardware. Several factors can produce them. This supports the order of our diagnosis: measure per worker first, and blame the hardware or the network only afterwards.

Silent errors have become a subject of their own. LLM-PRISM (Tyagi et al., 2026) simulated faults of chips in more than 7,000 training runs. The models tolerated rare faults, but certain parts of the chip and certain number formats led to complete divergence even at moderate rates. Altenbernd et al. (2026) inject errors into training runs with up to 1.3 billion weights and find that repeating the last step after a suspicious signal effectively limits the damage.

## Worked design: a 100-billion-parameter dense transformer on 1,024 GPUs

**The question.** “Design the training of a dense language model with 100 billion parameters.” Before I calculate, I ask for what is missing: the shape of the model, the length of the sequences, the number of training tokens, the hardware, the connections, and the date by which it must be finished. We agree on 96 layers, vectors of length 9,216, sequences of 4,096 tokens, $10^{12}$ tokens in total, and 128 servers with 8 GPUs of 80 GB each. Within a server the GPUs are connected directly, and between servers each has 400 Gbit/s, which are 50 GB/s.

**Memory first.** The state needs $16\cdot10^{11}$ bytes, or 1.6 TB. Twenty GPUs would have exactly this memory and not one byte for activations. Plain data parallelism is out of the question, because no single GPU can hold a copy.

**Three candidates.** Our planning program from the section on sharding has already compared them (with one sequence per micro-batch):

| Layout on 1,024 GPUs | State | Activations | Peak | Sent per update between copies |
|---|---|---|---|---|
| FSDP over all | 1.6 GB | 123.2 GB | 134.9 GB, too large | 599 GB |
| Tensor parallelism over 8, FSDP over 128 | 1.6 GB | 15.4 GB | 23.5 GB | 74 GB |
| Tensor 8 × pipeline 8 × data 16, ZeRO stage 1 | 7.4 GB | 15.4 GB | 28.8 GB | 5.9 GB |

The first layout has the smallest state and still fails, because the activations of one sequence through all 96 layers do not fit. Activation checkpointing would repair this. But 599 GB per update need 12 seconds on the network, while the calculation for one sequence per GPU takes about 6. It would also mean that every layer waits for the slowest of 1,024 GPUs.

Tensor parallelism over all 1,024 GPUs would send its activations between the servers in every layer. We have calculated that even for 8 GPUs the slower network would take longer than the calculation. And a pipeline alone would need very many stages, with a large bubble.

The second candidate is quite reasonable. It has no bubble and is simple to operate. The 74 GB take 1.5 seconds, and with several sequences per update they can be hidden to a good part. I would mention it to the interviewer as an alternative and decide by a measurement. The third sends the least over the slow network, and I choose it here in order to discuss the pipeline.

**The third layout in detail.** Each server holds one stage of 12 layers, cut into 8 pieces. Eight servers form one copy of the model, and there are 16 copies. Each GPU holds a sixty-fourth of the weights and gradients, $4\cdot10^{11}/64=6.25$ GB. The master weights and the optimizer state are divided further among the 16 copies, $12\cdot10^{11}/(64\cdot16)=1.17$ GB. These are the numbers that the program in the section on data parallelism printed.

**Time.** Let one update use 1,024 sequences, or 4.2 million tokens. Each copy receives 64 sequences, which go through the pipeline as 32 micro-batches of 2. (The activations then double to 31 GB, and the peak of about 44 GB still fits.) The calculation takes $6\cdot10^{11}\cdot4.2\cdot10^6/(1024\cdot0.4\cdot10^{15})=6.1$ seconds. The tensor-parallel messages take about 1 second. The bubble of $7/39$ stretches this by the factor $39/32$, and we get 8.7 seconds per update. The exchange of gradients between the copies, 0.12 seconds, is hidden. This makes 480,000 tokens per second. For $10^{12}$ tokens we need 24 days without failures. The MFU is 28 percent, if the GPU's maximum is $10^{15}$. This is lower than in the published runs, and I would say where the rest is: mainly in the bubble, which an interleaved schedule reduces, and in the assumption that a GPU reaches only 40 percent of its maximum in the calculation.

**Failures.** With 50,000 hours per GPU, the job fails about every 49 hours. A checkpoint of 1.2 TB is written in 60 seconds at 20 GB/s, with a pause of 5 seconds. The Young–Daly interval is $\sqrt{2\cdot5\cdot176{,}000}=1{,}300$ seconds, about 22 minutes. The loss through checkpoints is below 1 percent. So here the restarts and the discovery of silent problems deserve more attention than the interval.

**Before the start.** I test the layout with a tiny model against a single GPU, measure memory and time on 64 GPUs, one complete copy, then on 128, and then on all. I kill a server on purpose and check that the restart continues with the right data. Only then does the long run begin, with an alarm for each worker's time, the norm of the gradients, and the validation loss.

## Worked design: continuous retraining for a recommender

**The task.** The news app, now with 20 million readers, wants to learn from the clicks of yesterday every night, and it wants to show articles that are only one hour old. Design the training.

**Two speeds.** The slow part of the model, how interests, topics and times of day play together, changes little from day to day. The fast part is the articles, half of which did not exist yesterday. So we make two loops.

**Every night,** the pipeline takes the displays of the last day with their matured labels, checks them, and trains, starting from yesterday's weights. One fifth of each batch comes from older days, so that rare topics are not forgotten. The new model is evaluated on the most recent hours, which were not used in the training. Three gates can block it: the ranking quality (measured by NDCG, which rewards good articles at the top of the list), the calibration for the ten largest groups of readers, and the time per request. Calibration means that of all displays with a predicted click probability of 5 percent, about 5 percent are really clicked.

**Every hour,** a small job trains only the vectors of the new and very active articles on the latest clicks. Everything else stays fixed. Because no human looks at this, it has its own checks: are the lengths of the vectors in the usual range? Do well-known articles still have nearly the same neighbours? Is the loss on a small sample not worse? If something is suspicious, the new vectors are not published, and new articles are described by their content only.

**Every Sunday,** a training from zero uses 90 days. If it is clearly better than the model that has been continued every night, small errors have accumulated, and the new one takes over.

**Going back.** Vectors and model belong together, because a vector has a meaning only for the model that it was trained with. So the release is a package with one number, and going back restores both.

**How often, really?** We measure instead of guessing. We freeze a model and look at how its loss grows during the following hours and days. If it grows by 0.004 per day, and a nightly training costs the equivalent of 0.002 loss-days, the best interval is $\sqrt{2\cdot0.002/0.004}=1$ day. (The numbers are invented.) We repeat this measurement every quarter.

## Implementation laboratory

### A distributed training that you can read in one evening

Several programs of this chapter have shown one mechanism each. Now we put them together. The following program trains a small neural network with real processes that can only talk to their neighbours. It uses nothing but NumPy and the pipes of the operating system, so that every message is visible.

The program contains the ring with its two halves, and between them the update of ZeRO stage 1, where each worker keeps the optimizer state only for its own slice of the weights. The sum of the gradients is divided once by the number of all examples. The order of the data can be continued at any step. Every 20 steps, the workers write a checkpoint in parts, followed by a manifest. One worker dies in the middle of such a checkpoint. A small launcher notices this, stops the others, and starts again with *fewer* workers.

The most interesting part is the resharding. The files of four workers contain the slices of the weights and of the optimizer state in order. A restarted worker reads all of them, joins them to the complete vectors, and cuts out its own new slice. It does not need to know anything about the old workers except the order of the files.

```python
import json, multiprocessing as mp, os, tempfile, time
import numpy as np
fork = mp.get_context("fork")
SIZES = [(4, 8), (8, 1)]; SIZE = sum(a * b for a, b in SIZES)                       # a small network: 4 inputs, 8 hidden units, 1 output
data = np.random.default_rng(7515); X = data.normal(size=(600, 4)); Y = np.sin(X[:, :1]) + X[:, 1:2] * X[:, 2:3]

def loss_and_gradient(flat, x, y):                                                   # SUMS over the examples, not means
    A, B = flat[:32].reshape(4, 8), flat[32:].reshape(8, 1); h = np.tanh(x @ A); e = h @ B - y
    return .5 * np.sum(e ** 2), np.concatenate([(x.T @ ((e @ B.T) * (1 - h ** 2))).ravel(), (h.T @ e).ravel()])

class Ring:                                                                          # each worker talks only to its two neighbours
    def __init__(self, rank, world, to_right, from_left): self.r, self.n, self.out, self.inp = rank, world, to_right, from_left
    def exchange(self, a): self.out.send(a); return self.inp.recv()
    def reduce_scatter(self, parts):                                                 # afterwards, worker r owns the finished sum of part r
        for t in range(self.n - 1):
            i, j = (self.r - 1 - t) % self.n, (self.r - 2 - t) % self.n; parts[j] = parts[j] + self.exchange(parts[i])
        return parts[self.r]
    def all_gather(self, mine):
        parts = [None] * self.n; parts[self.r] = mine
        for t in range(self.n - 1):
            i, j = (self.r - t) % self.n, (self.r - 1 - t) % self.n; parts[j] = self.exchange(parts[i])
        return parts
    def barrier(self): self.all_gather(np.zeros(1))                                  # nobody leaves before everybody has arrived

def worker(rank, world, pipes, folder, steps, every, kill):
    ring = Ring(rank, world, pipes[rank][0], pipes[(rank - 1) % world][1]); batch = 24
    cut = [len(p) for p in np.array_split(np.zeros(SIZE), world)]; lo = sum(cut[:rank]); hi = lo + cut[rank]; ends = np.cumsum(cut)[:-1]
    w = np.random.default_rng(1).normal(0, .5, SIZE); m = v = np.zeros(hi - lo); step = 0
    if os.path.exists(f"{folder}/manifest.json"):                                    # resume: the shards may come from another number of workers
        man = json.load(open(f"{folder}/manifest.json")); step = man["step"]
        whole = np.concatenate([np.load(f"{folder}/{f}") for f in man["files"]], axis=1); w = whole[0].copy(); m, v = whole[1, lo:hi], whole[2, lo:hi]
    while step < steps:
        epoch, k = divmod(step, len(X) // batch); ids = np.random.default_rng([5, epoch]).permutation(len(X))[k * batch:(k + 1) * batch][rank::world]
        loss, g = loss_and_gradient(w, X[ids], Y[ids])
        g = ring.reduce_scatter(np.split(g, ends)) / batch                           # sum over all workers, then divide ONCE by all examples
        step += 1; m = .9 * m + .1 * g; v = .999 * v + .001 * g ** 2                 # Adam, only for the own slice (ZeRO stage 1)
        mine = w[lo:hi] - .01 * (m / (1 - .9 ** step)) / (np.sqrt(v / (1 - .999 ** step)) + 1e-8)
        w = np.concatenate(ring.all_gather(mine))
        if step % every == 0:
            if kill == (rank, step): os._exit(1)                                     # the machine dies before its shard is written
            np.save(f"{folder}/step{step}-of{world}-{rank}.npy", np.stack([w[lo:hi], m, v])); ring.barrier()
            if rank == 0:
                json.dump(dict(step=step, files=[f"step{step}-of{world}-{r}.npy" for r in range(world)]), open(f"{folder}/tmp", "w"))
                os.replace(f"{folder}/tmp", f"{folder}/manifest.json")
            ring.barrier()
    if rank == 0: np.save(f"{folder}/final.npy", w)

def launch(world, folder, steps=200, every=20, kill=None):                           # a very small torchrun
    pipes = [fork.Pipe()[::-1] for _ in range(world)]
    team = [fork.Process(target=worker, args=(r, world, pipes, folder, steps, every, kill), daemon=True) for r in range(world)]
    for p in team: p.start()
    while any(p.is_alive() for p in team) and not any(p.exitcode for p in team): time.sleep(.01)
    ok = all(p.exitcode == 0 for p in team)
    for p in team: p.kill(); p.join()                                                # one dead worker: stop all, because the others wait for ever
    return ok

mean_loss = lambda w: loss_and_gradient(w, X, Y)[0] / len(X)
with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b, tempfile.TemporaryDirectory() as c:
    launch(1, a); one = np.load(f"{a}/final.npy"); launch(4, b); four = np.load(f"{b}/final.npy")
    print(f"one process: loss {mean_loss(one):.6f}; four processes: loss {mean_loss(four):.6f}; largest difference of a weight {np.abs(one - four).max():.1e}")
    print("four processes, worker 2 dies at step 120: finished =", launch(4, c, kill=(2, 120)))
    print("last complete checkpoint: step", json.load(open(f"{c}/manifest.json"))["step"], "| new files of step 120:", len([f for f in os.listdir(c) if f.startswith("step120")]))
    print("restart with three processes: finished =", launch(3, c)); three = np.load(f"{c}/final.npy")
    print(f"loss {mean_loss(three):.6f}; largest difference from the uninterrupted run {np.abs(one - three).max():.1e}")
```

| Run | Loss after 200 steps | Largest difference of a weight |
|---|---|---|
| One process | 0.488069 | – |
| Four processes | 0.488069 | $3\cdot10^{-16}$ |
| Four, a crash at step 120, then three processes | 0.488069 | $4\cdot10^{-16}$ |

The differences are those of rounding in 64-bit numbers. They are not exactly zero, because the gradients of the examples are added in another order. When worker 2 dies at step 120, three of the four files of this step are already on the disk, but the manifest still names step 100. So the restart ignores the three files and repeats 20 steps.

Read the function `worker` once more and look for the two places where all wait for each other. The first barrier makes sure that rank 0 writes the manifest only after all parts are complete. The second makes sure that nobody continues before the manifest exists. If you remove the first one, the program will almost always still work, and this is what makes such mistakes dangerous.

For simplicity, two things are missing. The files have no checksums, which we have treated above. And the launcher sees only processes that *end*. A process that hangs would need a time limit.

### The same with PyTorch

In practice, nobody writes the ring by hand. The next program does the usual thing: `torchrun` starts the processes, `DistributedDataParallel` averages the gradients, and `DistributedSampler` divides the data. Interviewers sometimes ask for such a loop at the whiteboard, so it pays to know each line. On a machine with GPUs, one would replace `gloo` by `nccl` and move the model and the data to the device with the local rank.

The program accumulates two micro-batches and exchanges gradients only after the second. It clips the gradient, saves after each epoch, and can be continued with another number of processes.

```python
import os, subprocess, sys, tempfile
script = r'''
import contextlib, os, torch, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, TensorDataset, DistributedSampler
torch.set_num_threads(1); dist.init_process_group("gloo")                      # "nccl" on GPUs; torchrun has set the addresses
rank, world, path = dist.get_rank(), dist.get_world_size(), os.environ["CKPT"]
torch.manual_seed(0); x = torch.randn(256, 8); y = x[:, :1] * 2 - x[:, 1:2]    # every process builds the same data
net = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))
model = DDP(net); optimizer = torch.optim.AdamW(model.parameters(), lr=.03)
sampler = DistributedSampler(TensorDataset(x, y), shuffle=True, seed=3)        # gives each process its own part
loader = DataLoader(TensorDataset(x, y), batch_size=32 // world, sampler=sampler); parts = 2; first = 0
if os.path.exists(path):
    saved = torch.load(path); net.load_state_dict(saved["model"]); optimizer.load_state_dict(saved["optimizer"]); first = saved["epoch"]
for epoch in range(first, int(os.environ["EPOCHS"])):
    sampler.set_epoch(epoch)                                                   # without this line, every epoch has the same order
    for i, (a, b) in enumerate(loader):
        last = (i + 1) % parts == 0
        with contextlib.nullcontext() if last else model.no_sync():            # exchange gradients only after the last part
            loss = torch.nn.functional.mse_loss(model(a), b) / parts; loss.backward()
        if last:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step(); optimizer.zero_grad(set_to_none=True)
    if rank == 0:
        torch.save(dict(model=net.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch + 1), path + ".tmp"); os.replace(path + ".tmp", path)
    dist.barrier()                                                             # nobody starts the next epoch before the file exists
total = torch.nn.functional.mse_loss(net(x), y).detach(); check = torch.cat([p.detach().ravel() for p in net.parameters()]).sum()
both = [torch.zeros(()) for _ in range(world)]; dist.all_gather(both, check)
if rank == 0: print(f"{world} process(es): loss {total:.5f}, sum of the weights {check:.5f}, same on all processes: {all(b == check for b in both)}")
dist.destroy_process_group()
'''
def torchrun(world, epochs, checkpoint):
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={world}", f"{folder}/train.py"]
    out = subprocess.run(command, env={**os.environ, "CKPT": f"{folder}/{checkpoint}", "EPOCHS": str(epochs), "OMP_NUM_THREADS": "1"},
                         capture_output=True, text=True, timeout=180)
    return (out.stdout.strip() or out.stderr[-800:]).splitlines()[-1]
with tempfile.TemporaryDirectory() as folder:
    open(f"{folder}/train.py", "w").write(script)
    for world in (1, 2, 4): print(torchrun(world, 10, f"c{world}.pt"))
    print("stop after 5 epochs:", torchrun(2, 5, "stopped.pt")); print("continue with four: ", torchrun(4, 10, "stopped.pt"))
```

All runs end with a loss of 0.07970 and the same sum of the weights: with one, two and four processes, and also the run that was stopped after five epochs with two processes and continued with four. (With other versions of PyTorch the numbers can differ.) The printed test at the end of each line is worth copying into real projects. It compares the sum of the weights on all processes. If the copies have drifted apart, somebody has forgotten an all-reduce.

Three details are easy to get wrong. The batch size of each process is the global size divided by the number of processes. If we forget this, more processes silently mean a larger batch. The clipping comes after the exchange, because the norm must be that of the common gradient. And only rank 0 writes the file, but *all* call the barrier.

## Research state, 2024–2026

**Failures without a full restart.** A classic restart stops all, loads the checkpoint, and repeats the lost steps. Several systems of the last two years try to avoid parts of this. TierCheck (2026) keeps small, frequent checkpoints in the memory of the own and of neighbouring servers and moves complete ones to the slow storage in the background. PHOENIX (2026) replaces failed servers by spare ones while the job keeps running. LiveR (2026) changes the number of machines during the training and sends the state directly over the network instead of through the storage. FailBench (2026) compares eight such methods on seven kinds of parallel training and finds no universal winner. The best choice depends on the architecture. Its cluster has only 8 GPUs, so it says little about thousands.

**Proof instead of tests.** An asynchronous checkpointer has many possible orders of events, and a mistake in a rare order produces a file that loads without an error but is wrong. vCheck (2026) is a checkpointer whose correctness was proved with a proof program. The proof covers the running code of the checkpointer, and not the whole training system.

**Training in distant places.** All methods of this chapter exchange gradients in each update and need a fast network. DiLoCo (Douillard et al., 2023) lets groups of machines train alone for many steps and then combines their *changes* of the weights. In its experiments with 8 groups, it needs 500 times less communication for the same quality. Decoupled DiLoCo (2026) removes the common meeting point, too: a central program waits only until a minimum number of groups has delivered and a short extra time has passed. Then it combines what has arrived, so slow or failed groups do not stop the others. Whether such methods reach the quality of fully synchronous training with many groups and very large models is still being studied.

**Other optimizers.** Muon treats a weight matrix as a whole and makes its update approximately orthogonal. Liu et al. (2025) report about twice the efficiency of AdamW in their experiments. For the distribution this has a consequence. Adam can update each number alone, so any slice will do, as in our laboratory. Muon needs whole matrices, so the shards must be cut along the borders of the matrices, or the matrices must be gathered first.

**The compiler takes over.** Placing the collective operations, collecting them in buckets and fetching in advance were done by hand for years. SimpleFSDP (Zhang et al., 2024) lets the compiler see the calculation and the communication in one graph and move them. TorchTitan (Liang et al., 2024) is an open PyTorch project in which the methods of this chapter can be combined and read.

## Interview questions with model answers

**“How much memory does training a 7B model with Adam need?”** I count per parameter: 2 bytes for the 16-bit weight, 2 for the gradient, 4 for the master weight, and 8 for Adam's two averages. That is 16 bytes, or 112 GB. The activations come on top and depend on the batch and the sequence length. One GPU with 80 GB is not enough, so I would shard the state over several.

**“DDP or FSDP?”** DDP if a complete copy with its optimizer state fits and leaves room for a useful micro-batch. It is simpler and sends less. FSDP if it does not fit. It sends about one and a half times as much, but the freed memory can allow larger micro-batches. With many machines I shard within groups.

**“Why keep tensor parallelism within a node?”** It adds up activations four times per layer, and the next layer cannot start before the sum is there. So it needs the fastest connection. Gradients are exchanged once per update and can travel in the background, so they may use the slower network.

**“How often should a large job checkpoint?”** About every $\sqrt{2\delta M}$ seconds, where $\delta$ is the pause for saving and $M$ the mean time between failures. More important is to make the pause and the writing time short. I also test the restart.

**“How do you decide how often to retrain a production model?”** I freeze a model and measure how its quality falls on later data. I compare this loss with the cost and the risk of a training. A model cannot be fresher than its labels, so for faster reactions I use fresh inputs.

**“GPU utilization is 40% and memory is nearly full. What do you check?”** Full memory only says that the weights lie there. I look at the time line of a step: waiting for data, waiting for messages, waiting for other workers, many tiny calculations. A quick test is a batch that stays in memory. If the training is then fast, the loader is the problem.

**“What does gradient accumulation do, and what does it not do?”** It calculates the gradient of a large batch in several small portions, so the activations need less memory. It does not reduce the memory of weights, gradients or optimizer state. With DDP, I exchange gradients only after the last portion. And I divide by the number of all tokens, once.

**“What does `torch.distributed.barrier()` do?”** *(Reported: OpenAI, PracHub, 2025, in our wording.)* Every process waits until all processes of the group have called it. It carries no data. I use it, for example, when rank 0 prepares a file for the others. If one process does not call it, all others hang. In each step it would cost time, because all wait for the slowest.

**“The job resumes, but the loss diverges. What failed?”** *(Named as a preparation question by PracHub, 2026.)* Probably something other than the weights is missing: Adam's averages, the step number for the learning rate, the loss scale, or the position in the data. I continue a small run and an uninterrupted one side by side and compare the first step after the restart, number by number.

**“Would adding more GPUs fix an out-of-memory error?”** With DDP no, because each GPU holds everything. With sharding or tensor parallelism yes, for the part that is divided. First I find out which part of the memory is too large.

## Hard interview questions with worked answers

**Q1 (scaling). “A 200B model trains correctly on 64 GPUs but 1,024 GPUs give only 2.5 times the throughput. Diagnose and redesign.”** The efficiency is $2.5/16=16$ percent. I measure the parts of a step for each rank on both sizes. My first suspicion is that the global batch was kept fixed. Then each GPU has a sixteenth of the tokens, and the communication, which was hidden before, lies open. If FSDP gathers the weights over all 1,024 GPUs, every layer also waits for messages between the racks. And with more ranks, some rank is nearly always slow. In the new design, tensor parallelism stays within each server, a pipeline spans a few servers, and the sharding works in groups that hang on one switch. I make the global batch larger only if it is still below the critical batch size, and check this with the validation loss per token. Slow servers are found by their arrival times and replaced. Then I repeat the measurement at 128, 256 and 512, to see where the efficiency breaks.

**Q2 (checkpointing). “A 4,000-GPU job has a measured mean time between interruptions of 2 hours; a synchronous checkpoint takes 8 minutes; restart takes 15 minutes. What fraction of time is wasted, and what would you change first?”** With $\delta=480$ and $M=7{,}200$ seconds, the interval is $\sqrt{2\cdot480\cdot7200}=2{,}630$ seconds, or 44 minutes. Saving and repeated work cost $\sqrt{960/7200}=37$ percent, and restarts $900/7200=12.5$ percent. So about half of the time is lost. (The approximation is rough here, because the interval is not small compared with $M$.) First I make the checkpoint asynchronous, with a pause of 5 seconds. This does *not* bring the loss to the 4 percent that the formula promises, because a checkpoint counts only when it is written. If the writing still takes 8 minutes, 11 percent remain. So the parts are written in parallel, and a copy goes into the memory of a neighbouring server. Second, spare servers and prepared software shorten the restart. Third, 2 hours for 4,000 GPUs mean only 8,000 hours per GPU, which is bad. I look for the sick machines.

**Q3 (numerics). “Loss spikes every few thousand steps in a large run, then recovers. What do you investigate?”** I look at what is common to the spikes. For each one, I note the data in the batch, the norm of the gradient for each layer, the size of the attention scores, and the learning rate. If the same files appear, I read them. If the norm of one rank jumps and those of the others do not, I suspect its data or its hardware, and repeat the step on another machine. If the attention scores grow slowly before each spike, I normalize the queries and keys. With FP16, I check whether the loss scale has overflowed. As an immediate protection, I clip the gradient and skip extreme batches, but I count how often this happens.

**Q4 (pipeline design). “Design the retraining pipeline for a fraud model whose labels mature in 60 days.”** The model cannot learn from the last 60 days in the normal way. Freshness must come from the inputs: the number of payments with this card in the last ten minutes, or connections to known fraudsters. Fast but incomplete signals, such as calls from customers, can train a second model or enter with a correction for the delay (Chapter 72). I train every week on matured data, with more weight for recent weeks. The evaluation uses the newest matured period and counts money: a missed fraud costs more than a blocked customer. I check the calibration for each group of shops. The new model first runs silently beside the old one, and people look at the cases where the two disagree. Finally, payments that we block never show whether they were fraud. So a small random part of the doubtful ones is let through, to keep the training data honest.

**Q5 (cadence). “Our ranker is retrained daily. Leadership asks for hourly retraining. How do you decide?”** With a daily training, the average age of the model is half a day. If the loss grows by $g$ per day, hourly training saves at most about $g/2$ per day, and it costs 23 more trainings. I measure $g$ with a frozen model over the hours of several days. Then I ask about the labels. If purchases arrive after two days, hourly training mostly sees “no purchase yet”. My expectation is that most of the freshness comes from new articles and from the interests of the moment. Both can be updated each hour without training the whole model: vectors for new articles, fresh counters, and the calibration. I would propose this first and compare the two in an experiment.

**Q6 (asynchrony). “Moving from synchronous to asynchronous data parallelism on 64 workers made training diverge. Why?”** Each gradient is now about 63 updates old. On a parabola with curvature $h$, gradient descent with the staleness $\tau$ is stable only for $\eta h< 2\sin(\pi/(2(2\tau+1)))$. For $\tau=63$ this is 0.025, about 80 times smaller than the 2 of the synchronous case. A learning rate that was fine before is now far too large. I can make it smaller, limit the staleness, or go back to synchronous training for the dense part. For the rows of embedding tables, asynchronous updates are less dangerous, because two workers rarely touch the same row at the same time.

**Q7 (memory). “How do you estimate the memory for fine-tuning a language model?”** *(Reported: Voleon, PracHub, 2025, in our wording.)* I ask first: which optimizer, which number formats, how many trainable parameters, which batch and sequence length? Let $P$ be all parameters and $P_t$ the trainable ones. With 16-bit weights, the weights need $2P$, and the gradients, master weights and Adam's averages need $14P_t$. The activations are about $34\thinspace sbh$ per layer for a classic layer, or $2sbh$ if every layer is recalculated. Temporary space comes on top, and I look at the peak and not at the average.

For 7 billion parameters and full training, this makes 112 GB plus activations. With LoRA and 20 million trainable parameters, it is $14+0.28$ GB plus activations. So with LoRA, the activations can become the largest part. The use of the finished model costs the same as before, because all weights still take part in each prediction. Why can it fail although the sum fits? Because of the peak of a single operation, of buffers for messages, or because the free memory is cut into small holes.

**Q8 (FSDP inside). “Follow one layer through a training step with FSDP. What happens to its parameters?”** *(Reported: ByteDance, PracHub, 2026, in our wording.)* Between the steps, each worker holds a slice of the weights, of the gradient and of the optimizer state. Just before the layer calculates in the forward pass, an all-gather brings the complete weights together. After it, the complete copy is thrown away and the slice remains. In the backward pass, the weights are gathered again, because the gradient of the input needs them. When the layer's gradient is ready, a reduce-scatter adds the gradients of all workers and leaves each with the sum for its slice. The optimizer then works on the slice alone.

In PyTorch, this can be attached to the layers with **hooks**, functions that are called before or after a layer runs forward or backward. So the user's model does not change. While layer 5 calculates, the weights of layer 6 are already on their way in a second stream of the GPU. If one wraps very small units, there are many short messages. With very large ones, a large part of the model lies complete in memory. One transformer layer per unit is a good start. I add tensor parallelism if even one layer or its activations are too large, or if gathering takes too long.

**Q9 (parallelism). “Which kinds of distributed training exist, and how does backpropagation run in each?”** *(Reported in similar forms: Amazon, 2025, and Roblox, 2026, PracHub, in our wording.)* I explain each by what a device has and what it lacks. In data parallelism, it has the complete model and lacks the gradients of the other examples, so an all-reduce averages them. In sharded data parallelism, it also lacks most of the weights and gathers them before use. In tensor parallelism, it has a part of each matrix. For a column cut, the backward pass lacks the contributions of the other columns to the gradient of the *input*, and an all-reduce adds them. In pipeline parallelism, it has some layers and lacks the gradient of its output, which the next stage sends. The gradients of its own weights need no further communication. In practice, tensor parallelism is used in the server, the pipeline or sharding across servers, and copies of the whole on top.

**Q10 (orchestration). “Design the orchestration for versioned machine-learning data workflows.”** *(Reported: Mercor, PracHub, 2026, in our wording.)* Each workflow is a graph of tasks. A task names its inputs by version, its code version and its needs, such as 16 processors or one GPU. The result gets a name calculated from these, so a repetition finds the existing result, and nothing is produced twice. The state of every task lies in a database. A scheduler gives ready tasks to workers for a limited time. If a worker stops sending signs of life, another one gets the task. Since the first may still be alive, a result becomes visible only through one atomic operation, and the second one to finish changes nothing.

A data set is published by a manifest after its checks have passed, so that no training can see an unchecked or half-written one. Temporary errors are repeated with growing pauses, and data errors are not. A backfill is an ordinary run for old days, with low priority and without the release. Each team has a limit on its resources. If the interviewer asks what I would build myself: probably nothing of the scheduler, because there are proven ones. I would build the naming of the results and the checks.

**Q11 (platform). “Design a shared platform for distributed training.”** *(Reported: Nuro, PracHub, 2026, of which only a one-line outline is public.)* I begin with one user's experience: a command with the program, the data version, the number of GPUs, and the priority. The platform checks the quota of the team and waits until all machines are free at the same time. It places them close to each other in the network, starts the processes, and tells them how to find each other. It records the code, data and settings automatically, because people forget it. For failures, it offers a checkpoint library and restarts the job from the last complete manifest, up to a limit. A job that fails three times at the same step has a bug and is stopped. Unused quota may be borrowed by others, but their jobs can be interrupted after a warning of some minutes, in which they save. I measure the goodput and the waiting time of each team, and not only how many GPUs are occupied. Chapter 99 treats such platforms.

**Q12 (new hardware). “You have a model trained on a large data set. New devices measure slightly different inputs, with the same kind of label. There is a small labelled set and a large unlabelled one from the new devices. How do you build and test the new model?”** *(Reported: Meta, applied scientist intern, PracHub, 2026, in our wording.)* First I measure the simplest answer: the old model on the new labelled data. Then I try to translate the new inputs into the old ones, for example with recordings of the same persons with both devices, if they exist. The main plan is to start from the old weights and train on both data sets, with a sign for the device. The small labelled set must not be drowned, so it gets a fixed share of each batch.

The unlabelled data can teach the first layers how the new measurements look, for example by predicting hidden parts of the input. Later, confident predictions can serve as additional labels, with care, because they repeat the model's own mistakes. The most important point is the test. It must contain *new persons*, so I divide the data by person and not by row, and I look at the results by group and by device. The question also has a trap: if labels exist only for easy cases, the test shows only these. I ask how they were collected.

**Q13 (spoken summary). “Summarize how you would train a 100B model, in two minutes.”** “I begin with memory. The weights alone have 200 GB in 16 bits, and the training state has about 1.6 to 1.8 TB, depending on the format of the gradients. So copies are impossible, and I divide. Inside each server I cut the matrices, because this method speaks in every layer and needs the fastest connections. Across servers I use a pipeline or sharded data parallelism, whichever measures better. The micro-batch follows from the memory for activations. I accumulate until the global batch is reached, which also makes the exchange of gradients rare enough to be hidden. I check this in a profile and do not assume it. For operation, I write checkpoints in parts and in the background, keep the order of the data reproducible, and measure the time of every rank. I grow in stages, from one GPU to the full cluster. If the efficiency falls at some size, I look at what changes there: the network, the batch per device, or a slow machine.”

## Exercises

**Exercise 75.1.** Estimate the per-worker communication volume of a ring all-reduce of 14 GB of gradients over 256 workers, and its time at 50 GB/s.

*Solution.* Each worker sends $2\cdot\frac{255}{256}\cdot14=27.9$ GB. At 50 GB/s this takes 0.56 seconds. With 8 workers it would be 24.5 GB and 0.49 seconds, so the number of workers hardly matters.

**Exercise 75.2.** A pipeline has 12 stages. How many micro-batches keep the bubble below 10%?

*Solution.* We need $11/(m+11)< 0.1$, so $m+11>110$ and $m>99$. With 100 micro-batches, the bubble is $11/111=9.9$ percent. This is a lot of micro-batches, and an interleaved schedule would need fewer.

**Exercise 75.3.** A job has a mean time between failures of 6 hours and a checkpoint cost of 30 seconds. What is the Young–Daly interval and the approximate waste?

*Solution.* Six hours are 21,600 seconds. The interval is $\sqrt{2\cdot30\cdot21{,}600}=1{,}138$ seconds, about 19 minutes. The lost share is $\sqrt{60/21{,}600}=5.3$ percent, and the restarts come on top. The interval is the same as in the example with 60 seconds and 3 hours, because only the product $\delta M$ counts. The loss is half as large.

**Exercise 75.4.** A frozen model loses 0.5% of relative quality per day. Retraining costs the equivalent of 0.2% of a day's value. How often should it be retrained, approximately?

*Solution.* With an interval of $T$ days, the average age is $T/2$ and the average loss $0.25\thinspace T$ percent. The trainings cost $0.2/T$ percent per day. The derivative $0.25-0.2/T^2$ is zero for $T=\sqrt{0.8}=0.9$ days. So train every day.

**Exercise 75.5.** Why does a model that trains correctly with DDP produce different results with FSDP in bitwise terms, and is that a bug?

*Solution.* The gradients are added in another order and in other portions, and each addition rounds. The sum of the same numbers therefore differs in the last digits, and later steps enlarge this. It is no bug if the losses and gradients of the first steps agree up to rounding, and if the complete curves lie within the usual scatter of several runs. A difference of several percent in the first step *is* a bug.

**Exercise 75.6.** A model's excess loss grows by 0.002 per day and a retraining costs the equivalent of 0.016 loss-days. What is the optimal retraining interval, and what is the daily cost at the optimum, excluding label delay?

*Solution.* $T^\star=\sqrt{2\cdot0.016/0.002}=4$ days. The cost per day is $0.016/4+0.002\cdot4/2=0.004+0.004=0.008$. The two parts are equal, as they must be at the optimum.

**Exercise 75.7.** What is the largest stable $\eta h$ for gradient descent with a staleness of three steps?

*Solution.* $2\sin(\pi/14)=2\cdot0.2225=0.445$. This is less than a quarter of the limit 2 without delay.

### More practice, from easy to hard

The following questions, numbers and solutions are ours.

**Exercise 75.8 (easy).** Three micro-batches with 2 examples each have the mean gradients 3, 6 and 0. What is the gradient of the batch of 6? What happens if you forget the division?

*Solution.* $(3+6+0)/3=3$. Without the division, it is 9. The step is three times too long, as if the learning rate had been tripled.

**Exercise 75.9 (easy).** Worker A has 1,000 tokens with a mean loss of 2.0, and worker B has 100 tokens with a mean loss of 5.0. What is the correct loss, and what is the mean of the means?

*Solution.* Correct: $(2000+500)/1100=2.27$. The mean of the means is 3.5. In it, a token of B has ten times the influence of a token of A.

**Exercise 75.10 (easy).** A model has 13 billion parameters. How large are the 16-bit weights, and how large is the training state with 16 and with 18 bytes per parameter? How many GPUs with 80 GB are needed for the state alone?

*Solution.* 26 GB, 208 GB and 234 GB. The state needs at least 3 GPUs in both cases ($208/80=2.6$ and $234/80=2.9$). With activations, one would take 8.

**Exercise 75.11 (easy).** Which of these measures reduce the memory of the activations, and which that of the optimizer state: a smaller micro-batch, ZeRO stage 1, activation checkpointing, more DDP copies?

*Solution.* Activations: the smaller micro-batch and activation checkpointing. Optimizer state: ZeRO stage 1. More DDP copies reduce neither per device, unless the batch per copy becomes smaller.

**Exercise 75.12 (easy).** Four workers form a ring. How many steps does the all-reduce need, and which part of the vector does each worker send in total?

*Solution.* $2\cdot3=6$ steps, each with a quarter of the vector. So each sends 1.5 times the vector.

**Exercise 75.13 (easy).** A training step takes 0.5 seconds, and the loader needs 0.6 seconds per batch on average. Which share of the time is the accelerator idle? Does a buffer of 100 batches help?

*Solution.* $1-0.5/0.6=17$ percent. The buffer helps only at the beginning. The loader falls behind by 0.1 seconds per step, and the 100 stored batches are gone after about 600 steps, because in 600 steps the loader delivers 500 batches. A second loader process helps.

**Exercise 75.14 (easy).** A colleague says: “The GPUs show 100 percent utilization, so we cannot get faster.” Answer in three sentences.

*Solution.* The number only says that some program was running at each moment. The GPU may be working on tiny matrices, or repeating calculations. I would measure the tokens per second and calculate the MFU.

**Exercise 75.15 (easy).** You want five independent release gates and a total probability of a false alarm of at most 10 percent. Which level does each gate get? What does each get if you have twenty?

*Solution.* 2 percent, and 0.5 percent. The exact total for five independent gates is then $1-0.98^5=9.6$ percent.

**Exercise 75.16 (easy).** A bucket with gradients is sent over 8 workers at 50 GB/s. The start of each of the 14 steps takes 10 microseconds. From which size of the bucket on does the transport take longer than the starts?

*Solution.* Transport: $2\cdot\frac78\cdot S/B=1.75\thinspace S/B$. Starts: 140 microseconds. They are equal for $S=140\cdot10^{-6}\cdot50\cdot10^9/1.75=4$ MB. So buckets of 25 MB are mainly transport, and single small matrices of some kilobytes are mainly waiting.

**Exercise 75.17 (medium).** A network has 100 layers, and each layer needs one unit of memory for its activations. How many units are needed with 5, 10 and 20 segments? What do you pay?

*Solution.* $5+20=25$, $10+10=20$ and $20+5=25$. Instead of 100 units, 20 are enough. The price is one additional forward pass, about a third more calculation.

**Exercise 75.18 (medium).** The model with 7 billion weights runs on accelerators that perform $0.8\cdot10^{15}$ operations per second, over a network with 25 GB/s. How many tokens must each device process per update so that the all-reduce is hidden? What can you do if only 8,000 fit into memory?

*Solution.* $F/B=0.8\cdot10^{15}/(25\cdot10^9)=32{,}000$ tokens. Accumulate four micro-batches of 8,000 and exchange the gradients only after the fourth. The global batch then grows by a factor of four, so check that it is still useful.

**Exercise 75.19 (medium).** Multiply $(2,1)$ by the matrix $U$ with a column cut, and the result by the matrix $V$ with a row cut, on two workers. Which worker calculates what, and where is communication needed?

```math
U=\begin{pmatrix}1&0\cr1&3\end{pmatrix},\qquad V=\begin{pmatrix}2&1\cr0&1\end{pmatrix}
```

*Solution.* Worker A has the column $(1,1)$ and gets 3. Worker B has $(0,3)$ and gets 3. The row vector is $(3,3)$. Then A calculates $3\cdot(2,1)=(6,3)$ and B calculates $3\cdot(0,1)=(0,3)$. Only now is an all-reduce needed, and the sum is $(6,6)$.

**Exercise 75.20 (medium).** A pipeline with four stages needs 1.0, 1.0, 1.4 and 1.0 seconds per micro-batch. How long do 20 micro-batches take? What do you gain by moving work so that all stages need 1.1 seconds?

*Solution.* The first micro-batch needs 4.4 seconds. Each further one adds the time of the slowest stage: $4.4+19\cdot1.4=31$ seconds. Balanced: $4.4+19\cdot1.1=25.3$ seconds, 18 percent less with the same total work.

**Exercise 75.21 (medium).** Tables have the loads 9, 6, 5, 3, 3, and there are two devices. What does “longest processing time first” give? Is it the best? What changes if the first table has the load 20?

*Solution.* 9 to A, 6 to B, 5 to B (11), 3 to A (12), 3 to B (14). The largest load is 14. The total is 26, so 13 for each would be ideal. But no group of these numbers has the sum 13: with the 9, we can reach 12, 14 or 15, but not 13. So 14 is the best possible. With a load of 20, the total is 37 and the average 18.5. The first table alone exceeds it, so it must be cut into rows.

**Exercise 75.22 (medium).** Gradient descent with the staleness 1 and $\eta h=0.5$ starts with $x_0=x_1=1$. Calculate $x_2$ to $x_6$. Does it shrink?

*Solution.* $x_2=1-0.5=0.5$, $x_3=0.5-0.5=0$, $x_4=0-0.25=-0.25$, $x_5=-0.25-0=-0.25$, $x_6=-0.25+0.125=-0.125$. Yes, it overshoots once and shrinks. Without delay it would have been $1/32$ after five steps, so the delay costs speed even where it is stable.

**Exercise 75.23 (medium).** A model shall see $2\cdot10^{12}$ tokens. The cluster processes 2.1 million tokens per second, and the goodput is 85 percent. How many days does it take? What do 1,024 devices cost at an assumed 2 dollars per hour?

*Solution.* $2\cdot10^{12}/(2.1\cdot10^6)=952{,}000$ seconds, or 11.0 days. With the goodput it is $11.0/0.85=13.0$ days. The devices run for $13.0\cdot24\cdot1024=319{,}000$ hours and cost about 640,000 dollars.

**Exercise 75.24 (medium).** Each of 2,048 workers is delayed in 1 of 5,000 steps. How often is a step delayed? A delay costs 2 seconds, and a step takes 1 second. How much time is lost?

*Solution.* $1-(1-1/5000)^{2048}=34$ percent. The average step takes about 1.67 seconds, if delays do not coincide much. So 40 percent of the time is waiting.

**Exercise 75.25 (medium).** The last checkpoint was written after update 700, with 4 micro-batches per update. The job dies during update 731. The loader has already read micro-batch 2,935. (All counts start with 1.) Which micro-batch comes first after the restart, and how many updates are repeated?

*Solution.* After 700 updates, 2,800 micro-batches are used, so the first one is 2,801. The updates 701 to 730 were completed and must be repeated, which makes 30. The position of the loader does not matter.

**Exercise 75.26 (medium).** A training saves its checkpoints every 30 minutes asynchronously. The pause is 10 seconds, and the writing takes 6 minutes. The job fails every 5 hours on average, and a restart takes 10 minutes. Which share of the time is lost?

*Solution.* Pauses: $10/1800=0.6$ percent. Lost work: $(15+6)/300=7.0$ percent. Restarts: $10/300=3.3$ percent. Together about 11 percent. The best interval without the limit of the writing time would be $\sqrt{2\cdot10\cdot18{,}000}=600$ seconds. With 10 minutes, the first two items are $1.7+(5+6)/300=1.7+3.7=5.3$ percent instead of 7.6.

**Exercise 75.27 (medium).** The gradient of a sharded model is $(1,2)$ on worker A and $(2,4)$ on worker B. The limit for the norm is 1. What is the clipped gradient? What goes wrong if each worker clips alone?

*Solution.* The sum of the squares is $5+20=25$, so the norm is 5. All entries are divided by 5: $(0.2,0.4)$ and $(0.4,0.8)$. If each clips alone, A divides by $\sqrt5$ and B by $\sqrt{20}$, and both get $(0.45,0.89)$. The direction of the whole gradient has changed: B's part was twice as large and is now equal.

**Exercise 75.28 (medium).** A weight in BF16 has the value 4. What is the next larger number? How small must an update be to be lost? How do you prevent this?

*Solution.* Between 4 and 8, the numbers have the distance $4\cdot2^{-7}=0.031$. An update below half of this, 0.016, is rounded away. A master weight in 32 bits collects the updates.

**Exercise 75.29 (hard).** Derive the best number of segments if the recalculated part of the network must also be stored in FP32, so that each vector inside a segment needs twice the memory of a vector at a border. The network has $n$ layers.

*Solution.* The memory is $k+2n/k$. The derivative $1-2n/k^2$ is zero for $k=\sqrt{2n}$, and the memory is $2\sqrt{2n}$. For $n=128$ this gives 16 segments of 8 layers and 32 units.

**Exercise 75.30 (hard).** A job has $N$ devices with the mean time between failures $M_1$ each. The state has a fixed size, and the checkpoint cost $\delta$ does not depend on $N$. How does the smallest lost share grow with $N$? At which $N$ does it reach 20 percent for $\delta=30$ seconds and $M_1=50{,}000$ hours?

*Solution.* With $M=M_1/N$, the share is $\sqrt{2\delta N/M_1}$. It grows like the root of $N$. Setting it to 0.2 gives $N=0.04\thinspace M_1/(2\delta)=0.04\cdot1.8\cdot10^8/60=120{,}000$. If every device writes its own part and the storage grows with the cluster, $\delta$ falls like $1/N$, and the share stays constant.

**Exercise 75.31 (hard).** With the model $S(B)=S_{\min}(1+B_c/B)$, how many examples $E$ are processed in total with the batch size $B$? A step with the batch $B$ takes the time $B/(rN)$ on $N$ devices with the speed $r$. Each device holds $b$ examples, so $B=bN$. How does the training time depend on $N$?

*Solution.* $E=S\cdot B=S_{\min}(B+B_c)$. It is smallest for tiny batches and doubles at $B=B_c$. One step takes $b/r$, whatever $N$ is. So the training takes $\frac br\thinspace S_{\min}\big(1+\frac{B_c}{bN}\big)$. For few devices, it falls like $1/N$. For many, it approaches $bS_{\min}/r$, and additional devices change nothing. The change lies at $N=B_c/b$ devices.

**Exercise 75.32 (hard).** Two workers train the model $wx$ with DDP. A has the examples 1, 2 and 3 of our table, and B only the example 4. By which factors must the workers multiply their *summed* losses so that DDP, which averages over the workers, gives the correct gradient $-8.75$?

*Solution.* DDP calculates half of the sum of both gradients. We want a quarter of the sum over all examples. So each summed loss is multiplied by $2/4$, the number of workers divided by the number of all examples. Check: A has $-19\cdot0.5=-9.5$, B has $-16\cdot0.5=-8$, and the mean is $-8.75$. With local means, it would be $(-6.33-16)/2=-11.17$.

**Exercise 75.33 (hard).** Someone removes the first barrier in the laboratory, so that rank 0 writes the manifest directly after its own part. Describe an order of events that destroys the training. Why do ordinary tests not find it?

*Solution.* Rank 0 finishes its part and writes the manifest of step 120. Rank 2 is still writing, and its server dies. The manifest names a file that is missing or half written. The restart fails, or, without checksums, loads a damaged part. The old manifest of step 100 has already been replaced. In ordinary tests all parts take equally long and nothing dies in these few milliseconds. One finds the mistake by letting a worker sleep or die at every possible place, as in our program with the crashes.

**Exercise 75.34 (hard).** You train with ZeRO stage 1 in the ring. A colleague proposes to send the new weights in the all-gather with 16 bits instead of 32. What is saved, what is lost, and what must be true for the copies to stay equal?

*Solution.* This half of the traffic is halved. The complete master weights exist only at their owners, and the others have the rounded version, which is all they need for the calculation. The updates are not lost, because the owner adds them to its 32-bit slice. The copies used in the calculation are equal if *every* worker uses the rounded version, including the owner of the slice. If the owner calculates with its 32-bit numbers, the models differ slightly between the workers.

### Check the small calculations of this chapter

The next program repeats the calculations that we did by hand. If a number in the text were wrong, one of the tests would fail.

```python
# The small hand calculations of this chapter.
import math
import numpy as np
near = lambda x, y, tol=6e-3: np.allclose(x, y, atol=tol, rtol=0); root, sin, pi = math.sqrt, math.sin, math.pi
# One step, accumulation, pipeline, gates, tuning.
g = [(1 * a - b) * a for a, b in ((1, 2), (2, 2), (3, 9), (4, 8))]; assert g == [-1, 0, -18, -16] and near([sum(g) / 4, 1 + .875, (-1 - 34 / 3) / 2], [-8.75, 1.875, -6.167])
assert near([root(.2 / .008), root(.1 * .008 / 2), .0905 / .0853 - 1], [5, .02, .06]) and near([1 - .95 ** 5, 1 - .95 ** 20, 1 - .99 ** 5, 1 - .9975 ** 20], [.23, .64, .049, .049])
assert near((1.645 + .842) ** 2 * .04 / .002 ** 2, 61852, 10) and 27 + 18 + 18 + 18 == 81 and 27 * 27 == 9 * 81
assert np.float32(1) + np.float32(1e8) - np.float32(1e8) == 0 and np.float32(1) + (np.float32(1e8) - np.float32(1e8)) == 1
# Memory.
sbh = 4096 * 4096; layer = 34 * sbh / 1e9, 5 * 32 * 4096 * sbh / 4096 / 1e9; assert near([sbh / 1e6, *layer, 32 * layer[0], 32 * layer[1], 32 * 2 * sbh / 1e9], [16.8, .57, 2.68, 18.25, 85.9, 1.07], .03)
assert [7 * 16, 7 * 18, 7 * 12, 8 + 64 // 8, 1600 // 64, 25 + 14 + 40 + 5] == [112, 126, 84, 16, 25, 84] and near(2 * 84 / 50, 3.36) and 50 + 100 + 80 == 230
# Exchange, sharding, cutting matrices, assembly lines.
assert near([63 * 14 / 50, .4e15 / 50e9, 28 + 84 / 8, 3 * 7 / 8 * 14, 2 * 7 / 8 * 14], [17.64, 8000, 38.5, 36.75, 24.5]) and near(np.array([1, 1]) @ np.array([[1, 2], [3, 4]]) @ np.array([[1, 0], [2, 1]]), [16, 6])
message = 2 * 4096 * 9216; sent = 2 * 7 / 8 * message; assert near([message / 1e6, sent / 1e6, 4 * 96 * sent / 1e9, 4 * 96 * sent / 50e9, 4 * 96 * sent / 400e9, 6e11 * 4096 / 3.2e15], [75.5, 132.1, 50.7, 1.01, .127, .768], .05)
bubble = lambda p, m: (p - 1) / (m + p - 1); assert near([bubble(4, 6), bubble(8, 32), 38.5 / 27 - 1, bubble(12, 100)], [.333, .179, .426, .099], 6e-4)
# Tables, delays, loading.
assert near([4 / 3 - 1 / 24, 1e9 * 128 * 4 / 1e9, 2 * sin(pi / 254), 2 / (2 * sin(pi / 254)), 2 * sin(pi / 14)], [1.29, 512, .0247, 80.9, .445], .06)
def delayed(c, n, x=(1.0, 1.0)):
    x = list(x)
    while len(x) < n: x.append(x[-1] - c * x[-2])
    return x
assert delayed(1, 8) == [1, 1, 0, -1, -1, 0, 1, 1] and delayed(.5, 7)[2:] == [.5, 0, -.25, -.25, -.125] and near([1 - 4400 / 12000, 1 - 1 / 1.05, 1 - 6000 / 10000], [.633, .048, .4], 6e-4)
# Efficiency, duration, failures.
rate = .4e15 * 512 / 4.2e10; assert near([4.2e10 * 72000 / 8e15, rate / 1e6, 1e12 / rate / 86400, 55 / 60, 70 / 110, (127 * .3 + .8) / 128], [.378, 4.88, 2.37, .917, .636, .304]) and near(1e12 / rate / 3600 * 512, 29167, 10)
yd = lambda d, M: (root(2 * d * M), root(2 * d / M)); assert near([50000 / 16384, 54 * 24 / 419], [3.05, 3.09]) and near([*yd(60, 10800), *yd(480, 7200), *yd(30, 21600)], [1138.4, .105, 2629.1, .365, 1138.4, .053], .1) and near([300 / 10800, yd(5, 7200)[1], yd(30, 21600)[1]], [.028, .037, .053], 6e-4)
assert [100 * 2, 100 * 4, 100 * 8, 1400 // 20, 1200 // 20, 84 // 2] == [200, 400, 800, 70, 60, 42]
# Numbers, slow workers, batch size.
assert np.finfo(np.float16).max == 65504 and near(np.finfo(np.float32).eps, .00000012, 1e-9) and near([2.0 ** -7, 2.0 ** -10, 4 * 2.0 ** -7], [.0078, .00098, .03125], 5e-5) and near([1 - .999 ** 8, 1 - .999 ** 1024, 1 - (1 - 1 / 5000) ** 2048, 2 * .336 / 1.672], [.008, .64, .336, .40])
S = lambda B: 1 + 1000 / B; assert [S(100), S(200), S(4000), S(8000)] == [11, 6, 1.25, 1.125]
# The two designs.
work = 6e11 * 1024 * 4096 / (1024 * .4e15); tp = 64 * 4 * 12 * sent / 400e9; step = (work + tp) * 39 / 32; assert near([work, tp, step, 1024 * 4096 / step / 1e3, 1e12 / (1024 * 4096 / step) / 86400, work * .4 / step], [6.14, 1.01, 8.7, 481, 24, .28], 1.0) and near([work, tp, step], [6.14, 1.0, 8.7], .05)
assert near([599.4 / 50, 74.4 / 50, 5.9 / 50, 6e11 * 4096 / .4e15, 50000 / 1024, *yd(5, 48.8 * 3600)], [12, 1.49, .118, 6.14, 48.8, 1325.5, .0075], .1) and root(2 * .002 / .004) == 1
# Exercises.
assert near([2 * 255 / 256 * 14, 2 * 255 / 256 * 14 / 50, root(.8), root(2 * .016 / .002), 2500 / 1100, .208 / .08, 234 / 80, 1 - .5 / .6, 1 - .98 ** 5], [27.9, .56, .894, 4, 2.27, 2.6, 2.925, .167, .096], .02)
assert near([140e-6 * 50e9 / 1.75 / 1e6, .8e15 / 25e9 / 1000, 4.4 + 19 * 1.4, 4.4 + 19 * 1.1, 1 - 25.3 / 31, 2e12 / 2.1e6 / 86400, 2e12 / 2.1e6 / 86400 / .85], [4, 32, 31, 25.3, .184, 11.0, 12.97], .03) and near(np.array([2, 1]) @ np.array([[1, 0], [1, 3]]) @ np.array([[2, 1], [0, 1]]), [6, 6])
assert near([10 / 1800 + 21 / 300, 10 / 300, 10 / 600 + 11 / 300, (-9.5 - 8) / 2, (-19 / 3 - 16) / 2, 1 / root(5), 2 / root(5)], [.0756, .033, .053, -8.75, -11.17, .447, .894]) and near([.04 * 50000 * 3600 / 60, 12.97 * 24 * 1024], [120000, 318750], 100) and 16 + 2 * 128 / 16 == 32
print("all small examples of this chapter: passed")
```

## Fundamentals and follow-up

### Distributed training recovery

**Fundamentals.** A training job saves checkpoints every 500 steps and fails after completing step 1,240. The last durable checkpoint is at step 1,000. How many completed steps must be replayed?

**Follow-up.** A restored run diverges although it loads the same parameter values. What else can determine the next update, and how would you test recovery?

### Worked solutions

**Fundamentals.** 240 steps, namely 1,001 to 1,240. The checkpoint contains the state after step 1,000, so the restarted job begins with step 1,001 and with the data that this step would have used. The work of the 240 steps is lost, although they were completed. In the worst case, a failure directly before the next checkpoint, it would be almost 500, and on average 250.

**Follow-up.** The next update also depends on the averages of the optimizer, the number of the step (for the learning rate and for Adam's correction at the beginning), the states of the random generators, the position in the data, the scale of the loss with FP16, and a half-finished accumulation. To test it, I run a small training twice. One run is never stopped. The other is killed at a known step and continued. Then I compare, in this order, the numbers of the examples in the next batch, the learning rate, the loss, the gradient and the weights after the update. The first quantity that differs shows what was forgotten. Differences in the last digits are allowed if the order of the additions has changed.

## Further reading

Samyam Rajbhandari et al., "ZeRO: memory optimizations toward training trillion parameter models" (SC 2020); Deepak Narayanan et al., "Efficient large-scale language model training on GPU clusters using Megatron-LM" (SC 2021); Vijay Korthikanti et al., "Reducing activation recomputation in large transformer models" (2022); Yanping Huang et al., "GPipe" (NeurIPS 2019). Sam McCandlish et al., "An empirical model of large-batch training" (2018), introduces the critical batch size. Llama Team, "The Llama 3 herd of models" (2024), reports failure statistics and infrastructure lessons from a 16,384-GPU run. John Daly, "A higher order estimate of the optimum checkpoint interval for restart dumps" (2006), refines Young's 1974 result. Maxim Naumov et al. (2019) on DLRM and Dheevatsa Mudigere et al., "Software-hardware co-design for fast and scalable training of deep learning recommendation models" (ISCA 2022), cover sparse training. Zhuoran Liu et al., "Monolith: real time recommendation system with collisionless embedding table" (2022), describes online training. Chapters 40–43 derive the mechanics summarized here. For the theory added in this edition: Ronald Graham, "Bounds on multiprocessing timing anomalies" (SIAM Journal on Applied Mathematics, 1969), for the greedy placement bound; Alekh Agarwal and John Duchi, "Distributed delayed stochastic optimization" ([arXiv:1104.5525](https://arxiv.org/abs/1104.5525)); Apostolos Kokolis et al., "Revisiting reliability in large-scale machine learning research clusters" ([arXiv:2410.21680](https://arxiv.org/abs/2410.21680)); and Jinkun Lin et al., "Understanding stragglers in large model training using what-if analysis" ([arXiv:2505.05713](https://arxiv.org/abs/2505.05713)).

**Primary course material (Appendix E).** [D01: Machine Learning Systems, Volume I: Introduction to Machine Learning Systems](source:D01); [D02: Machine Learning Systems, Volume II: Scaling Machine Learning Systems (preview)](source:D02); [D04: CMU 10-414/714 Deep Learning Systems: Algorithms and Implementation, Fall 2026 slides](source:D04); [D10: Large-model training systems](source:D10).

*Added in December 2026.* The following abstracts were read for this edition: [ZeRO](https://arxiv.org/abs/1910.02054), [Megatron-LM on GPU clusters](https://arxiv.org/abs/2104.04473), [reducing activation recomputation](https://arxiv.org/abs/2205.05198) (here also the pages with the memory formula), [GPipe](https://arxiv.org/abs/1811.06965), [large-batch training](https://arxiv.org/abs/1812.06162), [training ImageNet in one hour](https://arxiv.org/abs/1706.02677), [PyTorch DDP](https://arxiv.org/abs/2006.15704), [PyTorch FSDP](https://arxiv.org/abs/2304.11277), [DLRM](https://arxiv.org/abs/1906.00091), [software-hardware co-design for DLRM](https://arxiv.org/abs/2104.05158), [Monolith](https://arxiv.org/abs/2209.07663), [distributed delayed stochastic optimization](https://arxiv.org/abs/1104.5525), [Hyperband](https://arxiv.org/abs/1603.06560), [Tensor Programs V (μP)](https://arxiv.org/abs/2203.03466), [sublinear memory cost](https://arxiv.org/abs/1604.06174), [mixed precision training](https://arxiv.org/abs/1710.03740), [FP8 formats](https://arxiv.org/abs/2209.05433), [Lion](https://arxiv.org/abs/2302.06675), [Muon is scalable](https://arxiv.org/abs/2502.16982), [ring attention](https://arxiv.org/abs/2310.01889), [DeepSpeed Ulysses](https://arxiv.org/abs/2309.14509), [MegaScale](https://arxiv.org/abs/2402.15627), [reliability in research clusters](https://arxiv.org/abs/2410.21680), [stragglers and what-if analysis](https://arxiv.org/abs/2505.05713), [ByteRobust](https://arxiv.org/abs/2509.16293), [DiLoCo](https://arxiv.org/abs/2311.08105), [Decoupled DiLoCo](https://arxiv.org/abs/2604.21428), [SimpleFSDP](https://arxiv.org/abs/2411.00284), [TorchTitan](https://arxiv.org/abs/2410.06511), [TierCheck](https://arxiv.org/abs/2605.17821), [PHOENIX](https://arxiv.org/abs/2607.01646), [LiveR](https://arxiv.org/abs/2605.22014), [FailBench](https://arxiv.org/abs/2610.07688), [vCheck](https://arxiv.org/abs/2612.15803), [LLM-PRISM](https://arxiv.org/abs/2604.10390), and [silent data corruption in LLM training](https://arxiv.org/abs/2604.00726). The page of the conference was read for [AEGIS, online detection of silent data corruption](https://www.usenix.org/node/318526) (OSDI 2026). The numbers for Llama 3 come from a machine-made summary of the infrastructure section of [the report](https://arxiv.org/abs/2407.21783). Daly's article was not opened again: only search extracts were read. The articles of Graham and Young are named as standard references and were not read again.

The statements about PyTorch follow its documentation for [DDP](https://docs.pytorch.org/docs/2.16/generated/torch.nn.parallel.DistributedDataParallel.html), [mixed precision](https://docs.pytorch.org/docs/2.16/amp.html), [randomness](https://docs.pytorch.org/docs/2.16/notes/randomness.html) and [distributed checkpoints](https://docs.pytorch.org/docs/2.16/distributed/checkpoint.html) (version 2.16, read as summaries), and the comments in the source code of version 2.8 for `torchrun`, the data loader and the gradient scaler. The programs ran with version 2.8.

The questions marked as reported come from PracHub: [the barrier](https://prachub.com/interview-questions/explain-what-torch-distributed-barrier-does) (OpenAI), [memory for fine-tuning](https://prachub.com/interview-questions/estimate-fine-tuning-memory-requirements) (Voleon), [FSDP and its hooks](https://prachub.com/interview-questions/distributed-training-with-fsdp-sharding-model-state-and-the-pytorch-hooks-behind-it) (ByteDance; the page says that its last part is a practice version), [parallelism and collective operations](https://prachub.com/interview-questions/explain-parallelism-and-collectives-in-training) (Amazon), [kinds of distributed training](https://prachub.com/interview-questions/distributed-training-strategies-and-how-backpropagation-works-in-each) (Roblox), [orchestration of data workflows](https://prachub.com/interview-questions/design-work-orchestration-for-machine-learning-data-pipelines) (Mercor), [a shared training platform](https://prachub.com/interview-questions/design-a-shared-distributed-ml-training-platform) (Nuro), [new hardware data](https://prachub.com/interview-experiences/meta-intern-applied-scientist-interview-experience-a-system-design-round-on-retraining-a-model-for-new-hardware-data) (Meta), and the [list of preparation questions](https://prachub.com/resources/distributed-training-interview-questions-parallelism-allreduce-checkpoints-and-failures). Their origin was not verified, and the wording here is ours.

