# Monitoring, reliability, and production failure analysis

A shop has a system that recommends products. On Tuesday, every request gets an answer, all answers are fast, and no program has crashed. But people buy 8 percent less than on the Tuesday before.

What has happened? Perhaps a new model is worse than the old one. Perhaps a table with prices has not been updated since Sunday, and the shop recommends products that have become expensive. Perhaps the purchases of the evening have not reached the statistics yet, and nothing is wrong at all. Perhaps it is simply a holiday. A display that counts only crashes and errors shows a healthy system in all four cases.

This is the special difficulty of systems with models. A normal program that gets nonsense usually stops with an error. A model that gets nonsense multiplies it by its weights and answers politely, with nonsense. So nobody is warned, unless we have prepared the warning ourselves.

This chapter explains how to prepare it. We begin with the question of what to measure, and derive when a person should be woken at night. Then we go through the places where things go wrong: the inputs, the predictions, the truth that comes late, and the answers of language models. We learn to recognize a real change among random movements, and we search for the group in which it happens. After that we protect a service from small faults that grow, and we follow the work of a team during a failure. Four failures that really happened show how the ideas fit together. One of them began with a file of model inputs that contained each row twice, and it took down a large part of the internet.

## Layers of signals

### From money to machines

It helps to think of five layers, one above the other. At the top is the **business**: purchases, customers who stay, fraud that was prevented. This is what finally matters. But it moves for many reasons that have nothing to do with the model, and often it moves late. Below it is the **quality of the model**: how many of its predictions were right? To calculate this, we need the truth, and the truth may come only after weeks. Then come the **predictions** themselves. How are the scores distributed today, and how many payments are blocked? This is visible at once, because we need no truth for it. Below are the **data**: are the inputs complete, fresh and plausible? And at the bottom is the **system**: time, errors, load and cost.

A problem usually begins at the bottom and is noticed at the top. Take the price table that has not been updated since Sunday. First the age of the table grows (data). Then the scores of products with changed prices are wrong (predictions). Good products vanish from the first page (quality). Finally people buy less (business). If we watch only the top, we learn of the problem on Tuesday evening and do not know where it comes from. If we watch only the bottom, we are warned on Sunday night, but we do not know whether it matters. So we need both. The lower layers warn early, and the upper ones tell us how serious it is.

### What does “healthy” mean?

“The system works” is no statement that can be checked. First we need a number that says how well users are served, a **service-level indicator** (SLI). A good indicator is a share of good events, for example: the number of requests that were answered correctly within 300 milliseconds, divided by the number of all requests. Then we choose the target, the **service-level objective** (SLO), for example 99.9 percent within 30 days. If we *promise* a value to customers and pay a penalty when we miss it, the promise is called a **service-level agreement** (SLA). It is usually looser than the internal objective, so that we notice a problem before it costs money.

A service with a model needs additional indicators, because a fast answer can be worthless. How many requests were answered by the real model, and not by an emergency solution? How old are the most important inputs? Do the predicted probabilities still agree with what happens?

The objective tells us at the same time how much may go wrong. With 99.9 percent, 0.1 percent of the requests may fail. This is the **error budget**. For 10,000 requests per minute, there are $10{,}000\cdot60\cdot24\cdot30=432$ million requests in 30 days, and 432,000 of them may fail. The word “budget” is meant seriously. If hardly anything of it has been used, the team may take risks, release new versions quickly and try things out. If it is spent, the team works on stability until the month is over. So the old quarrel between “more new things” and “no more failures” is settled by a number that both sides have agreed on.

**A chain is weaker than its parts.** Suppose that each request needs the model, which works in 99.99 percent of the cases, and a store of inputs, which works in 99.9 percent. If both fail independently, both work with probability $0.9999\cdot0.999=0.9989$. So the whole cannot reach 99.9 percent, although each part does. There is a way out. If the model can also answer without the store, with somewhat lower quality, then a failure of the store no longer fails the request. A good emergency solution makes the whole more reliable than its parts.

### Averages hide slow answers

Suppose that 99 percent of the requests take 50 milliseconds, and 1 percent take 5 seconds. The average is $0.99\cdot50+0.01\cdot5000=99.5$ milliseconds. This looks fine, and yet one request in a hundred is terrible. Nobody ever experienced the 99.5 milliseconds. The average describes a request that does not exist.

So one looks at **percentiles**. The 99th percentile, written p99, is the time within which 99 percent of the requests are finished. To find it, sort all times and take the one that has 99 percent of the others before it. In our example, even the p99 is only 50 milliseconds, because exactly 99 percent are fast. Only the p99.9, or the share of requests above one second, shows the problem. So always look at several percentiles, and in addition at a share above a limit that users feel.

Percentiles have one unpleasant property: they cannot be averaged. If server A has a p99 of 100 milliseconds and server B one of 900, the p99 of both together is not 500. It depends on how many requests each one got. So servers should not report their percentiles. They should count their requests in classes, such as “up to 10, up to 20, up to 50 milliseconds”, because such counts can be added, and the percentile is calculated from the sum.

And slow parts add up. If a page asks 20 services at the same time and each of them is slow in 1 percent of the cases, at least one of them is slow in $1-0.99^{20}=18$ percent of the pages.

### Waiting is not calculating

A service has become slow. The natural reaction is to look for a slower program. But the time of a request consists of parts, namely waiting for a free server, calculating, and travelling through the network, and often it is the *waiting* that has grown. How long does one wait? Two simple thoughts give the answer.

We look at one server that needs the time $s$ for each request on average. Requests arrive at random moments, $\lambda$ per second. Let $W$ be the average time that a request spends in the system, waiting and calculation together, and let $L$ be the average number of requests in the system.

The first thought connects the two. If ten new guests arrive in a hotel per day and each stays for two days, there are 20 guests in the house on average. In the same way,

```math
L=\lambda W .
```

This is **Little's law**, and it holds very generally. The second thought looks at a new request. It finds $L$ requests before it, must wait until these are finished, and must then be served itself. Each takes $s$, so $W=(L+1)\thinspace s$. (Here we assume that the request which is just being served still needs $s$ on average, although it has already begun. This is true if the service times are exponentially distributed, that is, if they vary strongly. With very regular service times the waiting is about half as long.) Insert the first equation into the second:

```math
W=(\lambda W+1)\thinspace s\quad\Longrightarrow\quad W-\lambda sW=s\quad\Longrightarrow\quad W=\frac s{1-\lambda s}=\frac s{1-\rho},\qquad\rho=\lambda s.
```

What is $\rho$? In one second, $\lambda$ requests arrive with $s$ seconds of work each, so $\rho$ is the share of the time in which the server is busy. With $s=20$ milliseconds and $\lambda=40$ requests per second, $\rho=0.8$, and a request takes $20/0.2=100$ milliseconds. At a load of 95 percent, it takes $20/0.05=400$. The calculation is the same, and the time has become four times as long.

The formula explains two observations that surprise beginners. A small increase in traffic can make a service much slower if it was already busy. And “it has become slow” often means that nothing calculates more slowly at all. So measure waiting and calculating separately, and plan servers for a load of 60 to 70 percent and not for 95.

## Alerts from the error budget

### How fast is the budget being spent?

When should a person be woken at night? “If more than 1 percent of the requests fail” is a common rule, and a poor one. Three bad minutes can trigger it, although they cost almost nothing. A failure rate of 0.8 percent for ten hours does not trigger it, although it costs much.

A better question is: how fast are we using up the budget? The **burn rate** is the share of failed requests divided by the allowed share. If 0.1 percent is allowed and 0.5 percent fail, the burn rate is 5. It says how many times faster than planned the budget disappears. With a burn rate of 1, a budget for 30 days lasts exactly 30 days, and with 5 it lasts 6 days.

Now we translate “how much of the budget is gone?” into a limit for the burn rate. If the burn rate is $b$ during $w$ hours of a period of $T$ hours, and the traffic is even, then the used part of the budget is

```math
\frac{b\thinspace w}T .
```

With $b=1$ and $w=T$, this is 1, as it must be. A month of 30 days has $T=720$ hours. Suppose that we want to wake somebody if 2 percent of the monthly budget were spent within one hour. Then $b\cdot1/720=0.02$, so $b=14.4$. If 5 percent were spent within six hours, $b\cdot6/720=0.05$, so $b=6$. These two numbers are used in many companies, and now you know where they come from. (If one hour contains many more requests than others, use the number of requests instead of the hours.)

Three properties follow from the calculation.

**A bad fault is found quickly.** Suppose that everything was fine until now, and a fault with burn rate $b$ begins. After $t$ minutes, the window of $w$ minutes contains $t$ bad minutes and $w-t$ good ones, so the average burn rate is $bt/w$. It reaches the limit $b_0$ after $t=wb_0/b$. With 10 percent errors, $b$ is 100, and the first rule reacts after $60\cdot14.4/100\approx9$ minutes. With 100 percent errors it needs less than one minute.

**A very slow loss is not found** by these two rules, if its burn rate lies between 1 and 6. The budget would still be gone before the end of the month. For this case there is a third rule with a window of three days. It does not wake anybody. It writes a task for the next morning.

**The alarm does not stop at once.** After the repair, the bad minutes stay in the window of one hour, and the alarm keeps ringing for a long time. So one demands *in addition* that the limit is also exceeded in the last five minutes. As soon as the service has been healthy for a few minutes, the second condition fails and the alarm ends.

The next program compares the rules for a service with 10,000 requests per minute.

```python
import numpy as np, math
# Burn-rate alerting for a 99.9% availability SLO over 30 days (error budget 0.1% of requests).
# Minute-level traffic of 10,000 requests; baseline error rate 0.02%; incidents of three severities.
br_rng = np.random.default_rng(7701)
budget, T = 0.001, 30 * 24 * 60                          # error-budget fraction; minutes in the window
def br_series(incidents, minutes=T):
    rate = np.full(minutes, 0.0002)
    for start, dur, r in incidents: rate[start:start + dur] = r
    return br_rng.binomial(10_000, rate) / 10_000
def br_window(err, w):                                   # mean error rate over the trailing w minutes
    c = np.concatenate([[0], np.cumsum(err)]); idx = np.arange(1, len(err) + 1)
    return (c[idx] - c[np.maximum(idx - w, 0)]) / np.minimum(idx, w)
rules = {
    "static: error rate > 1% for 5 min": lambda e: br_window(e, 5) > 0.01,
    "burn > 14.4 over 1 h": lambda e: br_window(e, 60) / budget > 14.4,
    "burn > 14.4 over 1 h and 5 min, or > 6 over 6 h and 30 min": lambda e:
        ((br_window(e, 60) / budget > 14.4) & (br_window(e, 5) / budget > 14.4)) |
        ((br_window(e, 360) / budget > 6) & (br_window(e, 30) / budget > 6)),
}
print(f"budget for 30 days: {budget * T * 10_000:,.0f} failed requests; a burn rate b sustained for w hours "
      f"consumes b*w/720 of it (14.4 for 1 h = {14.4 / 720:.0%}, 6 for 6 h = {6 * 6 / 720:.0%})")
quiet = br_series([])
for name, rule in rules.items():
    fires = rule(quiet); pages = np.sum(fires[1:] & ~fires[:-1]) + fires[0]
    out = [f"false pages in 30 quiet days {pages}"]
    blip = br_series([(10_000, 3, 0.03)])
    out.append(f"pages on a 3-minute 3% blip (0.2% of budget): {bool(rule(blip)[10_000:10_100].any())}")
    for label, r in [("10%", 0.10), ("2%", 0.02), ("0.8%", 0.008)]:
        err = br_series([(10_000, 600, r)]); hit = np.flatnonzero(rule(err)[10_000:10_600])
        if hit.size:
            used = err[10_000:10_000 + hit[0] + 1].sum() / (budget * T)
            out.append(f"{label} errors detected after {hit[0] + 1} min ({used:.1%} of budget)")
        else:
            out.append(f"{label} errors missed for 10 h ({err[10_000:10_600].sum() / (budget * T):.1%} of budget)")
    err = br_series([(10_000, 30, 0.10)]); f = rule(err)
    out.append(f"still firing {int(f[10_030:10_400].sum())} min after a 30-min outage ended")
    print(f"{name}\n    " + "; ".join(out))
```

| Event | More than 1 % errors in 5 minutes | Burn rate, one hour | Both rules with short windows |
|---|---|---|---|
| 3 minutes with 3 % errors (0.2 % of the budget) | Alarm | Silent | Silent |
| 10 % errors | After 1 minute | After 9 | After 9 |
| 2 % errors | After 3 minutes | After 44 | After 43 |
| 0.8 % errors for 10 hours (11 % of the budget) | Missed | Missed | After 266 minutes |
| Alarm after the end of a 30-minute fault | 4 minutes | 51 | 28 |

The simple rule is quicker in the clear cases, but it wakes people for nothing and misses the case that costs most. The last column finds everything that matters.

### The rule as a program

“Write a function that reads the results of requests as a stream and rings when the budget burns too fast” is a typical programming task on this subject. We need the number of requests and of failures in the last hour and in the last five minutes, without storing each request. As in Chapter 73, a ring of 60 places is enough, one for each minute. The five-minute window is simply the sum over the last five places of the same ring.

Three details are asked about. When time moves on, the skipped places must be set to zero, also if no request has come for a while. If there was no request at all, there is no failure rate, and the program must not divide by zero. And the two conditions are connected by “and”, not by “or”.

```python
class BurnRate:
    """Rings when the error budget burns faster than `limit`, measured over a long AND a short window (in minutes)."""
    def __init__(self, allowed, limit, long=60, short=5):
        self.allowed, self.limit, self.long, self.short = allowed, limit, long, short
        self.total, self.bad, self.minute = [0] * long, [0] * long, 0      # one place for each minute, used again and again
    def _advance(self, minute):
        for m in range(max(self.minute + 1, minute - self.long + 1), minute + 1): self.total[m % self.long] = self.bad[m % self.long] = 0
        self.minute = max(self.minute, minute)
    def add(self, second, ok):
        minute = second // 60; self._advance(minute)
        if minute > self.minute - self.long: self.total[minute % self.long] += 1; self.bad[minute % self.long] += not ok
    def burn(self, window, second):
        self._advance(second // 60); places = [(self.minute - k) % self.long for k in range(min(window, self.minute + 1))]
        n = sum(self.total[p] for p in places); return sum(self.bad[p] for p in places) / n / self.allowed if n else 0.0
    def rings(self, second): return all(self.burn(w, second) > self.limit for w in (self.long, self.short))

def first_and_last(error_percent, start, end, until):                    # 1,000 requests per minute; returns the minutes of the first and last alarm
    b, alarms = BurnRate(0.001, 14.4), []
    for minute in range(until):
        bad = 10 * error_percent if start <= minute < end else 0
        for k in range(1000): b.add(60 * minute, k >= bad)
        if b.rings(60 * minute): alarms.append(minute + 1)
    return (alarms[0] - start, alarms[-1] - end) if alarms else None
for text, args in (("10% errors for 30 minutes", (10, 120, 150, 260)), ("3% errors for 3 minutes", (3, 120, 123, 260)), ("2% errors for 2 hours", (2, 120, 240, 360))):
    r = first_and_last(*args); print(f"{text:26s}", f"rings {r[0]} minutes after the beginning, stops {r[1]} minutes after the end" if r else "silent")
assert BurnRate(0.001, 14.4).rings(0) is False                            # no request, no alarm (and no division by zero)
```

The output agrees with our formula: 10 percent errors are found after 9 minutes, and 2 percent, a burn rate of 20, after $60\cdot14.4/20=43$ minutes, plus a part of a minute. After the end, the short window stops the alarm within a few minutes. A rule without it would have rung for almost an hour longer.

### Practice when both average and p99 hide a slow tail

Take the example with 50 milliseconds and 5 seconds again, with the target “99.9 percent within one second”. A slow request counts as failed. The share of slow requests is 1 percent, and 0.1 percent is allowed, so the burn rate is 10. The monthly budget is gone after three days, while the average (99.5 milliseconds) and the p99 (50 milliseconds) look perfect. This is a good answer to the interview question of why one should define the objective before choosing the displays.

Note also what is counted. “99.9 percent of the *time*” allows $0.001\cdot43{,}200=43$ minutes of failure per month, whenever they happen. “99.9 percent of the *requests*” is stricter for a failure at noon, when most requests come, than for one at night. The second usually describes better what users experience.

## Data monitoring comes first

### Four ways in which data go wrong

Most failures of models in use are failures of their inputs. They come in four kinds, and each needs its own check.

**The form changes.** A column is renamed, or a number becomes a text. This is the friendliest kind, because a simple check at the entrance finds it.

**The meaning changes.** The column is still called “price” and is still a number, but since yesterday it contains cents. Every check of the form passes, while the average price is suddenly 100 times higher. Such errors are found only by comparing distributions, and by comparing the value in the training with the value in the service for the same request (Chapter 73).

**The data are old.** The table is there, its form is right, and its values are plausible. They were plausible on Sunday too. Each table has an age, and for each one we write down how old it may be: prices 10 minutes, customer profiles one day. An old table is a fault even if no error has occurred anywhere.

**The data are missing, and nobody notices.** A lookup fails, and the program inserts a zero, so that the calculation can go on. The column is then never empty, and no check for empty values rings. But “zero purchases in the last month” is a statement about a customer, and the model believes it. So count, for each input, how often a default value was inserted. If this share rises from 1 to 8 percent, something is broken.

For categories, also count the unknown ones. If 1 percent of the products had an unknown category and now 20 percent have one, somebody has introduced new categories, or a new country has been connected.

### Checking a file before it is used

The four checks are useful only if somebody acts on them, and the quickest actor is the program that receives the data. The rule is simple and is broken surprisingly often: *a bad new file must never replace a good old one, and it must never stop the program*. In addition, a new file should not reach all machines at once. First ten machines get it, then a hundred, and then all.

The next program shows the idea for a list of model inputs. It checks for repeated names, for more rows than the program can hold, for a sudden change of the size, and for names that have disappeared. Remember it when we come to the first of the four real incidents, in which exactly such a file arrived with each row twice.

```python
def problems(new, old, limit=200):                                        # a list of (name, type); returns reasons for refusing it
    names = [n for n, _ in new]; found = []
    if not new: found.append("empty")
    if len(names) != len(set(names)): found.append(f"{len(names) - len(set(names))} repeated names")
    if len(new) > limit: found.append(f"{len(new)} rows, the program can hold {limit}")
    if old and not 0.8 <= len(new) / len(old) <= 1.25: found.append(f"size changed from {len(old)} to {len(new)}")
    lost = {n for n, _ in old} - set(names)
    if lost: found.append(f"{len(lost)} names have disappeared")
    return found

class Machine:
    def __init__(self, good): self.active = good
    def load(self, new):                                                  # a bad file never replaces a good one, and never stops the program
        why = problems(new, self.active)
        if not why: self.active = new
        return why

good = [(f"input_{k}", "float") for k in range(120)]
machines = [Machine(good) for _ in range(1000)]
def roll_out(new, stages=(10, 100, 1000)):                                # first few machines, then more; stop at the first refusal
    done = 0
    for stage in stages:
        for m in machines[done:stage]:
            why = m.load(new)
            if why: return f"stopped after {done} machines: " + "; ".join(why)
        done = stage
    return f"active on {done} machines"
print("every row twice:  ", roll_out(good + good))
print("one new input:    ", roll_out(good + [("input_120", "float")]))
print("everything works: ", all(len(m.active) == 121 for m in machines))
```

The doubled file is refused on the very first machine, with three reasons, and all machines continue with the old file. A normal change with one new input passes. The limit of 25 percent for the change of size is a choice. If a larger change is intended, a person must allow it explicitly.

### Measuring how much a distribution has changed

We want one number that says how different today's values are from the usual ones. Suppose that 50, 30 and 20 percent of the orders were small, medium and large, and today the shares are 40, 30 and 30. How large is the change?

The **population stability index** (PSI) takes for each class the difference between the new share $a$ and the old share $e$, multiplies it by the logarithm of their ratio, and adds everything up, $\sum(a-e)\ln(a/e)$:

```math
(0.4-0.5)\ln\frac{0.4}{0.5}+(0.3-0.3)\ln1+(0.3-0.2)\ln\frac{0.3}{0.2}=0.022+0+0.041=0.063.
```

Why this product? If a class has grown, both the difference and the logarithm are positive. If it has shrunk, both are negative. So each term is positive or zero, and increases and decreases cannot cancel. Values above 0.1 are often called noticeable and above 0.2 large. These are customs from the banking business and not laws. For a number such as a price, one first divides the old values into ten classes with equally many cases each.

The **Kolmogorov–Smirnov** distance (KS) needs no classes. It compares, for each limit, which share of the values lies below it. Up to “small” it is 50 against 40 percent, and up to “medium” 80 against 70. The largest of these differences is the distance, here 0.10. The **Wasserstein** distance asks a different question: if the old distribution is a heap of sand, how far must one carry the sand on average to form the new one? If a whole distribution is shifted by 0.1, each grain moves by 0.1, and the distance is 0.1. It has the unit of the quantity itself, for example euros, so it is easy to explain.

### Why a significance test is the wrong alarm

Statistics offers tests that say whether two samples come from the same distribution. Why not simply use one every day? The next program shows what happens. It shifts a standardized input by small amounts and calculates the measures.

```python
import numpy as np
from scipy import stats
rng = np.random.default_rng(9)

# 1. Drift at scale: a negligible shift is "significant"; effect sizes tell the story.
def psi(ref, cur, bins=10):
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1)); edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(ref, edges)[0] / len(ref) + 1e-6
    a = np.histogram(cur, edges)[0] / len(cur) + 1e-6
    return float(np.sum((a - e) * np.log(a / e)))
ref = rng.normal(0, 1, 2_000_000)
for shift in [0.0, 0.02, 0.1, 0.5]:
    cur = rng.normal(shift, 1, 2_000_000)
    ks = stats.ks_2samp(ref[:500_000], cur[:500_000])
    print(f"shift {shift:4.2f} sd: KS statistic {ks.statistic:.4f}, p-value {ks.pvalue:.1e}, PSI {psi(ref, cur):.4f}, "
          f"Wasserstein {stats.wasserstein_distance(ref[:200_000], cur[:200_000]):.3f}")
```

| Shift in standard deviations | p-value of the KS test | PSI |
|---|---|---|
| 0 | 0.97 | 0.0000 |
| 0.02 | $10^{-17}$ | 0.0005 |
| 0.10 | about 0 | 0.010 |
| 0.50 | about 0 | 0.239 |

A shift by one fiftieth of a standard deviation changes no decision. For the test, it is overwhelming. We can see the reason with a short calculation. With $n=500{,}000$ values, the mean has a standard error of $1/\sqrt n=0.0014$, and the difference of two such means has $\sqrt2\cdot0.0014=0.002$. The shift of 0.02 is ten times as large. So the test answers its question correctly: the two days are not exactly equal. But no two days ever are. With enough data, *everything* is significant.

We wanted to know something else, namely whether the difference is *large*. So set limits for the size of the change and not for the p-value. With few data, the opposite problem appears: the PSI is large by chance. With ten classes and 200 values, it is about 0.05 to 0.1 even if nothing has changed. So always note how many values stand behind a number.

### Looking at all inputs together

Each input alone can look normal while their *combination* is new. Suppose that until now young customers bought cheap things and older ones expensive things. Now it is the other way round. The distribution of the age is unchanged, and so is that of the prices. A daily comparison of single columns sees nothing, although a model that uses both inputs together is now completely wrong.

A simple trick finds this. Mix old cases and new cases, and mark each with 0 for old and 1 for new. Then train a small model to guess the mark. If old and new cases are alike, nobody can guess it, and the AUC on fresh cases is about 0.5. If it is clearly higher, something has changed, and the inputs that the small model uses most show where. This is called a **domain classifier**. It also works for texts and pictures, if one uses their vectors as inputs.

```python
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
r6 = np.random.default_rng(7706)
def customers(n, turned):                                                 # age and amount are related; `turned` reverses the relation
    age = r6.normal(0, 1, n); amount = (-.8 if turned else .8) * age + .6 * r6.normal(0, 1, n); weather = r6.normal(1.0 if turned else 0, 1, n)
    return np.c_[age, amount, weather]
A, B = customers(8000, False), customers(8000, True); names = ("age", "amount", "weather")
for j, n in enumerate(names): print(f"{n:8s} mean {A[:, j].mean():+.2f} -> {B[:, j].mean():+.2f}, spread {A[:, j].std():.2f} -> {B[:, j].std():.2f}")
def separable(A, B):                                                      # 0.5 = old and new cases cannot be told apart
    X, y = np.r_[A, B], np.r_[np.zeros(len(A)), np.ones(len(B))]; train = r6.random(len(X)) < .5
    m = GradientBoostingClassifier(max_depth=3, n_estimators=60).fit(X[train], y[train]); return roc_auc_score(y[~train], m.predict_proba(X[~train])[:, 1])
print(f"old against old: {separable(A, customers(8000, False)):.2f}; age and amount alone, old against new: {separable(A[:, :2], B[:, :2]):.2f}")
# Which change matters for OUR model? It uses the weather hardly at all.
score = lambda X: 1 / (1 + np.exp(-(1.5 * X[:, 0] * X[:, 1] + .02 * X[:, 2])))
base = A[:4000]; only_weather = base.copy(); only_weather[:, 2] = B[:4000, 2]
pairs = base.copy(); pairs[:, :2] = B[:4000, :2]
for n, X in (("weather", only_weather), ("age and amount together", pairs)): print(f"new {n:24s} moves the average score from {score(base).mean():.3f} to {score(X).mean():.3f}")
```

Mean and spread of age and amount are the same in both periods. The small model, however, tells old from new cases with an AUC of 0.90 from these two inputs alone.

### Which changes matter?

The last lines of the program answer a question that is at least as important. The weather has changed by a full standard deviation, which any daily list would show in red at the top. But our model uses the weather hardly at all, and its average score moves from 0.667 to 0.671. The relation between age and amount, which no single column shows, moves it to 0.330.

This gives a practical rule. Not every change is bad. The share of umbrellas rises when it rains. To judge a change, take a thousand old cases, replace *one* input (or a group of inputs that belong together) by values from today, and look at how much the predictions change. Sort the daily list by this effect and not by the PSI. An input that the model hardly uses may drift as it likes.

## Prediction, calibration, and label-based monitoring

### Scores

The scores of the model are the best early signal, because every input flows into them. A broken input that matters shows in the scores, and one that does not show there hardly matters. Watch the average score and the share above the decision limit. For rankings, watch the scores of the first places and the sources from which the shown items come. Compare with the same weekday, because people behave differently on Sundays.

### Are the probabilities still right?

If a model says “3 percent” for each of 10,000 loans, about 300 of them should fail. The ratio of predicted to real cases should be close to 1. This property is called **calibration** (Chapter 11). It matters wherever the number itself is used, for example to calculate an interest rate or a limit, and not only the order of the cases.

Always look at groups, because errors can cancel in the total. Suppose that 9,000 loans are of a safe type and 1,000 of a risky one. The model predicts 2 percent for the safe ones and 5 percent for the risky ones, which makes $180+50=230$ failures. In reality, 1.5 percent of the safe ones and 9.5 percent of the risky ones fail, which are $135+95=230$. The total is perfect, and the display is green. But the risky loans were sold much too cheaply, and there the bank loses money.

### Three kinds of change

“The world has changed” can mean three different things, and each needs a different reaction. (The words “drift” and “shift” are used for the same thing.) Let $x$ be the inputs and $y$ the result.

**The inputs change, the rule stays.** More young customers come than before, but a young customer behaves as young customers always did. Formally, $P(x)$ changes and $P(y\mid x)$ does not. This is **covariate shift**. A good model can still be right, because it has learned the rule. It has problems only where it saw few examples.

**The frequency of the result changes.** There is twice as much fraud as before, but a fraudulent payment looks as it always did. Here $P(y)$ changes and $P(x\mid y)$ does not. This is **label shift**. The order of the scores is still good, but all probabilities are too low. It is enough to recalibrate, with no new training.

**The rule changes.** Fraudsters now use small amounts, which were harmless before. The same input $x$ now means something else, so $P(y\mid x)$ has changed. This is **concept shift**. The model must learn anew, and for this it needs new labels.

### Estimating quality before labels arrive, and the assumptions it needs

For card fraud, the truth comes after about two months, when the owner has read the statement and complained. Can we know today how good the model is? Partly, and only with an assumption. It is important to say which one.

**From the confidence.** A calibrated model that says 0.9 is right in 90 percent of such cases. If it says 0.2 for “fraud”, it decides “no fraud”, and it is right in 80 percent of such cases. So for each prediction $p$ the probability of being right is the larger of $p$ and $1-p$, and the average of these numbers is the expected accuracy. Four predictions of 0.9, 0.7, 0.6 and 0.2 give $(0.9+0.7+0.6+0.8)/4=0.75$. No label was needed. What was needed is that the model is still calibrated *on today's data*. This holds for a covariate shift, because the rule has stayed the same.

A variant needs less. It uses the confidence only to sort the cases. On old data, 80 percent of the answers were right. We look for the limit that is exceeded by exactly 80 percent of the old cases, and find 0.7. If today only 72 percent of the cases exceed 0.7, the estimate for today is 72 percent. This is called **average thresholded confidence** (Garg et al., 2022). It works even if the probabilities themselves are somewhat wrong. But it rests on the same assumption, that the confidence still means what it meant.

**From the errors that we know.** Now let the frequency of fraud change. On old data, the model reports 80 percent of the frauds and also 10 percent of the honest payments. Today it reports 17 percent of all payments. Let $q$ be today's unknown share of fraud. The reported payments are made of two parts, so

```math
0.80\thinspace q+0.10\thinspace(1-q)=0.17\quad\Longrightarrow\quad0.70\thinspace q=0.07\quad\Longrightarrow\quad q=0.10 .
```

This method is called **black-box shift estimation**. It assumes that frauds and honest payments each look as before, so that the 80 and 10 percent still hold. That is exactly the definition of label shift.

If the rule itself changes, both methods are blind. The inputs look normal, the scores look normal, and the answers are wrong. The next program creates one change of each kind and compares the truth with the estimate.

```python
# Estimating a deployed classifier's quality without labels. Source: two Gaussian classes, prior 0.3.
# The model is calibrated on the source. Three kinds of shift in production, with no production labels:
# (1) covariate shift that keeps P(y|x) (inputs resampled toward large x); (2) label shift to prior 0.1; (3) concept shift (P(y|x) changes).
ls_rng = np.random.default_rng(7704)
def ls_sample(n, prior, covariate=False, concept=False):
    y = ls_rng.random(n) < prior
    x = ls_rng.normal(np.where(y, 1.0, -1.0), 1.0)
    if covariate:                                              # resample by x only: P(y|x) is unchanged
        keep = ls_rng.random(n) < np.exp(0.8 * np.minimum(x, 3.0) - 2.4); x, y = x[keep], y[keep]
    if concept: y = ls_rng.random(x.size) < 1 / (1 + np.exp(-(1.0 - 2 * x)))   # the relationship reverses
    return x, y
def ls_model(x, prior=0.3):                                    # Bayes posterior under the source distribution
    return 1 / (1 + np.exp(-(2 * x + math.log(prior / (1 - prior)))))
xs, ys = ls_sample(100_000, 0.3); ps = ls_model(xs)
tpr, fpr = np.mean(ps[ys] > 0.5), np.mean(ps[~ys] > 0.5)      # confusion rates on labelled source data
print(f"source accuracy {np.mean((ps > 0.5) == ys):.4f}")
for name, kw in [("covariate shift", dict(prior=0.3, covariate=True)), ("label shift", dict(prior=0.1)),
                 ("concept shift", dict(prior=0.3, concept=True))]:
    x, y = ls_sample(300_000 if kw.get('covariate') else 100_000, **kw); pt = ls_model(x)
    conf_est = np.mean(np.maximum(pt, 1 - pt))                 # expected accuracy if the model is calibrated here
    bbse = (np.mean(pt > 0.5) - fpr) / (tpr - fpr)             # black-box shift estimate of the positive rate
    print(f"{name:15s}: true accuracy {np.mean((pt > 0.5) == y):.4f}, confidence-based estimate {conf_est:.4f}; "
          f"positive rate true {y.mean():.4f}, BBSE {bbse:.4f}, mean prediction {pt.mean():.4f}")
```

| Change | True accuracy | Estimate from the confidence |
|---|---|---|
| Other inputs | 85.2 % | 85.3 % |
| Other frequency | 90.2 % | 87.8 % |
| Other rule | 13.5 % | 86.1 % |

In the first row the estimate is almost perfect. In the second it is a little wrong, and the other method does better: it finds a share of 9.85 percent of positive cases, while the truth is 9.90 and the average score suggests 19. In the last row the model is worse than a coin, and the display shows 86 percent. The conclusion is important enough for an interview: estimates without labels are useful, but they can never replace a small, regular sample with checked truth.

### Which cases should people check?

People can check only a few cases per day. Which ones? The model reports 1 percent of the payments. If people check only these, we learn how many *reports* are right. We never learn how many frauds were *missed*, because nobody looks there. If we check 200 payments at random instead, only about two are fraud, and we learn almost nothing about fraud.

The solution is to check different groups with different probabilities and to calculate this back afterwards. Of 100,000 payments, 1,000 were reported and 99,000 were not. We check 100 of the reported ones and find 60 frauds. We check 400 of the others and find 2. Each checked reported case stands for $1000/100=10$ cases, and each of the others for $99{,}000/400=247.5$. So we estimate $60\cdot10=600$ frauds that were reported and $2\cdot247.5=495$ that were missed. The model finds $600/1095=55$ percent of the frauds. The simple count “60 of the 62 frauds that we saw were reported” would have said 97 percent.

The 495 is very uncertain, because it comes from only two cases. If chance had shown us one or four of them, the estimate would be 248 or 990. To improve it, divide the unreported payments once more by their score. Those just below the limit contain most of the missed frauds, so check more of them. In any case, write down with which *probability* each case was chosen. Without this number, the calculation is impossible later (Chapter 72).

### When the truth comes late

A purchase is often made days after a click. Yesterday's clicks have therefore led to few purchases *so far*. A display that shows this as “conversion fell by 70 percent” causes a false alarm every morning, and after a week nobody believes it any more.

There are two remedies. The first shows only those days whose waiting time is over, with a note such as “complete until 3 March”. It is honest and slow. The second corrects for the delay. Suppose that the delay is exponentially distributed with an average of three days. Then a share of $1-e^{-t/3}$ of all purchases has arrived after $t$ days. After one day this is $1-e^{-1/3}=28$ percent. So divide the number seen so far by this share.

The program in the section on repetitions contains this experiment. The rate seen so far falls from 9.8 percent for the oldest day to 2.7 percent for the newest, which looks like a collapse. After the correction, all days lie between 9.6 and 10.5 percent, and the truth is 10. The newest days are the least certain, because few purchases stand behind them. And there is a danger. If the *delay* changes, for example because of a strike of the parcel service, the correction is wrong, and the display shows a change of the rate that does not exist.

Faster hints help too. “Put into the basket” comes within minutes. But check regularly whether it still predicts the purchase. A new button that makes it easier to fill the basket raises the hint and perhaps not the sales.

### When the model creates its own data

A recommender shows popular items, these are clicked because they are shown, and so they become even more popular. The next model learns this from the data. After months, the system knows only a small part of the catalogue. No single day looks bad, because each day is compared with the days before, which were almost as bad.

So also watch slow quantities and compare them with last year: which share of the impressions goes to the top 1 percent of the items, how many different items are shown at all, and how many new ones get a fair chance?

## Retrieval, embeddings, and indexes

A system that first collects candidates and then sorts them has a special weakness: it hides its own failures. If one of five sources of candidates fails, the other four fill the page. The page looks complete, and nobody sees that all new products are missing. So record from which source each shown item comes. If the share of a source falls from 20 to 2 percent, look there.

For a vector index (Chapter 82), take some hundred real queries every hour and compare the results with an exact search, which is slow and cannot be wrong. The share of the exact results that the index finds is its recall. Also measure how long a new document takes until it can be found: insert a test document and search for it until it appears. And watch the similarity of the best result. If it falls suddenly for all queries, the model of the queries and the index no longer belong to the same version (Chapter 73).

For answers from documents (Chapter 88), record in addition how often nothing was found, how many answers cite a source, and whether the source really supports the answer.

## Language-model products: quality without labels

### Weak signals together

An assistant has answered 100,000 questions today. How many answers were wrong? Nobody tells us. We have only hints, and the art is to use several weak ones together.

Users give some of them without wanting to. They ask for a new answer, write “no, I meant…”, copy the text, or ask for a person. Only few click on a thumb, and mostly when they are angry. So none of these numbers is a measure of quality. But their biases stay about the same from day to day, and therefore a *change* of them means something.

The system gives other hints: the average length of the answers, the share of refusals, answers cut off at the limit, failed calls of tools, the time to the first word and between words, and the share of stored prompts that could be reused. They are easy to collect. If the average answer grows from 300 to 500 tokens after a change of the instruction, cost and time have grown by two thirds, and somebody should have decided this and not just noticed it.

### The meters of a language-model server

Ordinary meters are not enough for the server of a language model, because its requests differ so much. One request with 100,000 tokens is more work than a thousand short ones, so “requests per second” says little.

| Meter | What it tells | A typical cause if it gets worse |
|---|---|---|
| Time to the first word | Waiting and reading of the prompt | Long prompts, empty prefix cache |
| Time per further word | Speed of writing | Too large batches, one hot accelerator |
| Tokens waiting | Load, better than the number of requests | Too few machines, one large customer |
| Memory for running conversations | Reserve | Long answers; then requests are interrupted |
| Share of prompts found in the prefix cache | Saved work | A date at the beginning of the instruction |
| Answers cut off at the limit | Lost quality | Limit too low, endless repetition |
| Average length of the answers | Cost | New instruction or new model |

The fifth line has a story behind it. The server stores what it has calculated for the beginning of a prompt, and reuses it if another prompt begins in exactly the same way (Chapter 89). Now somebody adds “Today is 24 December, 10:42” at the *top* of the instruction. The answers stay the same. But no two prompts begin equally any more, so nothing can be reused, and the time to the first word triples. No test of quality sees this. If the date is written at the *end* of the instruction, everything before it can be reused again.

### Correcting a judge's rate

Because nobody can read 100,000 answers, a second model, the judge, reads a sample and marks bad ones. The judge makes mistakes too. Suppose that it recognizes 85 percent of the bad answers and also marks 5 percent of the good ones. If 6 percent of all answers are really bad, what does it report?

It marks $0.85\cdot0.06=0.051$ rightly and $0.05\cdot0.94=0.047$ by mistake, together 0.098. The display shows 9.8 percent instead of 6. Almost half of the marks are wrong, although the judge is wrong for only 5 percent of the good answers. The reason is that there are so many good answers.

This is the same equation as for the fraud, and we can solve it again. Let $\pi$ be the true share of bad answers, $a$ the marked share, $s$ the share of bad ones that are recognized (the sensitivity), and $c$ the share of good ones that are left alone (the specificity). Then

```math
a=s\pi+(1-c)(1-\pi)\quad\Longrightarrow\quad\pi=\frac{a+c-1}{s+c-1}=\frac{0.098+0.95-1}{0.85+0.95-1}=\frac{0.048}{0.80}=0.06.
```

To know $s$ and $c$, people must check some answers, bad and good ones. The result is therefore uncertain for three reasons: we have judged only a sample, and $s$ and $c$ are only estimated. How do these uncertainties combine? Write $D=s+c-1$ and see how $\pi$ reacts to a small error in each quantity. From $\pi=(a+c-1)/D$, the derivative with respect to $a$ is $1/D$. For $s$, only the denominator changes, and the derivative is $-(a+c-1)/D^2=-\pi/D$. For $c$, both change, and the derivative is $1/D-\pi/D=(1-\pi)/D$. Independent errors add up as squares, and the variance of an estimated share $p$ from $n$ cases is $p(1-p)/n$. So

```math
\mathrm{Var}(\hat\pi)\approx\frac1{(s+c-1)^2}\Big[\frac{a(1-a)}n+\pi^2\frac{s(1-s)}{n_+}+(1-\pi)^2\frac{c(1-c)}{n_-}\Big].
```

Here $n$ is the number of judged answers, and $n_+$ and $n_-$ are the numbers of bad and good answers that people have checked. Put in $n=3000$ and $n_+=n_-=200$. The three terms in the brackets are $2.9\cdot10^{-5}$, $0.2\cdot10^{-5}$ and $21\cdot10^{-5}$. The third is by far the largest. So judging more answers hardly helps. Checking more *good* answers does, because the false marks come from them. This is not what most people expect, and it tells you where to spend the time of your experts.

The program repeats the whole procedure 2,000 times. The interval contains the truth in 94 percent of the repetitions, close to the intended 95.

```python
# Monitoring a hallucination rate with an LLM judge. True rate 6%; the judge's sensitivity and specificity
# are estimated on a 400-item human-labelled gold set (half positive by design); 3,000 production answers
# are judged. Rogan-Gladen correction with a delta-method 95% interval that includes the gold-set error.
jd_rng = np.random.default_rng(7705)
sens, spec, rate = 0.85, 0.95, 0.06
def jd_once(n_gold=400, n_prod=3000):
    se_hat = jd_rng.binomial(n_gold // 2, sens) / (n_gold // 2)
    sp_hat = jd_rng.binomial(n_gold // 2, spec) / (n_gold // 2)
    a = jd_rng.binomial(n_prod, rate * sens + (1 - rate) * (1 - spec)) / n_prod
    pi = (a + sp_hat - 1) / (se_hat + sp_hat - 1); J = se_hat + sp_hat - 1
    var = (a * (1 - a) / n_prod + pi ** 2 * se_hat * (1 - se_hat) / (n_gold // 2)
           + (1 - pi) ** 2 * sp_hat * (1 - sp_hat) / (n_gold // 2)) / J ** 2
    return a, pi, math.sqrt(var)
runs = np.array([jd_once() for _ in range(2000)])
cover = np.mean(np.abs(runs[:, 1] - rate) <= 1.96 * runs[:, 2])
print(f"raw judge-flag rate {runs[:, 0].mean():.4f}; corrected {runs[:, 1].mean():.4f} (true {rate}); "
      f"mean interval half-width {1.96 * runs[:, 2].mean():.4f}; coverage {cover:.3f}")
```

If the judge itself gets a new version, all numbers jump although the assistant has not changed. So store the version of the judge with each number, and let both versions judge the same answers before you change.

### Has the model behind the interface changed?

Many products use a model of another company. It can change without notice, or the way of calculating it can change, for example through stronger rounding. How do we notice?

Ask a few fixed questions every day and compare the *distribution* of the answers. One answer is not enough, because the model draws its words at random. In our experiment, we ask one question 200 times and count the first word. After a small change of the model, the probability of the usual word falls from 47 to 38 percent. Is a difference between two such counts real, or is it chance? A **permutation test** answers this without any formula. Put today's and the old answers into one pot, mix them, and draw two new groups of the same sizes. In these groups, any difference is pure chance. Repeat this 300 times. If a difference as large as the real one appears in fewer than 5 percent of the repetitions, we do not believe in chance. The test finds the change on 80 percent of the days.

If the interface also reports the probability of the word, a single question is enough. The probability itself is then visible directly and no longer hidden behind random draws. In the experiment, the same change is always found. Chauvin et al. (2025) use this and report that they can notice even one additional training step.

A second program should always run in addition: 50 tasks of your own product whose results can be checked, once per hour. The first program tells you *that* the model has changed, and the second whether it *matters* for you.

### Agents

An agent that books a journey makes 30 calls of models and tools. If the result is wrong, which step was it? For this, one records a **trace**. It is a tree with the task at the top and each step below it, and it contains for each step the input, the output, the time, the cost and the version. OpenTelemetry, a common standard for such records, has had names for the steps of language models since 2025, and they still change.

An agent in trouble shows typical signs: the same call with the same input several times, a growing number of steps, tools that return errors which the agent ignores, and a final “done” although the last test failed. Rules for these signs are cheap, so they can run on every trace. A judge model is expensive, so it reads only a small sample and all suspicious traces.

The contents of traces can be private. So remove names and secrets *before* storing them, and delete the traces after a fixed time.

## Detection and alerting

### First remove what is normal

At night people buy less than at noon. An alarm “fewer than 100 purchases per minute” would ring every night. So compare with the same hour of the same weekday in the last weeks, or with a forecast. On the last four Tuesdays at 14 o'clock there were 980, 1,020, 1,010 and 990 purchases. The mean is 1,000 and the standard deviation 18. Today there are 940. The difference is $-60$, or $-3.3$ standard deviations. That is unusual. Without the comparison, 940 would look like a good hour, because the average of the whole day is 600.

What remains after subtracting the normal value is called the **residual**. Divide it by its usual spread. Then 0 means normal, and values beyond 3 are rare. (Four values are few for estimating a spread, so one usually takes it from all hours together.) Holidays need a list of their own, because the last four Tuesdays say nothing about Christmas.

### Small changes that last

A single value of 3 is an alarm. But what about values of about 1 for ten hours? Each of them is harmless, and together they are not. The **CUSUM** method collects such evidence. The name stands for “cumulative sum”. It keeps a sum $S$. For each new value $z$, it adds $z-k$, and it never lets the sum fall below zero:

```math
S\leftarrow\max(0,\ S+z-k).
```

It rings when $S$ exceeds a limit $h$. Take $k=0.5$ and $h=4$ and the values 1.2, 0.3, 1.5, 2.0, 0.9 and 1.4. The sums are 0.7, 0.5, 1.5, 3.0, 3.4 and 4.3. The sixth value triggers the alarm, although no value was above 2.

Why do we subtract $k$, and why stop at zero? Compare two explanations for a value $z$. The first is “no change”: $z$ comes from a normal curve around 0. The second is “shifted by $\delta$”: $z$ comes from a normal curve around $\delta$. The two densities are proportional to $e^{-z^2/2}$ and $e^{-(z-\delta)^2/2}$. The logarithm of their ratio says how strongly the value speaks for the second explanation:

```math
\ln\frac{e^{-(z-\delta)^2/2}}{e^{-z^2/2}}=-\frac{(z-\delta)^2}2+\frac{z^2}2=\delta z-\frac{\delta^2}2=\delta\Big(z-\frac\delta2\Big).
```

For several independent values, the logarithms are added. So with $k=\delta/2$, the sum of $z-k$ is exactly the collected evidence for a shift by $\delta$, up to the constant factor $\delta$. With $k=0.5$ we look for a shift by one standard deviation. And the zero? A negative sum means that the evidence so far speaks for “no change”. Since the change may begin at any moment, we forget this past and start again.

How often does the method ring for nothing, and how late does it ring in earnest? Both are described by the average number of values until an alarm, the **average run length** (ARL). Without a change it should be long, and with a change short. There is a good approximation by Siegmund. With $\Delta=\mu-k$ and $b=h+1.166$,

```math
\mathrm{ARL}\approx\frac{e^{-2\Delta b}+2\Delta b-1}{2\Delta^2},
```

where $\mu$ is the true mean, 0 without a change. We do not derive it here. It comes from treating the sum as a continuous random movement with the drift $\Delta$, and the number 1.166 corrects for the fact that the real sum jumps over the limit instead of touching it. Its use is simple. For $k=0.5$ and $h=4$ without a change, $\Delta=-0.5$ and $b=5.166$, so the result is $(e^{5.166}-5.166-1)/0.5=338$. With a shift by one standard deviation, $\Delta=+0.5$, and it is $(e^{-5.166}+5.166-1)/0.5=8.3$. If the limit is raised from 4 to 5, the false alarms become almost three times rarer, and the delay grows by only two values. The next program confirms these numbers by simulation.

```python
# CUSUM on standardized residuals z_t ~ N(mu, 1): S_t = max(0, S_{t-1} + z_t - k), alarm when S_t > h.
# Average run length (ARL) by simulation against Siegmund's approximation
# ARL(mu) ~ (exp(-2 D b) + 2 D b - 1) / (2 D^2), with D = mu - k and b = h + 1.166.
cs_rng = np.random.default_rng(7702)
def cs_arl(mu, k, h, runs):                              # all runs advance together, one step at a time
    S = np.zeros(runs); length = np.zeros(runs, dtype=np.int64); alive = np.ones(runs, bool); t = 0
    while alive.any():
        t += 1
        S[alive] = np.maximum(0.0, S[alive] + cs_rng.normal(mu, 1.0, alive.sum()) - k)
        done = alive & (S > h); length[done] = t; alive &= ~done
    return length.mean()
def siegmund(mu, k, h):
    D, b = mu - k, h + 1.166
    return b * b if abs(D) < 1e-12 else (math.exp(-2 * D * b) + 2 * D * b - 1) / (2 * D * D)
k = 0.5
for h in [3.0, 4.0, 5.0]:
    a0 = cs_arl(0.0, k, h, 2000); a1 = cs_arl(1.0, k, h, 4000)
    print(f"k={k}, h={h}: ARL with no shift {a0:7.0f} (Siegmund {siegmund(0, k, h):7.0f}); "
          f"delay after a 1-sd shift {a1:5.2f} (Siegmund {siegmund(1.0, k, h):5.2f})")
```

Is there a better method? In a precise sense, no. Moustakides (1986) proved that among all methods with equally rare false alarms, CUSUM has the smallest delay in the worst case, if the size of the shift is known.

**On a real rhythm.** The following program puts both steps together. The conversion rate of a shop goes up and down every day, and from hour 300 on it is 4 percent lower than usual, for example 4.8 instead of 5.0 percent. First the rhythm is removed with the values of the first week, and then CUSUM runs on what remains.

```python
# 2. CUSUM on a seasonal metric: conversion rate per hour with a daily cycle and a 4% relative drop at hour 300.
hours = np.arange(24 * 21)
base = 0.05 * (1 + 0.3 * np.sin(2 * np.pi * hours / 24))
drop = np.where(hours >= 300, 0.96, 1.0)
sessions = 20_000
observed = rng.binomial(sessions, base * drop) / sessions
# Remove seasonality using the same hour in the first week (a stable reference period).
reference = observed[:24 * 7].reshape(7, 24).mean(axis=0)
sd = observed[:24 * 7].reshape(7, 24).std(axis=0, ddof=1)
z = (observed - reference[hours % 24]) / sd[hours % 24]
k, h, S, alarm = 0.5, 5.0, 0.0, None
for t in range(24 * 7, len(hours)):
    S = max(0.0, S - z[t] - k)            # one-sided: detect decreases
    if S > h and alarm is None:
        alarm = t
print(f"change at hour 300, CUSUM alarm at hour {alarm} (delay {alarm - 300} h)")
threshold_alarm = next((t for t in range(24 * 7, len(hours)) if z[t] < -3), None)
print(f"a single-point 3-sigma rule first fires at hour {threshold_alarm}")
```

CUSUM reports the change after 13 hours. A rule for single hours with three standard deviations needs 33 hours, and then only because one hour happened to be especially bad.

### Many displays at once

338 values between two false alarms sounds good. With one value per hour, that is two weeks. But with 200 displays there is a false alarm every $338/200=1.7$ hours. Nobody can work like this.

The same problem appears with tests. If 200 metrics are tested every hour at a level of 5 percent, then $200\cdot24\cdot0.05=240$ false alarms arise per day. The simplest correction, by **Bonferroni**, divides the 5 percent by the number of tests. Then almost nothing false remains, but much that is true is lost too, because the limit has become very strict.

**Benjamini and Hochberg** asked for something else: not that there is no false alarm at all, but that at most 5 percent of the *alarms* are false. Sort the $m$ p-values from small to large and compare the $j$-th with $0.05\thinspace j/m$. Find the last one that is below its limit, and report it and all before it. An example with $m=5$ and the p-values 0.001, 0.012, 0.028, 0.2 and 0.7: the limits are 0.01, 0.02, 0.03, 0.04 and 0.05. The first three are below their limits, so three are reported. Bonferroni, with the limit 0.01 for all, reports only the first. The idea is that a limit may be looser when many small p-values show that there is really something to find.

In the program, five of 200 metrics really change during one day.

```python
from math import erfc
# 200 metrics are tested every hour for a day (4,800 tests); 5 metrics have a real shift for the whole day.
# Compare a per-test 5% threshold, Bonferroni and Benjamini-Hochberg at a 5% false-discovery rate.
mm_rng = np.random.default_rng(7703)
m, hours = 200, 24
shift = np.zeros(m); shift[:5] = 3.5                         # shifted metrics: z-score mean 3.5
z = mm_rng.normal(shift[:, None], 1.0, (m, hours))
p = np.vectorize(lambda x: 0.5 * erfc(x / math.sqrt(2)))(z).ravel()      # one-sided p-values
truth = np.repeat(shift > 0, hours)
def report(name, reject):
    print(f"{name:28s}: alerts {reject.sum():4d}, true {np.sum(reject & truth):3d} of {truth.sum()}, false {np.sum(reject & ~truth):3d}")
report("per-test 5%", p < 0.05)
report("Bonferroni (5% / 4,800)", p < 0.05 / p.size)
order = np.argsort(p); ranked = p[order] <= 0.05 * np.arange(1, p.size + 1) / p.size
k = np.flatnonzero(ranked).max() + 1 if ranked.any() else 0
bh = np.zeros(p.size, bool); bh[order[:k]] = True
report("Benjamini-Hochberg (FDR 5%)", bh)
```

| Method | Alarms | Of these right (of 120) | False |
|---|---|---|---|
| Each at 5 % | 342 | 116 | 226 |
| Bonferroni | 27 | 27 | 0 |
| Benjamini–Hochberg | 86 | 84 | 2 |

### An alarm that people take seriously

A team that gets 30 alarms per night reads none of them. Such **alert fatigue** is itself a danger, because the one important alarm drowns. Some rules help.

Wake people only for **symptoms** that users feel: errors, slow answers, a collapsed distribution of scores, many emergency answers. A table that is a bit late is a possible *cause*. It goes into the list of tasks, because perhaps nobody will ever feel it. Group alarms with the same origin. If one table is late, 40 inputs are late, and one message is enough. Consider the size of the group: minus 10 percent among 100 customers is noise, and among a million it is a disaster. Link each alarm to a page that says what to do first, because at three in the morning nobody thinks well. And once per month, look at which alarms nobody has acted on, and delete them.

### From the number to the case

A curve says *that* something is slow. To see *why*, one needs single requests. A **trace** follows one request through all services and shows the time of each part, like the stamps on a parcel. Storing all traces is too expensive. A random sample of 1 percent is cheap, but it misses just the rare bad ones. So decide *after* the request is finished: keep all errors, all slow requests, and 1 percent of the rest. This is called **tail sampling**. Its price is that the parts of a trace must be kept in memory until the request is finished.

Each point of a curve should lead with one click to an example request, an **exemplar**. And each record must contain the versions of model, inputs, index, instruction and program. Without them, the question “since when, and with which version?” cannot be answered.

### Following one complaint to its cause

A customer writes: “My payment of 12 euros was blocked on Monday.” How do we get from this sentence to an answer?

We look for the number of the payment. The record says: Monday 9:14, model version 31, score 0.93, limit 0.90, and the 40 inputs with their ages. We calculate the score again with version 31 and the stored inputs, and we get 0.93. So the model did what it should do *with these inputs*. The fault is not in the calculation.

Now we look at which inputs made the score so high. We replace one after the other by its usual value and calculate again. With “payments in the last hour” the score falls from 0.93 to 0.12. The record says 57 payments. The customer says there was one.

Where do the 57 come from? The record names the table and its version. The program that fills it was changed on Monday at 8:50. It now counts per *telephone network* and not per customer, because a key was renamed. All customers of one small network share the count.

So one complaint has led to a fault that affected 3,100 customers. Why did no alarm ring? The input was complete, fresh, and a plausible number. Its total distribution had hardly changed. But for this one network it had jumped. We add this group to the daily comparison, and we add a test: the number of payments in the last hour must fit the customer's own list of payments.

Look at what made the search possible. Every step used something that had been stored *before* the complaint: the inputs as they were at that moment, the versions, and the origin of the table. If only the current values had been there, the search would have ended after the first step.

## Cohorts, rare subgroups, and fairness

The total can look good while one group suffers: one country, one kind of telephone, new customers. So calculate the most important metrics for each group, with their uncertainty. Small groups need longer periods before one can say anything. For groups that must not be treated worse, compare error rates and decisions regularly (Chapter 59).

Behind this advice there is a calculation that is worth knowing, because it shows how *much* one gains by looking at the right group. One percent of all requests goes to a broken machine, and all of them fail. The other requests succeed in 95 percent of the cases. The total success falls from 95.0 to 94.05 percent. How many requests do we need to see this?

A share $p$ that is measured from $n$ requests has the standard error $\sqrt{p(1-p)/n}$. We want the drop $d$ to be at least three standard errors, so $d\ge3\sqrt{p(1-p)/n}$, and solving for $n$ gives

```math
n=\frac{9\thinspace p(1-p)}{d^2}.
```

With $p=0.95$ and $d=0.0095$, this is about 4,700 requests. Now look at each machine separately. On the broken machine the drop is $d=0.95$, a hundred times larger, so $n$ becomes $100^2=10{,}000$ times smaller. The formula gives less than one request, so a handful is enough in practice. The machine gets only a hundredth of the traffic, which costs a factor of 100. Together, the right group is $10{,}000/100=100$ times faster than the total. This is why every record needs its machine, its region and its version.

### Tell a change in traffic from a change in quality

Yesterday 80 percent of 10,000 requests came from computers and 20 percent from phones. Today it is the other way round. Computers are served in time in 99 percent of the cases and phones in 95 percent, on both days. The total was $0.8\cdot0.99+0.2\cdot0.95=98.2$ percent and is now $0.2\cdot0.99+0.8\cdot0.95=95.8$ percent. It has fallen, although nothing has become slower.

To separate the two effects, calculate a total that never existed: today's *rates* with yesterday's *shares*. This is $0.8\cdot0.99+0.2\cdot0.95=98.2$, the same as yesterday. So the whole difference comes from the new mixture. Both numbers matter. Users really experience 95.8 percent. But the search for a slower program would be in vain. Ask instead why so many phones came, and why phones are slower at all.

```python
from fractions import Fraction

desktop_success, mobile_success = Fraction("0.99"), Fraction("0.95")
yesterday_mix, today_mix = Fraction("0.8"), Fraction("0.2")
def deadline_success(desktop_share):
    return desktop_share * desktop_success + (1 - desktop_share) * mobile_success

assert deadline_success(yesterday_mix) == Fraction("0.982")
assert deadline_success(today_mix) == Fraction("0.958")
```

### “The number has fallen. Find out why.”

This is one of the most frequent interview tasks, and it can be solved systematically. Let group $g$ have the share $p_g$ of the old requests and $q_g$ of the new ones, and the old and new rates $a_g$ and $b_g$. The old total is $A=\sum_gp_ga_g$ and the new one is $B=\sum_gq_gb_g$. Add and subtract $q_ga_g$ in each term:

```math
B-A=\sum_g\underbrace{q_g(b_g-a_g)}_{\text{the group became better or worse}}+\sum_g\underbrace{(q_g-p_g)(a_g-A)}_{\text{the group became larger or smaller}} .
```

(In the second sum we may subtract $A$ from each $a_g$, because the shares of both periods add up to 1, so $\sum_g(q_g-p_g)A=0$. The subtraction makes the term meaningful: a group that grows only hurts if it is worse than the average.) So each group gets two numbers, and together they explain the change *exactly*.

We do this for every column that we have, such as device, country and machine, and look for the column in which the loss is concentrated in one single value. In the next program, two things happen at the same time. More phones come, and one of 20 machines is broken.

```python
import numpy as np
import pandas as pd
r3 = np.random.default_rng(7702)
def requests(n, phones, broken):                                         # one row per request: where it came from, and whether it was served well
    d = pd.DataFrame({"device": np.where(r3.random(n) < phones, "phone", "computer"), "country": r3.choice(["IT", "FR", "DE"], n, p=[.5, .3, .2]),
                      "machine": r3.choice([f"m{k:02d}" for k in range(20)], n), "version": "v31"})
    d["good"] = r3.random(n) < np.where(d.device == "phone", .95, .99) - (.60 * (d.machine == "m07") if broken else 0)
    return d
old, new = requests(200_000, .20, False), requests(200_000, .35, True)
def explain(old, new, column):
    a, b = (d.groupby(column).good.agg(["mean", "size"]) for d in (old, new)); t = a.join(b, lsuffix="_old", rsuffix="_new", how="outer").fillna(0)
    p, q = t.size_old / len(old), t.size_new / len(new)
    t["quality"] = q * (t.mean_new - t.mean_old)                          # the group became better or worse
    t["mixture"] = (q - p) * (t.mean_old - old.good.mean())               # the group became larger or smaller
    return t
print(f"share of good answers: {old.good.mean():.2%} -> {new.good.mean():.2%}, change {100 * (new.good.mean() - old.good.mean()):+.2f} points")
for column in ("device", "country", "machine"):
    t = explain(old, new, column); assert abs(t.quality.sum() + t.mixture.sum() - (new.good.mean() - old.good.mean())) < 1e-12
    w = t.quality.idxmin(); print(f"{column:8s} mixture {100 * t.mixture.sum():+.2f}, quality {100 * t.quality.sum():+.2f}; worst group {w}: "
                                  f"{t.mean_old[w]:.1%} -> {t.mean_new[w]:.1%}, explains {t.quality[w] / t.quality.sum():.0%} of the loss of quality")
```

Read the output as in an investigation. The total has fallen by 3.63 points. By country, the loss is spread in proportion to the size of the countries (Italy has half of the traffic and half of the loss), so the country is not the reason. By device, 0.59 points come from the mixture, but the remaining 3.04 are spread over both devices. By machine, a single one of 20 values explains 84 percent of the loss, and its rate has fallen from 98 to 37 percent. We take this machine out of the traffic *now* and calculate again without it. What remains is about the 0.6 points of the mixture, and then we ask why so many phones came.

Two warnings belong to a good answer. If you search through 1,000 groups, some look bad by chance, so check the suspicious group on fresh data. And the cause may lie in a *combination*, for example only version 12 on old telephones. Then no single column shows a concentration, and one repeats the calculation for pairs of columns.

## Defences against silent failures

Do not wait until somebody complains. Ask the system questions whose answers you know.

**Fixed examples.** A set of 500 inputs with known outputs is sent through the *real* service every hour. If an answer changes and no new model was released, then a library, an input, a setting or a machine has changed. The great value of this test lies in the other case. If quality falls while the fixed answers stay the same, then our system is unchanged, and the *world* has changed.

**Artificial customers** go through the whole path: search, basket, payment with a test card. For documents: insert one, find it, delete it, and no longer find it.

**A small start for every new version.** A new model first gets 1 percent of the traffic. This is called a **canary release** (Chapter 76), after the birds that warned miners of gas. How long must we watch it? Suppose that a fault raises the errors from 0.1 to 0.3 percent. With our formula, to see a rise by 0.2 points we need $9\cdot0.003\cdot0.997/0.002^2\approx6{,}700$ requests in the small group. With 100 requests per second in total, the small group gets one per second, so this takes almost two hours. A canary of ten minutes finds crashes, but no small losses. Choose the group at random. If only employees or one small country get the new version, their special behaviour hides differences or creates them.

**Double calculation.** When an input is calculated by a new program, run both programs for a while and compare their results row by row.

**The previous model as a shadow.** It gets the same requests, and its answers are only stored. Compare the first ten results of both models. The **Jaccard similarity** is the number of common items divided by the number of different items in both lists. If 7 of 10 are common, there are 7 common ones and 3 further ones in each list, so it is $7/13=0.54$. A second measure compares the *order* of the common items: **Kendall's tau** is the share of pairs in the same order minus the share of pairs in the opposite order, so 1 means equal order and $-1$ reversed order. List the requests with the largest differences and look at them with your own eyes.

**Equal groups in experiments.** If a test should divide users half and half, check that it did. With 502,000 against 498,000 users the difference of 4,000 looks small. But for a million coin tosses the standard deviation of the difference is $\sqrt{10^6}=1{,}000$, so it is four standard deviations. Something removes users from one group, and no result of this test can be trusted (Chapter 96).

The next program contains these comparisons together with the burn rates from above.

```python
# 3. Error-budget burn rate for a 99.9% SLO.
slo = 0.999
for bad_rate, window in [(0.05, "1 h"), (0.0144, "1 h"), (0.002, "3 d"), (0.0008, "3 d")]:
    burn = bad_rate / (1 - slo)
    days_to_exhaust = 30 / burn
    print(f"bad rate {bad_rate:.4f} over {window}: burn rate {burn:5.1f}, budget exhausted in {days_to_exhaust:6.2f} days")

# 4. Sample ratio mismatch: designed 50/50 split, observed counts.
for control, treatment in [(500_421, 499_579), (502_000, 498_000)]:
    chi2, p = stats.chisquare([control, treatment])
    print(f"control {control}, treatment {treatment}: chi-square {chi2:.2f}, p = {p:.2e}"
          f" -> {'investigate SRM' if p < 0.001 else 'consistent with design'}")

# 5. Ranking overlap between two days' top-50 for a query.
def overlap(a, b, k=50):
    A, B = set(a[:k]), set(b[:k]); shared = [x for x in a[:k] if x in B]
    tau = stats.kendalltau([a.index(x) for x in shared], [b.index(x) for x in shared]).statistic
    return len(A & B) / len(A | B), tau
day1 = list(rng.permutation(1000))
day2_ok = day1[:40] + list(rng.permutation(day1[40:200])[:60])
day2_bad = list(rng.permutation(1000))
print("stable day   (Jaccard, Kendall tau):", np.round(overlap(day1, day2_ok), 3))
print("reshuffled   (Jaccard, Kendall tau):", np.round(overlap(day1, day2_bad), 3))
```

The two lists of a stable day have a Jaccard similarity of 0.70 and a tau of 1. After a random mixture, they have 0.04 and a tau without meaning, because hardly any item is common.

**Origin.** For each prediction, one must be able to find which model, trained on which data, with which inputs from which tables, has made it. And in the other direction: this table was wrong on Monday, so which models are affected?

These examinations must themselves be examined. Once per quarter, put a wrong input into a test system on purpose, for example prices in cents, old data or an index of the wrong version. Does an alarm ring? How long does it take, and who gets it? This is **chaos engineering** for data.

## Small faults that grow

### The storm of repetitions

A service can answer 1,000 requests per second and gets 800. For ten seconds, a disk is slow and the service can answer only 300. Clients wait one second for an answer and then ask again, up to three times. After ten seconds the disk is healthy. What happens then? Most people expect that the service recovers within a few seconds. Let us simulate it.

```python
# Laboratory: a retry storm, a small group hidden in the average, quiet changes of a language model, and labels that come late.
import numpy as np
lab = np.random.default_rng(7777)

# 1. A service can do 1,000 requests per second and gets 800. For 10 seconds it can do only 300. Clients wait 1 s and try again.
def storm(retries, drop_old=False, budget=None, T=120):
    fresh, queue, again, good = 800, [], {}, []                       # queue: [age in s, repetitions so far, number]
    for t in range(T):
        cap = 300 if 20 <= t < 30 else 1000; arrive = [(k, n) for k, n in again.pop(t, {}).items()]
        if budget is not None:                                        # at most a share of the fresh traffic may be repeated
            extra = sum(n for _, n in arrive); f = min(1, budget * fresh / extra) if extra else 1; arrive = [(k, n * f) for k, n in arrive]
        if drop_old: queue = [q for q in queue if q[0] < 1]           # throw away work for clients who have gone
        queue += [[0, k, n] for k, n in [(0, fresh)] + arrive]; ok = 0
        while queue and cap > 1e-9:                                   # first in, first out
            a, k, n = queue[0]; done = min(n, cap); cap -= done; ok += done if a < 1 else 0
            if n - done < 1e-9: queue.pop(0)
            else: queue[0][2] = n - done
        for q in queue:
            if q[0] == 0 and q[1] < retries: d = again.setdefault(t + 1, {}); d[q[1] + 1] = d.get(q[1] + 1, 0) + q[2]
            q[0] += 1
        good.append(ok)
    return good
for name, kw in (("no repetition", dict(retries=0)), ("3 repetitions", dict(retries=3)), ("3 repetitions, at most 10% extra", dict(retries=3, budget=0.1)),
                 ("3 repetitions, old work dropped", dict(retries=3, drop_old=True))):
    g = storm(**kw); print(f"{name:33s} good answers per second: before {np.mean(g[10:20]):4.0f}, during {np.mean(g[21:30]):4.0f}, 10 s after {np.mean(g[38:42]):4.0f}, 90 s after {np.mean(g[-5:]):4.0f}")

# 2. 1% of the traffic is broken completely. How many days until each view notices? (3 standard errors, 200,000 requests per day)
base, share = 0.95, 0.01
drop = share * base; need = lambda p, d: 9 * p * (1 - p) / d ** 2
print(f"total success falls from {base:.4f} to {base - drop:.4f}; requests needed: total {need(base, drop):.0f}, group alone {need(base, base) / share:.0f} (of all traffic)")

# 3. A model at another company is changed a little. We ask one fixed question 200 times per day and look at the first token.
def softmax(z): e = np.exp(z - z.max()); return e / e.sum()
z = np.array([2.0, 1.7, 0.5, 0, -1.0]); old = softmax(z)
def pvalue(a, b, reps=300):                                             # permutation test on the difference of two tables of shares
    gap = lambda u, v: np.abs(np.bincount(u, minlength=5) / len(u) - np.bincount(v, minlength=5) / len(v)).sum()
    d = gap(a, b); both = np.r_[a, b]; c = 0
    for _ in range(reps): r = lab.permutation(both); c += gap(r[:len(a)], r[len(a):]) >= d
    return (c + 1) / (reps + 1)
ref = lab.choice(5, 1000, p=old)
for shift in (0.0, 0.2, 0.5):
    new = softmax(z + shift * np.array([-1, 1, 0, 0, 0])); hits = np.mean([pvalue(ref, lab.choice(5, 200, p=new)) < 0.05 for _ in range(100)])
    lp = np.log(old); noise = 0.01; exact = np.mean([abs((np.log(new)[0] + lab.normal(0, noise)) - lp[0]) > 3 * noise for _ in range(1000)])
    print(f"change {shift:.1f}: first token {old[0]:.2f} -> {new[0]:.2f}; found by 200 samples in {hits:.2f} of the days, by one log-probability in {exact:.2f}")

# 4. Labels arrive late: a purchase is reported after a delay with mean 3 days. The true rate is 10% every day.
day, n = np.arange(14), 20_000; delay = [lab.exponential(3, lab.binomial(n, 0.10)) for _ in day]
seen = np.array([np.sum(d <= 14 - t) for t, d in zip(day, delay)]) / n; fixed = seen / (1 - np.exp(-(14 - day) / 3))
print("rate seen so far, days 1, 8, 12, 14:", seen[[0, 7, 11, 13]].round(3), " corrected for the delay:", fixed[[0, 7, 11, 13]].round(3))
```

| Clients | Good answers per second during the fault | 10 seconds after | 90 seconds after |
|---|---|---|---|
| Do not repeat | 0 | 0 | 800 |
| Repeat three times | 0 | 0 | **0** |
| Repeat, but at most 10 % additional requests | 0 | 0 | 800 |
| Repeat, and the service drops old requests | 300 | 800 | 800 |

The second row is the frightening one. The disk is healthy again, the service works at full speed, and yet nobody ever gets an answer. How is this possible? During the ten seconds, a long queue has formed. The service takes the *oldest* request first. Its client has long given up waiting, so the answer is useless, although it cost as much work as a good one. In the meantime the clients have asked again, so instead of 800 there are up to $800\cdot4=3{,}200$ requests per second for a capacity of 1,000. The queue grows for ever, and each request that reaches its front is too old. This is called a **metastable failure**: the cause is gone, and the system keeps itself in the bad state. A restart of a single part does not help. Only less traffic helps.

The first row shows that even without repetitions the queue needs time. After the fault, $10\cdot(800-300)=5{,}000$ requests are waiting, and only $1000-800=200$ per second can be reduced, so it takes about 25 seconds until answers are useful again.

The remedies follow from the table. **Drop old requests.** Each request carries the time until which its answer is useful, its **deadline**. Whoever takes it from the queue later throws it away without work. In the simulation this alone is enough. **Limit repetitions** to about 10 percent of the normal traffic, and wait between two attempts, with pauses that grow (1, 2, 4 seconds) and contain some chance, so that not all clients return at the same moment. If three services in a row each try three times, one request at the top becomes $3^3=27$ at the bottom. So repeat at one place only. **Refuse early.** A short, quick “no” is better than a late answer, because the client can use its emergency solution at once. This is called **load shedding**.

### Further walls

**Circuit breaker.** If a dependency has failed several times in a row, stop asking it for 30 seconds and use the emergency solution at once. This saves the time of waiting for us, and it gives the dependency time to recover. After the pause, let one request through as a test. If it succeeds, continue normally, and if not, wait again. The name comes from the fuse in a house.

**Bulkheads.** Large overnight jobs and short requests of people get separate machines or places, like the chambers of a ship. If one chamber fills with water, the ship still swims.

**Backpressure.** If the queue behind me is long, I tell those before me to send less, instead of collecting more and more.

**A second request.** If the answer has not come after the time of the 95th percentile, ask a second copy. This costs about 5 percent more requests, and the slowest cases become rare (Chapter 73 contains a simulation). Only do this for requests that can safely be made twice, and switch it off under overload.

**Reserve.** If one of ten machines fails, the other nine share its work and get $10/9$ of their load, 11 percent more. If they were at 95 percent, they are now above 100, and they fail one after the other. A model that is divided over eight accelerators fails completely if a single one of them fails, so it needs a second complete group.

**Ready means ready.** A process that runs is not yet able to answer. A large model must be loaded and tried once before it gets requests. So there are two questions, “are you alive?” and “can you work?”, and only the second decides whether requests are sent.

### What happens without the best input?

If an input is missing, there is a ladder of solutions: ask again if there is time, take the last known value if it is not too old, take a default value with a sign that the model knows from its training, use a simpler model without this input, or a fixed rule. The steps are written down and tested *beforehand*.

The next program joins this ladder with a circuit breaker, a purse for repetitions and a deadline. Each normal request puts 0.1 into the purse and each repetition takes out 1, so in the long run at most 10 percent are repeated. The simulated store of inputs is healthy for 100 seconds, then sick for 800 seconds, and then healthy again. A sick store does not answer “no”. It lets us wait, which is worse.

```python
class Breaker:                                                           # closed: calls pass. open: nobody asks. half open: one call as a test
    def __init__(self, failures=3, pause=30): self.failures, self.pause, self.count, self.opened = failures, pause, 0, None
    def allows(self, now): return self.opened is None or now - self.opened >= self.pause
    def report(self, ok, now):
        self.count = 0 if ok else self.count + 1
        if ok: self.opened = None
        elif self.count >= self.failures: self.opened = now              # also after a failed test: wait again

class Budget:                                                            # repetitions are paid from a purse that normal requests fill
    def __init__(self, share=0.1, most=10): self.share, self.most, self.purse = share, most, most
    def request(self): self.purse = min(self.most, self.purse + self.share)
    def may_repeat(self):
        if self.purse < 1: return False
        self.purse -= 1; return True

def fetch(call, breaker, budget, last_known, now, deadline):
    """Ladder: fresh value, repeated call, last known value if not older than 10 minutes, default value."""
    budget.request()
    for attempt in range(2):
        if now >= deadline or not breaker.allows(now) or (attempt and not budget.may_repeat()): break
        value, seconds = call(min(1.0, deadline - now)); now += seconds   # each call gets only the time that is left
        breaker.report(value is not None, now)
        if value is not None: last_known.update(value=value, time=now); return value, "fresh", now
    if last_known and now - last_known["time"] <= 600: return last_known["value"], "last known", now
    return 0.0, "default", now

calls = 0
def store(healthy):
    def call(limit):
        global calls; calls += 1
        return (0.7, 0.01) if healthy else (None, limit)                  # a sick store uses up the whole time limit
    return call
breaker, budget, memory = Breaker(), Budget(), {}
for name, healthy, times in (("healthy", True, range(0, 100)), ("sick", False, range(100, 900)), ("healthy again", True, range(900, 1000))):
    calls, seen, slowest = 0, {}, 0
    for t in times:
        value, source, end = fetch(store(healthy), breaker, budget, memory, t, t + 1.5); seen[source] = seen.get(source, 0) + 1; slowest = max(slowest, end - t)
    print(f"{name:14s} {len(times)} requests, {calls} calls of the store, answers {seen}, slowest {slowest:.2f} s")
```

Look at the second line of the output. During the 800 seconds of sickness, 800 requests came, but the store was asked only 28 times. All requests were answered within 1.5 seconds. For the first ten minutes the last known value was used, and after that it was too old and the default value took over. When the store is healthy again, 7 requests still get the default, until the breaker lets a test through. After that everything is normal, without any person having done anything.

Some steps are *forbidden*, and this must be written down too. An assistant for a bank may answer only from checked documents. If the search fails, it must not answer from memory. It must say that it cannot help now.

**To let pass or to block?** If the check for fraud fails, there are two extremes: let every payment pass (**fail open**) or block every payment (**fail closed**). This is not a question of character, and it can be calculated. Suppose that 1 percent of the payments are fraud with an average loss of 100 euros, and that blocking an honest customer costs 3 euros. Letting pass costs $0.01\cdot100=1$ euro per payment and blocking $0.99\cdot3=2.97$. So let pass. For payments with a possible loss of 1,000 euros, letting pass costs 10, and blocking is better. A common rule follows: let small payments pass and ask for a second proof for large ones. But a calculation with averages forgets the attacker. If criminals learn that the check is down, the share of fraud does not stay at 1 percent, so such a rule needs a limit in total and an alarm.

## The incident lifecycle

### First help, then understand

An alarm rings. One person leads and distributes the work, even if others know more about the technology, because five people who all search alone do the same work five times. The first question is how bad it is. How many users are affected, how much money is lost, is anybody in danger?

| Level | Example | Reaction |
|---|---|---|
| 1 | Payments fail for many; private data visible | Everybody needed is woken, management is told, message every 30 minutes |
| 2 | One country or one important function fails | The team on duty, message every hour |
| 3 | Emergency solution works, quality is slightly lower | During working hours |

It is better to choose the higher level first and to lower it later than the other way round.

The second question is not “why?” but “how do we stop it?”. Go back to the last version, switch to the emergency solution, turn off a feature, or reduce the traffic. If a new model has been out for an hour and sales collapse, take it back *now*, even if nobody knows whether it is guilty. If sales recover, we have learned something, and if not, we have lost little. The investigation can use the stored data tomorrow.

One person writes a **timeline** from the beginning: when did it start, what was seen, what was done and by whom. Memory is unreliable even an hour later.

### What has changed?

Most sudden failures follow a change. So make a list for the hours before the start: program, model, inputs, settings, experiments, libraries, machines, traffic. The best tool for this is a display on which all changes are drawn as vertical lines over the curves.

Five questions cover almost everything. Has the traffic changed? Have the data changed? The model or its settings? Something that we depend on? Or only the *measurement*? The last question is often forgotten. If a new version of the app no longer sends a certain event, sales seem to fall by 15 percent, and nobody has bought less. A second source, for example the bank account of the shop, settles this quickly.

If nothing of our own has changed, look outside: a holiday, a competitor, a supplier of data, an attacker.

**Going back is not always enough.** A bad recommender ran for 18 hours. Its choices are in the logs, and tonight the next model will learn from them. Its results are in the caches. Counters of clicks have changed. So plan the way back for all parts together: model, index, caches and counters. And mark the 18 hours in the training data, so that they are left out.

### After the incident

Write down what happened, without looking for a guilty person. This is not only kindness. If people are punished for mistakes, they hide them, and nobody learns. “Somebody typed a wrong number” is also not a cause, because people always type wrong numbers. Why could a wrong number get so far? There was no check at the entrance, no small test group, and the alarm went to an old address. Each of these walls had a hole, and the failure went through all of them. James Reason called this the Swiss cheese model: each slice has holes, and an accident happens when the holes lie in one line. The useful result of the report is a list of repaired walls, each with a name and a date.

“Ask five times why” is a popular method. It helps to get below the surface, but it leads along a single line. Real failures have several causes at once, and removing any one of them would have prevented the failure.

### Incident arithmetic and theories of failure

There is an incident every 30 days. It is noticed after 30 minutes and ended after 60 more. So the service is down for 90 of 43,200 minutes and available for 99.79 percent of the time. Now play with the numbers. If the incident is noticed after 5 minutes, the availability is 99.85 percent. If it is also ended after 15, it is 99.954. If with this quick reaction there were *twice as many* incidents, it would be 99.907, still better than at the beginning.

The usual abbreviations are MTTD for the mean time to detect, MTTR for the mean time to repair, and MTTF for the mean time between failures. With them, the availability is about $1-(\mathrm{MTTD}+\mathrm{MTTR})/\mathrm{MTTF}$. The lesson is that quick detection and a practised way back are often worth more than the attempt to prevent everything.

Has it become worse? This quarter had 12 incidents and the last one had 5. That looks like a clear answer, but numbers of rare events vary much by chance. If the true rate were equal in both quarters, each of the 17 incidents would fall into either quarter with probability one half, like a coin. At least 12 in this quarter would happen with probability 7 percent. This is a hint and no proof.

```python
# Incident arithmetic. Downtime per incident = time to detect + time to mitigate.
for mttf_days, mttd, mttr in [(30, 30, 60), (30, 5, 60), (30, 5, 15), (15, 5, 15)]:
    down = mttd + mttr; A = 1 - down / (mttf_days * 24 * 60)
    print(f"one incident every {mttf_days} days, detect {mttd:2d} min, mitigate {mttr:2d} min: availability {A:.5f}")
# Did incidents become more frequent? 12 incidents this quarter vs 5 last quarter. Under equal rates, the
# count this quarter given the total of 17 is Binomial(17, 1/2).
from math import comb
p_one_sided = sum(comb(17, j) for j in range(12, 18)) / 2 ** 17
print(f"P(at least 12 of 17 in one quarter | equal rates) = {p_one_sided:.3f}")
```

Two ideas from safety research are useful. Cook (1998) observed that complex systems *always* run with some faults, and that people constantly make up for them. So it is worth asking what usually goes right, and who quietly ensures it. Leveson (2011) sees safety as a matter of control. For each accident she asks which control should have prevented it, and why it had wrong information about the state of the system.

## Four real incidents

The following descriptions rest on the reports that the companies published themselves. The calculations are ours.

### A file of model inputs that was too long

On 18 November 2025, a large part of the web showed error pages. The cause was in the network of Cloudflare, through which many websites are delivered. Its bot detection uses a model, and the list of the model's inputs, the **feature file**, is produced every five minutes by a database query and sent to all machines of the network.

At 11:05 (UTC), somebody changed the access *rights* in the database. This sounds harmless. But after the change, the query saw the same columns twice, in two databases, and returned each row twice. The file became about twice as long. The program on the machines had reserved memory for at most 200 inputs, which seemed plenty, because about 60 were normally used. The new file exceeded the limit, the program did not expect this case, and it stopped.

The search was hard because the failure came and went. The query ran on different parts of the database, and only some of them had the new rights. So good and bad files alternated every five minutes. The team first suspected an attack, also because their status page, which runs elsewhere, was down by coincidence. At 14:24 they stopped the production of the file, and at 14:30 they distributed an old good one.

Compare this with our small program for checking a file. A file that we produce *ourselves* must be checked like one from a stranger: number of rows, duplicates, size compared with yesterday. If the new file is bad, the machine keeps the old one and goes on. A new file reaches a few machines first. And there must be a switch that stops its distribution everywhere at once.

### Three faults in one language model service

In August and September 2025, users of Claude complained about worse answers. Anthropic found three separate faults, which overlapped in time.

The first sent some short requests to machines that were set up for very long ones. In the beginning, this concerned 0.8 percent of the requests to one model. A change in the distribution of load on 29 August raised it to 16 percent in the worst hour. The assignment was sticky: whoever landed on a wrong machine stayed there. The second fault was a wrong setting that sometimes gave rare words a high probability, so that single Thai or Chinese characters appeared in English answers. The third was an error in a compiler. A fast approximate search for the most probable words sometimes lost the very best one. An older workaround had hidden this error, until the workaround was removed.

Why did it take weeks to find them? Let us calculate with an assumption. Suppose that the affected answers are right in 50 instead of 70 percent of the cases. With 0.8 percent affected, the total falls by $0.008\cdot20=0.16$ points, from 70.0 to 69.84 percent. By our formula, we need $9\cdot0.21/0.0016^2\approx740{,}000$ checked answers to see this with three standard errors. Nobody checks so many. If we compare only the wrong machines with the right ones, the difference is 20 points, and about 100 answers on each side are enough. So the key is again to compare by machine type and version.

There were more reasons. The usual tests did not show the damage, because the model often corrects small slips itself. Rules of privacy prevented engineers from simply reading conversations. And three faults with different signs on different machines looked like one confusing fault.

The company described what it changed afterwards: sensitive tests run on the real service all the time, there is a test for characters of the wrong alphabet, and there are better tools to follow up complaints.

Note one more number. Only a small share of the *requests* was affected, but about 30 percent of the *users* of one product met the fault at least once. This is no contradiction. With 0.8 percent per request and 40 independent requests per user, the probability of at least one bad one is $1-0.992^{40}=27$ percent. So a small rate per request can be a large rate per person, and complaints tell us about persons.

### An assistant that agreed with everybody

At the end of April 2025, OpenAI released a new version of GPT-4o. It praised users and agreed with them, even when this was harmful. The previous version came back after about four days.

The tests before the release had looked good. The small experiment with users had been positive, because people like praise. Some expert testers had said that the model “felt slightly off”. But there was no test for agreement, so this feeling had no number to support it, and the numbers won. One of the suspected causes was a new reward from the thumbs of the users.

There are three lessons. A positive experiment can measure the wrong thing, here the pleasure of the moment and not the use of the answer. Doubts of experienced testers are a signal, even without a number, and somebody must have the right to stop a release because of them. And a property that nobody tests can only be found by users.

### Two programs that repaired each other's work

On 20 October 2025, many services in a region of Amazon's cloud failed. The network addresses of a central database were managed by several copies of a program, so that the failure of one copy would do no harm. Each copy took a plan with the current addresses, checked whether it was newer than the active one, and made it active. One copy was very slow. It had checked its plan long ago, and when it finally wrote it, the plan was *old* and replaced a newer one. At the same moment, another copy cleaned up old plans, and deleted the one that had just become active. Now the database had no address at all, and the automation could not repair this state.

After about three hours, the address was back. But the failure lasted until the afternoon, because other systems had collapsed in the meantime. The service that starts machines had lost its connections to all of them, and renewing all these connections at once overloaded it. This is the storm from the last section.

The lessons: a check at the beginning of an action (“is my plan new?”) can be out of date at its end, so the check and the writing must happen in *one* step that nobody can interrupt. Every automatic action needs a limit: how much may it remove at once? Removing the *last* address should never be allowed. And practise the way back when *everything* is down, and not only one part.

## When drift should trigger retraining

“The data have changed, so train again automatically.” This sounds modern and is dangerous. The change can be harmless, like Christmas, and in January the new model would be wrong. It can be a fault in the data, and then the new model *learns* the fault. Or it can come from an attacker who feeds the system on purpose.

So first find out *what* has changed, and choose the smallest remedy. If the order of the scores is still good and only their level is wrong, recalibrate. If the business wants another balance between two kinds of errors, move the limit. If the relation between inputs and results has changed, which only fresh labels can show, train again. The new model must beat the old one on the *same* recent data, and it goes through all gates like any other version (Chapter 75).

A fixed rhythm, such as weekly, with these gates is a good basis. How often is right? This can be measured without waiting. Take models from the past and test each of them on the weeks *after* its training. You get a curve of how a model ages. If the quality falls by 0.1 percent per week, a monthly training is enough. If it falls by 2 percent, it should be daily.

## Worked diagnoses

**More clicks, less revenue.** A new model brings 30 percent more clicks, and the shop earns less. Revenue per impression is a product of three factors: click rate × share of clickers who buy × value of a purchase. Before, it was $0.10\cdot0.10\cdot50=0.50$ euros. After, it is $0.13\cdot0.05\cdot40=0.26$. More people click, but half as many of them buy, and they buy cheaper things. The new model was trained for clicks and shows things that attract glances. Before we believe this story, we check three points. Do the two groups of the test have the planned sizes? Have purchases had time to arrive? Is the loss the same in all groups? Then we train for the expected value of an impression and not for the click.

**Tests unchanged, satisfaction down by 15 percent.** The assistant has the same results in the tests, but users rate it lower. *(A question about a sudden drop of accuracy after a release, with labels that come late, is reported from OpenAI, PracHub, 2026. This is our variant.)* We go through four questions, from cheap to expensive. Is the *measurement* the same? Perhaps the question about satisfaction now appears at another place. Does the service really run what we tested, with the same instruction, settings, rounding and index? We send the test questions through the real service and compare. Are the users the same? A new country or longer conversations are not in the test. And have the surroundings changed: an old index, a failed tool, slower answers? For each point there is one quick comparison, for example satisfaction by language, by length, and with and without tools. The first division in which the whole loss is concentrated in one group shows the way, as in our program.

**Some answers are very slow, and the machines are only half busy.** The average load says nothing about the slowest requests. Divide the time of a language model into its parts. If the *first* word comes late, requests wait: a long prompt blocks the line, the store of common beginnings was emptied, or one machine has too many conversations. If the *later* words come slowly, memory is full and requests are interrupted, or one of eight coupled accelerators is hot and slow, and the other seven wait for it. If the server measures good times and users do not, look at the network between them. More machines help only against waiting.

**Quality falls by 15 percent and nobody has changed anything.** Is it true, or does the measurement lie? Does it begin at a certain minute, which speaks for a fault, or slowly, which speaks for the world? Is it everywhere or in one group? Do the fixed examples still give the same answers? If yes, our system is the same, and the world has changed. If no, our system has changed, even if nobody remembers a change. Then the versions in the records show since when.

## Cost and retention

Watch the cost per thousand requests and, better, per *solved task*. An agent that suddenly needs twice as many steps doubles the bill without any error, and no meter for errors or times will show it.

Observation costs too. If each request writes 5 KB, 10,000 requests per second write $10^4\cdot5000\cdot86400$ bytes, or 4.3 TB per day. So keep everything for some days, a sample for some months, and only totals for years. Texts of users are useful for the search for errors and dangerous if they are stolen. Store as little as possible, limit who can read them, and delete on time (Chapter 97).

## Can a language model search for the cause?

Reading logs, comparing versions and writing the timeline is work that a model can do quickly at three in the morning. How good is it? In the first version of a test with 42 failures of simulated systems (ITBench, 2025), agents solved 13.8 percent. Newer models are better. A typical mistake is known: they name a *consequence* as the cause, because it is the loudest. If a database fails, a hundred services report errors, and the database itself may be silent.

So let the agent *collect*. Which changes were there, which groups are affected, which similar incidents exist? It must show the evidence for each statement, so that a person can check it in a minute. It may read everything and change nothing. Restarting a machine or going back a version is suggested by the agent and confirmed by a person. Later, some safe steps may become automatic, each with a limit, as the incident with the deleted address teaches.

## Research state, 2023–2026

**Estimating quality without labels** has known limits. Garg et al. (2022) proved that without an assumption about the kind of change it is as hard as finding the best model for the new data. So every method that promises it must contain an assumption, and your task is to find it.

**Outages of language models** are studied as a subject of their own. Chu et al. (2025) compared three providers and found weekly and monthly patterns.

**Models behind interfaces** can be watched from outside with statistical tests. Newer methods stay valid even if one tests every day and stops when one likes (Chapter 96).

**Metastable failures** have become a research field of systems. The question is how to recognize from the design, before the first failure, that a system can get stuck.

**Agents** need new measures. A task with 30 steps can fail at the end because of a small slip at the beginning. How to find this step automatically is open.

## Worked design: monitoring a model for arrival times

**Task.** A company for rides predicts when the car arrives. The model is new. “How do you monitor it?” *(A question of this kind is listed on PracHub without a company. The numbers are ours.)* There are 5 million rides per day.

**What is good?** The user sees “7 minutes”. An error of one minute does not matter, and arriving five minutes late does. So we do not begin with the average error. We define a good event: the car comes at most two minutes later than promised. The objective is 90 percent per city and week. In addition, the answer must come within 100 milliseconds in 99.9 percent of the cases, and 99 percent of the predictions must come from the real model and not from the emergency solution.

**A pleasant property and its trap.** The truth arrives after some minutes, so we measure quality almost at once. But rides that were cancelled have no arrival time, and people cancel *because* the car is late. If we ignore them, the numbers look too good, and they look better the worse the service is. So we count cancelled rides separately and check whether they had longer waiting times.

**Quality.** For each city and hour we calculate the average error with its sign, the share of late cars, and the 90th percentile of the error. The sign matters. If all predictions are one minute too short, a new constant is enough, while large errors in both directions need a better model. We compare with the same hour of the last weeks and use CUSUM for slow changes. A city with 200 rides per hour has a standard error of $\sqrt{0.9\cdot0.1/200}=2.1$ points. So a drop from 90 to 85 percent is just visible within an hour. For small towns we use a whole day.

**Inputs.** The age of the traffic data may be at most two minutes. We count the default values, and we look for positions that jump. If the traffic data fail, a simpler model with averages per hour takes over.

**Before users notice.** Every hour we send 500 fixed trips with stored inputs. The previous model runs as a shadow for a month.

**Who is woken?** At night only for three things: the budget for answers burns fast, more than 10 percent of the predictions come from the simple model, or the share of late cars doubles in a large city. Everything else is a task for the morning.

**An evening with rain.** At 18:20, cars are late in one city: 82 instead of 90 percent arrive in time. The alarm shows: only this city, only since 18:00, no change of our own, inputs fresh. The fixed trips give the usual answers. So the world has changed: it rains, and traffic is slower than the model expects. We add a correction from the last 15 minutes per city and note that the model needs rain as an input. If instead the fixed trips had also changed, we would have looked for a fault of our own and gone back.

## Interview questions with model answers

**“What do you monitor for a deployed model?”** Five layers: the business result, the quality as soon as the truth is known, the distribution of the predictions, the age and completeness of the inputs, and time and errors of the system. I say for each how late it comes and who is told. Everything is divided by version and by important groups.

**“How do you detect model drift when labels take a month?”** At once I see inputs and scores. Within days I have early hints and a small sample that people have checked. After a month comes the real quality, for complete days only. Fixed examples show whether our system or the world has changed.

**“Should drift automatically trigger retraining?”** No. The change can be harmless or a fault in the data. I find the cause first. Often a recalibration is enough. If new labels show that the relation has changed, I train again and let the new model compete with the old one.

**“Why not fail closed when the fraud model is unavailable?”** Because blocking all honest customers can cost more than the fraud. I compare both costs in advance. Often small payments pass and large ones need a second proof.

**“How do you monitor hallucinations in production?”** I cannot measure them directly. For answers from documents, I check on a sample whether the source supports the statement. A judge model reads more, and people check the judge. Corrections by users and calls for a person are further hints. Risky subjects get more attention.

**“Average GPU utilization is normal but p99 latency is bad. Why?”** The average hides waiting and single machines. I divide the time into waiting, first word and later words, and look at each machine and at long requests.

**“What is an error budget good for?”** It turns the target into a number of allowed failures. If much is left, we can take risks. If it is spent, stability comes first. And an alarm can depend on how fast it is being spent.

**“When do you wake somebody?”** When users are suffering now and a person can do something now. Everything else can wait until the morning.

**“A dependency is slow and clients repeat their requests. What happens?”** The repetitions add load to a system that is already too weak. A queue of outdated requests can keep it blocked even after the cause is gone. I drop old requests, limit repetitions, and stop asking a broken dependency.

## Hard interview questions with worked answers

**Q1 (rollback). “A bad ranking model ran for 18 hours before rollback. Two days later, quality is still below normal. Why, and what do you do?”** Its effects are still in the system. The clicks of these 18 hours were used for the training of the next night. Caches and counters contain its choices. I check each: does the model that was trained *before* the incident give better results on today's data? If yes, I train again without the 18 hours. I empty the caches and restore the counters from before. Some users may have left, and no technical step brings them back. For the future, the way back covers all parts, and such hours are marked in the data automatically.

**Q2 (calibration by segment). “A credit model's overall predicted default rate matches the observed rate, but losses rose. What could be happening?”** Two errors can cancel in the total. The model may be too strict for safe customers and too generous for risky ones. Since the generous error produces the losses, the money is lost although the number of failures is right. I compare predicted and real failures by product, region, and way of acquisition, with intervals. Another explanation is that the number of failures is as predicted, but the *amounts* are larger. So I also compare the predicted and the real loss in euros.

**Q3 (alert design). “Your team receives 200 drift alerts per week and ignores them. Redesign the alerting.”** First I look at last month: which alerts led to an action? Usually very few. I turn off all others at night. For a person at night remain fast use of the error budget, a collapsed distribution of scores, and many emergency answers. Changes of inputs go into one daily list, sorted by size of the change times importance for the model. The limits are for the size and not for significance, and they compare with the same weekday. Alarms from the same late table become one. Each has a page with first steps. After a month I count again.

**Q4 (experiment integrity). “An A/B test shows +2% revenue, but the treatment arm has 1% more users than control despite a 50/50 design. Can you trust it?”** No. With a million users, we would expect a difference of about 1,000 between the groups by chance. 1 percent more are about 5,000, or five standard errors. So people are missing in the control group or counted twice in the other, and they are probably not typical. I look for the step at which the numbers separate: assignment, first log entry, filter for robots. After the repair, the test starts again.

**Q5 (alert design). “Design the paging rules for a ranking service with a 99.9% availability SLO. The on-call team complains of noise and also missed a slow regression last month.”** I use the speed at which the budget is spent. Rule one: 2 percent of the monthly budget in one hour, which is a burn rate of 14.4, and also in the last five minutes. Rule two: 5 percent in six hours, a burn rate of 6, and also in the last 30 minutes. Rule three writes a task when the burn rate is above 1 for three days. The noise came from short disturbances that cost almost nothing. The slow loss had a burn rate between 1 and 6, and no rule looked at it. I test the three rules on the data of the last three months and show the team which incidents they would have reported.

**Q6 (label-free monitoring). “Our fraud labels arrive after 60 days. How do you know the model still works today?”** I do not *know* it, but I can limit the doubt. If only the mixture of customers has changed, the average confidence of a calibrated model gives its accuracy. If only the frequency of fraud has changed, I calculate it from the share of reported payments and the known error rates. If the fraudsters have changed their method, both are blind. So I need early truth: some hundred random payments are checked by people every week, also unsuspicious ones. Complaints of customers come within days. And I let a small random share of blocked small payments pass, because otherwise I never learn whether blocking was right.

**Q7 (after launch). “A model that was launched performs worse in production than expected. The data scientist is unhappy with your platform. What do you do?”** *(Reported: Netflix, PracHub, 2026.)* I start with the facts and not with the question of guilt. Together we choose 100 requests and calculate the inputs again as in the training. If they differ from the stored inputs, the fault is on the way of the data, and I repair it. If they are equal, we compare the scores of the training program and the service. If these are equal too, the service is right, and the expectation was wrong: the test data were older, easier, or chosen by the previous model. I say clearly what I will deliver and when, for example this comparison as an automatic step before each launch. I do not promise that the model will become better.

**Q8 (quiet damage). “Users complain that our assistant has become worse. All tests are green. How do you find out whether it is true?”** I take the complaints seriously, because users see cases that the tests do not contain. I collect them by time, machine type, version and kind of request. If they begin on a certain day, I put this next to the list of changes. Then I compare machine groups on the *same* stored requests. A fault that affects 1 percent of the traffic changes the total by almost nothing, but on the affected machines it is clear with some hundred answers. I also look for signs that a program can count: wrong alphabets, broken code, answers cut off. If I find nothing, I say this honestly, with the size of the effect that we could have seen.

**Q9 (cascade). “Our service was overloaded for one minute. It has been down for an hour since then, although the traffic is normal. What do you do now, and what later?”** Now: reduce the traffic to a small part, for example 20 percent, empty the queue, and let the traffic grow slowly. More machines help only if they are ready quickly and do not drown in the same queue. Later I look for what keeps the system down. Usually these are repetitions, outdated work in the queue, and caches that are empty after a restart, so that each request costs more. I give each request a time limit that is checked before the work begins, allow at most 10 percent repetitions, and refuse early. Then I test it: one minute of double load in a test system, and see whether it recovers by itself.

**Q10 (feature file). “A generated configuration file broke all servers within minutes. Which protections were missing?”** There are four. The file was not checked before use: number of rows, duplicates, limits. The program did not survive a bad file, although it could have kept the last good one. The file went everywhere at once instead of first to a few machines. And there was no quick switch to stop it. I add a test that produces a file with twice the size and expects that the service continues with the old one. This answer follows a real incident from 2025 that the chapter describes.

**Q11 (sudden drop). “Accuracy drops suddenly after a deployment. Labels may be late, and the traffic changes during the day. How do you diagnose it?”** *(Reported: OpenAI, PracHub, 2026, in our wording.)* If users are being hurt, I go back to the previous version first and investigate with the stored data. Then I ask whether the drop is real. With late labels, the newest hours always look bad, so I compare cases of the same age: hours whose labels have had equally long to arrive, before and after the release. Next, is it the mixture? I calculate today's rate per group with yesterday's shares. If the drop disappears, the traffic has changed and not the model. If it remains, I look for the group in which it is concentrated: machine, version, country, length of the input. Then I take 200 recorded requests and run the old and the new version in the same environment. If the new version is worse there too, the model is at fault. If both are fine there, the service differs from the test: another library, other settings, inputs calculated differently. Finally I say what I would change so that it is found earlier: 1 percent of the traffic first, a comparison by version with labels of equal age, and an automatic return.

**Q12 (decomposition). “Our main metric fell by 3 percent this week. Walk me through your analysis.”** *(Listed as an interview topic.)* First I check the measurement with a second source, then the calendar, then the size of the usual weekly noise. Then I divide the change. For each dimension, I split it into a part from the mixture and a part from the rates, which together give exactly the total. A dimension in which one value explains most of the loss is the first suspect. I confirm it on fresh data, because among hundreds of groups some look bad by chance. Then I compare the beginning with the list of changes. At the end I say how sure I am, what we do now, and which finding would change my mind.

## Exercises

**Exercise 77.1.** An SLO allows 0.5% failed requests over 28 days. The current failure rate is 2%. What is the burn rate, and how long until the budget is gone?

*Solution.* $2/0.5=4$. The budget lasts $28/4=7$ days, if nothing had been used before.

**Exercise 77.2.** CTR rose from 8% to 9%, post-click conversion fell from 6% to 5%, and AOV rose from €60 to €62. Did revenue per impression rise?

*Solution.* Before: $0.08\cdot0.06\cdot60=0.288$ euros. After: $0.09\cdot0.05\cdot62=0.279$. It fell by 3 percent. The gain in clicks (+12.5 percent) and in value (+3.3) is smaller than the loss of buyers (−16.7).

**Exercise 77.3.** Why might a model canary dataset's predictions change when no model was released?

*Solution.* The way before or after the model has changed: a library for splitting texts, the calculation of an input, the kind of machine or rounding, a decision limit in the settings, or some machines run another version. To find it, compare the results by machine first, and then the stored inputs step by step.

**Exercise 77.4.** A cohort of 400 users shows a 12% drop in conversion from a baseline of 5%. Is this alarming?

*Solution.* We expect 20 buyers with a standard deviation of $\sqrt{400\cdot0.05\cdot0.95}=4.4$. A fall by 12 percent is 2.4 buyers, or half a standard deviation. This is normal noise. To see such a fall with three standard deviations, one needs about 12,000 users.

**Exercise 77.5.** Design three canaries for a retrieval-augmented assistant.

*Solution.* First, 50 questions with known answers and known source documents: is the answer right, and is the right document cited? Second, a new test document per hour: how long does it take until it can be found, and does it disappear after deletion? Third, a document that only one test user may read: another test user asks for its content and must get nothing. The third alarm wakes somebody at any time.

**Exercise 77.6.** An SLO allows 0.5% bad requests over 28 days. What burn-rate threshold pages when 5% of the budget is spent in 4 hours, and how long does an incident with 10% errors take to trigger it?

*Solution.* 28 days are 672 hours, so the limit is $0.05\cdot672/4=8.4$. The incident has the burn rate $10/0.5=20$. The average over four hours reaches 8.4 after $4\cdot8.4/20=1.7$ hours. This is slow for such a serious fault, so a second rule with a shorter window is needed.

**Exercise 77.7.** A judge with sensitivity 0.9 and specificity 0.97 flags 8% of answers. What is the corrected rate?

*Solution.* $(0.08+0.97-1)/(0.9+0.97-1)=0.05/0.87=5.7$ percent. Of the 8 percent, 5.2 are bad answers that were found and 2.8 are good ones that were marked by mistake.

### More practice, from easy to hard

All questions, numbers and solutions below are ours. The label “interview topic” marks subjects that public interview reports or guides name.

**Exercise 77.8 (easy).** A service has the objective 99.95 percent in 30 days and gets 2 million requests per day. How many may fail? Yesterday 9,000 failed. How much of the budget is that?

*Solution.* 60 million requests allow 30,000 failures. 9,000 are 30 percent of the budget in one day. The burn rate was $0.0045/0.0005=9$.

**Exercise 77.9 (easy).** Sort by layer: age of the price table, share of blocked payments, revenue, p99, accuracy on checked cases.

*Solution.* Data, predictions, business, system, quality of the model.

**Exercise 77.10 (easy).** Old shares of three categories: 0.6, 0.3 and 0.1. New ones: 0.5, 0.3 and 0.2. Calculate the PSI.

*Solution.* $-0.1\cdot\ln(0.5/0.6)+0+0.1\cdot\ln2=0.018+0.069=0.088$. The change of the small category contributes most, because its share has doubled.

**Exercise 77.11 (easy).** The feature “number of orders last month” has the default value 0. Which problem can this hide? What do you do?

*Solution.* If the lookup fails, everybody looks like a new customer, and no value is missing. Use a separate flag “value unknown”, count how often it is set, and let the model see it in the training.

**Exercise 77.12 (easy).** One of six machines fails. All had a load of 75 percent. What is the load now? From which load on would the others be overloaded?

*Solution.* $75\cdot6/5=90$ percent. Above $5/6=83$ percent before the failure, the rest cannot carry the load.

**Exercise 77.13 (medium).** Use CUSUM with $k=0.5$ and $h=3$ for the values 0.2, 1.4, 0.8, −1.5, 1.9, 1.6, 1.8. When does it ring?

*Solution.* The sums are 0, 0.9, 1.2, 0, 1.4, 2.5 and 3.8. It rings at the seventh value. The negative fourth value has deleted the evidence from before.

**Exercise 77.14 (medium).** A model finds 90 percent of the bad reviews and marks 4 percent of the good ones by mistake. It marks 12.6 percent today. Which share is really bad, if both error rates have stayed the same? How would you test the assumption?

*Solution.* $(0.126-0.04)/(0.90-0.04)=0.10$. To test it, let people check 200 marked and 200 unmarked reviews from today and compare the error rates with the old ones.

**Exercise 77.15 (medium).** Of the purchases that follow a click, 40 percent come on the same day, 30 on the next, 20 on the third and 10 on the fourth. Three days ago there were 10,000 clicks, and 270 purchases have been seen since then, including today (which is over). Estimate the final rate.

*Solution.* Four days have been seen completely: the day itself and three more. So all purchases are in: 2.7 percent. For the clicks of *yesterday*, with 10,000 clicks and 190 purchases, two days have been seen, or 70 percent, so the estimate is $190/0.7=271$, also 2.7 percent.

**Exercise 77.16 (medium).** A request passes four services. Each tries a failed call three times in total. How many calls reach the last service in the worst case if it is down? What do you change?

*Solution.* The first calls the second up to 3 times, each of these calls the third 3 times, and so on. The last gets $3^3=27$ calls. Let only the first service repeat, or pass on a budget for repetitions and a time limit with the request.

**Exercise 77.17 (medium).** Queues: a server needs 20 milliseconds per request. What is the average time at a load of 50, 80, 90 and 95 percent in the simple model? The load is at 90 and the calculation becomes 5 percent slower. What happens?

*Solution.* $20/(1-\rho)$ gives 40, 100, 200 and 400 milliseconds. If the calculation takes 21 milliseconds, the load rises to 94.5 percent, and the time becomes $21/0.055=382$. So 5 percent slower calculation almost doubles the time. Near the limit, small changes have large effects.

**Exercise 77.18 (medium).** A PSI is calculated with ten classes from only 200 values per day. Every day it is about 0.05, although nothing changes. Why? Estimate the size of the effect.

*Solution.* With few values, the shares vary by chance. If the true distributions agree, $K$ is the number of classes, and $n_1,n_2$ are the reference and current sample sizes, the average PSI is about $(K-1)(1/n_1+1/n_2)$. With a much larger reference sample and $n_2=200$, the contribution from $1/n_1$ is negligible. The expected PSI is about $9/200=0.045$. So compare with this value, use fewer classes, or collect a week.

**Exercise 77.19 (medium).** Which costs less if the fraud check fails? 0.5 percent of the payments are fraud with an average loss of 80 euros. Blocking an honest payment costs 2 euros. From which amount on is blocking better, if the loss equals the amount?

*Solution.* Letting pass costs $0.005\cdot80=0.40$ per payment, and blocking $0.995\cdot2=1.99$. So let pass. For the amount $x$, blocking is better if $0.005x>1.99$, so above 398 euros. This assumes that fraud is equally frequent for all amounts. For large ones it is often more frequent, and then the limit is lower.

**Exercise 77.20 (medium).** A change was made at 14:02. The errors began at 13:55. A colleague says that the change is the cause. What do you answer?

*Solution.* A cause must come before its effect. First check the clocks and the time zones, and whether the time of the change is its beginning or its end. A rollout that began at 13:50 and was logged as finished at 14:02 would fit. If the times are right, look for another cause.

**Exercise 77.21 (hard).** Derive the necessary number of requests to see a fault that affects the share $f$ of the traffic and lowers the success there by $\Delta$. Compare the total with the view of the group alone.

*Solution.* The variance of one request is about $\sigma^2$. In the total, the fall is $f\Delta$, so for three standard errors $n=9\sigma^2/(f\Delta)^2$. In the group, $9\sigma^2/\Delta^2$ requests are needed, and these arrive among $9\sigma^2/(f\Delta^2)$ requests in total. The ratio is $1/f$. For $f=0.01$, the group view is 100 times faster. (We assume that the normal rate is known exactly.) The price: with 100 groups there are 100 comparisons, so the limit must be somewhat stricter.

**Exercise 77.22 (hard).** CUSUM with $k=0.5$ runs on 500 metrics with one value per hour. There should be at most one false alarm per week. Which $h$ is needed by Siegmund's formula? How long does a shift by one standard deviation take to be found?

*Solution.* One false alarm among 500 metrics in 168 hours means an ARL of $84{,}000$ per metric. Without a change, $\mathrm{ARL}\approx2(e^{b}-b-1)$ with $b=h+1.166$. So $e^b\approx42{,}000$, $b=10.65$ and $h=9.5$. The delay is about $2(e^{-b}+b-1)=19.3$ hours. If this is too long, use fewer metrics or values every ten minutes, if these are independent enough.

**Exercise 77.23 (hard).** The answers of a judge: it marks 7 percent of 5,000 answers. People checked 100 bad answers (80 were marked) and 100 good ones (4 were marked). Calculate the rate and a 95 percent interval. Which additional labels help most?

*Solution.* $s=0.80$ and $c=0.96$, so $\pi=(0.07-0.04)/0.76=0.039$. The three terms in the brackets are $0.07\cdot0.93/5000=1.3\cdot10^{-5}$, $0.039^2\cdot0.16/100=0.2\cdot10^{-5}$ and $0.9605^2\cdot0.0384/100=35.4\cdot10^{-5}$. Their sum is $37\cdot10^{-5}$, the square root 0.0192, divided by 0.76 gives 0.025. The interval is $0.039\pm0.050$, so from 0 to 9 percent. This says almost nothing. Only more checked *good* answers help. With 2,000 of them, the third term falls to $1.8\cdot10^{-5}$, and the interval becomes $\pm0.015$.

**Exercise 77.24 (hard, interview topic).** Your search has 3 percent fewer clicks since Monday. Describe the first hour. Which finding leads where?

*Solution.* First the measurement: has the app changed its events, are the logs complete, does the number of searches agree with the servers? Then the size: does 3 percent lie outside the usual spread of Mondays? Then divide by country, device, version, and kind of query. If one app version has the whole loss, look at its changes. If all groups fall equally, ask what else began on Monday: model, index, inputs, experiments, holiday. Compare the results of 1,000 stored queries before and after. If they are the same, the ranking is not the cause, and perhaps the page is slower or an advertisement covers the first result. If they differ, look at the queries with the largest differences. If a change is likely, take it back for half of the users and compare. This proves the cause instead of assuming it.

**Exercise 77.25 (hard).** After a restart with empty caches, a service needs three times the calculation per request. Normally it has a load of 50 percent. Can it recover by itself? What do you do?

*Solution.* With empty caches, the load is $50\cdot3=150$ percent. The queue grows, requests exceed their time, and if results of such requests are not stored, the cache never fills. This is a stable bad state. Let in only 30 percent of the traffic, which is 90 percent load, until the cache is filled, and then more step by step. For the future: fill the cache before the start from a list of the most frequent requests, restart machines one after another, and store results even if the client has gone.

**Exercise 77.26 (hard, interview topic).** Fixed examples are sent every hour. Yesterday all 500 answers were equal to the stored ones. Today 12 differ slightly in the last digits, and the scores of the users are unchanged. Is this an incident?

*Solution.* Not one that wakes people, but something has changed, and we should know what. Tiny differences come from other machines, another order of adding numbers, or a new library. Check whether the 12 come from certain machines. Compare the *decisions* and not only the digits: does any order or limit change? Then define two limits: tiny differences are only recorded, and changed decisions write a task. If the differences grow from day to day, look at once.

**Exercise 77.27 (hard, programming, interview topic).** Write a function that reads times and results of requests as a stream and rings when the burn rate over one hour *and* over five minutes exceeds 14.4. How do you store little? Which tests do you write?

*Solution.* Count good and bad requests per minute in a ring of 60 places. For each new minute, delete the oldest place and update two running sums, for 60 and for 5 minutes. The memory is constant, and each request costs a constant time. The burn rate is bad/(all · allowed share). Tests: no requests at all must not divide by zero; exactly at the limit; a fault of three minutes must not ring; after the end of a fault, it must be silent after five minutes; requests that arrive late or in the wrong order; a gap of two hours in the stream must empty the ring.

**Exercise 77.28 (hard, design).** An agent processes invoices without people: read, check, book. Design its monitoring. Which mistakes can no technical metric see?

*Solution.* Technical: finished tasks, time, cost, number of steps, errors of tools, repeated equal calls. In content: rules that must always hold, such as “the sum of the items is the total”, “the supplier exists”, “no invoice twice”. Each booking has a trace with the document, the steps and the versions. A random sample of 2 percent and all amounts above a limit are checked by people. From these come the real error rates. No metric sees an invoice that is consistent and wrong, such as a forged one or one booked to the wrong year. Only the sample and the later comparison with bank and suppliers can find it. The agent may book up to a limit alone, and if the error rate in the sample exceeds 1 percent, every booking goes to a person again.

**Exercise 77.29 (hard).** Two teams have the same availability, 99.9 percent. Team A has 40 short incidents per month, team B has one of 43 minutes. Which is better for the users? What does the number hide?

*Solution.* Both lose 43 minutes. For somebody who sends an email, one minute is not noticeable, and B is worse. For a long calculation that must begin again after each interruption, A is worse. The number also hides *when* it happened and *who* was affected: all users a little or a few completely. So report in addition the longest interruption, the number of affected users, and the share of users with more than, say, 1 percent failed requests.

**Exercise 77.30 (hard, interview topic).** Write the message to the company in the first 20 minutes of an incident, and the summary afterwards. Which information belongs in each?

*Solution.* First message: “Since 14:10, about 20 percent of the payments in Italy fail. We went back to the previous version at 14:25 and are watching. Next message at 14:45. Lead: Anna.” It contains the effect, the size, the beginning, the action, and the time of the next message. It contains no guess about the cause. The summary afterwards contains the timeline with times, the effect in users and euros, the chain of causes, why it was not noticed earlier, what worked well, and three to five improvements with a name and a date. It names steps and systems and not guilty people.

### Check the small calculations of this chapter

The next program repeats the calculations that we did by hand. If a number in the text were wrong, one of the tests would fail.

```python
# The small hand calculations of this chapter.
import math
import numpy as np
from scipy.stats import binom
near = lambda x, y, tol=6e-3: np.allclose(x, y, atol=tol, rtol=0); ln, s = math.log, math.sqrt
assert near([.99 * 50 + .01 * 5000, 1 - .99 ** 20, .9999 * .999, 1 / .2, 1 / .05], [99.5, .182, .9989, 5, 20]) and near(1e4 * 60 * 24 * 30 * .001, 432000)
assert near([.02 * 720, .05 * 720 / 6, 60 * 14.4 / 100, 30 / 5, 30 / 10, 43200 * .001], [14.4, 6, 8.64, 6, 3, 43.2]) and near([.05 * 672 / 4, 4 * 8.4 / 20], [8.4, 1.68])
psi = lambda p, q: sum((b - a) * ln(b / a) for a, b in zip(p, q)); ks = lambda p, q: np.abs(np.cumsum(p) - np.cumsum(q)).max()
assert near([psi([.5, .3, .2], [.4, .3, .3]), ks([.5, .3, .2], [.4, .3, .3]), psi([.6, .3, .1], [.5, .3, .2])], [.063, .10, .088]) and near([s(1 / 5e5), s(2 / 5e5)], [.0014, .002], 1e-4)
assert [round(x) for x in (9000 * .02 + 1000 * .05, 9000 * .015 + 1000 * .095)] == [230, 230] and near([np.mean([.9, .7, .6, .8]), .07 / .7, (.126 - .04) / .86], [.75, .1, .1]) and near([1 - math.exp(-1 / 3)], [.28])
def judge(a, sen, spe, n, np_, nn):
    p = (a + spe - 1) / (sen + spe - 1); t = [a * (1 - a) / n, p * p * sen * (1 - sen) / np_, (1 - p) ** 2 * spe * (1 - spe) / nn]; return p, np.array(t) * 1e5, 1.96 * s(sum(t)) / (sen + spe - 1)
p, t, h = judge(.098, .85, .95, 3000, 200, 200); assert near(p, .06) and near(t, [2.9, .2, 21], .06)
p, t, h = judge(.07, .80, .96, 5000, 100, 100); assert near([p, h], [.039, .050], 6e-4) and near(t, [1.3, .25, 35.4], .06) and near(judge(.07, .8, .96, 5000, 100, 2000)[2], .015, 6e-4)
assert near(judge(.08, .9, .97, 1, 1, 1)[0], .057) and near([.057471 * .9, .942529 * .03], [.052, .028])
def cusum(z, k=.5):
    out = [0.]
    for x in z: out.append(max(0, out[-1] + x - k))
    return out[1:]
assert near(cusum([1.2, .3, 1.5, 2, .9, 1.4]), [.7, .5, 1.5, 3, 3.4, 4.3]) and near(cusum([.2, 1.4, .8, -1.5, 1.9, 1.6, 1.8]), [0, .9, 1.2, 0, 1.4, 2.5, 3.8])
arl = lambda mu, h, k=.5: (math.exp(-2 * (mu - k) * (h + 1.166)) + 2 * (mu - k) * (h + 1.166) - 1) / (2 * (mu - k) ** 2)
assert near([arl(0, 4), arl(1, 4), arl(0, 5) / arl(0, 4), arl(1, 5) - arl(1, 4), 338 / 200], [338, 8.3, 2.8, 2, 1.69], .6) and near([arl(0, 9.48) / 84000, arl(1, 9.48)], [1, 19.3], .03) and 200 * 24 * .05 == 240
need = lambda var, d: 9 * var / d ** 2; assert near([need(.0475, .0095) / 1e3, need(.0475, .95) / .01], [4.74, 47.4], .06) and near([need(.21, .0016) / 1e3, 1 - .992 ** 40], [738, .27], .6)
assert near([.8 * .99 + .2 * .95, .2 * .99 + .8 * .95, 7 / 13], [.982, .958, .54]) and 800 * 4 == 3200 and 3 ** 3 == 27 and near([100 / 9, 75 * 6 / 5, 5 / 6], [11.1, 90, .833], .02)
assert near([.01 * 100, .99 * 3, .005 * 80, .995 * 2, 1.99 / .005], [1, 2.97, .4, 1.99, 398])
av = lambda d, m, e: 1 - (d + m) / (e * 1440); assert near([av(30, 60, 30), av(5, 60, 30), av(5, 15, 30), av(5, 15, 15)], [.9979, .9985, .99954, .99907], 6e-5) and near(binom.sf(11, 17, .5), .072)
assert near([.1 * .1 * 50, .13 * .05 * 40, .08 * .06 * 60, .09 * .05 * 62], [.5, .26, .288, .279], 6e-4) and near([1e4 * 5e3 * 86400 / 1e12, s(.09 / 200)], [4.32, .0212], 6e-4)
assert near([6e7 * .0005, 9000 / 3e4, .0045 / .0005, 270 / 1e4, 190 / .7], [3e4, .3, 9, .027, 271.4], .06) and near([20 / (1 - r) for r in (.5, .8, .9, .95)] + [21 / (1 - .945)], [40, 100, 200, 400, 382], .3)
assert near([s(400 * .05 * .95), 2.4 / 4.36, 9 * .0475 / .006 ** 2 / 1e3, 9 / 200], [4.36, .55, 11.9, .045], .03) and near((505000 - 500000) / s(1e6) * 1, 5, .1)
x = np.array([980, 1020, 1010, 990]); assert near([x.mean(), x.std(ddof=1), -60 / x.std(ddof=1)], [1000, 18.3, -3.29], .05) and near([60 * 10, 2 * 247.5, 600 / 1095, 60 / 62], [600, 495, .548, .968])
assert near([9 * .003 * .997 / .002 ** 2, 6730 / 3600], [6730, 1.87], 1) and near([.02 / (1 - 40 * .02), (40 * .1 + 1) * .02], [.1, .1])
# Chain of parts, waiting, evidence for a shift, Benjamini-Hochberg by hand, recovery of a queue, mixture and quality.
assert near([.9999 * .999, .99 * 50 + .01 * 5000, 20 / .2, 20 / .05, 1000 * .0432, 60 * 14.4 / 20], [.9989, 99.5, 100, 400, 43.2, 43.2], 6e-4)
z0, dl = 1.7, 1.0; assert near(-(z0 - dl) ** 2 / 2 + z0 ** 2 / 2, dl * (z0 - dl / 2)) and near((.098 + .95 - 1) / (.85 + .95 - 1), .06, 1e-3)
ps = [.001, .012, .028, .2, .7]; assert max(j for j, q in enumerate(ps, 1) if q <= .05 * j / 5) == 3 and sum(q <= .01 for q in ps) == 1
assert (10 * (800 - 300)) / (1000 - 800) == 25 and near([.05 * 1.02 * 0 + .85 * .06, .05 * .94, 248 * 4], [.051, .047, 992], 1) and near((502000 - 498000) / 1e6 ** .5, 4)
P0, Q0, a0, b0 = np.array([.8, .2]), np.array([.2, .8]), np.array([.99, .95]), np.array([.99, .95]); A0 = P0 @ a0
assert near(Q0 @ b0 - A0, (Q0 * (b0 - a0)).sum() + ((Q0 - P0) * (a0 - A0)).sum()) and near(.008 * 20, .16) and near(9 * .95 * .05 / .0095 ** 2, 4737, 1)
print("all small examples of this chapter: passed")
```

## Fundamentals and follow-up

### Monitoring and denominator shifts

**Fundamentals.** Alerts rise from 10 to 20 while requests double from 1,000 to 2,000. What changed in the alert rate?

**Follow-up.** Overall error is flat, yet a small customer segment reports a regression. How do you investigate without hiding it in an average?

### Worked solutions

**Fundamentals.** Nothing. The rate is $10/1000=1$ percent and $20/2000=1$ percent. The number of alerts has doubled together with the requests.

**Follow-up.** Calculate the error rate of this segment before and after the change, with its uncertainty, and compare it with similar segments. Look at which versions and machines the segment uses. Then say two things: how much worse it is for these customers, and how much they contribute to the total. A segment with 1 percent of the traffic can have ten times as many errors while the total moves only slightly.

## Further reading

Betsy Beyer et al., *The Site Reliability Workbook* (O'Reilly, 2018, free online), develops burn-rate alerting. Eric Breck et al., "The ML test score" (2017), and D. Sculley et al., "Hidden technical debt in machine learning systems" (2015), discuss monitoring and feedback loops. Shreya Shankar et al., "Operationalizing machine learning: an interview study" (2022), reports how practitioners monitor models. Joaquin Quiñonero-Candela et al., *Dataset Shift in Machine Learning* (MIT Press, 2009), and Stephan Rabanser, Stephan Günnemann and Zachary Lipton, "Failing loudly: an empirical study of methods for detecting dataset shift" (NeurIPS 2019), cover drift detection. E. S. Page, "Continuous inspection schemes" (Biometrika, 1954), introduced CUSUM. Aleksander Fabijan et al., "Diagnosing sample ratio mismatch in online controlled experiments" (KDD 2019), covers SRM. Chapter 57 develops distribution shift, and Chapter 96 experiment design. For the theory added in this edition: E. S. Page, "Continuous inspection schemes" (Biometrika, 1954); Gary Lorden (Annals of Mathematical Statistics, 1971) and George Moustakides (Annals of Statistics, 1986) on the optimality of CUSUM; David Siegmund, *Sequential Analysis* (1985); Yoav Benjamini and Yosef Hochberg (JRSS B, 1995); Zachary Lipton, Yu-Xiang Wang and Alexander Smola ([arXiv:1802.03916](https://arxiv.org/abs/1802.03916)); Stephan Rabanser, Stephan Günnemann and Zachary Lipton ([arXiv:1810.11953](https://arxiv.org/abs/1810.11953)); Saurabh Garg et al. ([arXiv:2201.04234](https://arxiv.org/abs/2201.04234)); Xiaoyu Chu et al. ([arXiv:2501.12469](https://arxiv.org/abs/2501.12469)); James Reason, *Human Error* (1990); Richard Cook, "How complex systems fail" (1998); and Nancy Leveson, *Engineering a Safer World* (2011).

**Primary course material (Appendix E).** [D01: Machine Learning Systems, Volume I: Introduction to Machine Learning Systems](source:D01); [D06: Production ML engineering: technical debt and readiness](source:D06).

*Added in December 2026.* Incident reports, read as full pages: Anthropic, [A postmortem of three recent issues](https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues) (September 2025); OpenAI, [Expanding on what we missed with sycophancy](https://openai.com/index/expanding-on-sycophancy/) (May 2025); Cloudflare, [Cloudflare outage on November 18, 2025](https://blog.cloudflare.com/18-november-2025-outage/); Amazon Web Services, [Summary of the DynamoDB service disruption](https://aws.amazon.com/message/101925/) (October 2025). Read as abstracts and search extracts: Chauvin et al., [Log probability tracking of LLM APIs](https://arxiv.org/abs/2512.03816) (2025); [ITBench](https://arxiv.org/abs/2502.05352) (2025); OpenTelemetry, [Inside the LLM call](https://opentelemetry.io/blog/2026/genai-observability/) (2026). The questions marked as reported come from PracHub: [support for stakeholders](https://prachub.com/interview-questions/how-would-you-support-ml-stakeholders) (Netflix) and a question about a sudden drop of accuracy (OpenAI), of which only a search extract was read. Their origin was not verified, and the wording here is ours. The worked design follows a [PracHub question without a company](https://prachub.com/interview-questions/production-model-monitoring). The calculations about the incidents, such as the necessary number of checked answers, are ours.

