# Feature systems, embeddings, and representation platforms

It is noon. A model has to decide which shoes to show to Anna, who has just opened the page of a shop. It would help the model to know how many shoes Anna has looked at in the last hour, because somebody who has just looked at six pairs is probably going to buy one. This number is an input of the model, and an input that somebody has prepared is called a **feature**. The model cannot find the number by itself. Some program must calculate it from Anna's clicks, keep it somewhere, and bring it to the model within a few milliseconds, while Anna is waiting for the page.

Three weeks later the model is trained again. The training table contains Anna's visit as one row, and in this row the same number is needed: how many shoes had Anna looked at in the hour before noon, three weeks ago, as far as the system knew at that moment? If the training calculates 7 where the running service had used 6, the model learns from numbers that it will never see in use. A small difference like this happens easily, for instance because one click arrived late, and no error message appears. The model is simply a little worse than the tests had promised, and nobody knows why.

This chapter follows features on their way from the click to the decision. We ask how quickly a number must be updated, and we calculate what an old number costs. We turn prices, names, histories, texts and pictures into inputs that a model can use. We build a small system that gives the training and the service the same values, and we study what happens when they still differ. Finally we look at learned vectors, which behave like features but have a trap of their own: a vector made by one version of a model means nothing to another version. Anna's shoe views accompany us from the first section to the last.

## Feature classes by time scale

### Four speeds

The most useful question about a feature is how fast it changes, because the answer decides how it must be calculated.

Some features are **fixed**, or almost: the category of a product, the country of a customer. They are written once and read many times. Others are **slow** and change over days, such as Anna's favourite brands or the share of parcels that are returned to a seller. For these it is enough to calculate all values once per night, in one large job. A third kind is **fast** and changes within minutes: Anna's shoe views in the last hour, or the number of payments with a certain card in the last ten minutes. A nightly job would be useless here, so a program updates the value each time an event arrives. We call this calculation in a **stream**. The last kind exists **only in the moment** of the request. The words that Anna types into the search field are not known a second earlier.

The distance between a hungry customer and a restaurant also belongs to the last kind, for an interesting reason. The place of the customer and the place of the restaurant may both be known in advance. But the feature belongs to the *pair*, and with 10 million customers and 100,000 restaurants there are $10^7\cdot10^5=10^{12}$ pairs, a trillion. Nobody calculates a trillion distances in order to use a few hundred of them. So we store the two places and calculate the distance when the request comes.

Each kind has its typical mistake. A fixed feature turns out not to be fixed, for example when a product moves to another category. A nightly job fails, and the service keeps using the values of the day before yesterday. A stream loses events. The feature of the moment is calculated by a second program that differs a little from the one used in the training.

A simple rule protects against most of these. For each feature, write down how old its value may be. After this time the value counts as *missing*, even if the store still contains it. The limit is called the **time to live**. The reason is that an old value which looks new is worse than an honest gap. A model can be prepared for a gap, as we will see, but it cannot notice that “6 views in the last hour” describes yesterday.

### How much staleness costs

How fresh must a feature be? Teams often argue about this question, although a small calculation answers it to a good approximation.

Let us think of a quantity that moves up and down around an average, such as Anna's interest in shoes. Call its value now $x_{\text{now}}$ and its value some time ago $x_{\text{old}}$. To keep the formulas short, we measure it in such units that the average is 0 and the variance is 1. The variance is the average of the square, so $\mathbb E[x_{\text{now}}^2]=\mathbb E[x_{\text{old}}^2]=1$, where $\mathbb E$ means the average over many customers and times. How similar are two values with the time $a$ between them? This is measured by the correlation $\rho(a)=\mathbb E[x_{\text{now}}x_{\text{old}}]$. For $a=0$ the two values are the same and $\rho=1$. After a very long time they have nothing to do with each other and $\rho=0$.

Suppose that the model uses the old value as if it were the current one. The mistake is $x_{\text{now}}-x_{\text{old}}$, and its average square is found by multiplying out:

```math
\mathbb E\big[(x_{\text{now}}-x_{\text{old}})^2\big]
=\mathbb E[x_{\text{now}}^2]-2\thinspace\mathbb E[x_{\text{now}}x_{\text{old}}]+\mathbb E[x_{\text{old}}^2]
=1-2\rho(a)+1=2\big(1-\rho(a)\big).
```

To get numbers, we need to know how the correlation falls. A common and simple case is $\rho(a)=e^{-a/6}$ with $a$ in hours. We say that the quantity has a correlation time of six hours. After 45 minutes, $a=0.75$, the correlation is $e^{-0.125}=0.88$, and the error is $2\cdot0.12=0.24$. After six hours it is $e^{-1}=0.37$, and the error is $2\cdot0.63=1.26$.

Is 1.26 much? Compare it with using *nothing at all*. Without the feature, the best guess for everybody is the average, 0, and the average square of the mistake is the variance, 1. So the six-hour-old value, if we trust it fully, is worse than no value. Setting $2(1-\rho)=1$ shows where the border lies: at a correlation of one half.

But we need not trust it fully. An old value is still a hint, so let us multiply it by a factor $c$ between 0 and 1 before using it. The same multiplication as above gives the error $1-2c\rho+c^2$. The derivative with respect to $c$ is $-2\rho+2c$, which is zero for $c=\rho$. So the best factor is the correlation itself, and the error becomes

```math
1-2\rho\cdot\rho+\rho^2=1-\rho(a)^2 .
```

This is never larger than 1, so an old value that is used carefully never harms. After six hours, the error is $1-0.37^2=0.86$ instead of 1.26. The value still explains $\rho^2=14$ percent of the variance. A model finds this factor by itself, because its weights are fitted. But it finds the right one only if the values in the training are *as old as* those in the service. If the training uses perfectly fresh values and the service six-hour-old ones, the model trusts the feature fully and pays the 1.26. This is the first reason why training and service must treat time in the same way.

Now we can compare ways of calculating. A job that starts every $T$ hours and needs $L$ hours delivers values whose age is $L$ directly after the delivery and $L+T$ directly before the next one, so $L+T/2$ on average. The following program simulates a quantity with a correlation time of six hours and compares the measured error with our formula.

```python
import numpy as np, math
# Staleness of a feature whose underlying value drifts as a stationary AR(1) process per minute,
# x_t = phi x_{t-1} + noise, Var(x) = 1, with phi chosen for a 6-hour correlation time.
fr_rng = np.random.default_rng(7303)
phi = math.exp(-1 / 360.0)                                     # per minute
def fr_mse(age_minutes):                                       # E[(x_t - x_{t-a})^2] = 2 (1 - phi^a)
    return np.mean(2 * (1 - phi ** np.asarray(age_minutes)))
minutes = 7 * 24 * 60; n_ent = 400
x = np.empty((minutes, n_ent)); x[0] = fr_rng.normal(size=n_ent)
eps = fr_rng.normal(0, math.sqrt(1 - phi ** 2), (minutes, n_ent))
for t in range(1, minutes): x[t] = phi * x[t - 1] + eps[t]
for name, period, lag in [("daily batch, 2 h pipeline", 1440, 120), ("hourly batch, 15 min pipeline", 60, 15),
                          ("stream, 1 min lag", 1, 1)]:
    t = np.arange(2000, minutes)
    snapshot = ((t - lag) // period) * period                 # time of the data the serving value reflects
    age = t - snapshot
    sim = np.mean((x[t] - x[snapshot]) ** 2)
    print(f"{name:30s}: mean age {age.mean():6.1f} min, excess squared error {sim:.4f} (theory {fr_mse(age):.4f})")
```

| Calculation | Average age | Error if used directly |
|---|---|---|
| Once per day, ready after 2 hours | 857 minutes | 1.65 |
| Every hour, ready after 15 minutes | 45 minutes | 0.23 |
| With each event, 1 minute delay | 1 minute | 0.006 |

For this quantity the daily job is worse than having no feature. But this is no general argument for streams. If the correlation time were 60 days, as for a favourite brand, the daily job would cost only 0.02, and a stream would be wasted money.

### Measuring freshness before building anything

In practice nobody tells you the correlation time. You can measure it from old data in a few minutes: calculate the feature for many customers at every hour, and correlate the values with the values of the same customers one hour, two hours or a day later. This gives $\rho(a)$ directly, without assuming a formula.

The next program does this for two invented features. It then compares three plans. If the job takes $L$ hours and runs every $T$ hours, it averages $\rho(a)^2$ over the ages that occur, because this is the share of the variance that the old value still explains. We assume that perfect knowledge of the feature would be worth 100,000 euros per year, that the value falls in proportion to the explained share, and that the plans cost 30,000, 6,000 and 500 euros. These amounts are invented, and the assumption of proportionality is rough. The purpose is to show the form of the argument.

```python
import numpy as np
lab = np.random.default_rng(7312)
def ages_and_similarity(values, ages): return [np.corrcoef(values[:-a].ravel(), values[a:].ravel())[0, 1] for a in ages]
def simulate(correlation_time, hours=24 * 60, customers=300):                     # hourly values that wander around their average
    f = np.exp(-1 / correlation_time); x = np.empty((hours, customers)); x[0] = lab.normal(0, 1, customers)
    for t in range(1, hours): x[t] = f * x[t - 1] + lab.normal(0, np.sqrt(1 - f * f), customers)
    return x
plans = {"stream": (0, 1), "hourly": (1, 2), "nightly": (2, 26)}                  # youngest and oldest age in hours
yearly_cost = {"stream": 30_000, "hourly": 6_000, "nightly": 500}; value_of_perfect = 100_000      # assumed amounts
for name, T in (("current interest", 6), ("favourite category", 24 * 60)):
    x = simulate(T); best = None
    for plan, (young, old) in plans.items():
        rho = ages_and_similarity(x, range(max(young, 1), old + 1)); kept = np.mean(np.square(rho))      # share of the variance still explained
        gain = value_of_perfect * kept - yearly_cost[plan]; best = max(best or (gain, plan), (gain, plan))
        print(f"{name:19s} {plan:8s} correlation with the present {np.mean(rho):.2f}, value kept {kept:.0%}, value minus cost {gain:8,.0f}")
    print(f"{name:19s} -> choose {best[1]}")
```

| Feature | Stream | Hourly | Nightly |
|---|---|---|---|
| Interest of the moment (6 hours) | 72 % of the value kept | 62 % | 7 % |
| Favourite category (60 days) | 100 % | 100 % | 98 % |

(The data are hourly, so “stream” here means up to an hour old. A real stream would keep more.) For the interest of the moment, the hourly job wins after its cost is subtracted. The nightly job almost destroys this feature. For the favourite category, it is the other way round: the nightly job keeps 98 percent of the value and costs almost nothing. Few answers in an interview are as convincing as this one: “I would measure the correlation with one hour and one day of delay, and then choose the cheapest plan that keeps most of the value.”

One caution remains. A feature with much random noise, such as the number of views in the last minute, has a low correlation even after one minute, because the noise changes and not the interest. In this case a longer window helps more than a faster calculation. The final word therefore belongs to a test with the model: delay the values artificially in both training and test, and look at how much the predictions suffer.

## Numerical features

### Making numbers comfortable for a model

A price is already a number, so why not simply use it? Most products of our shop cost between 5 and 100 euros, and a few cost 20,000. A neural network multiplies each input by a weight and adds the results. If the weight is suitable for prices around 50, a price of 20,000 produces a term 400 times as large, which drowns everything else. If the weight is made small enough for the expensive products, the difference between 20 and 60 euros disappears.

The logarithm repairs this. It turns equal *ratios* into equal *distances*, and for prices ratios are what matters: the step from 10 to 20 euros feels as large as that from 1,000 to 2,000. One usually takes $\ln(1+x)$, so that the value 0 is allowed. Then 5 becomes 1.8, 100 becomes 4.6 and 20,000 becomes 9.9. A second way sorts the products by price and cuts them into **bins** with equally many products each, for example ten. The model then sees only the number of the bin. This is very robust, but two products in the same bin can no longer be told apart.

After this step, one subtracts the mean and divides by the standard deviation, so that all features have a similar size and the training runs smoothly (Chapter 3). Here lies a small trap. The mean and the standard deviation must be calculated *once*, from the training data, and stored together with the model. Suppose that the service calculated them from today's data instead. In a week with many discounts the mean price falls, and an unchanged price of 50 euros suddenly gets a higher transformed value. The product has not changed, and yet the model sees a different one.

Decision trees need none of this. A tree asks questions such as “is the price above 40?”. If all prices are replaced by their logarithms, the question becomes “is $\ln(1+x)$ above 3.71?” and separates exactly the same products. Any transformation that keeps the order leaves a tree unchanged.

### Hours and other circles

The hour is a number from 0 to 23. For a model, 23 and 1 are far apart, because they differ by 22. In reality, only two hours lie between 23 o'clock and 1 o'clock. The number line is the wrong picture for hours. A clock is a circle, so let us put the hours on a circle.

The hour $h$ gets the angle $\varphi=2\pi h/24$, so that 24 hours make one full turn. The point on the circle with this angle has the coordinates $\cos\varphi$ and $\sin\varphi$, and these two numbers become our features. For 23 o'clock they are $(0.97,-0.26)$ and for 1 o'clock $(0.97,0.26)$. The distance between the two points is 0.52. For 12 and 1 o'clock it is 1.98, almost the full width of the circle. Now hours that are close in reality have points that are close for the model.

Why two features and not only one? The cosine alone cannot distinguish 6 o'clock in the morning from 6 in the evening, because both lie at height zero. The sine tells them apart. The same trick works for weekdays with $2\pi d/7$ and for months. A tree does not need it, although it then has to spend one more cut to join the late evening with the early morning.

### Counting over time

How often has Anna looked at shoes? The answer depends on the time that we consider. The number for the last hour shows what she wants now, and the number for the last 90 days shows what she likes in general. Neither replaces the other. If Anna has 6 views in the last hour and 9 in the last 90 days, the two numbers together say something that neither says alone: “this is new”. So a model normally gets the same count for several windows.

The calculation of such counts looks trivial and is a favourite topic in interviews, because it must work for millions of customers with little memory and in constant time per event. There are three techniques, and each solves a different problem.

**A counter that forgets.** A window has a hard edge. A click counts fully for 60 minutes and then, from one second to the next, not at all. A softer way lets each click lose its value slowly. With a rate $\lambda$, a click that is $s$ hours old counts $e^{-\lambda s}$. Its value has fallen to one half when $e^{-\lambda s}=\frac12$, that is, after $s=\ln2/\lambda$ hours, the **half-life**. The counter at time $t$ is the sum over all clicks $i$ with their times $t_i$:

```math
c(t)=\sum_i e^{-\lambda(t-t_i)} .
```

It seems that we must keep all the times $t_i$. We need not. Look at how the sum changes between two moments $t'$ and $t$ when no new click arrives. Each term $e^{-\lambda(t-t_i)}$ equals $e^{-\lambda(t-t')}\cdot e^{-\lambda(t'-t_i)}$, so every term is multiplied by the *same* factor $e^{-\lambda(t-t')}$. This factor can be taken out of the sum, and $c(t)=e^{-\lambda(t-t')}\thinspace c(t')$. A new click has age 0 and adds 1. So when a click arrives,

```math
c\leftarrow c\thinspace e^{-\lambda(t-t_{\text{last}})}+1,
```

and it is enough to store two numbers, the last value of the counter and the time at which it was calculated.

An example with a half-life of two hours: the counter has the value 5 at 10:00, and at 11:00 a new click comes. One hour is half of a half-life, so the old value is multiplied by $2^{-1/2}=0.71$. The new value is $5\cdot0.71+1=4.54$. If nothing more happens until 13:00, one full half-life passes, and the counter shows 2.27. In the reading direction one must apply the factor too. A frequent mistake returns the stored 4.54 at 13:00, because no event has updated it.

**Exact windows.** Some rules need a hard window, for example “at most five payments in 60 minutes”. For a sum, we keep the events of the window in a queue. A new event is added at the end and its value is added to the sum. Events that have become too old are taken from the front, and their value is subtracted. This works because an addition can be undone.

The *largest* payment of the last hour is harder, because taking the maximum cannot be undone. When the largest payment leaves the window, which one is the largest now? Searching through the whole window again would be slow. The idea is to keep only those values that still have a chance. When a new value arrives, look at the earlier values that are smaller. They will leave the window *before* the new one, and as long as they are inside, the new one is inside too and is larger. So they can never be the maximum again, and we delete them. What remains is a list that falls from left to right, and its first entry is the maximum. In textbooks this list is called a **monotone queue**.

Follow it for a window of three values and the stream 5, 3, 4, 1. After the first two values, the list is $(5,3)$. The 3 stays, because it could become the maximum when the 5 has gone. Then the 4 arrives and deletes the 3, so we have $(5,4)$, with the maximum 5. Then the 1 arrives. The window now covers 3, 4 and 1, so the 5 has become too old and leaves at the front. The list is $(4,1)$ and the maximum is 4.

How much work is this? A single new value may delete many old ones. But each value enters the list once and is deleted at most once, so for $n$ events there are at most $2n$ operations in total. The average work per event is constant, no matter how long the window is.

```python
from collections import deque
# Sliding-window aggregates over the last W events. A sum is invertible (subtract what leaves); a maximum
# is not, and a monotone deque keeps it in amortized O(1) per event instead of O(W).
sw_rng = np.random.default_rng(7304)
vals = sw_rng.exponential(1.0, 100_000); W = 1000
dq, out_max, s, out_sum, ops = deque(), [], 0.0, [], 0
for i, v in enumerate(vals):
    while dq and vals[dq[-1]] <= v: dq.pop(); ops += 1      # drop values that can never be the maximum
    dq.append(i)
    if dq[0] <= i - W: dq.popleft()
    s += v - (vals[i - W] if i >= W else 0.0)
    out_max.append(vals[dq[0]]); out_sum.append(s)
ref_max = [vals[max(0, i - W + 1):i + 1].max() for i in range(0, len(vals), 997)]
ref_sum = [vals[max(0, i - W + 1):i + 1].sum() for i in range(0, len(vals), 997)]
print(f"window max matches recomputation: {np.allclose(out_max[::997], ref_max)}; window sum matches: "
      f"{np.allclose(out_sum[::997], ref_sum)}; deque pops per event {ops / len(vals):.3f} (recomputation: {W} reads per event)")
```

**Long windows with much traffic.** A large customer of ours, a company, produces 50,000 events per month. Its number of payments in the last seven days would need more than ten thousand events for each question, and the question may come several times per second. So one prepares partial sums, called **tiles**: one for each finished hour and one for each finished day. A question for the last seven days is then answered by the few full days in the middle, by full hours at both ends, and by single events only for the two remaining pieces of less than an hour. In a program that follows in the section “Codes with a meaning”, 93 values are read instead of 11,648, and the result is exactly the same.

Many systems simplify further and round the *beginning* of the window down to a full hour. Then the left edge needs no single events, and none of them must be kept. In our example this changes the count from 11,648 to 11,693, or by 0.4 percent. Such a small difference is harmless, as long as the training rounds in the same way. If it does not, we have created a difference between training and service with our own hands.

**When is an hour finished?** Events come late. If we close the tile for 11 to 12 o'clock at 12:00:00, we lose each click that is still on its way. If we wait for ever, there is never a final value. A stream program therefore carries a **watermark**, a statement such as “I believe that all events up to 11:55 have arrived”. Usually it is the newest event time seen so far minus a fixed reserve. When the watermark passes 12:00, the hour is declared finished.

The reserve is a choice between speed and completeness, and one should make it with measured delays. Suppose that 98 percent of the events arrive within one minute and 99.5 percent within ten. A reserve of ten minutes then buys 1.5 percent more events for nine minutes of additional delay. For a report that is read the next morning, one takes the ten minutes or even a day. For a value in the service, one normally does not wait at all: the open tile is shown at once and corrected when late events arrive. What arrives even after the reserve is counted separately, so that one sees it if this number grows.

### The task “events in the last hour”, written as a program

“Write a counter for the events of each customer in the last 60 minutes, for 100,000 events per second” is a common interview task. *(Listed as an interview topic.)* Let us think it through before writing.

Storing all events of the last hour would need $10^5\cdot3600=3.6\cdot10^8$ entries. If an answer that is exact to the minute is enough, 60 small numbers for each active customer will do, one for each minute. We arrange them in a **ring**: minute $m$ is stored at place $m\bmod60$. Minute 0 and minute 60 share a place, which is fine, because they never lie in the same window. The ring must only be cleaned: when time moves on from minute 58 to minute 61, the places of the minutes 59, 60 and 61 still contain numbers from an hour ago and must be set to zero.

Three details separate a good solution from a quick one. A late event belongs to the minute in which it *happened*, so we add it to an older place, provided that this minute is still in the window. An event that is sent twice carries the same number, so we remember the numbers of the last ten minutes and ignore repetitions. And reading must also clean the ring, because otherwise a customer who does nothing for two hours keeps their old count for ever.

```python
import random

class LastHour:
    """Events per customer in the last 60 minutes: one ring of 60 minute counters for each active customer."""
    def __init__(self, minutes=60, remember=600):
        self.M, self.remember, self.rings, self.numbers = minutes, remember, {}, {}
    def _advance(self, customer, minute):
        ring, last = self.rings.setdefault(customer, ([0] * self.M, minute))
        for m in range(max(last + 1, minute - self.M + 1), minute + 1): ring[m % self.M] = 0      # empty the places of the skipped minutes
        self.rings[customer] = (ring, max(last, minute))
        return ring, max(last, minute)
    def add(self, customer, number, happened, now):              # times in seconds
        while self.numbers and next(iter(self.numbers.values())) < now - self.remember:
            del self.numbers[next(iter(self.numbers))]           # forget old event numbers (a dictionary keeps the order of insertion)
        if number in self.numbers: return "repeated"
        self.numbers[number] = now
        ring, newest = self._advance(customer, now // 60)
        minute = happened // 60
        if not newest - self.M < minute <= newest: return "too late"
        ring[minute % self.M] += 1
        return "counted"
    def count(self, customer, now):
        if customer not in self.rings: return 0
        return sum(self._advance(customer, now // 60)[0])

c = LastHour()
assert c.add("anna", "a", 0, 0) == "counted" and c.add("anna", "a", 0, 5) == "repeated"
assert c.count("anna", 59 * 60 + 59) == 1 and c.count("anna", 60 * 60) == 0          # minute 0 leaves the ring at minute 60
assert c.add("anna", "b", 3700, 7300) == "too late" and c.add("anna", "d", 3720, 7300) == "counted"      # minutes 61 and 62 seen at minute 121
random.seed(7); c, log, now = LastHour(), [], 0
for k in range(20_000):                                          # compare with a slow count over a list of all events
    now += random.choice((0, 1, 5, 20, 400)) if random.random() < .5 else 0
    who, happened = random.choice("xyz"), max(0, now - random.choice((0, 0, 0, 30, 3000, 5000)))
    if c.add(who, k, happened, now) == "counted": log.append((who, happened // 60))
    if k % 50 == 0: assert c.count(who, now) == sum(w == who and now // 60 - 60 < m for w, m in log)
print("20,000 random events: the ring agrees with the slow count")
```

The last lines are worth copying. They produce 20,000 random events, some of them late, and compare the quick ring with a slow count over a plain list. If the two always agree, whole classes of mistakes at the edges are excluded. Proposing such a comparison in an interview takes one sentence and shows experience. What is still missing for a real system? Customers without events for an hour must be deleted, or the memory grows for ever. And with 100,000 events per second one divides the customers over several machines, by a hash of the customer number, so that all events of one customer reach the same machine.

Stripe described in 2024 how it calculates tiles in a stream, so that 99 percent of the features are at most 150 milliseconds old. A model for fraud in bank transfers uses more than 200 of them.

### Rates from few observations

One product was shown twice and clicked once. Another was shown 100,000 times and clicked 5,000 times. Their click rates are 50 and 5 percent. If we sorted the products by these rates, the first would win, and nobody would believe the result. One click in two views says almost nothing.

What do we know about the first product before looking at its two views? We know that it is a product of our shop, and that typical products of our shop are clicked in about 5 percent of the views. So we begin with this knowledge and let the observations change it. We pretend that each product has already been shown 40 times with 2 clicks before its real history begins. The first product then has $(1+2)/(2+40)=7.1$ percent, a little better than typical. The second has $(5000+2)/(100000+40)=5.0$ percent, because 40 invented views are nothing against 100,000 real ones. This is called **smoothing**.

The invented observations look like a trick, but there is a theory behind them, and an interviewer may ask for it. Let $p$ be the true click rate of a product. Before we see any data, we describe our knowledge about $p$ by a Beta distribution. Its density is proportional to $p^{\alpha-1}(1-p)^{\beta-1}$, a flexible hill between 0 and 1 with the mean $\alpha/(\alpha+\beta)$ (Chapter 1). Now we observe $k$ clicks in $n$ views. If the rate is $p$, a certain sequence with $k$ clicks and $n-k$ other views has the probability $p^k(1-p)^{n-k}$. Bayes' rule says: multiply the prior density by the probability of the observation. When powers of the same number are multiplied, the exponents are added:

```math
p^{\alpha-1}(1-p)^{\beta-1}\cdot p^{k}(1-p)^{n-k}=p^{(\alpha+k)-1}\thinspace(1-p)^{(\beta+n-k)-1}.
```

This is again a Beta distribution, with $\alpha+k$ in the place of $\alpha$ and $\beta+n-k$ in the place of $\beta$. Its mean is the first number divided by the sum of both:

```math
\hat p=\frac{\alpha+k}{(\alpha+k)+(\beta+n-k)}=\frac{k+\alpha}{n+\alpha+\beta}.
```

So $\alpha$ plays the part of the invented clicks and $\alpha+\beta$ that of the invented views. In our example, $\alpha=2$ and $\beta=38$.

The formula can be read in a second way. Let $n_0=\alpha+\beta$ be the number of invented views and $p_0=\alpha/n_0$ the typical rate. Then

```math
\hat p=\frac{n}{n+n_0}\cdot\frac kn+\frac{n_0}{n+n_0}\cdot p_0 ,
```

which you can check by cancelling $n$ and $n_0$. The smoothed rate is a mixture of the product's own rate and the typical rate. The own rate gets the weight $n/(n+n_0)$. With $n=n_0=40$ views, both count equally. So $n_0$ is the number of views from which on a product's own history is trusted more than the average.

How large should $n_0$ be? If the true rates of the products hardly differ, the average is a good guess and $n_0$ should be large. If they differ strongly, $n_0$ should be small. This can be calculated. The rates that we observe scatter for two reasons: the true rates differ, and chance adds noise, which for one product has the variance $p(1-p)/n$. Subtract the average noise from the observed scatter, and the scatter of the true rates remains. A Beta distribution with mean $m$ and variance $v$ has $\alpha+\beta=m(1-m)/v-1$, and this gives $n_0$. The method is called **empirical Bayes**, because the prior itself is estimated from the data.

The next program invents 20,000 products with rates from a Beta distribution with $\alpha=2$ and $\beta=60$. It estimates the prior from the clicks alone, and then selects the best 200 products once by the raw rate and once by the smoothed one.

```python
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(5)

# 1. Smoothed CTR: items have true CTRs from Beta(2, 60); impressions are heavy-tailed.
n_items = 20_000
true_ctr = rng.beta(2, 60, n_items)
impressions = np.maximum(1, rng.lognormal(3, 1.5, n_items).astype(int))
clicks = rng.binomial(impressions, true_ctr)
raw = clicks / impressions
# Empirical Bayes by the method of moments: Var(raw) = Var(r) + E[r(1-r)/n].
m = raw.mean()
var_r = max(raw.var() - np.mean(m * (1 - m) / impressions), 1e-8)
strength = m * (1 - m) / var_r - 1                       # alpha + beta
alpha, beta = m * strength, (1 - m) * strength
smoothed = (clicks + alpha) / (impressions + alpha + beta)
print(f"fitted prior alpha={alpha:.2f}, beta={beta:.1f} (true 2, 60)")
top = 200
for name, score in [("raw CTR", raw), ("smoothed CTR", smoothed)]:
    chosen = np.argsort(-score)[:top]
    print(f"{name:13s}: mean true CTR of top {top} = {true_ctr[chosen].mean():.4f}, "
          f"median impressions {np.median(impressions[chosen]):.0f}")
print("oracle       : mean true CTR of top 200 =", round(np.sort(true_ctr)[-top:].mean(), 4))
```

By the raw rate, the selected products have a true rate of 5.0 percent. Their middle value is 3 views: we have selected the lucky ones. By the smoothed rate, the selected products have 8.7 percent. Somebody who knew all true rates would reach 11.9. The program estimates $\alpha=1.34$ and $\beta=40.4$ instead of the true 2 and 60, so the invented views are not estimated very precisely. The selection works nevertheless, because the exact number of invented views matters little as long as it is of the right size. Give the model the number of views $n$ as a second feature, so that it knows how much a rate is worth. And a finer version uses the average of the *category* as $p_0$ instead of the average of the whole shop, because a new pair of shoes resembles other shoes more than it resembles books.

The same program continues with a check of the forgetting counter from above. It feeds 300 events into the counter with its two stored numbers and compares the result with the full sum over all events. Both give 33.828122.

```python
# 2. Exponentially decayed counter: incremental update equals the exact sum.
half_life = 24.0                                         # hours
lam = np.log(2) / half_life
events = np.sort(rng.uniform(0, 240, 300))
c, t_last = 0.0, 0.0
for t in events:
    c = c * np.exp(-lam * (t - t_last)) + 1.0
    t_last = t
t_query = 250.0
incremental = c * np.exp(-lam * (t_query - t_last))
exact = np.exp(-lam * (t_query - events)).sum()
print(f"decayed count at t={t_query}: incremental {incremental:.6f}, exact {exact:.6f}")
assert abs(incremental - exact) < 1e-9
```

## Categorical features, embeddings, and hashing

### From a name to a vector

“Red”, “blue” and “green” are not numbers, and it would be a mistake to call them 1, 2 and 3, because then the model would believe that blue lies between red and green. With only a few values, one gives each its own column. Red becomes $(1,0,0)$, blue $(0,1,0)$ and green $(0,0,1)$. This is called **one-hot**, because exactly one place is “switched on”.

With 100 million customers, each customer would be a vector with 100 million places, of which one is 1. The first layer of a network multiplies this vector by a matrix with one row for each customer. A tiny example with three customers and two columns shows what comes out:

```math
\begin{pmatrix}0&1&0\end{pmatrix}\begin{pmatrix}0.3&0.8\\-0.5&0.2\\0.9&0.1\end{pmatrix}=\begin{pmatrix}-0.5&0.2\end{pmatrix}.
```

The multiplication simply copies the second row. So one skips the multiplication and reads the row directly. This matrix is called an **embedding table**, and each row is a short list of learned numbers, for example 64, that describes one customer. At the beginning the rows are random. During the training, each example changes the rows that it has used, in the direction that would have made its prediction better. Customers who behave alike receive similar changes, and so their rows become similar, although nobody has told the model who resembles whom.

The size is easily calculated: $10^8$ rows with 64 numbers of 4 bytes are 25.6 GB. This is large for one accelerator. On the other hand, each example touches only one row of the table, so a step of the training changes few rows, and the table can be divided over many machines (Chapter 54).

**Who deserves a row?** A row that has been used five times has hardly moved from its random start. It is noise that the model may even trust. For such rare values, one uses a common row “rare” or, better, properties such as category and price. A row for a *popular* product, on the other hand, is valuable, because it can learn what no property says, for example that this shoe is simply loved. But it says nothing about a new product.

**How long should a row be?** A longer row can describe more, but each number has to be learned from data, and a product with five clicks cannot determine 64 numbers. In practice one tries 16, 32, 64 and 128, looks at the quality on later data, and takes the smallest that is almost as good. The memory grows in proportion to the length. Popular products can get longer rows than rare ones.

**A sign of trouble.** Sometimes the rows have 128 numbers and nevertheless all lie almost in the same few directions. The rest of the numbers is then wasted, and the products can hardly be told apart. One can detect this with the singular values of the table (Chapter 1), whose squares say how much of the table lies in each direction. If ten of 128 directions contain 99 percent of the sum of squares, either a much shorter row would do, or the training has a fault. One speaks of a **collapse** of the dimensions.

### Sharing rows

New products arrive every minute, but a table has a fixed number of rows. The **hashing trick** calculates the row number from the name with a fixed function whose results look random, for example the remainder of a large scrambled number. No list of names is needed, and a new name immediately has a row. The price is that some names share one.

How many? Let there be $n$ names and $m$ rows, and take one particular name. Another name falls into the same row with probability $1/m$ and misses it with probability $1-1/m$. All $n-1$ others miss it with probability $(1-1/m)^{n-1}$. For small $x$ we have $1-x\approx e^{-x}$, so this is approximately $e^{-(n-1)/m}\approx e^{-n/m}$. The share of names that have at least one neighbour is therefore

```math
1-e^{-n/m}.
```

With as many rows as names, this is $1-e^{-1}=63$ percent, which surprises most people. Even with ten times as many rows as names, it is still $1-e^{-0.1}=9.5$ percent.

What does sharing cost? The row is trained by all its names together. If a product with 1,000 clicks shares a row with one that has 10, the row describes almost only the first. The large product loses nothing, and the small one gets a wrong description, which matters little for the business. The bad case is two *large* products in one row, because then both are described by a mixture that fits neither. The usual remedy follows directly: the frequent names get their own rows, and only the rest is hashed.

Another remedy uses two tables with two different hash functions and adds the two rows. Two products that share a row in the first table almost never share one in the second as well, so their sums differ. A related trick simply divides the number of the product. Product 123,456 is split by 10,000 into the quotient 12 and the rest 3,456. The quotient selects a row in the first table and the rest a row in the second. With two tables of 10,000 rows each, there are $10^4\cdot10^4=10^8$ different pairs, so 100 million products get different descriptions with only 20,000 stored rows. This is known as the **quotient–remainder trick**. The descriptions are different, but not independent: products with the same quotient have half of their description in common, whether they are similar or not.

### Codes with a meaning

This brings us to a better idea. A random hash puts a red running shoe and a frying pan into the same row. If products have to share, could we not arrange that *similar* products share? This has become common since 2023 under the name **semantic IDs**.

First a model for pictures and texts gives each product a content vector, so that similar products have near vectors. Then each vector is described by a few codes, as in the residual quantization of Chapter 82. The first code names the nearest of, say, 2,048 typical vectors. The difference between the product and this typical vector is described by a second code, what then remains by a third, and so on. The codes go from coarse to fine, like country, city and street in an address. A running shoe may get $(5,17,3)$, where 5 stands for something like “shoes”, 17 for “running” and 3 for “light red ones”. The words are ours, and the machine knows only numbers.

Now each *beginning* of the code gets a row: one for $(5)$, one for $(5,17)$ and one for $(5,17,3)$. The three rows are added to describe the product. A new red running shoe has no history, but the rows of $(5)$ and $(5,17)$ have been trained by thousands of other shoes. So it starts with a sensible description on its first day. Why do we use beginnings and not the single codes? Because the second code has a meaning only together with the first. The 17 may mean “running” among shoes and “non-stick” among pans.

The following program contains four small experiments of this chapter. The first one shows the effect of meaningful codes with invented data. The task is to guess the click rate of products that have never been shown, from the products that share a row with them.

```python
# Laboratory: codes with a meaning, windows built from tiles, missing features, and importance that misleads.
import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
lab = np.random.default_rng(7373)

# 1. 20,000 items; similar content means similar click rates. Predict the rate of NEW items that share a bucket with old ones.
n, topics = 20_000, 60
center = lab.normal(0, 1, (topics, 8)); topic = lab.integers(0, topics, n); X = center[topic] * 2 + lab.normal(0, .6, (n, 8))
rate = 1 / (1 + np.exp(-(-3 + 1.0 * lab.normal(0, 1, topics)[topic] + X[:, 0] * .3 + lab.normal(0, .3, n))))
views = np.minimum(lab.zipf(1.5, n) * 20, 20_000); clicks = lab.binomial(views, rate); new = lab.random(n) < 0.2; old = ~new
def by_bucket(b, m):                                            # rate of the old items in the same bucket, pulled to the average
    c, v = np.bincount(b[old], clicks[old], m), np.bincount(b[old], views[old], m); p0 = clicks[old].sum() / views[old].sum()
    return ((c + 200 * p0) / (v + 200))[b]
k1 = KMeans(32, n_init=2, random_state=0).fit(X); r1 = X - k1.cluster_centers_[k1.labels_]
k2 = KMeans(32, n_init=2, random_state=0).fit(r1); code = k1.labels_ * 32 + k2.labels_
err = lambda p, s: np.sqrt(np.mean((np.log(p[s] / (1 - p[s])) - np.log(rate[s] / (1 - rate[s]))) ** 2))
for name, p in (("one average for all", np.full(n, clicks[old].sum() / views[old].sum())), ("random hash, 1,024 buckets", by_bucket(lab.integers(0, 1024, n), 1024)),
                ("first code (32)", by_bucket(k1.labels_, 32)), ("both codes (1,024)", by_bucket(code, 1024))):
    print(f"{name:28s} error of the log-odds for new items {err(p, new):.3f}")

# 2. Events of one customer in the last 7 days. Exact reading against tiles of one hour and one day.
now = 30 * 86400; ev = np.sort(lab.uniform(0, now, 50_000)); start = now - 5000 - 7 * 86400; t = now - 5000      # a request at an odd time
exact = np.sum((ev > start) & (ev <= t)); day, hour = 86400, 3600
def tiles(a, b):                                                # cover (a, b] by whole days, whole hours, and single events at the edges
    reads, total, x = 0, 0, a
    while x < b:
        size = next((s for s in (day, hour) if x % s == 0 and x + s <= b), None)
        nxt = x + size if size else min(b, (x // hour + 1) * hour); c = np.sum((ev > x) & (ev <= nxt)); total += c; reads += 1 if size else c; x = nxt
    return total, reads
total, reads = tiles(start, t); saw = np.sum((ev > start // hour * hour) & (ev <= t))
print(f"7-day count: exact {exact} from {exact} events; tiles {total} from {reads} reads; start rounded to the hour {saw} ({(saw - exact) / exact:+.2%})")

# 3. The best feature is missing for 30% of the requests. Train with and without seeing this.
def data(m): F = lab.normal(0, 1, (m, 4)); F[:, 1] = .7 * F[:, 0] + .7 * F[:, 1]; return F, lab.random(m) < 1 / (1 + np.exp(-(-1.5 + 1.2 * F[:, 0] + .6 * F[:, 1] + .4 * F[:, 2])))
A, ya = data(60_000); B, yb = data(60_000); gone = lab.random(len(B)) < .3; B0 = B.copy(); B0[gone, 0] = 0
def with_flag(F, miss): G = F.copy(); G[miss, 0] = 0; return np.c_[G, miss, G * miss[:, None]]
plain = LogisticRegression().fit(A, ya); drop = lab.random(len(A)) < .3; flag = LogisticRegression(max_iter=500).fit(with_flag(A, drop), ya)
s = lambda p: f"log loss {log_loss(yb, p):.4f}, AUC {roc_auc_score(yb, p):.4f}"
print("nothing missing:             ", s(plain.predict_proba(B)[:, 1])); print("30% replaced by 0:           ", s(plain.predict_proba(B0)[:, 1])); print("trained with flag and gaps:  ", s(flag.predict_proba(with_flag(B, gone))[:, 1]))

# 4. Two copies of the same information. Shuffling one of them against leaving it out.
z = lab.normal(0, 1, 40_000); F = np.c_[z + lab.normal(0, .1, 40_000), z + lab.normal(0, .1, 40_000), lab.normal(0, 1, 40_000)]; y = lab.random(40_000) < 1 / (1 + np.exp(-(1.5 * z + .5 * F[:, 2])))
tr, te = slice(0, 20_000), slice(20_000, None); m = LogisticRegression().fit(F[tr], y[tr]); base = roc_auc_score(y[te], m.predict_proba(F[te])[:, 1])
for j, name in enumerate(("copy 1", "copy 2", "other")):
    P = F[te].copy(); P[:, j] = lab.permutation(P[:, j]); keep = [i for i in range(3) if i != j]; m2 = LogisticRegression().fit(F[tr][:, keep], y[tr])
    print(f"{name}: AUC falls by {base - roc_auc_score(y[te], m.predict_proba(P)[:, 1]):.3f} when shuffled, by {base - roc_auc_score(y[te], m2.predict_proba(F[te][:, keep])[:, 1]):.3f} when left out")
```

| Products share a row by | Error for new products |
|---|---|
| All together, one average | 1.36 |
| Random hash with 1,024 rows | 1.44 |
| First code, 32 rows | 0.96 |
| Both codes, 1,024 rows | 0.54 |

(The error is measured in log-odds, so that a mistake from 1 to 2 percent counts about as much as one from 10 to 18.) With the same number of rows, the meaningful codes have little more than a third of the error of the random hash. The random hash is even worse than one average for all, because each row has learned the chance results of a few unrelated products.

Meta described the use for advertisements in 2025, and its numbers show why the topic matters. The most popular 0.1 percent of the advertisements get a quarter of all views, while the least popular 94 percent together get another quarter. After six days, half of all advertisements have been replaced by new ones. A row that is chosen by a random hash therefore constantly changes its meaning, because its inhabitants change. With meaningful codes, the prediction error for new advertisements fell by 0.41 percent compared with random hashing, and by 0.05 percent for all advertisements. Online, the main measure rose by 0.15 percent. Such percentages look tiny and are large for a system of this size. In addition, two versions of the same model differed less from each other.

Snapchat reported similar work in 2026, together with two difficulties that you should know. The first is **codebook collapse**: during the training of the codes, most of the 2,048 typical vectors are never the nearest one, so they never receive a correction and stay unused forever. Many products then get the same code. One remedy lets the correction reach *all* typical vectors in proportion to their similarity, and not only the winner. The second concerns the measure of success. One might think that each product should have a code of its own. In a public test, codes with 65 percent uniqueness gave a recall of 5.8 and with 71 percent 6.0, but going up to 93 percent brought only 6.1. So sharing is not a fault to be removed, because it is the purpose of the method. Uniqueness only shows whether something is badly wrong.

The method has a condition. If similar content does not go together with similar clicks, sharing by content does not help. A study on music found an advantage over random numbers, but none when other facts about the songs were given too.

### Combinations

“Umbrella” is interesting and “rain” is interesting, but both together are much more than the sum of the two. A linear model gives each value its weight and adds them, so it cannot express this, unless we give it a separate feature “umbrella *and* rain”, called a **cross**. The Wide & Deep model (2016) works with such crosses. They learn single facts by heart, while a neural network beside them generalizes.

A cross has a weakness: a pair that never occurred in the training has no weight. With 200 customers and 300 products there are 60,000 pairs, and we may have seen a tenth of them. What should we predict for the others? **Factorization machines** give an answer. Instead of one weight for each *pair*, each *name* gets a vector, and the weight of a pair is the inner product of the two vectors. Let “umbrella” be $(1,0)$, “rain” $(2,0)$ and “city” $(0,1)$. Then umbrella and rain get $1\cdot2+0\cdot0=2$, while both pairs with “city” get 0. If “umbrella” has been seen with “snow” and “rain” with “coat”, their vectors have been trained by these examples, and the weight of the new pair “umbrella and rain” follows from them.

With many values in one example, one would have to add up all pairs. This is not necessary. Multiply out the square of the sum of three vectors:

```math
\Vert v_1+v_2+v_3\Vert^2=\Vert v_1\Vert^2+\Vert v_2\Vert^2+\Vert v_3\Vert^2+2\thinspace(v_1\cdot v_2+v_1\cdot v_3+v_2\cdot v_3).
```

The last bracket is what we want. Solve for it, and write it for any number of vectors:

```math
\sum_{i< j}v_i\cdot v_j=\frac12\Big(\Big\Vert\sum_iv_i\Big\Vert^2-\sum_i\Vert v_i\Vert^2\Big).
```

In our example, the sum is $(3,1)$ with the squared length 10. The single squared lengths are 1, 4 and 1. Half of $10-6$ is 2, as before. The effort now grows with the number of values and no longer with the number of pairs.

The next program shows the difference. The truth is that three hidden properties of the customers and of the products decide about the taste. One pair in ten is observed, with some noise. The program trains embedding tables from scratch, so you can see the whole mechanism in a few lines: the prediction, the error, and the correction that reaches only the rows of the names that were observed.

```python
import numpy as np
lab = np.random.default_rng(7311)
# 200 customers and 300 products. The taste of a customer and the kind of a product decide; one pair in ten was observed.
P0, Q0 = lab.normal(0, 1, (200, 3)), lab.normal(0, 1, (300, 3)); truth = P0 @ Q0.T
seen = lab.random(truth.shape) < .10; i, j = np.nonzero(seen); y = truth[i, j] + lab.normal(0, .3, len(i))
def train(use_vectors, d=3, steps=1500, rate=.02, pull=.02):
    b, c, m = np.zeros(200), np.zeros(300), y.mean()                             # one number per customer and per product, and the average
    P, Q = lab.normal(0, .1, (200, d)) * use_vectors, lab.normal(0, .1, (300, d)) * use_vectors
    for _ in range(steps):
        e = m + b[i] + c[j] + (P[i] * Q[j]).sum(1) - y                           # prediction minus observation
        b -= rate * (np.bincount(i, e, 200) + pull * b); c -= rate * (np.bincount(j, e, 300) + pull * c)
        if use_vectors:
            dP, dQ = np.zeros_like(P), np.zeros_like(Q)
            np.add.at(dP, i, e[:, None] * Q[j]); np.add.at(dQ, j, e[:, None] * P[i])      # only the rows of observed names receive anything
            P -= rate * (dP + pull * P); Q -= rate * (dQ + pull * Q)
    return m + b[:, None] + c[None] + P @ Q.T
error = lambda S, where: np.sqrt(np.mean((S - truth)[where] ** 2))
cross = np.full(truth.shape, y.mean()); cross[i, j] = y                           # one weight per observed pair, the average for all others
for name, S in (("one weight per pair", cross), ("one number per name", train(False)), ("one vector per name", train(True))):
    print(f"{name:20s} error on observed pairs {error(S, seen):.2f}, on pairs never observed {error(S, ~seen):.2f}")
```

| Model | Error on observed pairs | Error on pairs never observed |
|---|---|---|
| One weight per pair | 0.30 | 1.60 |
| One number per customer and per product | 1.56 | 1.68 |
| One vector per customer and per product | 0.17 | 0.22 |

The first model has learned the observed pairs by heart, including their noise of 0.30, and knows nothing about the others. The vectors predict pairs that were never observed almost as well as the others. They are even better than the observation itself on observed pairs, because each vector combines the evidence of many pairs and averages the noise away. The result is so clear because the invented truth has exactly the form that the model assumes. Real tastes do not, and the gain is smaller.

Newer networks form such products over several layers (Chapter 54). Trees find combinations by asking two questions one after the other. So the right choice of features depends on the model: a linear model needs prepared crosses, a network needs vectors, and a tree needs neither, but has difficulties with names that have millions of values.

## Target encoding and its leakage trap

### A feature that contains the answer

There are a million shops, and we want to recognize fraudulent payments. A natural feature is the answer to the question: “Which share of the payments at this shop was fraud?” The name of the shop, which is only a label, is replaced by the average result for this label. This is called **target encoding**. It turns a column with a million different names into a single meaningful number. It is also the most frequent way in which people deceive themselves, and the reason is worth understanding completely.

Take a shop with a single payment in the training data, and let this payment be fraud. The share of the shop is 100 percent. The model sees the input “100 percent” and learns to answer “fraud”. It is right, but only because the feature *is* the answer, written in another column. In use, a new payment comes from a new shop, and there is nothing to copy.

The first repair that comes to mind is to leave out the payment itself. For each payment, we calculate the share of fraud among the *other* payments of the shop. This is called leave-one-out, and it looks clean. It is not. Suppose that a shop has 10 payments, 3 of them fraud. For one of the fraudulent payments, 2 of the other 9 are fraud, so the feature is $2/9=22$ percent. For one of the honest payments, 3 of the other 9 are fraud, so the feature is $3/9=33$ percent. Look at these two numbers. Within this shop, the *lower* value means fraud, with certainty. A tree that knows the shop, or just its number of payments, finds this at once and is perfect in the training. The answer has been subtracted from the feature, and a difference reveals what was subtracted just as well as a sum does.

### Two safe ways

**In parts.** Divide the training data into five parts by chance. For a payment in part 1, calculate the share of its shop from the parts 2 to 5 only. All payments of one shop in part 1 then get the *same* number, whether they are fraud or not, so within the part it reveals nothing. Between the parts a weak trace remains, because the shop's payments in part 1 influence the numbers in the other parts. With smoothing, this hardly matters.

**In time order.** For a payment on 5 May, use only what was *known* before 5 May. This is exactly what the service will be able to do, so it is the more honest way whenever the data have times. For fraud, “known” is the important word. A fraud that happened on 1 May may be reported by the card owner on 20 June. On 5 May nobody knew of it, so it must not count yet. If we forget this, the feature is too good again, although the order of time seems to be respected.

In both ways, smooth the share as in the previous section, because most shops have few payments.

The next program compares the careless way with the way in time order. It invents 60,000 payments at 15,000 shops, so there are only four payments per shop on average, which is realistic for a long list of small shops.

```python
# 3. Target encoding: naive (statistics include each row's own label) vs time-ordered
# (only earlier labels), evaluated as in production on a later period. Many merchants
# with few transactions each, as in a long-tailed marketplace.
n = 60_000
merchants = rng.integers(0, 15_000, n)
merchant_risk = rng.beta(0.5, 20, 15_000)
t = np.sort(rng.uniform(0, 100, n))
y = rng.random(n) < merchant_risk[merchants]
df = pd.DataFrame({"m": merchants, "t": t, "y": y.astype(float)})
train, test = df[df.t < 70].copy(), df[df.t >= 70].copy()
prior, k = train.y.mean(), 20.0
g = train.groupby("m").y.agg(["sum", "count"])
table = (g["sum"] + k * prior) / (g["count"] + k)          # built on the training period
train["te_naive"] = table.reindex(train.m).values          # includes each row's own label
test["te_naive"] = table.reindex(test.m).fillna(prior).values
earlier = (df.groupby("m").y.cumsum() - df.y + k * prior) / (df.groupby("m").cumcount() + k)
train["te_time"], test["te_time"] = earlier[df.t < 70].values, earlier[df.t >= 70].values
for name in ["te_naive", "te_time"]:
    print(f"{name:9s} AUC on training period {roc_auc_score(train.y, train[name]):.3f}, "
          f"on later period {roc_auc_score(test.y, test[name]):.3f}")
```

| Feature | AUC in the training period | AUC later |
|---|---|---|
| Careless, with the payment itself | 0.98 | 0.56 |
| In time order | 0.56 | 0.57 |

(An AUC of 0.5 is guessing and 1 is perfect, see Chapter 4.) The careless feature looks excellent and is worth no more than the honest one. The honest feature looks weak, and it is the truth: from so few payments, one simply cannot learn much about a shop. Its great advantage is that both numbers agree, so nobody is surprised after the release.

This gives a useful habit. If one single feature reaches an AUC of 0.98 on a hard problem, look for the leak before you celebrate.

## Sequences of behaviour

### The history as a list

Anna has looked at a tent, a sleeping bag and a stove. A counter says “three views in Sports”. The *list* says “she is going camping”. A counter throws away which products they were, in which order they came, and how they fit together. So one gives the model the last actions themselves: which product, which kind of action, and how long ago. Each product in the list is represented by its embedding vector.

But how can a list of varying length become one input of fixed size? The simplest way is to take the average of the vectors. This works surprisingly well, but it has a weakness. The same history means different things for different candidates. If the candidate is a lamp for tents, the three camping products matter. If the candidate is a novel, the only thing that matters is the book that Anna looked at last week. An average mixes everything together before the candidate is known.

**Attention** weighs the history anew for each candidate. First, calculate the similarity of each old product with the candidate, for example the inner product of their vectors. Then turn the similarities into positive weights that sum to 1 with the softmax function: take $e$ to the power of each similarity, and divide by the sum. Finally, form the average with these weights.

Take a small example with vectors of length two, where the first number stands for camping and the second for books. The history is a tent $(1,0)$, a novel $(0,1)$ and a camping guide $(1,1)$. The candidate is a lamp $(2,0)$. The three similarities are 2, 0 and 2. The powers are $e^2=7.39$, $e^0=1$ and 7.39, with the sum 15.78. So the weights are 0.468, 0.063 and 0.468, and the weighted average is

```math
0.468\cdot(1,0)+0.063\cdot(0,1)+0.468\cdot(1,1)=(0.937,\ 0.532).
```

The simple average would be $(0.67,0.67)$. For the lamp, the history now looks more like camping than like books. For a novel as candidate, the same history would be turned the other way. This is the idea of the **Deep Interest Network** (2018), and it is the same operation as the attention in a transformer (Chapter 33), with the candidate as the question and the history as the answers. Its price is that the calculation must be repeated for each candidate, so it belongs in the ranking of some hundred candidates and not in the search among millions.

How long should the list be? Each entry must be stored, fetched and calculated for each request. Common are 50 to a few hundred entries. And do not forget the *time*. Three clicks within a minute mean something else than three clicks within a year. So add the age of each action, for example in classes such as “under one minute”, “under one hour”, “today” and “this week”, each with its own learned vector that is added to that of the product.

One mistake appears again and again. In the training, the history of a row must end *before* the decision of this row. If the list contains the click that we want to predict, the model learns to find the candidate in the list and says “yes”. This is the same leak as in the target encoding.

### Very long histories

Some people have 50,000 actions. We cannot run attention over all of them for each candidate. There are two ways out.

The first *searches* before it calculates. For the candidate “lamp for tents”, take only the actions from the history that belong to the same category, or whose vectors are near, perhaps 100 of the 50,000, and run the attention over these. This keeps the exact old actions, but the search must happen within the request.

The second *summarizes* the long history in advance. Instagram described such a vector in 2025. Up to 70,000 actions of a person, 40,000 on average, are divided into about 200 groups, such as “long watched videos about sport”. Each group is averaged, and a network compresses all groups into a vector of 136 bytes. This is calculated for 3 billion people and used by 15 different models. An interesting result concerns the freshness. A frozen version that was no longer updated helped just as much, during the time of the study, as one that was updated every day. The vectors of the same person with seven days between them had a cosine above 0.9. This fits our calculation at the beginning of the chapter: what somebody has liked for years does not change overnight, so its correlation time is long, and a slow plan is enough.

**List or summary?** Use both, because they answer different questions. The last 50 actions as a list tell what the person wants *now*, where order and freshness matter. The sums and vectors over the long time tell what the person *is like*.

## Text, image, and multimodal features

### Ready-made vectors

How does a photo become a feature? A large model that has been trained with millions of pictures turns a photo of a shoe into a list of, say, 1,024 numbers. The training was arranged so that similar pictures get near vectors (Chapters 36 and 82). The same exists for texts, and there are models that put pictures and texts into one common space. For the shop, this is valuable because such a vector exists from the first second. A new product has no clicks, but it has a photo and a description.

Three decisions come up again and again.

**As it is, or trained further?** The ready vector can be calculated once and used by all teams. But it knows what a shoe *looks like* and not what makes it sell. Two shoes that look alike may differ in comfort and price. If the vector model is trained further for our task, its vectors become better for this task, and everybody else who uses them must change with it. A middle way leaves the large model untouched and trains only a small additional layer on top, separately for each task.

**In advance or in the moment?** The picture of a product hardly ever changes, so its vector is calculated once, when the product is created. The text of a search is new each time, so its vector must be calculated during the request. A large model may be too slow for this. Then one trains a small model to imitate the large one for the queries, while the products keep the vectors of the large one.

**How many bytes?** A billion vectors with 1,024 numbers of 4 bytes are 4.1 TB. If each number is rounded to one byte, it is 1.0 TB. If the first 256 numbers are enough, because the model was trained to put the most important information first, it is 0.26 TB. Each of these steps loses a little, so measure how the quality of the *final* decision changes, and not only how much the vectors change (Chapter 82).

### Words or vectors?

For the search “RTX 5090 32GB”, a vector finds graphics cards in general, and perhaps the wrong ones, because for the vector model the numbers 5090 and 5080 are almost the same. Counting common words finds exactly the right one. For “quiet computer for work at night” it is the other way round. No description contains these words, but the vector of a silent office computer is near.

So the two methods fail in different cases, and this is the best reason for combining them. Give the ranking model both numbers as features: a score from common words, such as BM25 (Chapter 34), and the similarity of the vectors. The model learns when to trust which one, for example that common words count more if the query contains digits. If there is no ranking model yet, bring both scores to a common scale and add them.

### Language models as a source of features

A language model can read a product description and fill in a table: material, occasion, age group, “suitable as a gift”. Compared with a vector, such features have a great advantage. People can read them, and so people can check them.

What does it cost? Take 100 million products with 500 tokens each. This makes $10^8\cdot500=5\cdot10^{10}$ tokens. At an assumed price of 0.10 dollars per million tokens, reading them costs $5\cdot10^4\cdot0.10=5{,}000$ dollars, once. The same table calculated again for each *request* would be a different matter. With 500 candidates per page, a single page would read 250,000 tokens and cost 2.5 cents, more than most pages earn. So the rule from the beginning of the chapter applies: what depends only on the product is calculated when the product changes.

Treat the language model as a part of the feature's definition. If its version or its instruction changes, the feature gets a new version, because “suitable as a gift” from two models are two different features. Test a sample by hand and count how often the model invents a property that the text does not mention. And make sure that it can answer “unknown”. A model that is forced to choose will choose something.

### Vectors are not neutral

A vector contains what was in the training data, including prejudice. Suppose that a system for job applications uses vectors of texts. The name of a sports club or a pause in the career may shift the vector in a direction that stands for a gender, although the gender was never entered. One cannot see this in the numbers of the vector. One can only measure its *effect*: compare the decisions for groups, as for any other feature (Chapter 59).

A vector can also reveal its source. Programs exist that reconstruct a good part of a short text from its vector. So a vector of a private message is private data. It must be protected like the message and deleted together with it (Chapter 82).

## Choosing features: value, cost, and risk

### What is a feature worth?

The honest way to find out is to leave it out. Train the model once with the feature and once without it, on the same data, and compare both on *later* data. This experiment is called an **ablation**. Repeat it with several random starts, because two trainings of the same model already differ a little, and a gain smaller than this difference means nothing.

Training again for each of 300 features is expensive, so people use shortcuts, and some of them mislead. The most popular one trains only once. It then shuffles the values of one feature among the rows, so that each row gets the value of a random other one, and looks at how much worse the predictions become. This is the **permutation importance**. What does it measure? In our program for this section (the fourth experiment above), two features contain almost the same information, and a third contains other information.

| Feature | AUC falls when it is shuffled | AUC falls when it is left out and the model trained again |
|---|---|---|
| First copy | 0.068 | 0.001 |
| Second copy | 0.113 | 0.001 |
| The other one | 0.031 | 0.018 |

By shuffling, the two copies look like the most important features. But if we remove one of them and train again, almost nothing is lost, because the other copy takes over its work. The third feature, which looked least important, is the only one that cannot be replaced. So shuffling answers the question “how strongly does *this trained* model lean on the feature?”, and leaving out answers the question “do we need it?”. For the decision whether to pay for a feature, we want the second answer.

Counting how often a tree uses a feature has another weakness. A feature with many different values, such as a random number, offers many places for a cut. With enough trials, one of them looks useful by chance. So such features are chosen more often, even if they have no real use.

There is one more step. If you remove *one* of the two copies, nothing happens, and if you remove the other, nothing happens either. Somebody could conclude that both are useless. Only when both are removed does one see what the information is worth. So test *groups* of related features and not only single ones.

### What does it cost?

The price of a feature consists of the calculation, the memory, the time to fetch it, and the work of the people who keep it alive. Suppose that a feature brings 0.05 percent more revenue on 200 million euros per year. This is 100,000 euros. Its stream costs 30,000 per year for machines and a tenth of an engineer, perhaps 10,000 to 15,000. That is worth it. The same feature with a gain of 0.005 percent brings 10,000 euros and is not. In addition, each feature is one more thing that can fail at night. So once per year, look for the features that no longer bring anything and remove them. Nobody does this voluntarily, because removing a feature brings no praise. A date of review in the definition helps.

A feature may also be good but too slow. “This one takes 400 milliseconds, and we have 30.” There are four ways out, and it is worth going through them in this order. Calculate it in advance, for everybody or at least for the most active people. If this is impossible because the feature depends on a pair, split it: calculate a part for the customer and a part for the product in advance, and only combine them in the moment. If it cannot be split, train a small, quick model to imitate it. Or use the value from the *previous* request, and update it in the background for the next one.

### What can go wrong?

**Protected properties**, such as religion or health, may not be used for some decisions. But other features can stand for them, such as a postal code for origin or a first name for age. Leaving out the property itself does not solve this problem, because the model finds the substitute (Chapter 59).

**Should you use age and gender?** This is a popular question in interviews, and a quick yes or no is a weak answer. First ask what they add. When somebody has clicked for a week, their behaviour says more about their taste than their age does. For new customers they may help a little. Then ask whether they may be used at all for this purpose, how reliable they are, and what an error does to the person. The usual answer is to begin with behaviour, and to use such data only with a reason and with a test for unequal treatment.

**Cheating.** Somebody who wants to deceive a system changes what is cheap to change: the text of a profile, the type of device. The age of an account and a long history of honest payments are expensive to fake. For fraud, prefer the second kind, even if the first looks stronger in the old data. The old data show the cheaters of yesterday, before they knew your model.

**Echo.** The feature “number of clicks” depends on how often *we* have shown a product, and in which place. If the model uses it as a sign of quality, it strengthens our own old decisions: what was shown much gets clicks, and what has clicks is shown more. A better feature divides the clicks by the number that one would expect at these places. If a product was shown at the bottom of the page, where 10 clicks would be normal for its number of views, and it got 30, its ratio is 3. A product with 300 clicks in the first place, where 400 would be normal, has only 0.75. The first one is the better product, although it has a tenth of the clicks.

## The feature store

### Why it exists

Team A needs “spending of the last 7 days”. It writes a query for the training and a program for the service. Team B needs the same feature and writes both again. Now there are four calculations of what everybody calls by the same name. One of them counts returned goods and three do not. One begins the week at midnight, and another counts 168 hours backwards. All four are reasonable, and no two are equal. Nobody notices, because each team only sees that its own model works fairly well.

A **feature store** is a system in which each feature is defined *once*, calculated once, and delivered to both training and service. Figure 73.1 shows its parts.

![Figure 73.1. A feature store. Definitions in the registry drive batch and streaming materialization into an offline store, which keeps full history with timestamps for point-in-time training retrieval, and an online store, which keeps the latest values for low-latency serving. Logged serving values close the loop for skew checks.](../diagrams/sd-feature-store.svg)

The **registry** is the list of all definitions. For each feature it says what is calculated, for whom (a customer, a product or a pair), from which source, over which time, how fresh it must be, who is responsible, and which version this is. The **calculation** follows the definition, at night for slow features and with each event for fast ones. Writing the results into the stores is called **materialization**.

The **offline store** keeps *all* values that a feature has ever had, each with its time. It is used for training, where the typical question is “this one feature for a billion rows”. So the data are arranged by columns: all values of one feature lie side by side on the disk, and the other features need not be read. The **online store** keeps only the *newest* value for each customer or product. The typical question is “all features of this one customer, within 5 milliseconds”. So the data are arranged by rows and lie in the working memory. These two needs are so different that a single store can hardly serve both well.

A feature store is not a vector database, although both hold numbers for products. The feature store answers “give me the values of customer 8412”. The vector database answers “give me the products that are similar to this one”.

Do you need a feature store? A team with two models does not. It can read the inputs from its own database and write down with each decision what the model saw. With 50 models that share many features, a common system saves work and avoids errors. But it has a price too. A shared feature cannot simply be changed any more, because other teams depend on it. So a change creates a *new* version with its own number, and the old version lives until nobody uses it.

### Following one feature

Let us follow Anna's shoe views through the whole system, event by event. Between 11:10 and 11:14 she has looked at five shoes, so her count stands at 5.

At 11:58:03 Anna clicks on another shoe. Her telephone sends the event at 11:58:05 together with a unique number, say v5. The confirmation is lost in the network, so the telephone sends the same event again. The entrance of our system writes both copies into a log, each with the time of its arrival. The program that counts sees the number v5 twice and counts it once. The count grows from 5 to 6 and is written into the online store.

At 12:00:00 Anna opens the page. The service asks the online store for “shoe views in the last hour” and gets 6. The model decides, and the service writes a record: Anna, 12:00:00, feature version 3, value 6, together with all other inputs and the products shown.

At 12:07 a second telephone of Anna, which was in the subway without a connection, delivers a click that happened at 11:50. The count is corrected to 7. This is right, because she really had looked at seven shoes. But at noon nobody knew it.

Three weeks later the training wants the value for the decision at 12:00:00. If it counts all clicks that *happened* between 11:00 and 12:00, it gets 7, while the service had 6. If it counts only the clicks that had *arrived* by 12:00:00, it gets 6. And if it reads the record of the service, it gets 6 without any calculation.

The next program contains this story and, at the same time, the smallest feature store that deserves the name. Read it in this order. `Feature` is the definition with its version, its window and its allowed age. `compute` is the *only* place in which the value is calculated. The stream calls it with each arriving event, and the training calls it for a past moment, so the two cannot differ in returned goods or time zones. `Store.write` only ever adds rows and never changes old ones. `Store.as_of` looks up the newest value that was written up to a given time, and answers “missing” if the value is older than allowed. If one always asks for the present moment, this is the online store. If one asks for past moments, it is the offline store.

```python
from bisect import bisect_right
from dataclasses import dataclass

@dataclass(frozen=True)
class Feature:                              # one definition, used by the service AND by the training
    name: str; version: int; action: str; window: int; max_age: int      # times in seconds

@dataclass(frozen=True)
class Event:
    number: str; customer: str; action: str; happened: int; arrived: int

def compute(feature, events, customer, t):
    """Value of the feature for a decision at time t, using only events that had ARRIVED by t."""
    seen = {}
    for e in events:
        if e.customer == customer and e.action == feature.action and e.arrived <= t and t - feature.window < e.happened <= t:
            seen[e.number] = e              # the same number twice is one event
    return len(seen)

class Store:
    def __init__(self): self.history = {}   # (feature name, version, customer) -> sorted list of (time written, value)
    def write(self, feature, customer, t, value):
        rows = self.history.setdefault((feature.name, feature.version, customer), [])
        assert not rows or rows[-1][0] <= t, "a store never changes the past"
        rows.append((t, value))
    def as_of(self, feature, customer, t):  # newest value written not after t; None if there is none or it is too old
        rows = self.history.get((feature.name, feature.version, customer), [])
        k = bisect_right(rows, (t, float("inf"))) - 1
        if k < 0 or t - rows[k][0] > feature.max_age: return None
        return rows[k][1]

clock = lambda text: sum(int(x) * f for x, f in zip(text.split(":"), (3600, 60, 1)))
views = Feature("shoe_views_1h", 3, "view", window=3600, max_age=600)
events = [Event(f"v{k}", "anna", "view", clock(f"11:{10 + k}:00"), clock(f"11:{10 + k}:01")) for k in range(5)]
events += [Event("v5", "anna", "view", clock("11:58:03"), clock("11:58:05")),
           Event("v5", "anna", "view", clock("11:58:03"), clock("11:58:09")),       # sent again
           Event("v6", "anna", "view", clock("11:50:00"), clock("12:07:00"))]       # second telephone, was offline
store = Store()
for e in sorted(events, key=lambda e: e.arrived): store.write(views, "anna", e.arrived, compute(views, events, "anna", e.arrived))
noon = clock("12:00:00")
served = store.as_of(views, "anna", noon)
recomputed = compute(views, events, "anna", noon)
careless = len({e.number for e in events if noon - 3600 < e.happened <= noon})
print(f"served at noon: {served}; recomputed by arrival: {recomputed}; careless recomputation by event time: {careless}")
print(f"asked at 12:30 (last write 12:07, allowed age 10 minutes): {store.as_of(views, 'anna', clock('12:30:00'))}")
assert served == recomputed == 6 and careless == 7
```

The program prints 6 for the service, 6 for the calculation by arrival, and 7 for the careless calculation. At 12:30, the last value was written 23 minutes earlier and only 10 are allowed, so the store answers `None` instead of an old number that looks new. A real system stores the running sums instead of counting again for each event, as in the section about counters. The interface remains the same.

### Point-in-time retrieval on availability time, and keeping the stores consistent

The rule for training data is now clear. For a decision at time $t$, use the newest value that was *available* at $t$. As a database operation it reads: for each decision, find among the rows of the same customer the one with the largest time that is not after $t$. This is called an **as-of join** or a point-in-time join. If the values are sorted by customer and time, each decision can be looked up with a binary search. With $E$ events and $Q$ decisions, the sorting takes a time of the order $E\log E$ and the search $Q\log E$, so a table with billions of rows is possible.

Each event has two times: when it happened and when we knew it. The *window* of a feature is defined by the first (“views between 11 and 12”), and the *permission* to use an event is decided by the second (“had it arrived?”). The late click of Anna shows that both are needed.

How much does it matter in numbers? In the next program, nine tenths of the events arrive within minutes and one tenth much later, after twelve hours on average, as with telephones that are offline for a while. The feature is the number of events in the last 24 hours.

```python
import numpy as np, math
# Point-in-time features on availability time. Each event has an event time and an availability time
# (when the feature pipeline ingested it): usually minutes later, sometimes hours (mobile clients offline).
pt_rng = np.random.default_rng(7301)
n_ent, n_ev, n_ex = 2000, 200_000, 50_000
ev_ent = pt_rng.integers(0, n_ent, n_ev); ev_time = pt_rng.uniform(0, 30 * 24, n_ev)          # hours
lag = np.where(pt_rng.random(n_ev) < 0.9, pt_rng.exponential(0.1, n_ev), pt_rng.exponential(12.0, n_ev))
ev_avail = ev_time + lag
ex_ent = pt_rng.integers(0, n_ent, n_ex); ex_time = pt_rng.uniform(24, 30 * 24, n_ex)
def as_of_count(ent_ev, t_ev, ent_q, t_q, window=24.0):
    """Number of events of the same entity with timestamp in (t_q - window, t_q]: sort once by (entity, time),
    then two binary searches per query; O((E + Q) log E)."""
    order = np.lexsort((t_ev, ent_ev)); key = ent_ev[order] * 1e6 + t_ev[order]
    hi = np.searchsorted(key, ent_q * 1e6 + t_q, side='right')
    lo = np.searchsorted(key, ent_q * 1e6 + t_q - window, side='right')
    return hi - lo
by_event = as_of_count(ev_ent, ev_time, ex_ent, ex_time)
# What serving saw: events in the window by event time that had ALSO been ingested by the decision time.
order = np.lexsort((ev_time, ev_ent)); key = ev_ent[order] * 1e6 + ev_time[order]; av = ev_avail[order]
hi = np.searchsorted(key, ex_ent * 1e6 + ex_time, side='right'); lo = np.searchsorted(key, ex_ent * 1e6 + ex_time - 24.0, side='right')
served = np.array([(av[a:b] <= t).sum() for a, b, t in zip(lo, hi, ex_time)])
print(f"24-hour count feature: event-time join differs from what serving saw on {np.mean(by_event != served):.1%} of "
      f"examples (mean excess {np.mean(by_event - served):.3f} events, serving mean {served.mean():.2f})")
```

A join by the time of the event gives another number than the service had in 14.5 percent of the examples, and always a higher one, because it knows events that had not arrived. The model then learns from counts that are too complete. In the service, where the counts are lower, it believes that customers are less active than they are.

A similar mistake uses today's table of properties for old decisions. Anna is a premium customer *now*. Six months ago she was not. If the training joins her old visits with the current customer list, it learns that premium customers buy like beginners. So a table of properties needs a history with the validity of each row, “not premium until 2 March, premium since 3 March”, and the join must pick the row that was valid and known at the time of the decision.

**How do the two stores stay equal?** A tempting program writes each new value first into the online store and then into the offline store. If it crashes between the two steps, the stores differ for ever, and nobody knows it. Changing the order only moves the problem. The better way writes each change only *once*, into a log. Both stores then read the log and update themselves, each at its own speed. If one of them crashes, it continues from the last entry that it had processed. If one is damaged, it is built again from the log. The two may differ for some seconds, but not for ever.

### A new feature needs a past

Somebody invents a feature today. To train a model with it, we need its values for each decision of the last year. They must be calculated afterwards from the old events. This is called a **backfill**, and three things go wrong here.

The old events may lack a field that has only been recorded since March, so before March the feature is not zero but unknown. The calculation may use the final state of a table instead of its state at the time, as with the premium customers. And it may simply be very expensive. If the feature reads a year with a trillion events of 200 bytes, this is 200 TB.

So first test the idea on a sample. Take 1 percent of the *customers* with *all* their events. Do not take 1 percent of the *events*, because then each customer would have a hundredth of their clicks, and a feature such as “views in the last hour” would be 0 for almost everybody. Let the system show the expected price before the calculation starts. And do not switch the feature on in the service while only 60 percent of the customers have a value. The model would see “missing” for the others and draw a conclusion from it, although it only means “not calculated yet”.

### Definitions are programs

A definition of a feature is a piece of code, so it should be treated like one. It lies in a repository that keeps all its versions. When somebody proposes a change, automatic checks run before a person looks at it. (The task “include tests and automatic releases” is part of a question reported from Reddit, see Q8.)

The first checks take seconds. Does the source exist? Is an owner named? Does the calculation give the expected result for ten small examples that were written by hand? One of these examples should contain a late event, one a repeated event, and one no event at all.

The second group takes minutes. The new version is calculated for one past day in two ways, once as a nightly job and once by replaying the events of the day through the stream, and the results are compared row by row. The new version is also compared with the old one: how many values change, and by how much? The author must explain a large change.

The third group concerns the effect on others. Which models read this feature? How much memory and how many calculations will it need?

Then the new version is calculated in the real system, but no model reads it yet. After some days, its age, its gaps and its distribution are known from real use. Only then may a model use it. The way back is easy, because the old version still exists. A feature is deleted when the records show that nobody has read it for 30 days.

### Who may use what?

The registry also contains the *purpose* of each feature. The place of a customer may be used for the delivery and perhaps not for advertising. So each request names the model and its purpose, and the store refuses what is not allowed. This rule is much easier to keep, and to prove, in one place than in 60 programs.

If a customer wants their data to be deleted, this concerns the events, the features in both stores, all copies, and the vectors that were calculated from them. So the registry must know which feature was made from which source.

### If a region fails

A large service runs in several regions of the world. If one fails, its customers are sent to another. There, the slow features exist as copies that are a few seconds or hours old, but the clicks of the current visit are perhaps missing. For recommendations this is harmless, and one simply starts the visit anew. For the rule “at most five payments per hour”, a missing count is dangerous, because an attacker could wait for exactly such a moment. So divide the features into three classes: those that may be lost, those that may be late, and those without which the decision must be more careful.

## Training–serving skew

### The same feature, two values

Any difference between the value of a feature in the training and its value in the service is called **skew**. The causes are often trivial. One program treats an empty field as 0 and the other as “unknown”. One uses the time in Rome and the other that in London. One rounds to whole euros. One reads prices at the end of the day and the other at the moment of the request.

There are three protections, and good systems use all of them.

**One definition for both.** The same text of the definition is executed for old and for new data, as in our small store, and a test compares both on examples. This removes the differences between two programs, but not those between two *inputs*. If the nightly job reads a cleaned table and the stream the raw events, one definition still gives two values.

**Store what the model saw.** Write the features with each decision, and train from these records. Then the two are equal by construction. It costs memory, and a *new* feature has no records yet. For it, one either calculates the past or records it for some weeks before the first use.

**Compare regularly.** Take 10,000 recorded decisions per day, calculate their features again from the events, and count for each feature how many rows differ. This finds the mistakes that nobody thought of.

The third protection needs a good measure. Many teams compare only the *distributions*, for example with the population stability index (PSI), which adds up how much the shares of ten groups of values have moved (Chapter 72). The following program shows why this is not enough. In the service, 15 percent of the prices are recorded in cents instead of euros, and the clicks of the visit have been replaced by 0 in about 30 percent of the cases.

```python
# 4. Training-serving parity report: logged online values vs offline recomputation.
def psi(expected, actual, bins=10):
    edges = np.quantile(expected, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected) + 1e-6
    a = np.histogram(actual, edges)[0] / len(actual) + 1e-6
    return float(np.sum((a - e) * np.log(a / e)))

n = 50_000
offline = {"views_7d": rng.poisson(20, n).astype(float),
           "price": rng.lognormal(3, 0.5, n),
           "session_clicks": rng.poisson(3, n).astype(float)}
online = {"views_7d": offline["views_7d"].copy(),
          "price": offline["price"] * np.where(rng.random(n) < 0.15, 100, 1),   # 15% in cents
          "session_clicks": np.where(rng.random(n) < 0.3, 0.0, offline["session_clicks"])}  # 30% defaulted
print(f"{'feature':15s} {'mismatch rate':>13s} {'PSI':>8s}")
for f in offline:
    mismatch = np.mean(~np.isclose(offline[f], online[f]))
    print(f"{f:15s} {mismatch:13.3f} {psi(offline[f], online[f]):8.3f}")
```

| Feature | Rows that differ | PSI |
|---|---|---|
| Views in 7 days | 0 % | 0.00 |
| Price | 15 % | 0.14 |
| Clicks of the visit | 29 % | 0.66 |

Look at the price. 15 percent of the values are wrong by a factor of 100, and the PSI is only 0.14, below the usual alarm of 0.2. The reason is that these prices simply move into the group of the highest prices, and one group that grows is not much for the index. The comparison row by row sees it at once.

### What skew costs, to first and second order

How bad is a wrong feature? For a logistic model we can calculate it, and the result explains which mistakes are visible in which measure.

The model adds up $z=w\cdot x=\sum_jw_jx_j$ and turns the sum into a probability $p=1/(1+e^{-z})$. For the true result $y$, which is 0 or 1, the loss is $\ell(z)=-y\ln p-(1-y)\ln(1-p)$. We need its derivatives. For $y=1$ the loss is $-\ln p=\ln(1+e^{-z})$, with the derivative $-e^{-z}/(1+e^{-z})=-(1-p)=p-1$. For $y=0$ it is $-\ln(1-p)=\ln(1+e^{z})$, with the derivative $e^z/(1+e^z)=p$. Both cases together are $p-y$. The second derivative is the derivative of $p$ itself, which is $p(1-p)$.

Suppose that feature $j$ is wrong by $\delta$ in the service. Then the sum is wrong by $w_j\delta$. For a small change $h$, a function can be approximated by $\ell(z+h)\approx\ell(z)+\ell'(z)\thinspace h+\frac12\ell''(z)\thinspace h^2$. Put $h=w_j\delta$ and take the average over all cases:

```math
\Delta\text{loss}\approx w_j\thinspace\mathbb E\big[(p-y)\thinspace\delta\big]+\tfrac12\thinspace w_j^2\thinspace\mathbb E\big[p(1-p)\thinspace\delta^2\big].
```

Look at the first term. If the model is calibrated, then among all cases with similar inputs the average of $y$ is $p$, so $p-y$ is zero on average. If the error $\delta$ has nothing to do with the result $y$, the first term therefore disappears. What remains is the second term, with the *square* of the error. Twice the error costs four times as much, and a tiny error costs almost nothing.

An example: the weight is $w_j=1$, the probability is $p=0.2$, and the feature is always 0.5 too high. The loss grows by $\frac12\cdot1\cdot0.2\cdot0.8\cdot0.25=0.02$. For a *random* error of the same average size, the formula gives the same 0.02, because only $\delta^2$ appears in it. But the two do different damage. A constant error raises *all* scores by the same amount. The order of the cases stays the same, and so does the AUC, which only looks at the order. All probabilities, however, are now too high. A random error raises some and lowers others, so it mixes up the order, while the average hardly moves. The program confirms this and adds two rougher mistakes.

```python
# What training-serving skew costs. Train a logistic model on four standardized features, then serve it
# with one feature perturbed in different ways and measure log loss, AUC and the mean prediction.
sk_rng = np.random.default_rng(7302)
def sk_data(n):
    X = sk_rng.normal(size=(n, 4))
    p = 1 / (1 + np.exp(-(-2.0 + X @ np.array([1.0, 0.7, -0.5, 0.3]))))
    return X, (sk_rng.random(n) < p).astype(float)
Xtr, ytr = sk_data(200_000); Xte, yte = sk_data(200_000)
A = np.c_[np.ones(len(Xtr)), Xtr]; w = np.zeros(5)
for _ in range(30):
    q = 1 / (1 + np.exp(-A @ w)); w += np.linalg.solve(A.T @ (A * (q * (1 - q))[:, None]), A.T @ (ytr - q))
def sk_eval(X):
    p = np.clip(1 / (1 + np.exp(-(np.c_[np.ones(len(X)), X] @ w))), 1e-12, 1 - 1e-12)
    ll = -np.mean(yte * np.log(p) + (1 - yte) * np.log(1 - p))
    r = np.argsort(np.argsort(p)); pos = yte == 1
    auc = (r[pos].mean() - (pos.sum() - 1) / 2) / (~pos).sum()
    return ll, auc, p.mean()
base = sk_eval(Xte)
print(f"no skew: log loss {base[0]:.4f}, AUC {base[1]:.4f}, mean prediction {base[2]:.4f} (label mean {yte.mean():.4f})")
def perturbed(kind):
    X = Xte.copy()
    if kind == 'noise, sd 0.5': X[:, 0] += sk_rng.normal(0, 0.5, len(X))
    if kind == 'constant shift +0.5': X[:, 0] += 0.5
    if kind == 'default 0 on 30% of requests': X[sk_rng.random(len(X)) < 0.3, 0] = 0.0
    if kind == 'units x100 on 5% of requests': X[sk_rng.random(len(X)) < 0.05, 0] *= 100
    return X
for kind in ['noise, sd 0.5', 'constant shift +0.5', 'default 0 on 30% of requests', 'units x100 on 5% of requests']:
    ll, auc, m = sk_eval(perturbed(kind))
    print(f"{kind:30s}: log loss {ll:.4f} ({ll - base[0]:+.4f}), AUC {auc:.4f}, mean prediction {m:.4f}")
```

| Error in the most important feature | Loss grows by | AUC | Average prediction |
|---|---|---|---|
| None | | 0.802 | 18.1 % |
| Random, with spread 0.5 | 0.015 | 0.783 | 18.7 % |
| Always 0.5 too high | 0.016 | 0.802 | 24.6 % |
| 30 % of the values replaced by 0 | 0.018 | 0.774 | 17.2 % |
| 5 % of the values 100 times too large | 0.457 | 0.788 | 19.6 % |

The second and third rows cost almost the same loss and look completely different in the other two columns. If only the AUC were watched, the constant error would be invisible, although every price or bid that is calculated from the probability would be wrong by a third.

The last row is the worst by far, although only 5 percent of the values are wrong. Multiplying by 100 makes the model absolutely sure, and often of the wrong answer. If the model says 0.999999 and the result is 0, the loss of this single case is 13.8. Our approximation for small errors does not hold here at all.

So one meter is not enough. Watch the share of rows that differ, the average prediction, and the quality of the order.

### Find the first place the two feature values disagree

The service used the price 12.99 at 10:00. The training calculated 9.99 for the same decision. A colleague has noticed the difference and asks why. In the raw records the numbers look even stranger: one side shows 1299 and the other 9.99.

There are two causes at once. The service counts in cents and the training in euros, which explains the form 1299. And the price was changed from 12.99 to 9.99 at 9:59, but the new price reached the online store only at 10:01. The training used the time at which the change was *valid*, and the service used what it *knew*.

How does one find such causes without guessing? Follow the value backwards on both sides and compare at each station. Is it the same product and the same decision? Do both use the same unit? Which row of the source did each side read, and since when was this row available? Which version of the program ran? Stop at the first difference and repair it. Then compare *again*, because a second error may be hidden behind the first, as here: after the units have been corrected, 12.99 and 9.99 still differ.

The program picks the price in the right way. Among all rows that were both valid and available at the time of the decision, it takes the newest. (The clock times are written as whole numbers, 959 for 9:59.)

```python
from decimal import Decimal

prices = [(958, 958, 1299), (959, 1001, 999)]

def price_at_prediction(records, cutoff):
    # The tuple is (event clock, availability clock, price in cents).
    _, _, cents = max(row for row in records if row[0] <= cutoff and row[1] <= cutoff)
    return Decimal(cents) / Decimal(100)

assert price_at_prediction(prices, 1000) == Decimal("12.99")
assert price_at_prediction(prices, 1001) == Decimal("9.99")
```

At 10:00 the answer is 12.99, although 9.99 was already valid, and from 10:01 on it is 9.99. If two changes carry the same time, an additional running number must decide which one is newer. Otherwise the two sides may choose differently.

## Serving features online

### Hundreds of products, few milliseconds

A page needs features for one customer and for 500 candidates, 40 features for each product. If each value were fetched alone, this would be $500\cdot40=20{,}000$ questions to the store, far too many. So all 40 values of a product stand in *one* row, and one question asks for 50 rows at once. Now there are $500/50=10$ questions, all sent at the same time, each perhaps to another machine.

Since they run at the same time, one might think that ten questions take as long as one. They do not. The page can only continue when the *slowest* answer has arrived. Suppose that a single question takes longer than 8 milliseconds with probability 1 percent. All ten are quick with probability $0.99^{10}=0.904$. So in 9.6 percent of the pages, at least one is slow. A rare problem of one machine has become a frequent problem of the page.

There are two remedies. The first is a time limit. What has not arrived after, say, 12 milliseconds is replaced by a default value with the sign “missing”. The second asks a *second copy* of the data when an answer is late, and takes whichever comes first (Chapter 69). Is it not wasteful to ask twice? The next program simulates it. An answer usually takes about 3 milliseconds, and one in a hundred takes much longer. After 6 milliseconds without an answer, the second copy is asked.

```python
import numpy as np
lab = np.random.default_rng(7313)
def answer_times(shape):                                                          # milliseconds: usually about 3, one in a hundred much slower
    return 2 + lab.exponential(1.0, shape) + (lab.random(shape) < .01) * lab.uniform(6, 60, shape)
pages = 200_000
for questions in (1, 10, 16):
    first = answer_times((pages, questions)); second = 6 + answer_times((pages, questions))
    hedged = np.where(first > 6, np.minimum(first, second), first)                 # after 6 ms ask a second copy; the quicker answer wins
    a, b = first.max(1), hedged.max(1)
    print(f"{questions:2d} questions: slower than 12 ms {np.mean(a > 12):6.2%}; with a second copy {np.mean(b > 12):6.2%}; "
          f"additional questions {np.mean(first > 6):.1%}; 99.9th percentile {np.quantile(a, .999):.0f} and {np.quantile(b, .999):.0f} ms")
```

| Questions per page | Slower than 12 ms | With a second copy | Additional questions |
|---|---|---|---|
| 1 | 0.97 % | 0.03 % | 2.8 % |
| 10 | 9.14 % | 0.27 % | 2.8 % |
| 16 | 14.04 % | 0.41 % | 2.8 % |

With only 2.8 percent more questions, the slow pages become more than thirty times rarer. The reason is that both copies must be slow at the same time, and in the simulation this happens by independent chance. If both copies are slow for the *same* reason, for example because the whole store is overloaded, the second question makes things worse. So one limits the additional questions, for example to 5 percent of all.

Now the load. With 5,000 pages per second and 500 products each, there are 2.5 million rows per second. With 1 KB per row, this is 2.5 GB per second. But a few thousand popular products appear on almost every page. If each server keeps the rows of popular products in its own memory, a **cache**, and finds 90 percent of the rows there, only 250,000 rows per second remain for the store. In general, if a share $H$ of $r$ rows per second is found nearby, the store gets $(1-H)\thinspace r$. So the *misses* determine its size. An improvement from 90 to 95 percent sounds small and halves the load of the store.

The kept copy is a little old. For the click rate of a product this does not matter. For the stock it does, so check the stock separately for the few products that are finally shown.

**How large is $H$?** Popularity often follows a simple law: the second product is asked for half as often as the first, the third a third as often, and so on. This is called Zipf's law. If we keep the $m$ most popular of $n$ products, the share of the requests that they receive is

```math
H=\frac{1+\frac12+\frac13+\dots+\frac1m}{1+\frac12+\frac13+\dots+\frac1n}\approx\frac{\ln m+0.58}{\ln n+0.58}.
```

(The sum $1+\frac12+\dots+\frac1m$ grows like the logarithm, because it is almost the area under the curve $1/x$ from 1 to $m$. The difference approaches 0.577.) Among a billion products, the most popular million, only 0.1 percent of all, get $14.4/21.3=68$ percent of the requests. Ten times as much memory brings only 78 percent. So the first gigabytes help most, and one should look at this curve before buying memory.

A single *very* popular product can overload the one machine that holds its row, while all others are idle. Keep copies of such rows on several machines. Writing has the same problem. If a million people view one video per second, do not write a million times into one row. Each server counts for one second in its own memory and then writes one sum.

One can also let the search for candidates bring the features along. The search index has to look at each product anyway, so the slow features of the product can be stored right there.

### When a value is missing

Sooner or later a value is missing, because a machine is slow, the product is new, or the value was too old. What does the model do then? In our third experiment, the most important feature is missing in 30 percent of the requests.

| | Log loss | AUC |
|---|---|---|
| Nothing is missing | 0.416 | 0.843 |
| Missing values are replaced by 0 | 0.443 | 0.820 |
| The model was trained with such gaps and a sign “missing” | 0.431 | 0.829 |

Replacing by 0 costs 0.027. A model that has practised with gaps loses only 0.015, about half as much. The method is called **feature dropout**: during the training, delete the feature at random in some rows, write 0, and set an additional input “missing” to 1. The model then learns two behaviours, one for each case. If the sign is set, it gives more weight to the other features that say something similar.

But there is a subtle point. In our training, the gaps were *random*. In reality, perhaps the values of *new customers* are missing. Then “missing” is itself information: it means “new customer”, and new customers behave differently. A model trained with random gaps does not know this. So let the gaps in the training resemble the real ones, or train from the records of the service, which contain the real gaps.

For an important group of features, keep a second model that never uses them, and switch to it if the group fails as a whole. And decide *beforehand* what happens with risky decisions. For a recommendation, a gap is harmless. For a payment, “the number of payments in the last ten minutes is unknown” can be a reason to ask the customer for a second confirmation.

### Agreements

For each feature, write down how old it may be, how often it may be missing, how quickly it must come, and who is called if it fails. Such an agreement makes the responsibilities clear before the first failure. In several regions of the world, slow values can be copied everywhere. For the clicks of the current visit, a copy that is five seconds late is acceptable for recommendations and perhaps not for fraud. Some personal data may not leave their region at all, and then the model must run where the data are.

## Embeddings in production: versions, compatibility, and drift

### A number without a meaning of its own

A price of 12.99 means the same for every model and in every year. The third number of an embedding vector means nothing by itself. It has a sense only together with the other vectors of the *same* training, because the model only learned to compare vectors with each other. A vector is like a position on a map: “three centimetres to the right” says nothing without the map.

So everything that belongs together must be changed together. If the vectors of the products are calculated by version 2 of a model, the vectors of the queries must be too. If a ranking model was trained with version 1 of a customer vector, it must keep getting version 1, although version 2 may be better. In practice, the team that makes the vector delivers both versions side by side for some weeks, until all users have trained their models again and changed over.

A search index for products is changed as follows. Calculate the vectors of all products with version 2, build a second index from them, and test it with known queries. Then switch the query model and the index at the *same moment*, and keep the old pair ready for a return. For a billion products with 0.2 milliseconds each, the calculation needs $10^9\cdot0.0002=200{,}000$ seconds on one accelerator, or 52 minutes on 64.

### Why embedding versions are incompatible, and how to align them

Why do two trainings with the same data not give the same vectors? The reason can be seen in the way in which the model uses them. It calculates only inner products $u\cdot v$ of a customer vector and a product vector. Now turn *all* vectors by the same rotation. Lengths and angles stay the same, so all inner products stay the same, and so does the training loss. The training therefore has no reason to prefer one direction to another. The random start decides, and each training ends in a different one of infinitely many equally good solutions.

Look at a small example. In version 1, a customer has the vector $u=(1,0)$, a shoe has $(0.9,0.1)$ and a book has $(0.1,0.9)$. The inner products are 0.9 for the shoe and 0.1 for the book, so the shoe wins. In version 2, everything has turned by 90 degrees, so that $(a,b)$ has become $(-b,a)$. The customer is $(0,1)$, the shoe $(-0.1,0.9)$ and the book $(-0.9,0.1)$. The inner products are again 0.9 and 0.1. Now mix the versions, and use the customer of version 2 with the products of version 1. The shoe gets $(0,1)\cdot(0.9,0.1)=0.1$ and the book gets 0.9. The book wins. Nothing has crashed, no value is missing, and the answers are nonsense.

If the versions differ mainly by such a rotation, can we find the rotation and undo it? Take some products, the **anchors**, and calculate their vectors with both versions. Write the old vectors as the rows of a matrix $V_1$ and the new ones as the rows of $V_2$. We look for a rotation $R$ such that $V_1R$ is as close as possible to $V_2$. Closeness is measured by the sum of the squares of all differences, $\Vert V_1R-V_2\Vert^2$, where $\Vert A\Vert^2$ means the sum of the squares of all entries of $A$. In matrix form, this sum is the trace $\mathrm{tr}(A^\top A)$, that is, the sum of the diagonal of $A^\top A$. Multiply out as with ordinary squares:

```math
\Vert V_1R-V_2\Vert^2=\Vert V_1R\Vert^2+\Vert V_2\Vert^2-2\thinspace\mathrm{tr}\big((V_1R)^\top V_2\big)
=\Vert V_1\Vert^2+\Vert V_2\Vert^2-2\thinspace\mathrm{tr}(R^\top V_1^\top V_2).
```

In the second step we used that a rotation does not change the lengths of the rows. The first two terms do not depend on $R$. So we must make the last trace as large as possible.

The matrix $M=V_1^\top V_2$ is small, 64 by 64 for vectors of length 64. Take its singular value decomposition $M=P\Sigma Q^\top$, where $P$ and $Q$ are orthogonal and $\Sigma$ is diagonal with the singular values $\sigma_1,\sigma_2,\dots\ge0$ (Chapter 1). In a trace, factors may be moved cyclically from the front to the back, $\mathrm{tr}(ABC)=\mathrm{tr}(BCA)$, so

```math
\mathrm{tr}(R^\top P\Sigma Q^\top)=\mathrm{tr}(\underbrace{Q^\top R^\top P}_{Z}\thinspace\Sigma)=\sum_iZ_{ii}\thinspace\sigma_i .
```

The matrix $Z$ is a product of orthogonal matrices and therefore orthogonal itself. Its rows have length 1, so no entry can be larger than 1. Hence the sum is at most $\sigma_1+\sigma_2+\dots$, and this value is reached if all diagonal entries are 1, that is, for $Z=I$. From $Q^\top R^\top P=I$ follows $R^\top=QP^\top$, and so

```math
R=PQ^\top .
```

This is the solution of the **Procrustes problem**, named after a robber in a Greek legend who made his guests fit the bed. In our small example with the shoe and the book as anchors, it returns exactly the rotation by 90 degrees. (Strictly, the solution is an orthogonal matrix. It may contain a reflection besides the rotation, which is fine here, because a reflection does not change inner products either.)

The program trains the same model twice with different noise and a different random start, and measures how many of the ten truly best products are found.

```python
# Embedding versions. Two trainings of a factorization model on different samples of the same interactions
# give item and user spaces that agree only up to an (almost) orthogonal transformation. Querying the old
# index with new user vectors fails; aligning the old index by orthogonal Procrustes on anchor items restores it.
ev_rng = np.random.default_rng(7305)
n_u, n_i, d = 1200, 2000, 24
U0 = ev_rng.normal(size=(n_u, d)); V0 = ev_rng.normal(size=(n_i, d))
S = U0 @ V0.T / math.sqrt(d)                                     # true affinities
def ev_train(seed):
    r = np.random.default_rng(seed)
    obs = S + r.normal(0, 1.0, S.shape)                          # a different noisy sample of interactions
    u, s, vt = np.linalg.svd(obs, full_matrices=False)
    Q = np.linalg.qr(r.normal(size=(d, d)))[0]                   # training is identified only up to rotation
    return (u[:, :d] * np.sqrt(s[:d])) @ Q, (vt[:d].T * np.sqrt(s[:d])) @ Q
Uold, Vold = ev_train(1); Unew, Vnew = ev_train(2)
truth_top = np.argsort(-S, axis=1)[:, :10]
def recall10(Uq, Vidx, users=np.arange(0, n_u, 10)):
    top = np.argsort(-(Uq[users] @ Vidx.T), axis=1)[:, :10]
    return np.mean([len(set(a) & set(b)) / 10 for a, b in zip(top, truth_top[users])])
print(f"new users against new index (matched bundle): recall@10 {recall10(Unew, Vnew):.3f}")
print(f"new users against old index (mixed versions): recall@10 {recall10(Unew, Vold):.3f}")
for anchors in [50, 500]:
    idx = ev_rng.choice(n_i, anchors, replace=False)
    a, _, bt = np.linalg.svd(Vold[idx].T @ Vnew[idx])          # R = argmin ||Vold[idx] R - Vnew[idx]|| over rotations
    R = a @ bt
    print(f"old index aligned by Procrustes on {anchors:3d} anchor items: recall@10 {recall10(Unew, Vold @ R):.3f}")
```

| Customers and products | Share of the ten best products found |
|---|---|
| Both from the new version | 78.8 % |
| New customers, old products | 1.4 % |
| Old products turned, rotation from 50 anchors | 74.2 % |
| Old products turned, rotation from 500 anchors | 77.8 % |

Mixed versions are almost as bad as chance, and a rotation that is calculated in a fraction of a second repairs nearly everything.

**How many anchors?** They must point in all directions. If all anchors lie on one line, a rotation around this line changes none of them, and we cannot know it from them. For 64 dimensions we need at least about 64 independent anchors, and more because of the noise. In the program, the dimension is 24, so that 50 anchors are just enough and 500 are comfortable.

**The limit of the trick.** Our two trainings had learned the same thing. Real versions differ by more than a rotation, because the new one has learned something new, and no rotation can bring this into the old vectors. So the rotation is a bridge for some days and no replacement for calculating again. A second way prevents the problem in advance. When the new model is trained, an additional term in the loss keeps its vectors close to those of the old one, so that new queries can search in the old index. This is **backward-compatible training** (Shen et al., 2020). It costs some quality, because the new model is not free. A third way turns the vectors after *each* training into a fixed standard position, so that the users of the vector notice nothing.

### Offline or online?

When should a vector be calculated? A product vector is calculated in advance, because products change rarely. The vector of a search text must be calculated in the moment. For a customer vector, both are possible. Once per night is cheap, but the vector does not know this evening's clicks. After each click is fresh and expensive: with 10,000 clicks per second and 5 milliseconds of calculation each, $10{,}000\cdot0.005=50$ accelerators would always be busy.

The usual answer is a mixture. A vector for the long time comes from the night, and the last 50 clicks go as a list directly into the ranking model. The list brings the freshness, and the vector brings the memory. This also answers a question that is often asked at the end of an interview: “Should we update the customer vector after every click?” First ask what would become better. If the list already contains the click, usually very little.

### Watching vectors

One cannot see from a vector that it is wrong. But a few numbers help to notice that something has changed.

The average length of the vectors is the simplest. If it jumps from one day to the next, the model or its input has changed. The cosine between yesterday's and today's vector of the same product should be near 1 within one version. The common neighbours are the most telling: take some hundred products, look up the ten nearest products of each today and yesterday, and count how many are the same. If the neighbours of a shoe are completely different today, look closer. Finally, count the vectors that consist of zeros or are the default, because they come from products for which the calculation failed.

The length of a vector often contains popularity. The training raises the inner products of popular products with many customers, and the easiest way to do so is to make their vectors longer. If all vectors are scaled to length 1 afterwards, this information vanishes. Sometimes that is wanted, for example if similar products are searched, and sometimes it is not. Decide it before the training and not afterwards.

## Online learning versus online features

Two things are easily confused, because both are sold as “real time”. With **online features**, the model stays the same and its *inputs* are fresh. The model has learned what “6 shoe views in the last hour” means, and the 6 changes with each click. With **online learning**, the *model* itself changes, because its weights are corrected with each new result.

The first is safer. A wrong input spoils one decision. A wrong update of the model, caused for example by a broken log, spoils all later decisions, and one must be able to return to an earlier version. But some things cannot be expressed by inputs. A product that is new today has no trained row in the embedding table, and no fresh input changes this. So the usual order of steps is this: first fresh features, then frequent updates of small parts, such as rows of new products and the calibration, and complete training at fixed times (Chapter 75). Monolith, the system of ByteDance (2022), updates embedding tables within minutes. In return, it accepts that a failure loses some updates, because for recommendations a few lost clicks do little harm.

## Hand-engineered features and learned representations

“Deep learning makes features superfluous.” This is half true. A network finds combinations and similarities that people used to build by hand. But it can only use what it gets. Somebody must still decide that it sees the stock, the age of each click, and whether a product was really seen or only loaded. For a language model, this work has other names. How is a text divided into tokens (Chapter 33)? Which documents and tools are put into the prompt (Chapter 88)? These are decisions about inputs too.

**Trees or networks?** For a table with 30 columns and 100,000 rows, boosted trees are quick, robust and hard to beat. For billions of examples with product numbers, texts and lists, networks are better, because trees cannot learn embedding tables. A third kind has appeared in recent years. **TabPFN** is a network that was trained once on millions of invented tables. It gets a new table together with its known answers as *input* and predicts the missing answers directly, without any training on this table, much as a language model continues a pattern from its prompt. Version 2.5 (2025) is made for up to 50,000 rows and 2,000 columns. Its authors report results at or above those of tuned trees on a common collection of tests. For larger or quickly changing data, trees are still the first choice.

**Domain knowledge** is most valuable where data are few. For card payments, take “distance between two payments, divided by the time between them”. This is a speed. If a card pays in Milan and ten minutes later in a shop 2,000 kilometres away, the speed is 12,000 kilometres per hour, faster than any aeroplane. No learning is needed to understand this, and a model would need many examples to find the division by itself.

**Agents need features too.** An assistant that helps a customer gets a text with facts: the name, the open orders, the last complaint. This is a list of features in words, and it has all the problems of this chapter. The status of the order can be old. The same fact can come from two sources and differ. So give each fact its time (“as of 14:05”), decide which source wins, and record the complete text, so that a wrong answer can be explained later.

## A worked interview answer: features for product recommendations

“Which features would you use to recommend products?” A weak answer lists 30 names. A strong answer gives an order, so that the listener sees that nothing important has been forgotten. Three questions create this order.

*Whom does the feature describe?* The customer: favourite categories over 90 days, usual price, last actions as a list. The product: content vector, price, stock, smoothed click and purchase rates over an hour, a day and a month, share of returns. The situation: device, hour, page. And the *pair*, which beginners often forget: has she seen the product before, how similar is it to the products of this visit, how does its price compare with what she usually pays?

*How quickly does it change?* Stock and the clicks of this visit are updated with each event, rates every hour, preferences every night, and content vectors when a product is created.

*What can go wrong with it?* Rates are smoothed and calculated in time order. The stock must be fresh. New customers and products have default values that also occurred in the training. And three features get a daily comparison between service and training: price, stock and the clicks of the visit.

Then say what you would leave out at first, for example the photo vector, and how you would find out whether it is missing: by an ablation on later data, separately for new products.

## Worked design: will this person write a comment?

**Task.** “Predict how likely a user is to comment on a post. Concentrate on features and serving.” *(Reported: Reddit, PracHub, 2026. The numbers below are ours.)*

**Clarify.** What is the prediction used for? We assume that it is added to other predictions in order to sort the home page. So the order alone is not enough, and the number must be calibrated. There are 50 million users per day, 10,000 page requests per second at the peak with 300 candidates each, and 50 milliseconds for features and model together.

**The label.** A comment within 24 hours after the post was *seen* for at least one second. Comments are rare, perhaps 0.3 percent of the seen posts. A post that was loaded but never seen is no negative example, because the user had no chance to comment. We wait 24 hours, and then the example is complete. Deleted spam does not count as a comment.

**Features.** For the user: comments per seen post over 7 and 90 days, smoothed, the communities in which they write, and the last 50 actions as a list. For the post: comments in the last 10 and 60 minutes, age, length, content vector. For the pair: is the user a member of the community, have they written there before, how similar is the post to the last ten on which they commented? For the situation: device and hour.

The most dangerous feature is “number of comments”. In the training, one easily reads it from today's table instead of the table at the time of the request. A post with 5,000 comments today had 12 then. The model would learn that posts with many comments get comments, and in the service it would always see small numbers. So this feature is taken from the records.

**Speed.** The number of comments on a post changes within minutes, so it is calculated with each event, with tiles of one minute. The communities of a user change over weeks and are calculated at night. By our formula, a daily calculation of the 90-day rate costs practically nothing.

**Fetching.** Each request needs one row for the user (2 KB with the list) and 300 rows for posts (500 bytes each). At the peak, these are $10{,}000\cdot300=3$ million post rows per second, or 1.5 GB per second. The 100,000 newest and most popular posts cover perhaps 95 percent of them. They need only $100{,}000\cdot500$ bytes, which is 50 MB, so they lie in the memory of each server and are updated every 10 seconds. Then 150,000 rows per second go to the store. The features of the pairs are calculated in the server from the two rows.

**Time.** User and posts are fetched in parallel: 8 milliseconds, with a limit of 12. The pairs take 3 milliseconds and the model 15 for 300 posts at once. This makes 30 in the worst planned case and leaves 20 for bad moments. If the user row does not come, the model gets the sign “missing”, for which it was trained.

**Equal in training and service.** The record of each request contains all features. For one request in ten they are stored completely. At an average of half the peak, there are $10^4\cdot0.5\cdot86400\cdot0.1$ or about 43 million such requests per day. Of the 300 candidates, only the seen ones are kept, about 20 each with 600 bytes. This is 0.5 TB per day. All comments are kept, and only a part of the non-comments, each with its weight, so that the calibration can be corrected (Chapter 72).

**Release.** First the new model runs silently beside the old one, and we compare features and scores. Then it gets 1 percent of the requests. We watch the average prediction against the real rate for each community. If the store fails, a model with only the features of the server memory answers.

**What can go wrong?** The model may prefer posts that make people angry, because anger produces comments. This is no fault of the features. The *goal* must contain more than comments, for example complaints with a negative weight.

## Worked round: build the prediction service on your own machine

A newer kind of interview gives you an hour, a computer, and an AI assistant for programming. The following task is reported from DoorDash *(PracHub, 2026, in our wording)*. Build a small working system that predicts whether a delivery will be late. It must have a feature store, a registry of models and a prediction service as separate parts that talk through interfaces. The caller must not need to know which model answers or where the inputs are stored. The model itself may be a toy. Then keep the system running: change a feature and show that the prediction moves, and bring a new model into use without stopping the service. What happens with unknown restaurants, old features or a broken store?

**Begin with the interfaces.** In such a round, the temptation is to let the assistant write 500 lines at once. It is better to say first which calls exist. The feature store has `put` and `get`. The registry has `register`, `promote`, `roll_back` and `current`. The prediction service has a single call: the caller gives the task (“late”), the entity (the restaurant) and the facts that exist only in the moment (the distance), and gets a probability. Everything else is hidden.

**Then decide the hard cases before writing.** A model lists its inputs, and for each one a default value and an allowed age. If a value is missing or too old, the default is used, and the answer *says so*. If the caller forgets a fact that only the caller knows, this is an error, because no default can be right for a distance. If the store is unreachable, we still answer, with all defaults and a clear sign, because a rough estimate is better than none for a delivery time. For a payment we might decide the opposite.

**How does a new model go live without a stop?** Registered models never change. The registry only holds a pointer that says which version is live. The service asks for this pointer with each request, so moving it changes the next answer. Going back means moving the pointer back. (With many requests, the service would ask once per second and keep the answer, so that a change takes effect within a second.)

```python
import math

class FeatureService:                                            # process 1: newest values with the time at which they were written
    def __init__(self): self.rows, self.up = {}, True
    def put(self, kind, key, values, now): self.rows.setdefault((kind, key), {}).update({n: (v, now) for n, v in values.items()})
    def get(self, kind, key):
        if not self.up: raise ConnectionError("feature store unreachable")
        return self.rows.get((kind, key), {})

class Registry:                                                  # process 2: models never change; only the pointer "live" moves
    def __init__(self): self.models, self.live, self.previous = {}, {}, {}
    def register(self, task, version, inputs, predict):
        assert (task, version) not in self.models, "a version is never overwritten"
        self.models[task, version] = (inputs, predict)
    def promote(self, task, version):
        assert (task, version) in self.models
        self.previous[task], self.live[task] = self.live.get(task), version
    def roll_back(self, task): self.live[task] = self.previous[task]
    def current(self, task): return self.live[task], *self.models[task, self.live[task]]

class Inference:                                                 # process 3: the caller names a task and an entity, nothing else
    def __init__(self, features, registry): self.features, self.registry, self.log = features, registry, []
    def predict(self, task, kind, key, request, now):
        version, inputs, model = self.registry.current(task)     # inputs: name -> (default value, allowed age in seconds; None = comes with the request)
        try: stored = self.features.get(kind, key); state = "ok" if stored else "unknown entity"
        except ConnectionError: stored, state = {}, "store unreachable"
        used, replaced = {}, []
        for name, (default, max_age) in inputs.items():
            if max_age is None:
                if name not in request: return {"error": f"request needs {name}"}
                used[name] = request[name]
            else:
                value, written = stored.get(name, (None, -math.inf))
                fresh = value is not None and now - written <= max_age
                used[name] = value if fresh else default
                if not fresh: replaced.append(name)
        answer = {"id": len(self.log), "probability": round(model(used), 3), "version": version, "state": state, "replaced": replaced}
        self.log.append({**answer, "task": task, "key": key, "time": now, "inputs": used}); return answer

logistic = lambda z: 1 / (1 + math.exp(-z))
F, R = FeatureService(), Registry(); service = Inference(F, R)
inputs = {"open_orders": (5, 120), "usual_minutes": (20, 86_400), "distance_km": (None, None)}
R.register("late", "v1", inputs, lambda x: logistic(-4 + .15 * x["open_orders"] + .05 * x["usual_minutes"] + .3 * x["distance_km"]))
R.register("late", "v2", inputs, lambda x: logistic(-5 + .25 * x["open_orders"] + .05 * x["usual_minutes"] + .3 * x["distance_km"]))
R.promote("late", "v1"); F.put("restaurant", "roma", {"open_orders": 4, "usual_minutes": 18}, now=0)
ask = lambda now, key="roma", **more: service.predict("late", "restaurant", key, {"distance_km": 3, **more}, now)
print("quiet evening     ", ask(10))
F.put("restaurant", "roma", {"open_orders": 16}, now=20);  print("orders pile up    ", ask(30))
R.promote("late", "v2");                                   print("new version, live ", ask(40))
R.roll_back("late");                                       print("rolled back       ", ask(50))
print("stream has stopped", ask(1000)); print("unknown restaurant", ask(1000, key="new place"))
F.up = False;                                              print("store is down     ", ask(1010))
arrived_late = {0: 0, 1: 1, 2: 1}                                # results that become known later are joined by the id of the prediction
print("log joined with results:", [(service.log[k]["version"], service.log[k]["probability"], late) for k, late in arrived_late.items()])
assert ask(1020)["replaced"] == ["open_orders", "usual_minutes"] and service.log[0]["inputs"]["open_orders"] == 4
```

Go through the output. With 4 open orders, the probability of a late delivery is 0.168. When 16 orders have piled up, it is 0.55. The new version says 0.69 for the same situation, and after the return it is 0.55 again. At second 1,000, the number of open orders is older than the allowed 120 seconds, so the default 5 is used, and the answer lists the replaced input. An unknown restaurant and a broken store give the same number, 0.206, but different signs, and the person on duty needs exactly this difference.

The last lines show why every answer has a number and why the inputs are recorded. When it becomes known whether the delivery was late, the result is joined by this number, and one can compare the versions and train the next model with the inputs that were really used.

**What to say about the limits.** Our three parts are objects in one program, while the task wants separate processes. The interfaces would stay the same, and each call would travel over the network, which adds time limits and repeated attempts. With hundreds of models, the inputs of all models should be fetched in one question. The same call works for a fraud check of a customer, because task and kind of entity are parameters and not built in. And be ready to explain how you tested what the assistant wrote. The two assertions at the end are a beginning. A reviewer would also like to see a test for the forgotten distance.

## Research state, 2023–2026

**Codes with a meaning** instead of random numbers are used at large companies, among them Meta, YouTube and Snapchat. An open question is how to change the codes when the content model improves, without losing what the rows have learned. A new code for a product is a new address, and its old description stays behind.

**One vector per person for many models** saves work and creates a new dependency. If the vector changes, all 15 models change their behaviour. Methods that keep the vectors stable over several trainings are an active subject. Some turn them into a standard position after the training, as described above, and some add a term to the training.

**Platforms** such as Chronon (Airbnb, open source since 2024) let one write a definition once and derive the training data, the stream and the service from it.

**Vectors as features.** Orr et al. (2021) pointed out that classic feature stores do not answer the questions that one has about vectors: who made them, from which data, how good are they, and who uses them?

**Tables and large models.** Whether pretrained models for tables replace trees is being tested on more and larger collections. The results change quickly, so check the date of any comparison that you quote.

## Interview questions with model answers

**“What is a feature store and when would you not use one?”** A system in which each feature is defined once and delivered to both training and service, with the old values for training and the newest for the service. A small team with a few models does better without it. It reads from its database and records with each decision what the model saw.

**“How do you prevent training–serving skew?”** One definition for both sides, records of the features that the model really saw, training values as they were available at the time, and a daily comparison of some thousand decisions, row by row.

**“How do you represent a categorical feature with 100 million values?”** Frequent values get their own learned row. The others share rows, best by similar content and not by chance. New and very rare ones are described by their properties.

**“How do you handle a feature that is sometimes missing at serving time?”** With a sign “missing” and a model that has practised with such gaps. I count the gaps. For important groups there is a second model without them, and for risky decisions there is a rule.

**“Why smooth a click-through-rate feature?”** Because one click in two views says almost nothing. I add some views and clicks with the typical rate. With many real views, they no longer matter. I also give the model the number of views.

**“Should you update the user embedding after every click?”** Usually not. The long preferences change slowly, and the calculation is expensive. I give the ranking model the last clicks as a list, which is fresh and cheap.

**“Two teams both need spending over the last seven days. How do you avoid two versions?”** One definition in a registry, with an owner, tests and answers to the details: returned goods, time zone, beginning of the window. A team that needs something different creates a new feature with a new name.

**“Raw history or summary?”** Both. The last actions as a list for what somebody wants now, and sums or a vector for the long time.

**“Why is the offline store not used for serving?”** It is built for reading a few columns of billions of rows. The service needs all columns of one row within milliseconds. These need different orders on the disk.

## Hard interview questions with worked answers

**Q1 (target encoding). “A fraud model uses merchant-level fraud rate as a feature. It has AUC 0.96 in validation and 0.82 in production. The team computed the rate over the full training period. What went wrong?”** The rate contained the result of the payment itself and of later ones. For a shop with few payments, it almost *is* the answer. In production, this knowledge does not exist, and frauds are reported only weeks later. I calculate the rate for each payment from what was known at that time, including the delay of the reports, and smooth it. Then I test on a later period. I expect a value near 0.82 and not near 0.96. If it is clearly above 0.82, there is a second fault in the service.

**Q2 (embedding compatibility). “After deploying a new two-tower model, retrieval quality collapses in one region only. What is your hypothesis and how do you prevent it?”** In this region, the new model for the queries is probably reading the old index, because its copy was late. Both sides then speak different languages, and the results are almost random. I check the two versions and go back to the old query model there at once. For the future, model and index are one package with one version number. The service compares the numbers at each request and refuses a mixture. A region switches only when its complete package has arrived and some test queries give the right products.

**Q3 (fan-out). “A ranker needs 40 item features for 800 candidates; the online store has a p99 of 8 ms per multi-get of 50 keys. Design the fetch path for a 20 ms budget.”** All 40 values of a product stand in one row. So there are 800 rows in 16 questions at the same time. At least one is slower than 8 milliseconds in $1-0.99^{16}=15$ percent of the pages. After 6 milliseconds, I ask a second copy for the late ones, and at 12 I stop and use default values with a sign. In a simulation of this chapter, the second copy lowers the share of pages that need more than 12 milliseconds from 14 to 0.4 percent, for 3 percent more questions, if the two copies are not slow for the same reason. The most popular products lie in the memory of the server. If this covers 80 percent, only 160 rows and 4 questions remain, and the share of slow pages falls to 4 percent. If it is still too much, a small model first reduces 800 to 300 with features that the candidate search has brought along.

**Q4 (feature value). “A team wants to add 200 new features. How do you decide which to keep?”** I sort them into groups by source and price. For each group, I train with and without it, several times with different random starts, and compare on later data. Groups that bring nothing are dropped. For the others I compare the gain in money with the cost of calculation, memory, time and care. A single feature that is suspiciously strong is checked for a leak. The rest goes into an online test. In half a year I do the same with the *old* features, because some have become superfluous.

**Q5 (skew diagnosis). “A new model's AUC online matches offline, but revenue from the auction dropped. What do you check?”** The level of the probabilities. If a feature is always too high by the same amount, all scores rise, the order stays, and so does the AUC. An auction multiplies the bid by the probability, so all bids are wrong. I compare the average prediction with the real click rate, in total and for groups. Then I calculate the features of 10,000 records again and look for one whose difference is not zero on average. A random error would look different: the AUC would fall and the average would stay.

**Q6 (freshness). “Should this feature be computed in streaming or daily batch?”** I measure how fast it changes: the correlation of its values with those of one hour and one day before. If this is $\rho$, an old value costs $2(1-\rho)$ times the variance. For a correlation of 0.99 after a day, a night calculation costs 0.02, and that is enough. For 0.3 it costs 1.4, more than having no feature. Then I test it with the model: I train and test with artificially delayed values. If the gain of freshness is worth more than the stream costs, I build it.

**Q7 (serving design). “Design the prediction of how likely a user is to comment on a post, with the focus on features and serving.”** *(Reported: Reddit, PracHub, 2026.)* The worked design of this chapter gives the full answer. The points that I would not forget: a post counts only if it was really seen. The number of comments must be that of the moment and not of today. Popular posts lie in the memory of each server, so that only a small part goes to the store. The features of each decision are recorded for the training. And the predicted probability is compared with the real one, because it is added to other predictions.

**Q8 (platform). “Design a feature store for training and for quick online use. Include tests, automatic releases and reliability.”** *(Reported: Reddit, PracHub, 2025.)* I begin with the requirements: how many models, how many rows per second, how fresh, how much may be missing. Then the way of the data. Events go into a log. A nightly calculation and a stream produce values from the *same* definition, and both write to one log of results. From it come the offline store with all old values and the online store with the newest. The interface has two calls: “values for these customers now” and “values for these customers at these times”. The second uses the time of arrival.

For the releases, a change of a definition runs through small examples, a comparison of the stream with the nightly calculation for one past day, and a comparison with the old version. Then it runs for some days without being read. For reliability, each feature has limits for age and gaps. The online store has copies, popular rows lie in the memory of the servers, and each request has a time limit with default values. If the stream fails, the nightly value takes over, marked as old. I measure daily for some thousand requests whether service and training agree. Teams have quotas, so that one cannot fill the store for all. At the end I say what I would build first: the records and the registry, and the stream last.

**Q9 (too slow). “This feature takes 400 ms to compute, and the request budget is 30 ms. Now what?”** *(Listed as an interview topic.)* First I ask what it is worth. If it hardly helps, I drop it. Then I ask what it depends on. If only on the product, I calculate it when the product changes. If only on the user, I calculate it at night or after each visit. If on both, I look for a split: a vector for the user and one for the product, both in advance, and only their product in the moment. Or a small model learns to imitate it. As a last way, I calculate it in the background and use it from the next request on.

**Q10 (good offline, bad online). “A feature looks great in offline evaluation and hurts us in production. Where do you look first?”** *(Listed as an interview topic.)* First at time. Was the value really known at the moment of the decision, or was it calculated from later events or from today's table? I take 100 recorded decisions and compare the training value with the recorded one. If they are equal, I look at gaps: is the feature often missing or late in the service? Then at the feedback: does the feature measure something that our own system produces, such as clicks on what we show at the top? And at last at time to load: perhaps the feature is good, but the page became slower.

**Q11 (new items). “Half of our items are replaced every week. How do you design their representation?”** A row with a random number is useless here, because it has no time to learn, and its meaning changes when another item gets the same row. I describe items by content: a vector from picture and text, and codes from coarse to fine whose rows are shared by similar items. So a new item starts with what its relatives have learned. The first real clicks come in as smoothed rates, updated within minutes, with the average of the coarse code as a start. For the few items that live long and are seen often, I add a row of their own. I measure success separately for items younger than a day.

**Q12 (real-time feature store). “Design a feature store for the ranking of advertisements that serves fresh values within milliseconds and also builds correct training tables.”** *(Reported: Cognitiv, PracHub, 2026.)* I begin with the two calls, because they show the whole problem: “the newest values for these 300 entities” and “the values for these entities as they were available at these times”. Both must come from one definition. Events go into a log with two times, happened and arrived. A stream keeps tiles of one minute and one hour, and writes each new value once into a second log, from which the online and the offline store are filled. Late events correct the tile, and the correction gets its own time of writing, so that the training still sees what the service saw at the time. For a new feature, I calculate its past by replaying the event log with the same program, first for 1 percent of the customers. For quality, I measure for each feature the age, the share of gaps, and the share of rows that differ between record and recalculation. If the interviewer asks what breaks first at ten times the load, I answer: the machine with the most popular key, and then I describe caches, copies, and counting in each server before writing.

**Q13 (live models). “You promoted a new model version under live traffic and the predictions look wrong. What do you do, and how do you find the cause?”** *(Follow-up in a round reported from DoorDash, PracHub, 2026.)* I move the pointer back to the previous version at once, and search afterwards. This is possible because versions are never overwritten and the old one is still loaded. Then I take the recorded inputs of some hundred requests and run both versions on them. If the new version gives sensible numbers on these recorded inputs in my test environment and gave other numbers in the service, then the two environments differ, for example in the version of a library. If it gives the same strange numbers, the inputs or the model are at fault. I look at the signs in the answers: does the new version read a feature that is often missing or too old? I compare the distribution of each input with that of the training. For the next time, I let a new version first run silently beside the old one, then answer 1 percent of the requests, and I return automatically if the average prediction moves by more than an agreed amount.

## Exercises

**Exercise 73.1.** An item has 3 clicks in 20 impressions; the prior is Beta(1, 49). What is the smoothed CTR? What would it be with 300 clicks in 2,000 impressions?

*Solution.* $(3+1)/(20+50)=5.7$ percent, and $(300+1)/(2000+50)=14.7$ percent. The raw rate is 15 percent in both cases. With few views, the typical 2 percent pulls strongly, and with many hardly at all.

**Exercise 73.2.** A decayed counter with a half-life of 2 hours has value 5 at 10:00 and receives an event at 11:00. What is its value just after the event, and at 13:00?

*Solution.* At 11:00: $5\cdot2^{-1/2}+1=4.54$. Two hours later, half of it is left: 2.27.

**Exercise 73.3.** With 50 million distinct user IDs hashed into 100 million buckets, what fraction of users share a bucket with another user?

*Solution.* $1-e^{-0.5}=39$ percent.

**Exercise 73.4.** List three ways the "price" feature could differ between training and serving.

*Solution.* The unit: cents on one side and euros on the other. The time: the training uses the price at the end of the day and the service that of the moment, with a discount for one hour. A missing price: 0 on one side and “unknown” on the other. Others are the currency and rounding.

**Exercise 73.5.** An item tower update requires reindexing 800 million items; each embedding costs 0.2 ms of accelerator time. How long does reindexing take on 64 accelerators?

*Solution.* $8\cdot10^8\cdot0.0002=160{,}000$ seconds, divided by 64 are 2,500 seconds, or 42 minutes. Reading the pictures and texts and building the index come on top and often take longer.

**Exercise 73.6.** A feature's signal has a correlation time of 12 hours. What is the expected excess squared error, in units of the feature's variance, of an hourly batch with 30 minutes of lag, and of a daily batch with 2 hours of lag?

*Solution.* The correlation is $e^{-a/12}$ with $a$ in hours. Hourly: the age lies between 0.5 and 1.5. The average of $e^{-a/12}$ is $12\thinspace(e^{-0.5/12}-e^{-1.5/12})=0.920$, so the error is $2\cdot0.080=0.16$. Daily: the age lies between 2 and 26. The average is $\frac{12}{24}(e^{-2/12}-e^{-26/12})=0.366$, so the error is 1.27. This is worse than no value at all.

**Exercise 73.7.** Item embeddings of the old and new model differ by an exact rotation. How many anchor items are needed, in principle, to recover it in 64 dimensions, and why are more used in practice?

*Solution.* 64 independent ones. Write them as rows of a square matrix $V_1$ and the new vectors as $V_2$. From $V_1R=V_2$ follows $R=V_1^{-1}V_2$. If the anchors are dependent, some direction is not covered. For example, if all lie in a plane of the three-dimensional space, we cannot tell whether the third direction was mirrored. (For a pure rotation, 63 independent ones are already enough, because the last direction is then fixed.) In practice the vectors contain noise and real differences, so one uses some hundred of different kinds and tests the result on others.

### More practice, from easy to hard

All questions, numbers and solutions below are ours. The label “interview topic” marks subjects that public interview reports or guides name.

**Exercise 73.8 (easy).** Sort by speed: birth year, clicks of this visit, share of returned parcels of a seller, words of the search query, favourite brand.

*Solution.* Birth year is fixed. Share of returns and favourite brand are slow. The clicks of the visit are fast. The words of the query exist only in the moment.

**Exercise 73.9 (easy).** An embedding table has 20 million rows with 128 numbers of 4 bytes. How large is it? What changes if Adagrad stores one additional number per row?

*Solution.* 10.2 GB. One number per row adds only 0.08 GB. With one number for each weight, the memory would double.

**Exercise 73.10 (easy).** The stream 2, 7, 4, 6, 3 arrives, and the window has three values. Give the list of candidates and the maximum after each value.

*Solution.* (2), maximum 2. (7), maximum 7. (7, 4), maximum 7. The 6 deletes the 4: (7, 6), maximum 7. Now the 7 leaves and the 3 comes: (6, 3), maximum 6.

**Exercise 73.11 (easy).** A model gets the feature “average rating”, and new products have none. A colleague inserts 0. What does the model believe? Give two better ways.

*Solution.* It believes that new products are the worst of all. Better are the average of the category together with the number of ratings, or a separate sign “no rating yet”.

**Exercise 73.12 (easy).** 3 million rows per second are requested. How many reach the store with 80, 90 and 99 percent found in the memory of the servers?

*Solution.* 600,000, 300,000 and 30,000. The step from 90 to 99 saves a factor of ten.

**Exercise 73.13 (medium).** A feature has the correlation 0.8 between today and yesterday. Which error does yesterday's value have if it is used directly, and which if it is multiplied by 0.8? What is the error without the feature?

*Solution.* Directly: $2\cdot0.2=0.40$. Multiplied: $1-0.64=0.36$. Without it: 1. (All in units of the variance.) Below a correlation of 0.5, the direct use would be worse than nothing.

**Exercise 73.14 (medium).** A shop has 20 payments, 4 of them fraud. Calculate the leave-one-out share for a fraudulent and for an honest payment. How can a model exploit it?

*Solution.* $3/19=15.8$ percent and $4/19=21.1$ percent. Within the shop, the smaller number means fraud. With the shop's name or its size as a second feature, a tree can separate them perfectly in the training data.

**Exercise 73.15 (medium).** The numbers 0 to 999,999 are described by two tables with 1,000 rows each: quotient and rest by 1,000. Which rows does 734,210 get? How many numbers share the first row, how many the second, and how many both?

*Solution.* Rows 734 and 210. 1,000 numbers share the first, 1,000 the second, and none shares both. But 734,210 and 734,211 have the same first row by chance of the numbering. If the numbers have no order, this is a random relationship.

**Exercise 73.16 (medium).** A history has the products (1, 0), (0, 1) and (1, 1). The candidate is (2, 0). Calculate the attention weights from the inner products, and the weighted average.

*Solution.* The products are 2, 0 and 2. The weights are $7.39/(7.39+1+7.39)=0.468$, 0.063 and 0.468. The average is $(0.468+0.468,\ 0.063+0.468)=(0.937,0.532)$. The simple average would be (0.67, 0.67).

**Exercise 73.17 (medium).** A logistic model has the weight 2 for a feature. In the service, the feature is always 0.3 too low. The average of $p(1-p)$ is 0.1. By how much does the loss grow? What happens to the AUC and to the average prediction?

*Solution.* $\frac12\cdot4\cdot0.1\cdot0.09=0.018$. All scores fall by 0.6, so the order and the AUC stay the same. The average prediction falls by about $0.6\cdot0.1=0.06$, or 6 points.

**Exercise 73.18 (medium).** Popularity follows the law 1, 1/2, 1/3, … for 10 million products. Which share of the requests goes to the 10,000 most popular? How much memory do they need with 2 KB each?

*Solution.* $(\ln10^4+0.58)/(\ln10^7+0.58)=9.79/16.70=59$ percent, with only 20 MB.

**Exercise 73.19 (medium).** An event happened at 9:50 and arrived at 10:20. The decisions were at 10:00 and 10:30. The feature counts events of the last hour. In which decisions does the event count, and what does a join by the time of the event give?

*Solution.* At 10:00 it was unknown, so it does not count. At 10:30 it is known and lies within the hour from 9:30, so it counts. A join by the time of the event counts it in both, which is wrong for the first.

**Exercise 73.20 (medium).** You want the count of the last 24 hours, and tiles of one hour are stored. A request comes at 15:20. Which tiles and events are needed for the exact value? What does the simpler version with a rounded beginning count?

*Solution.* The window is from 15:20 yesterday to 15:20 today. Exact: single events from 15:20 to 16:00 yesterday, 23 full tiles from 16:00 to 15:00, and the running tile from 15:00 to 15:20. The simple version takes the full tile from 15:00 yesterday. So it covers 24 hours and 20 minutes. The length changes between 24 and 25 hours in the course of an hour. The training must do the same.

**Exercise 73.21 (medium).** A content vector is calculated by a language model for 200 million products with 300 tokens each. The price is assumed as 0.02 dollars per million tokens. 2 percent of the products change per day. Calculate the first cost and the cost per year. What does a change of the model cost?

*Solution.* $6\cdot10^{10}$ tokens cost 1,200 dollars. Per day, 24 dollars, and 8,760 per year. A new model means calculating all again, 1,200 dollars, plus the new index and the training of all models that use the vector. These are the real cost.

**Exercise 73.22 (hard).** Derive the best factor for an old value: minimize $\mathbb E[(x_{\text{now}}-cx_{\text{old}})^2]$ with variance 1, mean 0 and correlation $\rho$. What is the error?

*Solution.* Multiply out: $1-2c\rho+c^2$. The derivative $-2\rho+2c$ is zero for $c=\rho$. The error is $1-\rho^2$. For $c=1$ we get $2(1-\rho)$. The difference is $(1-\rho)^2$, so the shrinking always helps, and most for old values.

**Exercise 73.23 (hard).** Two rotated versions: the old vectors are $(1,0)$ and $(0,2)$, the new ones $(0,1)$ and $(-2,0)$. Find $R$ by $V_1^\top V_2$ and check it.

*Solution.* With rows as vectors, $V_1^\top V_2$ has the rows $(0,1)$ and $(-4,0)$. Its singular values are 4 and 1. The matrix is $\Sigma$ times a rotation, and $PQ^\top$ has the rows $(0,1)$ and $(-1,0)$. Check: $(1,0)R=(0,1)$ and $(0,2)R=(-2,0)$. Both fit. It is a rotation by 90 degrees.

**Exercise 73.24 (hard).** A new product shares the row of the coarse code with 5,000 others and has a row of its own that is still zero. How should its own row and the common one share the work while clicks arrive? Compare with smoothing.

*Solution.* At first only the common row speaks: “like the average of its relatives”. With each click, its own row learns the difference to them. A penalty on large values keeps it near zero as long as there are few clicks. This has the same effect as smoothing with the average of the group: with $n$ views, the own observation has roughly the weight $n/(n+n_0)$, where $n_0$ grows with the strength of the penalty. So codes with a meaning are a learned form of smoothing in several levels.

**Exercise 73.25 (hard, interview topic).** Build the training data for a fraud model that judges each payment at the checkout. Which times do you store, and how do you treat labels?

*Solution.* For each payment, store the time of the decision and all features that the model saw then. For features without records, join by the time at which each value was available. Labels come from complaints, which arrive up to 120 days later. So use only payments older than 120 days as “honest”, or correct for the delay. For each label, store when it was known, so that rates of shops can be calculated as of any day. Payments that were *blocked* have no label. A small random share of them must be let through, with a limit for the amount, or the model never learns whether blocking was right. The test period lies after the training period, with a gap of the length of the delay.

**Exercise 73.26 (hard, programming, interview topic).** Write a counter “number of events per customer in the last 60 minutes” for 100,000 events per second. How do you store little, what about late events, and which tests do you write?

*Solution.* For each customer, keep a ring of 60 numbers, one per minute, and the minute of the last update. When an event comes, set the skipped minutes to zero, and add one to the minute of the event if it is still in the window, also if the event is late. Drop repeated numbers of events with a small memory of the last ones. The sum of the ring is the answer. Memory: 60 small numbers per *active* customer, and customers without events for an hour are deleted. Divide customers over machines by a hash. Tests: an event exactly at the border, a gap of two hours, late and repeated events, a jump of the clock, and a comparison with a simple count over a list of all events.

**Exercise 73.27 (hard).** A ranking model uses the customer vector of another team. They want to deliver version 8 instead of 7 next Monday. What do you demand?

*Solution.* Both versions in parallel for at least four weeks, with the version in the name of the feature. Values of version 8 for the past of our training period, as they would have been available then. A comparison: how similar are the neighbours, how many customers have no vector? Then we train our model with version 8 and test it against the current one online. Only after this do we switch, and version 7 is deleted when no model reads it. If they cannot run both, a rotation to the space of version 7 is a possible bridge, after a test.

**Exercise 73.28 (hard).** The feature “clicks on the product in the last day” is the strongest of a recommender. After a year, 1 percent of the products get 80 percent of the views. Explain the connection and change the feature.

*Solution.* Products with many clicks are shown more, get more clicks, and so on. The feature measures how often we have shown something and not how good it is. Replace it by the ratio of real clicks to those that were expected at the shown places, smoothed. Give new products a small guaranteed number of views at random places, so that their quality can be measured at all. Watch the share of the top 1 percent as a guardrail. A small group of customers without this feature shows how strong the effect is.

**Exercise 73.29 (hard).** A daily comparison finds that 2 percent of the values of “stock” differ between service and training. The difference occurs only between 0:00 and 0:20. What is the likely cause? Is it harmful?

*Solution.* The nightly update runs in this time. The service still reads the old value, and the training joins the value of the new day, whose time is given as midnight although it arrived at 0:20. The cause is the use of the validity instead of the arrival. The harm for the whole model is small. For products that sell out at midnight, it is large. The repair is to join by the time of arrival. The pattern in time was the clue, so always show differences by hour and not only as a total.

**Exercise 73.30 (hard, design).** Your company wants a feature platform for 60 models. You have three engineers and a year. What do you build first, and what not at all?

*Solution.* First the records: each decision with its features and versions. This solves the largest problem, unequal values, for all models, and needs no new way of calculating. Second, a registry with definitions, owners and dates of deletion. It is hardly more than a checked file. Third, one common way for nightly features into the online store, because most features are slow. Fourth, the daily comparison. A stream comes only for the two or three features for which the measured correlation demands it. Not at all: an own database, an own language for definitions, or a complete replacement of the old programs. Teams move over one feature at a time, beginning with those that several teams have built twice. Success is measured by the number of double definitions removed and by the differences found.

**Exercise 73.31 (easy).** The typical click rate is 4 percent and we use $n_0=100$ invented views. A product has 30 clicks in 300 views. Calculate the smoothed rate once by the formula with invented clicks and once as a mixture of two rates.

*Solution.* With invented clicks: $\alpha=4$, so $(30+4)/(300+100)=8.5$ percent. As a mixture: the own rate of 10 percent has the weight $300/400=0.75$, and the typical rate has 0.25, so $0.75\cdot10+0.25\cdot4=8.5$ percent.

**Exercise 73.32 (medium).** A question is slow with probability 1 percent. A page asks 20 questions at the same time. Which share of the pages is slow? What is the share if every late question is also sent to a second copy that is slow independently with the same probability? And what if in 30 percent of the cases the second copy is slow for the same reason?

*Solution.* Without a second copy: $1-0.99^{20}=18.2$ percent. With an independent one, a question is slow only if both are, with probability 0.0001, so $1-0.9999^{20}=0.2$ percent. With a common cause in 30 percent of the slow cases, a question is slow with probability $0.01\cdot(0.3+0.7\cdot0.01)=0.00307$, and the page with $1-0.99693^{20}=6.0$ percent. The common cause destroys most of the gain. So place the second copy on another machine, in another rack, with another schedule for its maintenance.

**Exercise 73.33 (hard).** An old value with correlation $\rho$ is used, and the model may multiply it by a factor. Two plans exist: plan A delivers values that are always one hour old. Plan B delivers values that are fresh in half of the cases and two hours old in the other half, but the model does not know which. The correlation is $e^{-a/4}$ with $a$ in hours. Which plan is better? What changes if the model also gets the age as an input?

*Solution.* Plan A: $\rho=e^{-0.25}=0.779$, and the best error is $1-\rho^2=0.393$. Plan B without the age: the model has to use one factor $c$ for both cases. The average error is $1-2c\thinspace\bar\rho+c^2$ with the average correlation $\bar\rho=\frac12(1+e^{-0.5})=0.803$. The best factor is $\bar\rho$ and the error is $1-\bar\rho^2=0.355$. With the age as an input, the model uses the right factor in each case: the error is $\frac12\cdot0+\frac12(1-e^{-1})=0.316$. So B is slightly better here, and the age as an additional input is worth more than the choice between the plans. This is an argument for giving the model the age of important features.

**Exercise 73.34 (hard, programming).** Extend the prediction service of this chapter so that a new version first answers 5 percent of the requests. The same customer must always get the same version. How do you choose the requests, and what do you add to the record?

*Solution.* Take a number from a fixed hash of task, name of the experiment and customer number, divide it by the largest possible value, and give the new version to all customers whose number is below 0.05. A random choice at each request would let a customer jump between versions. The name of the experiment belongs into the hash, because otherwise the same 5 percent of the customers would be the testers of every experiment. In the registry, `current` gets the customer number and returns the version. The record already contains the version, and one adds the share that was valid at this time. Test: 100,000 customers give about 5,000 for the new version, with a standard deviation of $\sqrt{100000\cdot0.05\cdot0.95}=69$. The same customer asked twice gets the same version. And if the share is raised from 5 to 10 percent, all who had the new version keep it, because the limit only moves up.

### Check the small calculations of this chapter

The next program repeats the calculations that we did by hand. If a number in the text were wrong, one of the tests would fail.

```python
# The small hand calculations of this chapter.
import math
import numpy as np
near = lambda x, y, tol=6e-3: np.allclose(x, y, atol=tol, rtol=0); e, ln = math.exp, math.log
old = lambda r: 2 * (1 - r); assert near([e(-.75 / 6), old(e(-.75 / 6)), old(e(-1)), old(e(-(14 / 24) / 60)), old(.8), 1 - .8 ** 2, old(.99), old(.3)], [.88, .235, 1.264, .0194, .4, .36, .02, 1.4])
avg = lambda T, lo, hi: T / (hi - lo) * (e(-lo / T) - e(-hi / T)); assert near([avg(12, .5, 1.5), old(avg(12, .5, 1.5)), avg(12, 2, 26), old(avg(12, 2, 26))], [.920, .16, .366, 1.27])
assert near([ln(6), ln(101), ln(20001)], [1.79, 4.62, 9.90]) and near([5 * 2 ** -.5 + 1, (5 * 2 ** -.5 + 1) / 2], [4.54, 2.27])
def largest(xs, w):
    q, out = [], []
    for i, x in enumerate(xs):
        while q and xs[q[-1]] <= x: q.pop()
        q.append(i)
        if q[0] <= i - w: q.pop(0)
        out.append([xs[j] for j in q])
    return out
assert largest([5, 3, 4, 1], 3) == [[5], [5, 3], [5, 4], [4, 1]] and largest([2, 7, 4, 6, 3], 3) == [[2], [7], [7, 4], [7, 6], [6, 3]]
smooth = lambda k, n, a, s: (k + a) / (n + s); assert near([smooth(1, 2, 2, 40), smooth(5000, 1e5, 2, 40), smooth(3, 20, 1, 50), smooth(300, 2000, 1, 50)], [.071, .05, .057, .147], 6e-4)
share = lambda r: 1 - e(-r); assert near([share(1), share(.1), share(.5)], [.632, .095, .393], 6e-4) and divmod(123456, 10000) == (12, 3456) and divmod(734210, 1000) == (734, 210)
assert near([1e8 * 64 * 4 / 1e9, 2e7 * 128 * 4 / 1e9, 2e7 * 4 / 1e9, 1e9 * 1024 * 4 / 1e12, 1e9 * 256 / 1e12], [25.6, 10.24, .08, 4.096, .256]) and near([2 / 9, 3 / 9, 3 / 19, 4 / 19], [.22, .33, .158, .211])
def attend(H, c): w = np.exp(H @ c); w /= w.sum(); return w, w @ H
H = np.array([[1, 0], [0, 1], [1, 1.]]); w, m = attend(H, np.array([2., 0])); assert near(w, [.468, .063, .468], 6e-4) and near(m, [.937, .532], 6e-4)
assert near([.5 * .16 * .25, .5 * 4 * .1 * .09, 2 * .3 * .1], [.02, .018, .06]) and near([1 - .99 ** 10, 1 - .99 ** 16, 1 - .99 ** 4], [.096, .149, .039], 6e-4)
assert [5000 * 500, 2_500_000 // 10, 800 // 50, 10000 * 300] == [2_500_000, 250_000, 16, 3_000_000] and near([3e6 * 500 / 1e9, 1e5 * 500 / 1e6, 1e4 * .005], [1.5, 50, 50])
zipf = lambda m, n: (ln(m) + .577) / (ln(n) + .577); assert near([zipf(1e6, 1e9), zipf(1e7, 1e9), zipf(1e4, 1e7)], [.676, .784, .586]) and near(sum(1 / k for k in range(1, 10001)) / sum(1 / k for k in range(1, 10 ** 6 + 1)), zipf(1e4, 1e6), 1e-3)
# Rotated versions and the rotation that brings them together.
turn = np.array([[0, 1], [-1, 0.]]); u, items = np.array([1, 0.]), np.array([[.9, .1], [.1, .9]]); assert near(items @ u, (items @ turn) @ (u @ turn)) and near(items @ (u @ turn), [.1, .9])
A, B = np.array([[1, 0], [0, 2.]]), np.array([[0, 1], [-2, 0.]]); P, S, Qt = np.linalg.svd(A.T @ B); R = P @ Qt; assert near(S, [4, 1]) and near(A @ R, B) and near(R, turn)
assert near([1e9 * .0002 / 64 / 60, 8e8 * .0002 / 64 / 60, 2e8 * 300 / 1e6 * .02, 1200 * .02 * 365, 1e8 * 500 / 1e6 * .1], [52.1, 41.7, 1200, 8760, 5000], .05) and near([1e4 * .5 * 86400 * .1 / 1e6, 43.2e6 * 20 * 600 / 1e12], [43.2, .518])
hour = lambda h: np.array([math.cos(2 * math.pi * h / 24), math.sin(2 * math.pi * h / 24)]); assert near([np.linalg.norm(hour(23) - hour(1)), np.linalg.norm(hour(12) - hour(1))], [.518, 1.983], 6e-4)
V = np.array([[1, 0], [2, 0], [0, 1.]]); assert (V[0] @ V[1] + V[0] @ V[2] + V[1] @ V[2]) == 2 == ((V.sum(0) ** 2).sum() - (V ** 2).sum()) / 2
# Best factor for an old value, attention, smoothing as a mixture, slow answers, speed, and the price of a language model per page.
assert near([1 - e(-1) ** 2, 400 * 50 / 1000, 1 + 1 - 2 * .5], [.865, 20, 1]) and near(np.array([0, 1, 0]) @ np.array([[.3, .8], [-.5, .2], [.9, .1]]), [-.5, .2]) and near(ln(41), 3.71)
h23, h1 = hour(23), hour(1); assert near(h23, [.966, -.259], 6e-4) and near(h1, [.966, .259], 6e-4) and near([-ln(1e-6), 24.6 / 18.1], [13.8, 1.36], .05)
own = lambda n, n0, rate, typical: (n * rate + n0 * typical) / (n + n0); assert near([own(2, 40, .5, .05), own(300, 100, .1, .04)], [.0714, .085], 1e-4)
assert near([1 - .99 ** 20, 1 - .9999 ** 20, .01 * (.3 + .7 * .01), 1 - (1 - .00307) ** 20], [.182, .002, .00307, .0596], 6e-4)
rb = (1 + e(-.5)) / 2; assert near([e(-.25), 1 - e(-.5), rb, 1 - rb ** 2, .5 * (1 - e(-1))], [.779, .393, .803, .355, .316], 6e-4) and near([2000 / (10 / 60), math.sqrt(1e5 * .05 * .95)], [12000, 68.9], .05)
assert near([500 * 500 * .10 / 1e6, 1e12 * 200 / 1e12, 1e4 * .005, 2e8 * .0005, 2e8 * .00005, 12 + 3 + 15], [.025, 200, 50, 1e5, 1e4, 30])
print("all small examples of this chapter: passed")
```

## Fundamentals and follow-up

### Feature freshness and parity

**Fundamentals.** The feature is the number of clicks in the previous 24 hours. An example occurs at noon Wednesday. Does a click at 1 p.m. Wednesday belong to its feature?

**Follow-up.** The store refreshes every 15 minutes. Describe how to test whether a backfilled training feature matches the online feature.

### Worked solutions

**Fundamentals.** No. The decision was made at noon, and at that time nobody could know a click from 1 p.m. The window goes from noon on Tuesday to noon on Wednesday.

**Follow-up.** Record for some thousand requests the value that the service used, together with the time and the version of the store. Then calculate the same values from the events, with the same rule: only events that had arrived before the last update of the store. Compare them row by row. Look especially at requests shortly before and after an update, at late events, and at customers without any event.

## Further reading

Heng-Tze Cheng et al., "Wide & deep learning for recommender systems" (DLRS 2016), and Ruoxi Wang et al., "DCN V2" (WWW 2021), present explicit and learned crosses. Guorui Zhou et al., "Deep interest network for click-through rate prediction" (KDD 2018), introduces attention over behaviour sequences. Kilian Weinberger et al., "Feature hashing for large scale multitask learning" (ICML 2009), analyses hashing. Daniele Micci-Barreca, "A preprocessing scheme for high-cardinality categorical attributes" (SIGKDD Explorations 2001), introduces smoothed target encoding, and Liudmila Prokhorenkova et al., "CatBoost: unbiased boosting with categorical features" (NeurIPS 2018), analyses its leakage and the ordered remedy. Yantao Shen et al., "Towards backward-compatible representation learning" (CVPR 2020), addresses embedding compatibility. The Feast and Uber Michelangelo documentation describe production feature stores. Chapter 54 covers recommender embeddings, and Chapter 11 the calibration of model outputs consumed as features. For the theory added in this edition: Peter Schönemann, "A generalized solution of the orthogonal Procrustes problem" (Psychometrika, 1966); Yantao Shen et al., "Towards backward-compatible representation learning" ([arXiv:2003.11942](https://arxiv.org/abs/2003.11942)); Laurel Orr et al., "Managing ML pipelines: feature stores and the coming wave of embedding ecosystems" ([arXiv:2108.05053](https://arxiv.org/abs/2108.05053)); and Zhuoran Liu et al., "Monolith" ([arXiv:2209.07663](https://arxiv.org/abs/2209.07663)).

**Primary course material (Appendix E).** [D01: Machine Learning Systems, Volume I: Introduction to Machine Learning Systems](source:D01); [D08: Recommendation and ranking systems papers](source:D08).

*Added in December 2026.* Read as full pages or detailed summaries: Zheng et al. (Meta), [Enhancing embedding representation stability in recommendation systems with semantic ID](https://arxiv.org/abs/2504.02137) (2025); [DV365: extremely long user history modeling at Instagram](https://arxiv.org/abs/2506.00450) (2025); Stripe, [Shepherd: how Stripe adapted Chronon](https://stripe.dev/blog/shepherd-how-stripe-adapted-chronon-to-scale-ml-feature-development) (2024); Snap, [Semantic IDs for recommender systems at Snapchat](https://arxiv.org/abs/2604.03949) (2026). Read as abstracts and search extracts: Singh et al. (YouTube), [Better generalization with semantic IDs](https://arxiv.org/abs/2306.08121) (2023); the music study [Semantic IDs for music recommendation](https://arxiv.org/abs/2507.18800) (2025); [Orthogonal low rank embedding stabilization](https://arxiv.org/abs/2508.07574) (2025); [TabPFN-2.5](https://arxiv.org/abs/2511.08667) (2025); Airbnb, [Chronon](https://github.com/airbnb/chronon). The questions marked as reported come from PracHub: [feature store with tests and releases](https://prachub.com/interview-questions/design-a-feature-store-with-ci-cd-and-reliability) and [prediction of comments](https://prachub.com/interview-questions/design-a-comment-likelihood-prediction-system-with-a-focus-on-feature-and-model-serving) (both Reddit), [real-time feature store](https://prachub.com/interview-questions/design-a-real-time-feature-store) (Cognitiv), and [late-delivery prediction service](https://prachub.com/interview-questions/real-time-late-delivery-prediction-system-with-feature-store-and-model-registry) (DoorDash). Their origin was not verified, and the wording here is ours. The questions listed as interview topics follow a [guide by techinterview.org](https://www.techinterview.org/post/3233477290/feature-store-interview-point-in-time-joins/).

