# Feature systems, embeddings, and representation platforms

It is noon. A model has to decide which shoes to show to Anna. It would like to know how many shoes Anna has looked at in the last hour. This number is an input of the model, a **feature**. Somebody must calculate it from Anna's clicks, store it, and bring it to the model within a few milliseconds.

Three weeks later, the model is trained again. The training needs the same number: how many shoes had Anna looked at *at noon three weeks ago*, as far as the system knew then? If the training gets another number than the service had, the model learns something that will not be true in use. This happens easily, and no error message appears.

This chapter follows features from the click to the decision. How quickly must a number be updated? How do we turn a price, a category, a history or a picture into something that a model can use? How do we keep the training and the service equal? And what happens when a vector that was made by one model is read by another?

## Feature classes by time scale

### Four speeds

The most useful question about a feature is how fast it changes.

**Fixed** features hardly ever change: the category of a product, the country of a customer. **Slow** ones change over days: the favourite brands, the share of returned parcels of a seller. They are calculated once per night. **Fast** ones change within minutes: the clicks of this visit, the number of payments with this card in the last ten minutes. They are updated with each event. And some exist **only in the moment** of the request: the search text, the hour, the distance between this customer and this restaurant. The last example depends on two things, so it cannot be calculated in advance for all pairs. With 10 million customers and 100,000 restaurants, there would be a trillion.

Each speed has its own way of calculation and its own mistakes. So write down for each feature how old it may be. After this time it counts as *missing*. This limit is called the **time to live**. An old value that looks new is worse than an honest gap.

### How much staleness costs

Can we calculate how fresh a feature must be? Think of a quantity $x$ that goes up and down around an average, such as somebody's interest in shoes. Let its variance be 1. Two values with the time $a$ between them have the correlation $\rho(a)$. It is 1 for $a=0$ and falls towards 0.

If we use the old value instead of the current one, the average squared error is

```math
\mathbb E\big[(x_{\text{now}}-x_{\text{old}})^2\big]=1+1-2\rho(a)=2\big(1-\rho(a)\big).
```

(Multiply out the square: each of the two variances is 1, and the product term is the correlation.) Suppose that the correlation falls like $e^{-a/6}$ with $a$ in hours. After 45 minutes it is 0.88, and the error is 0.24. After six hours it is 0.37, and the error is 1.26.

Now compare with using *nothing*. Then we take the average for everybody, and the error is the variance, 1. So as soon as the correlation is below one half, the old value does more harm than good, if we trust it fully. The best use is in between: multiply the old value by $\rho(a)$. Then the error is $1-\rho(a)^2$, which is never above 1. A model learns this by itself, but only if it sees equally old values in the training.

A calculation that runs every $T$ hours and takes $L$ hours delivers values with an age between $L$ and $L+T$, on average $L+T/2$. The laboratory compares three ways for a quantity with a correlation time of six hours.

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

| Calculation | Average age | Error |
|---|---|---|
| Once per day, ready after 2 hours | 857 minutes | 1.65 |
| Every hour, ready after 15 minutes | 45 minutes | 0.23 |
| With each event, 1 minute delay | 1 minute | 0.006 |

For this quantity, the daily calculation is worse than nothing. If the correlation time were 60 days, the daily one would cost 0.02, and nobody needs a stream. So measure how fast the feature changes before building anything: calculate its correlation with itself one hour, one day and one week later.

## Numerical features

### Making numbers comfortable for a model

Most products cost between 5 and 100 euros, and a few cost 20,000. In a neural network, the few large numbers dominate every sum. The logarithm $\ln(1+x)$ helps: 5 becomes 1.8, 100 becomes 4.6 and 20,000 becomes 9.9. Another way divides the values into **bins** with equally many products, and the model sees only the number of the bin. Then subtract the mean and divide by the standard deviation. Calculate both from the training data *once* and store them with the model. If the service calculated them from today's data, the same price would mean something different every day.

Decision trees do not need this. They only ask “is the price above 40?”, and the answer does not change if all prices are replaced by their logarithms.

### Hours and other circles

The hour is a number from 0 to 23. But 23 o'clock and 1 o'clock are only two hours apart, while the numbers differ by 22. Put the hours on a circle: the hour $h$ gets the angle $\varphi=2\pi h/24$ and the two features $\cos\varphi$ and $\sin\varphi$. The distance between the points of 23 and 1 o'clock is 0.52, and between 12 and 1 o'clock it is 1.98. Now near hours have near points. The same works for weekdays and months. A tree does not need it, but it needs one more cut to join late evening and early morning.

### Counting over time

How often has Anna looked at shoes? The number for the last hour shows what she wants now, and the number for the last 90 days shows what she likes in general. Give the model both. If Anna has 6 views in the last hour and 9 in the last 90 days, the two numbers together say “this is new”.

**A counter that forgets.** Windows have a hard edge: an event counts fully for 60 minutes and then not at all. A softer way lets each event lose value over time. With the rate $\lambda$, an event that is $s$ hours old counts $e^{-\lambda s}$. It has lost half of its value after $\ln2/\lambda$ hours. For this, we need not store the events. If the counter had the value $c$ at the time of the last event, then all its parts have been multiplied by the same factor since then. So

```math
c\leftarrow c\thinspace e^{-\lambda(t-t_{\text{last}})}+1.
```

Two stored numbers are enough, the value and the time. An example with a half-life of two hours: the counter has the value 5 at 10:00. At 11:00, a new event comes. One hour is half of a half-life, so the factor is $2^{-1/2}=0.71$, and the new value is $5\cdot0.71+1=4.54$.

**Exact windows.** For the sum of the last hour, keep the events of the hour, add each new one and subtract each one that becomes too old. This works because an addition can be undone. The *largest* payment of the last hour is harder. When the largest one leaves, which is the next largest?

Keep a list of candidates only. When a new value arrives, all smaller values before it can be deleted: they will leave the window earlier and are smaller, so they can never be the largest again. The list is therefore always sorted from large to small, and its first entry is the answer. Take a window of three values and the stream 5, 3, 4, 1. After 5 and 3, the list is (5, 3). The 4 deletes the 3, so (5, 4). Then the 5 is too old and leaves, and the 1 is added: (4, 1). The largest is 4. Each value is added once and deleted at most once, so the average work per event is constant.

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

**Long windows with much traffic.** A shop has 50,000 events per month. Its number of payments in the last 7 days would need some ten thousand events for each question. So one stores finished partial sums, **tiles**: one for each full day and one for each full hour. A question for the last 7 days takes the full days in the middle, full hours at both ends, and single events only for the rest. In our laboratory, 93 values are read instead of 11,648, and the result is exact. Many systems round the *beginning* of the window to a full hour. Then the edge needs no single events. In the laboratory, this changes the count by 0.4 percent. This is harmless, if the training rounds in the same way.

**When is an hour finished?** Events come late. If the tile for 11 to 12 o'clock is closed at 12:00:00, all late events are lost. If we wait for ever, there is never a final value. So the stream carries a **watermark**: a statement such as “I think that all events up to 11:55 have arrived”. It is usually the newest time seen minus a fixed reserve. Measure the delay to choose the reserve. If 98 percent of the events arrive within one minute and 99.5 percent within ten, decide what is worth more, nine minutes or 1.5 percent of the events. For the online value, one normally shows the open tile at once and corrects it later. What arrives after the reserve is counted separately, so that one sees if it becomes more.

Stripe described in 2024 how it calculates such tiles in a stream, so that 99 percent of the features are at most 150 milliseconds old. A model for fraud in bank transfers uses more than 200 of them.

### Rates from few observations

One product was shown twice and clicked once. Another was shown 100,000 times and clicked 5,000 times. Their click rates are 50 and 5 percent. Nobody believes that the first is ten times better. One click says almost nothing.

We bring in what we know from other products. Typical rates are around 5 percent. We pretend that each product has already been shown 40 times with 2 clicks, before its real history begins. The first then has $(1+2)/(2+40)=7.1$ percent, and the second $(5000+2)/(100000+40)=5.0$. This is **smoothing**.

There is a theory behind these invented observations. Assume that the true rates of all products follow a Beta distribution, whose density is proportional to $p^{\alpha-1}(1-p)^{\beta-1}$. After $k$ clicks in $n$ views, multiply it by the probability of this observation, which is proportional to $p^k(1-p)^{n-k}$. The result is proportional to $p^{k+\alpha-1}(1-p)^{n-k+\beta-1}$. This is again a Beta distribution, with $\alpha+k$ and $\beta+n-k$. Its mean is

```math
\hat p=\frac{k+\alpha}{n+\alpha+\beta}.
```

So $\alpha$ plays the part of clicks and $\alpha+\beta$ the part of views that we have added. How many should it be? If the rates of the products differ little, many; if they differ strongly, few. Estimate it from the products with many views. A finer version uses the average of the *category* instead of the average of all.

Give the model the number of views $n$ as a second feature. Then it knows how much the rate is worth. In the laboratory, we choose the best 200 of many products. By the raw rate, the chosen ones have a true rate of 5.0 percent, because we have chosen the lucky ones with a middle value of 3 views. By the smoothed rate, it is 8.7. Perfect knowledge would reach 11.9.

## Categorical features, embeddings, and hashing

### From a name to a vector

“Red”, “blue” and “green” are not numbers. If there are few values, one gives each its own column with 0 or 1 (**one-hot**). With 100 million customers, this is a vector with 100 million places. Multiply it by a matrix with 100 million rows, and the result is simply the row of this customer. So one skips the multiplication and reads the row. This table of rows is an **embedding table**, and each row is a short list of learned numbers, for example 64.

The table is large: $10^8\cdot64\cdot4$ bytes are 25.6 GB. But each training example uses only one row. So only a few rows change in each step, and the table can be divided over many machines (Chapter 54).

Not everything deserves its own row. A row that was seen five times has hardly moved from its random start. For such rare values, use a common row “rare” or, better, properties such as category and price. A row for each popular product is valuable, because it learns what no property says: that this shoe is simply loved. But it says nothing about a new product.

How long should a row be? A longer row can describe more, but each number must be learned. A product with five clicks cannot fix 64 numbers. In practice one tries 16, 32, 64 and 128, looks at the quality on later data, and takes the smallest that is almost as good. The memory grows in proportion. Frequent products can get longer rows than rare ones.

Be careful with one sign of trouble. Sometimes the rows of all products lie almost in the same few directions, although they have 128 numbers. Then the other numbers are wasted. Calculate the singular values of the table: if ten of them contain 99 percent of the sum of squares, a much shorter row would do, or the training has a fault.

### Sharing rows

New products arrive every minute, and a table has a fixed size. The **hashing trick** calculates a row number from the name with a fixed function that looks random. No list of names is necessary. The price is that some names share a row.

How many? With $n$ names and $m$ rows, a certain other name falls into my row with probability $1/m$. All $n-1$ others miss it with probability $(1-1/m)^{n-1}\approx e^{-n/m}$. So a share of $1-e^{-n/m}$ of all names has a neighbour in its row. With as many rows as names, it is 63 percent, and with ten times as many still 9.5 percent.

What does sharing cost? The row is trained by all its names together. If a product with 1,000 clicks shares with one that has 10, the row is almost completely that of the first. The large product loses nothing, and the small one gets a wrong description. The bad case is two *large* products in one row. Both are described by their mixture. So give the frequent names their own rows and hash only the rest.

Another remedy uses two different hash functions with two tables and adds the two rows. Two products that share in the first table almost never share in the second. A related trick divides the number of the product: number 123,456 becomes 12 and 3,456 (divide by 10,000 and take the rest). With two tables of 10,000 rows, 100 million products each get a different *pair* of rows.

### Codes with a meaning

A random hash puts a red running shoe and a frying pan into the same row. Could we arrange that *similar* products share? This idea has become common since 2023 under the name **semantic IDs**.

A model for pictures and texts first gives each product a content vector. Then the vectors are described by codes, as in the residual quantization of Chapter 82. The first code names the nearest of, say, 2,048 typical vectors. The difference to it is described by a second code, what then remains by a third, and so on. The codes go from coarse to fine. A running shoe may be (5, 17, 3), where 5 stands for something like “shoes”, 17 for “running” and 3 for “light red ones”. The names are ours. The machine knows only numbers.

Now each *beginning* of the code gets a row: (5), (5, 17) and (5, 17, 3). The three rows are added. A new red running shoe has no history, but the rows (5) and (5, 17) have been trained by thousands of other shoes.

Our laboratory shows the effect with invented data. The task is to guess the click rate of products that have never been shown.

```python
# Laboratory: codes with a meaning, windows built from tiles, missing features, and importance that misleads.
import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
rng = np.random.default_rng(7373)

# 1. 20,000 items; similar content means similar click rates. Predict the rate of NEW items that share a bucket with old ones.
n, topics = 20_000, 60
center = rng.normal(0, 1, (topics, 8)); topic = rng.integers(0, topics, n); X = center[topic] * 2 + rng.normal(0, .6, (n, 8))
rate = 1 / (1 + np.exp(-(-3 + 1.0 * rng.normal(0, 1, topics)[topic] + X[:, 0] * .3 + rng.normal(0, .3, n))))
views = np.minimum(rng.zipf(1.5, n) * 20, 20_000); clicks = rng.binomial(views, rate); new = rng.random(n) < 0.2; old = ~new
def by_bucket(b, m):                                            # rate of the old items in the same bucket, pulled to the average
    c, v = np.bincount(b[old], clicks[old], m), np.bincount(b[old], views[old], m); p0 = clicks[old].sum() / views[old].sum()
    return ((c + 200 * p0) / (v + 200))[b]
k1 = KMeans(32, n_init=2, random_state=0).fit(X); r1 = X - k1.cluster_centers_[k1.labels_]
k2 = KMeans(32, n_init=2, random_state=0).fit(r1); code = k1.labels_ * 32 + k2.labels_
err = lambda p, s: np.sqrt(np.mean((np.log(p[s] / (1 - p[s])) - np.log(rate[s] / (1 - rate[s]))) ** 2))
for name, p in (("one average for all", np.full(n, clicks[old].sum() / views[old].sum())), ("random hash, 1,024 buckets", by_bucket(rng.integers(0, 1024, n), 1024)),
                ("first code (32)", by_bucket(k1.labels_, 32)), ("both codes (1,024)", by_bucket(code, 1024))):
    print(f"{name:28s} error of the log-odds for new items {err(p, new):.3f}")

# 2. Events of one customer in the last 7 days. Exact reading against tiles of one hour and one day.
now = 30 * 86400; ev = np.sort(rng.uniform(0, now, 50_000)); start = now - 5000 - 7 * 86400; t = now - 5000      # a request at an odd time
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
def data(m): F = rng.normal(0, 1, (m, 4)); F[:, 1] = .7 * F[:, 0] + .7 * F[:, 1]; return F, rng.random(m) < 1 / (1 + np.exp(-(-1.5 + 1.2 * F[:, 0] + .6 * F[:, 1] + .4 * F[:, 2])))
A, ya = data(60_000); B, yb = data(60_000); gone = rng.random(len(B)) < .3; B0 = B.copy(); B0[gone, 0] = 0
def with_flag(F, miss): G = F.copy(); G[miss, 0] = 0; return np.c_[G, miss, G * miss[:, None]]
plain = LogisticRegression().fit(A, ya); drop = rng.random(len(A)) < .3; flag = LogisticRegression(max_iter=500).fit(with_flag(A, drop), ya)
s = lambda p: f"log loss {log_loss(yb, p):.4f}, AUC {roc_auc_score(yb, p):.4f}"
print("nothing missing:             ", s(plain.predict_proba(B)[:, 1])); print("30% replaced by 0:           ", s(plain.predict_proba(B0)[:, 1])); print("trained with flag and gaps:  ", s(flag.predict_proba(with_flag(B, gone))[:, 1]))

# 4. Two copies of the same information. Shuffling one of them against leaving it out.
z = rng.normal(0, 1, 40_000); F = np.c_[z + rng.normal(0, .1, 40_000), z + rng.normal(0, .1, 40_000), rng.normal(0, 1, 40_000)]; y = rng.random(40_000) < 1 / (1 + np.exp(-(1.5 * z + .5 * F[:, 2])))
tr, te = slice(0, 20_000), slice(20_000, None); m = LogisticRegression().fit(F[tr], y[tr]); base = roc_auc_score(y[te], m.predict_proba(F[te])[:, 1])
for j, name in enumerate(("copy 1", "copy 2", "other")):
    P = F[te].copy(); P[:, j] = rng.permutation(P[:, j]); keep = [i for i in range(3) if i != j]; m2 = LogisticRegression().fit(F[tr][:, keep], y[tr])
    print(f"{name}: AUC falls by {base - roc_auc_score(y[te], m.predict_proba(P)[:, 1]):.3f} when shuffled, by {base - roc_auc_score(y[te], m2.predict_proba(F[te][:, keep])[:, 1]):.3f} when left out")
```

| Products share a row by | Error for new products |
|---|---|
| All together, one average | 1.36 |
| Random hash with 1,024 rows | 1.44 |
| First code, 32 rows | 0.96 |
| Both codes, 1,024 rows | 0.54 |

With the same number of rows, the meaningful codes have little more than a third of the error. The random hash is even worse than one average for all, because it learns chance from its few neighbours.

Meta described the use for advertisements in 2025. Its numbers show why the topic matters. 0.1 percent of the advertisements get a quarter of all views, and 94 percent together get another quarter. And after six days, half of all advertisements have been replaced by new ones. A row for a random hash therefore constantly changes its meaning. With the codes, the prediction error for new advertisements fell by 0.41 percent compared with random hashing, and by 0.05 percent for all. Online, the main measure rose by 0.15 percent. Such percentages look tiny and are large for a system of this size. In addition, two versions of the same model differed less from each other.

The method has a condition. If the similarity of the content does not say much about the clicks, sharing by content does not help. A study on music found an advantage over random numbers, but none when other facts about the songs were given too.

### Combinations

“Umbrella” is interesting, and “rain” is interesting, and both together much more. A linear model can use this only if we give it the **cross** “umbrella and rain” as a separate feature. The Wide & Deep model (2016) combines such crosses, which learn single facts by heart, with a neural network that generalizes. A pair that never occurred in the training has no weight, though. **Factorization machines** solve this. Each value has a vector, and the weight of a pair is the product of the two vectors. “Umbrella” is $(1,0)$, “rain” is $(2,0)$ and “city” is $(0,1)$. Then umbrella and rain get 2, and both pairs with city get 0. The weight of a new pair follows from what the two have learned with others. For many values one need not calculate all pairs, because

```math
\sum_{i< j}v_i\cdot v_j=\frac12\Big(\Big\Vert\sum_iv_i\Big\Vert^2-\sum_i\Vert v_i\Vert^2\Big).
```

(The square of the sum contains each pair twice and each value once with itself.) In our example, the sum is $(3,1)$ with the squared length 10, the single squares are 1, 4 and 1, and half of $10-6$ is 2. Newer networks form such products over several layers (Chapter 54). Trees find combinations by asking two questions one after the other. So the choice of features depends on the model.

## Target encoding and its leakage trap

### A feature that contains the answer

There are a million shops, and we want to recognize fraud. A natural feature is: “which share of the payments at this shop was fraud?” The name is replaced by an average of the result. This is **target encoding**. It is short and strong, and it is the most frequent way to deceive oneself.

Take a shop with a single payment, and it was fraud. The share is 100 percent. The model sees “100 percent” and says “fraud”. It is right, because the feature *is* the answer. In use, a new payment comes from a new shop, and there is nothing to copy.

Leaving out the payment itself is not enough. A shop has 10 payments, of which 3 are fraud. For each payment, we calculate the share among the *other nine*. For a fraudulent one it is $2/9=22$ percent. For an honest one it is $3/9=33$. So within this shop, a *lower* number means fraud, with certainty. A tree finds this at once and is perfect in the training. It has learned nonsense.

### Two safe ways

**In parts.** Divide the data into five parts. For a payment in part 1, calculate the share of its shop from parts 2 to 5. All payments of a shop in the same part get the same number, so it no longer reveals the single result (up to small effects between the parts).

**In time order.** For a payment on 5 May, use only what was *known* before 5 May. This is exactly what the service can do. For fraud, note the difference between “happened” and “known”: a fraud of 1 May may be reported on 20 June. So on 5 May it does not count yet.

In both cases, smooth the share as above. In the laboratory, the naive feature alone separates the classes with an AUC of 0.98 in the training period and 0.56 later. The feature in time order has 0.56 and 0.57. This looks weak, and it is the truth.

The same trap is hidden in many features that do not look like it. “Number of calls to the fraud department” is high for fraud, because people call *afterwards*. If one single feature has an AUC of 0.99 on a hard problem, look for the leak before you celebrate.

## Sequences of behaviour

### The history as a list

Anna has looked at a tent, a sleeping bag and a stove. A counter says “three views in Sports”. The *list* says “she is going camping”. So one gives the model the last actions themselves: which product, which action, how long ago.

The simplest use is the average of the product vectors. But the same history means different things for different candidates. If the candidate is a lamp for tents, the three camping things matter. If it is a novel, only the book from last week does. **Attention** weighs the history with the candidate: calculate the similarity of each old product with the candidate, turn the similarities into weights that sum to 1, and form the weighted average. If the similarities are 2, 0 and 2, the weights are $e^2/(e^2+1+e^2)=0.47$, 0.06 and 0.47. This is the idea of the Deep Interest Network (2018).

How long should the list be? Each entry must be stored, read and calculated. Common are 50 to a few hundred. The *time* of each action matters: three clicks within a minute are something else than three clicks within a year. So add the age, for example in classes such as “under one minute, under one hour, today, this week”.

### Very long histories

Some people have 50,000 actions. One way searches the history for entries that fit the candidate, for example those of the same category, and gives only these to the model.

Another way summarizes the long history in advance. Instagram described such a vector in 2025. Up to 70,000 actions of a person, on average 40,000, are divided into about 200 groups, such as “long watched videos about sport”. Each group is averaged, and a network compresses everything into 136 bytes. This is calculated for 3 billion people and used by 15 different models. An interesting result concerns freshness. A frozen version that was no longer updated helped just as much as one that was updated daily, during the time of the study. Vectors of the same person with seven days between them had a cosine above 0.9. This fits the calculation at the beginning of the chapter: what somebody has liked for years does not change overnight.

**List or summary?** Use both. The last 50 actions as a list, because their order and freshness matter, and sums or vectors for the long time.

## Text, image, and multimodal features

### Ready-made vectors

A large model that has seen millions of pictures turns a photo of a shoe into a list of 1,024 numbers in which similar shoes are near each other. The same exists for texts. Such vectors work for a new product from the first second.

Three decisions come up again and again.

**As it is, or trained further?** The ready vector can be calculated once and used by all teams. But it knows what a shoe looks like and not what sells it. If the model is trained further for our task, it becomes better, and everybody who uses its vectors must change with it. A middle way leaves the large model as it is and trains only a small layer on top.

**In advance or in the moment?** The picture of a product hardly changes, so calculate its vector when the product is created. The search text is new each time, so its vector must be calculated during the request. For this one uses a small model that has learned from the large one.

**How many bytes?** A billion vectors with 1,024 numbers of 4 bytes are 4.1 TB. With one byte per number it is 1.0 TB. If the first 256 numbers are enough, it is 0.26 TB. Measure what each step costs in quality (Chapter 82).

### Words or vectors?

For the query “RTX 5090 32GB”, a vector finds graphics cards in general, and perhaps the wrong ones. Counting common words finds exactly this one. For “quiet computer for work at night”, it is the other way round, because no description contains these words. So give the ranking model both numbers: a score from common words (BM25, Chapter 34) and the similarity of the vectors. It learns when to trust which. If there is no model, add the two scores after bringing them to a common scale.

### Language models as a source of features

A language model can read a product description and write a table: material, occasion, age group, “suitable as a gift”. Such features are readable, and one can check them. They cost once per product. For 100 million products with 500 tokens each, this is $5\cdot10^{10}$ tokens. At an assumed price of 0.10 dollars per million, it is 5,000 dollars. If the table is calculated again for each *request*, the price is quite different.

Treat the model as part of the feature. If its version or its instruction changes, the feature has a new version. Test a sample by hand: how often does it invent a property? And check that it says “unknown” if the text says nothing.

### Vectors are not neutral

A vector contains what was in the training data, also prejudice. If a job system uses vectors of texts, a hobby can stand for a gender. So measure the effect on groups as for any other feature (Chapter 59). A vector can also reveal its source. It must be protected and deleted like the text itself (Chapter 82).

## Choosing features: value, cost, and risk

### What is a feature worth?

The honest answer comes from leaving it out: train with it and without it, and compare on *later* data. This is an **ablation**.

Shortcuts can mislead. A popular one shuffles the values of one feature and looks at how much worse the model becomes. In our laboratory, two features contain almost the same information. If one of them is shuffled, the AUC falls by 0.068 for the first and 0.113 for the second, the largest losses of all. But if either is *left out* and the model trained again, it falls by 0.001. The other copy takes over. So shuffling answers the question “how strongly does *this* model lean on it?” and not “do we need it?”. Counting how often a tree uses a feature has another weakness: a feature with many different values offers many places for a cut and is chosen more often, even without real use.

Test groups instead of single features. If you remove one of the two copies, nothing happens. If you remove both, you see what the information is worth.

### What does it cost?

There is the calculation, the memory, the time to fetch it, and the work of the people who keep it alive. Suppose that a feature brings +0.05 percent revenue on 200 million euros per year, which is 100,000 euros. Its stream costs 30,000 per year for machines and a tenth of an engineer. That is worth it. The same feature with +0.005 percent is not. And each feature is one more thing that can fail at night. So once per year, look for features that no longer bring anything and remove them.

A feature may also be good but too slow. “This takes 400 milliseconds, and we have 30.” There are four ways out. Calculate it in advance for everybody or for the most active people. Calculate a part in advance and only the rest in the moment. Train a small, quick model to imitate it. Or use the value from the *previous* request and update it afterwards in the background.

### What can go wrong?

**Protected properties**, such as religion or health, are forbidden for some decisions. Others can stand for them: a postal code for origin, a first name for age. Leaving out the property itself does not solve this (Chapter 59).

**Age and gender?** In interviews this is a popular question. First ask what they add. When somebody has clicked for a week, their behaviour says more. For new customers they may help a little. Then ask whether they may be used at all, how reliable they are, and what an error does. The usual answer is to begin with behaviour, and to use such data only with a reason and a test for unequal treatment.

**Cheating.** Somebody who wants to deceive changes what is cheap: the text of a profile, the type of device. The age of an account and a long payment history are expensive to fake. For fraud, prefer the second kind.

**Echo.** “Number of clicks” depends on how often *we* have shown something and at which place. If we use it as a measure of quality, we strengthen our own old decisions. Better is the ratio of clicks to the clicks that one would expect at these places. A product with 30 clicks at the bottom of the page, where 10 would be normal, has a ratio of 3.

## The feature store

### Why it exists

Team A needs “spending of the last 7 days”. It writes a query for the training and a program for the service. Team B needs the same and writes both again. One of the four counts returned goods and three do not. One begins the week at midnight, and another counts 168 hours. Nobody notices.

A **feature store** is a system in which each feature is defined *once*, calculated once, and delivered to both training and service. Figure 73.1 shows its parts.

![Figure 73.1. A feature store. Definitions in the registry drive batch and streaming materialization into an offline store, which keeps full history with timestamps for point-in-time training retrieval, and an online store, which keeps the latest values for low-latency serving. Logged serving values close the loop for skew checks.](../diagrams/sd-feature-store.pdf)

The **registry** is the list of definitions: what is calculated, for whom (customer, product, pair), from which source, over which time, how fresh, who is responsible, and which version. The **calculation** runs at night or with each event. The **offline store** keeps all old values with their times. It is read in columns: “this one feature for a billion rows”. The **online store** keeps only the newest value for each customer or product and is read in rows: “all features of this one customer, in 5 milliseconds”. These two needs are so different that one store cannot serve both well.

It is not a vector database. A feature store answers “give me the values of customer 8412”. A vector database answers “give me the products that are similar to this one”.

Do you need one? A team with two models does not. It can read from its database and store with each decision what the model saw. With 50 models that share features, a common system saves work and errors. It has a price too: a shared feature cannot simply be changed, because others depend on it. So a change creates a *new* version, and the old one lives until nobody uses it.

### Following one feature

At 11:58:03 Anna clicks on a shoe. The telephone sends the event at 11:58:05 with a unique number. The network fails, and it sends the event again. The entrance writes both into a log, with the time of arrival. The program that counts sees the same number twice and counts once. The tile for 11:00 to 12:00 of Anna grows from 5 to 6 and is written to the online store at 11:58:06.

At 12:00:00 Anna opens the page. The service asks for “shoe views in the last hour”, that is, since 11:00. It reads the tile and gets 6. The model decides, and the service writes a record: Anna, 12:00:00, feature version 3, value 6, together with all other features and the products shown.

At 12:07 a second telephone of Anna, which was in the subway, delivers a click from 11:50. The tile now says 7.

Three weeks later, the training wants the value for 12:00:00. If it counts all clicks between 11:00 and 12:00, it gets 7. The service had 6. If it counts only clicks that had *arrived* by 12:00:00, it gets 6. And if it reads the record of the service, it gets 6 without any calculation. The next section explains why this difference matters.

### Point-in-time retrieval on availability time, and keeping the stores consistent

The rule for training data is: for a decision at time $t$, use the newest value that was *available* at $t$. In a table, this means: for each decision, find the row with the largest time that is not after $t$. This is an **as-of join**. If the values are sorted by customer and time, one looks up each decision with a binary search.

Each event has two times: when it happened and when we knew it. Use the second one for this rule. In the laboratory, one tenth of the events arrives late, on average by twelve hours. A join by the first time gives another number than the service had in 14.5 percent of the cases, and almost always a higher one. The model then learns from numbers that are too complete.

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

A similar mistake uses today's table for old decisions. Anna is a premium customer *now*. Six months ago she was not. If the training joins the current customer list, it believes that premium customers bought like beginners. So tables of properties need a history: “premium from 3 March until today”.

How do the two stores stay equal? A tempting program writes each new value first to the online store and then to the offline store. If it crashes in between, they differ for ever, and nobody knows. The better way writes each change only *once*, to a log. Both stores are built from this log. If one is damaged, it is rebuilt from the log.

### A new feature needs a past

Somebody invents a feature today. The training needs its values for the last year. They must be calculated from the old events, a **backfill**. Three things go wrong here. The old events lack a field that is only recorded since March. The calculation uses the final state instead of the state of that time. Or it is simply very expensive: a feature over a year of a trillion events reads hundreds of terabytes.

So first test the idea on 1 percent of the *customers*, with all their events. A sample of 1 percent of the *events* would give everybody a hundredth of their clicks. Show the expected price before the calculation starts. And do not switch the feature on in the service while only 60 percent of the customers have a value, because the model would see “missing” for the others and draw a conclusion from it.

### Definitions are programs

A definition of a feature is a piece of code, so treat it like one. It lies in a repository with all its versions. Somebody proposes a change, and before a person looks at it, automatic checks run.

The first checks take seconds. Does the source exist, is the owner named, does the calculation give the expected result for ten small examples written by hand? One of them should have a late event, one a repeated event, and one no event at all. The second kind takes minutes. The new version is calculated for one past day, once in the way for old data and once in the way for the stream, and the two are compared row by row. The new version is also compared with the old one: how many values change, and by how much? The author must explain a large change. The third kind concerns the effect. Which models read this feature? How much memory and how many calculations will it need?

Then the new version is calculated in the real system, but no model reads it. After some days, its age, its gaps and its distribution are known. Only then may a model use it. The way back is easy, because the old version still exists. A feature is deleted when the records show that nobody has read it for 30 days.

### Who may use what?

The registry also contains the *purpose*. The place of a customer may be used for the delivery and perhaps not for advertising. So a request for a feature names the model and its purpose, and the store refuses what is not allowed. This is easier to check in one place than in 60 programs.

### If a region fails

The customers of a failed region are sent to another. There, the slow features exist as copies, a few seconds or hours old. The clicks of the current visit are perhaps missing. For recommendations, one starts the visit anew. For the limit “at most five payments per hour”, a missing count is dangerous, because an attacker could wait for exactly this. So divide the features into classes: those that may be lost, those that may be late, and those without which the decision must be more careful.

## Training–serving skew

### The same feature, two values

Any difference between the feature in the training and in the service is called **skew**. The causes are often trivial. One program treats an empty field as 0 and the other as “unknown”. One uses the time in Rome and the other in London. One rounds. One reads prices at the end of the day and the other at the moment.

There are three protections.

**One definition for both.** The same text of the definition is executed for old and for new data, and a test compares both on examples.

**Store what the model saw.** Write the features with each decision, and train from these records. Then the two are equal by construction. It costs memory, and a *new* feature has no records yet. So one calculates its past, or one records it for some weeks before the first use.

**Compare regularly.** Take 10,000 recorded decisions per day, calculate their features again, and count the differences for each feature.

### What skew costs, to first and second order

How bad is a wrong feature? We can calculate it for a logistic model. It adds up $z=w\cdot x$ and turns it into a probability $p$. If the feature $j$ is wrong by $\delta$, the sum changes by $w_j\delta$. For a small change, we develop the loss in a series. The first derivative of the log loss with respect to $z$ is $p-y$, and the second is $p(1-p)$. So

```math
\Delta\text{loss}\approx w_j\thinspace\mathbb E\big[(p-y)\thinspace\delta\big]+\tfrac12\thinspace w_j^2\thinspace\mathbb E\big[p(1-p)\thinspace\delta^2\big].
```

If the model is calibrated, $p-y$ is zero on average in every group of similar inputs. So the first term disappears, as long as the error $\delta$ has nothing to do with the result $y$. What remains is the second term, with the *square* of the error. Twice the error costs four times as much.

An example: $w_j=1$, $p=0.2$ and a constant error of 0.5. The loss grows by $\frac12\cdot0.16\cdot0.25=0.02$. Is a constant error as bad as a random one of the same size? For the loss, yes. But they do different damage. A constant error raises *all* scores equally. The order stays the same, and so does the AUC, but all probabilities are too high. A random error mixes up the order. The laboratory confirms it.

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

The last row is the worst by far, although only 5 percent are wrong. Such cases make the model absolutely sure and completely wrong. The approximation for small errors does not hold for them.

So one meter is not enough. Watch the share of different values, the average prediction, and the order.

### Find the first place the two feature values disagree

The service used the price 1,299 at 10:00. The training calculated 9.99. What happened? There are two errors at once. The service counts in cents and the training in euros. And the price was changed from 12.99 to 9.99 at 9:59, but the new price reached the online store only at 10:01. The training used the time of the change, and the service used what it knew.

The search goes in fixed steps. Is it the same product, and the same decision? Which unit? Which row of the source did each side read, and since when was it available? Which version of the program? Stop at the first difference and repair it. Then compare again, because a second error may be hidden behind the first, as here.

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

If two changes have the same time, a running number decides which is newer.

## Serving features online

### Hundreds of products, few milliseconds

A page needs features for one customer and 500 candidates, 40 for each product. If each value were fetched alone, this would be 20,000 questions. Instead, all 40 values of a product stand in *one* row, and one question brings 50 rows. So there are 10 questions, all at the same time, each perhaps to another machine.

The answer is complete when the *slowest* has arrived. If each question takes longer than 8 milliseconds with probability 1 percent, then with ten questions at least one does so in $1-0.99^{10}=9.6$ percent of the pages. So set a time limit. What has not arrived by then gets a default value. Or ask a second copy when an answer is late (Chapter 69).

Let us calculate the load. With 5,000 pages per second and 500 products each, there are 2.5 million rows per second. A row of 1 KB makes 2.5 GB per second. But a few thousand popular products appear everywhere. If the service keeps them in its own memory and finds 90 percent there, only 250,000 rows per second remain. The kept copy is a little old. For the click rate this does not matter. For the stock it does, so check the stock separately at the end.

In general, if a share $H$ of $r$ rows per second is found nearby, the store gets $(1-H)\thinspace r$. So the *misses* determine its size. From 90 to 95 percent sounds like little and halves the load.

How large is $H$? Popularity often follows a simple law: the second product is asked for half as often as the first, the third a third as often, and so on. Then the hottest $m$ of $n$ products get the share $(1+\frac12+\dots+\frac1m)/(1+\frac12+\dots+\frac1n)$, which is about $(\ln m+0.58)/(\ln n+0.58)$. Among a billion products, the hottest million, or 0.1 percent, get $14.4/21.3=68$ percent of all requests. Ten times as much memory brings only 78 percent. So the first gigabytes help most.

A single very popular product can overload the one machine that holds its row. Keep copies of such rows on several machines. Count its views on each server first and write the sum once per second, instead of a million small writes.

One can also let the search for candidates bring the features along. The index knows the product anyway, so its slow features can be stored right there.

### When a value is missing

Sooner or later a value is missing. What does the model do then? In the laboratory, the best feature is missing in 30 percent of the requests.

| | Log loss | AUC |
|---|---|---|
| Nothing is missing | 0.416 | 0.843 |
| Missing values are replaced by 0 | 0.443 | 0.820 |
| The model was trained with such gaps and a sign “missing” | 0.431 | 0.829 |

A model that has practised with gaps loses only about half as much. This is **feature dropout**: during the training, delete the feature at random and set the sign. The model learns to look more at the others in this case.

But there is a subtle point. In the training, the gaps were *random*. In reality, perhaps the values of new customers are missing. Then “missing” means “new customer”. So let the gaps in the training resemble the real ones, or use the real records.

For an important group of features, keep a second model that never uses them. And decide beforehand what happens for risky decisions. For a recommendation, a gap is harmless. For a payment, “the number of payments in the last ten minutes is unknown” can be a reason for a second check.

### Agreements

For each feature, write down how old it may be, how often it may be missing, how quickly it must come, and who is called if it fails. In several regions of the world, slow values can be copied everywhere. For the clicks of this visit, a copy that is five seconds late is acceptable for recommendations and perhaps not for fraud. Some personal data may not leave their region at all.

If a customer wants their data to be deleted, this concerns the events, the features in both stores, the copies and the vectors calculated from them. So the registry must know which feature was made from which source.

## Embeddings in production: versions, compatibility, and drift

### A number without a meaning of its own

A price of 12.99 means the same for every model. The third number of a vector means nothing by itself. It has a sense only together with the other vectors of the *same* training.

So everything that belongs together must be changed together. If the vectors of the products are calculated by version 2, the vectors of the queries must be too. If a ranking model was trained with version 1 of a customer vector, it must keep getting version 1, although version 2 is better. In practice, the maker of the vector delivers both versions for some weeks, until all users have changed.

A product index is changed like this: calculate all products with version 2, build a second index, test it, and then switch the query model and the index at the *same moment*, with the old pair ready for a return. For a billion products at 0.2 milliseconds each, this is 200,000 seconds on one accelerator, or 52 minutes on 64.

### Why embedding versions are incompatible, and how to align them

Why do two trainings with the same data not give the same vectors? The model calculates only products of vectors, $u\cdot v$. Turn *all* vectors by the same rotation. All products stay the same, and so does the training loss. So the training has no reason to prefer one direction, and the random start decides.

A small example: in version 1, a customer has $u=(1,0)$, a shoe $(0.9,0.1)$ and a book $(0.1,0.9)$. The products are 0.9 and 0.1, so the shoe wins. Version 2 has turned everything by 90 degrees: the customer is $(0,1)$, the shoe $(-0.1,0.9)$, the book $(-0.9,0.1)$. The products are again 0.9 and 0.1. Now mix them: the customer of version 2 with the products of version 1. The shoe gets $0.1$ and the book $0.9$. The book wins. Nothing has crashed.

If the versions differ mainly by such a rotation, we can find it. Take some products, the **anchors**, calculate their vectors with both versions, and look for the rotation $R$ that brings the old ones closest to the new ones. Write the vectors as rows of two matrices, $V_1$ and $V_2$. We minimize the sum of all squared differences:

```math
\Vert V_1R-V_2\Vert^2=\Vert V_1\Vert^2+\Vert V_2\Vert^2-2\thinspace\mathrm{tr}(R^\top V_1^\top V_2).
```

The first two terms do not depend on $R$, because a rotation does not change lengths. So make the last one as large as possible. Take the singular value decomposition $V_1^\top V_2=P\Sigma Q^\top$ (Chapter 1). The trace becomes $\mathrm{tr}(Z\Sigma)$ with the orthogonal matrix $Z=Q^\top R^\top P$. This is the sum of the singular values, each multiplied by a diagonal entry of $Z$. No entry of an orthogonal matrix is larger than 1. So the best is $Z=I$, which means $R=PQ^\top$. This is the solution of the **Procrustes problem**.

In the laboratory, the matched pair finds 78.8 percent of the ten best products. The new customers with the old products find 1.4 percent, which is almost chance. After the rotation found with 50 anchors, it is 74.2, and with 500 anchors 77.8.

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

**How many anchors?** They must point in all directions. If all anchors lie on one line, a rotation around this line changes none of them, and we cannot know it. For 64 dimensions we need at least 64 independent ones, and more against noise.

**The limit of the trick.** Real versions differ by more than a rotation, because the new one has learned something new. So this is a bridge for some days and no replacement for calculating again. A second way prevents the problem: when the new model is trained, an additional term keeps its vectors close to those of the old one. This is **backward-compatible training** (Shen et al., 2020). It costs some quality. A third way turns the vectors after each training into a fixed standard position, so that users of the vector notice nothing.

### Offline or online?

A product vector is calculated in advance. A query vector must be calculated in the moment. For a customer vector, both are possible. Once per night is cheap and does not know this evening's clicks. After each click is fresh and expensive: with 10,000 clicks per second and 5 milliseconds each, 50 accelerators would always be busy. The usual answer is a mixture: a vector for the long time from the night, and the last 50 clicks as a list for the ranking model. The list brings the freshness.

### Watching vectors

One cannot see from a vector that it is wrong. But some numbers help. The average length: if it jumps, something has changed. The cosine between yesterday's and today's vector of the same product: normally near 1. The common neighbours: if the ten nearest products of a shoe are completely different today, look closer. And the share of vectors that consist of zeros or are the default.

The length often contains popularity. Products that are clicked often get long vectors, because this raises their products with many customers. If all vectors are scaled to length 1, this vanishes. Sometimes that is wanted and sometimes not. Decide it before the training and not afterwards.

## Online learning versus online features

Two things are easily confused. With **online features**, the model stays the same and its *inputs* are fresh. It has learned what “6 shoe views in the last hour” means, and the 6 changes with each click. With **online learning**, the *model* itself changes with each new result.

The first is safer. A wrong input spoils one decision, and a wrong update of the model spoils all. But some things cannot be expressed by inputs, such as the row of a product that is new today. So the usual order is: first fresh features, then frequent updates of small parts, such as rows of new products and the calibration, and complete training at fixed times (Chapter 75). Monolith, the system of ByteDance (2022), updates embedding tables within minutes. In return, it accepts that a failure loses some updates.

## Hand-engineered features and learned representations

“Deep learning makes features superfluous.” This is half true. A network finds combinations and similarities that people used to build by hand. But it can only use what it gets. Somebody must decide that it sees the stock, the age of each click, and whether a product was seen or only shown. For a language model, this work has other names: how is text divided into tokens (Chapter 33), and which documents and tools are put into the prompt (Chapter 88)? These are decisions about inputs too.

**Trees or networks?** For a table with 30 columns and 100,000 rows, boosted trees are quick, robust and hard to beat. For billions of examples with product numbers, texts and lists, networks are better. A third kind has appeared. **TabPFN** is a network that was trained once on millions of invented tables. It gets a new table with its solutions as input and predicts the missing ones, without training. Version 2.5 (2025) is made for up to 50,000 rows and 2,000 columns. Its authors report results at or above tuned trees on a common collection of tests. For larger or strongly changing data, trees are still the first choice.

**Domain knowledge** is most valuable where data are few. For fraud, “distance between two payments divided by the time between them” gives a speed. 2,000 kilometres in 10 minutes needs no learning.

**Agents need features too.** An assistant that helps a customer gets a text with facts: name, open orders, last complaint. This is a list of features in words, and it has all the problems of this chapter. The order status can be old. The same fact can come from two sources and differ. So give each fact its time (“as of 14:05”), and record the complete text, so that a wrong answer can be explained later.

## A worked interview answer: features for product recommendations

“Which features would you use?” A weak answer lists 30 names. A strong one gives an order.

By *whom* it describes: the customer (favourite categories over 90 days, usual price, last actions as a list), the product (content vector, price, stock, smoothed click and purchase rates over an hour, a day and a month, share of returns), the situation (device, hour, page), and the *pair* (has she seen it before, how similar is it to this visit's products, how does the price compare with her usual one?).

By *speed*: stock and the clicks of this visit with each event, rates every hour, preferences every night, content vectors when a product is created.

By *danger*: rates are smoothed and calculated in time order. The stock must be fresh. New customers and products have default values that occurred in the training. And three features get a daily comparison between service and training: price, stock and the clicks of the visit.

Then say what you would leave out at first, and how you would find out whether it is missing.

## Worked design: will this person write a comment?

**Task.** “Predict how likely a user is to comment on a post. Concentrate on features and serving.” *(Reported: Reddit, PracHub, 2026. The numbers below are ours.)*

**Clarify.** The number is used to sort the home page together with other predictions, so it must be calibrated. There are 50 million users per day, 10,000 page requests per second at the peak, 300 candidates each, and 50 milliseconds for features and model together.

**The label.** A comment within 24 hours after the post was *seen* for at least one second. Comments are rare, perhaps 0.3 percent. A post that was loaded but never seen is no negative example. We wait 24 hours, and then the example is complete. Deleted spam does not count.

**Features.** For the user: comments per seen post over 7 and 90 days, smoothed; the communities in which they write; the last 50 actions as a list. For the post: comments in the last 10 and 60 minutes, age, length, content vector. For the pair: is the user a member of the community, have they written there before, how similar is the post to the last ten they commented on? For the situation: device and hour.

The most dangerous feature is “number of comments”. In the training, one easily uses the number of *today* instead of the number at the time of the request. A post with 5,000 comments today had 12 then. So this feature is taken from the records.

**Speed.** Comments per post change within minutes, so they are calculated with each event, with tiles of one minute. The communities of a user change over weeks and are calculated at night. By our formula, a daily calculation of the 90-day rate costs practically nothing.

**Fetching.** Each request needs one row for the user (2 KB with the list) and 300 rows for posts (500 bytes). At the peak, these are 3 million post rows per second, or 1.5 GB per second. The 100,000 newest and most popular posts cover perhaps 95 percent. They need only 50 MB and lie in the memory of each server, updated every 10 seconds. So 150,000 rows per second go to the store. The features of pairs are calculated in the server from the two rows.

**Time.** User and posts in parallel: 8 milliseconds, with a limit of 12. Pairs: 3. Model for 300 posts at once: 15. There is a reserve for bad moments. If the user row does not come, the model gets the sign “missing”, for which it was trained.

**Equal in training and service.** The record of each request contains all features. For 1 in 10 requests they are stored completely: $10^4\cdot0.5\cdot86400\cdot0.1$ gives about 43 million requests per day at an average of half the peak. Of the 300 candidates, only the seen ones are kept, about 20 each with 600 bytes. This is 0.5 TB per day. All comments are kept, and only a part of the non-comments, with their weight, so that the calibration can be corrected.

**Release.** First the new model runs silently beside the old one, and we compare features and scores. Then it gets 1 percent. We watch the average prediction against the real rate for each community. If the store fails, a model with only the features of the server memory answers.

**What can go wrong?** The model prefers posts that make people angry, because anger produces comments. This is no fault of the features. The *goal* must contain more than comments, for example complaints with a negative weight.

## Research state, 2023–2026

**Codes with a meaning** instead of random numbers are used at large companies. The open question is how to change the codes when the content model improves, without losing what the rows have learned.

**One vector per person for many models** saves work and creates a new dependency. If it changes, everything changes. Methods that keep the vectors stable over several trainings are an active subject.

**Platforms** such as Chronon (Airbnb, open source since 2024) let one write a definition once and derive the training data, the stream and the service from it.

**Vectors as features.** Orr et al. (2021) pointed out that classic feature stores do not answer the questions about vectors: who made them, from which data, how good are they, and who uses them?

**Tables and large models.** Whether pretrained models for tables replace trees is being tested on more and larger collections. The results change quickly.

## Implementation laboratory

The first program compares raw and smoothed click rates.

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

The second checks the forgetting counter with its two stored numbers against the full sum. Both give 33.828122.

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

The third shows the leak of the target encoding.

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

The fourth compares the features of the service with those of the training. Prices were recorded in cents in 15 percent of the cases, and the clicks of the visit were replaced by 0 in about 30 percent.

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

Look at the price. 15 percent of the values are wrong by a factor of 100, and the measure for a changed distribution is only 0.14, below the usual alarm of 0.2. The comparison row by row sees it at once. So a look at distributions does not replace this comparison.

The program in the section about codes contains four experiments: codes with a meaning, windows from tiles, a missing feature, and importance that misleads.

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

**Q3 (fan-out). “A ranker needs 40 item features for 800 candidates; the online store has a p99 of 8 ms per multi-get of 50 keys. Design the fetch path for a 20 ms budget.”** All 40 values of a product stand in one row. So there are 800 rows in 16 questions at the same time. At least one is slower than 8 milliseconds in $1-0.99^{16}=15$ percent of the pages. After 6 milliseconds, I ask a second copy for the late ones, and at 12 I stop and use default values with a sign. The most popular products lie in the memory of the server. If this covers 80 percent, only 160 rows and 4 questions remain, and the share of slow pages falls to 4 percent. If it is still too much, a small model first reduces 800 to 300 with features that the candidate search has brought along.

**Q4 (feature value). “A team wants to add 200 new features. How do you decide which to keep?”** I sort them into groups by source and price. For each group, I train with and without it, several times with different random starts, and compare on later data. Groups that bring nothing are dropped. For the others I compare the gain in money with the cost of calculation, memory, time and care. A single feature that is suspiciously strong is checked for a leak. The rest goes into an online test. In half a year I do the same with the *old* features, because some have become superfluous.

**Q5 (skew diagnosis). “A new model's AUC online matches offline, but revenue from the auction dropped. What do you check?”** The level of the probabilities. If a feature is always too high by the same amount, all scores rise, the order stays, and so does the AUC. An auction multiplies the bid by the probability, so all bids are wrong. I compare the average prediction with the real click rate, in total and for groups. Then I calculate the features of 10,000 records again and look for one whose difference is not zero on average. A random error would look different: the AUC would fall and the average would stay.

**Q6 (freshness). “Should this feature be computed in streaming or daily batch?”** I measure how fast it changes: the correlation of its values with those of one hour and one day before. If this is $\rho$, an old value costs $2(1-\rho)$ times the variance. For a correlation of 0.99 after a day, a night calculation costs 0.02, and that is enough. For 0.3 it costs 1.4, more than having no feature. Then I test it with the model: I train and test with artificially delayed values. If the gain of freshness is worth more than the stream costs, I build it.

**Q7 (serving design). “Design the prediction of how likely a user is to comment on a post, with the focus on features and serving.”** *(Reported: Reddit, PracHub, 2026.)* The worked design of this chapter gives the full answer. The points that I would not forget: a post counts only if it was really seen. The number of comments must be that of the moment and not of today. Popular posts lie in the memory of each server, so that only a small part goes to the store. The features of each decision are recorded for the training. And the predicted probability is compared with the real one, because it is added to other predictions.

**Q8 (platform). “Design a feature store for training and for quick online use. Include tests, automatic releases and reliability.”** *(Reported: Reddit, PracHub, 2025.)* I begin with the requirements: how many models, how many rows per second, how fresh, how much may be missing. Then the way of the data. Events go into a log. A nightly calculation and a stream produce values from the *same* definition, and both write to one log of results. From it come the offline store with all old values and the online store with the newest. The interface has two calls: “values for these customers now” and “values for these customers at these times”. The second uses the time of arrival.

For the releases, a change of a definition runs through small examples, a comparison of the stream with the nightly calculation for one past day, and a comparison with the old version. Then it runs for some days without being read. For reliability, each feature has limits for age and gaps. The online store has copies, popular rows lie in the memory of the servers, and each request has a time limit with default values. If the stream fails, the nightly value takes over, marked as old. I measure daily for some thousand requests whether service and training agree. Teams have quotas, so that one cannot fill the store for all. At the end I say what I would build first: the records and the registry, and the stream last.

**Q9 (too slow). “This feature takes 400 ms to compute, and the request budget is 30 ms. Now what?”** *(Listed as an interview topic.)* First I ask what it is worth. If it hardly helps, I drop it. Then I ask what it depends on. If only on the product, I calculate it when the product changes. If only on the user, I calculate it at night or after each visit. If on both, I look for a split: a vector for the user and one for the product, both in advance, and only their product in the moment. Or a small model learns to imitate it. As a last way, I calculate it in the background and use it from the next request on.

**Q10 (good offline, bad online). “A feature looks great in offline evaluation and hurts us in production. Where do you look first?”** *(Listed as an interview topic.)* First at time. Was the value really known at the moment of the decision, or was it calculated from later events or from today's table? I take 100 recorded decisions and compare the training value with the recorded one. If they are equal, I look at gaps: is the feature often missing or late in the service? Then at the feedback: does the feature measure something that our own system produces, such as clicks on what we show at the top? And at last at time to load: perhaps the feature is good, but the page became slower.

**Q11 (new items). “Half of our items are replaced every week. How do you design their representation?”** A row with a random number is useless here, because it has no time to learn, and its meaning changes when another item gets the same row. I describe items by content: a vector from picture and text, and codes from coarse to fine whose rows are shared by similar items. So a new item starts with what its relatives have learned. The first real clicks come in as smoothed rates, updated within minutes, with the average of the coarse code as a start. For the few items that live long and are seen often, I add a row of their own. I measure success separately for items younger than a day.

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

*Added in December 2026.* Read as full pages or detailed summaries: Zheng et al. (Meta), [Enhancing embedding representation stability in recommendation systems with semantic ID](https://arxiv.org/abs/2504.02137) (2025); [DV365: extremely long user history modeling at Instagram](https://arxiv.org/abs/2506.00450) (2025); Stripe, [Shepherd: how Stripe adapted Chronon](https://stripe.dev/blog/shepherd-how-stripe-adapted-chronon-to-scale-ml-feature-development) (2024). Read as abstracts and search extracts: Singh et al. (YouTube), [Better generalization with semantic IDs](https://arxiv.org/abs/2306.08121) (2023); the music study [Semantic IDs for music recommendation](https://arxiv.org/abs/2507.18800) (2025); [Orthogonal low rank embedding stabilization](https://arxiv.org/abs/2508.07574) (2025); [TabPFN-2.5](https://arxiv.org/abs/2511.08667) (2025); Airbnb, [Chronon](https://github.com/airbnb/chronon). The questions marked as reported come from PracHub: [feature store with tests and releases](https://prachub.com/interview-questions/design-a-feature-store-with-ci-cd-and-reliability) and [prediction of comments](https://prachub.com/interview-questions/design-a-comment-likelihood-prediction-system-with-a-focus-on-feature-and-model-serving) (both Reddit). Their origin was not verified, and the wording here is ours. The questions listed as interview topics follow a [guide by techinterview.org](https://www.techinterview.org/post/3233477290/feature-store-interview-point-in-time-joins/).

