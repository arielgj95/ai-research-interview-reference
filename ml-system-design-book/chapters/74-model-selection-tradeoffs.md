# Model selection and architecture trade-offs

A faster model scores worse on the offline test. A slower model handles new users better. Which one should you ship? Before you can answer, you need to know how common new users are, how long a visitor is willing to wait, and what the simplest model already achieves. With these three answers, the question changes from “which model is better?” to “which measurement would change my choice?”. The second question can be worked on.

This chapter is about such decisions. Interviewers ask them in many forms: boosted trees or a neural network, one large model or several small ones, a model that reads a question and a document together or one that reads them separately. A list of the strengths of each model is not a good answer. A good answer connects a property of the *data* with a property of the *model* and with a *limit* of the system. At the end of the chapter you should be able to build this chain for a problem you have never seen, calculate the important numbers by hand, and say which experiment would prove you wrong.

One example goes through the whole chapter. An online store shows a list of products on its home page and wants to put them in a better order. It serves 30 billion requests per year and earns on average 2 cents of margin per request. These numbers, like all costs and speeds of the store, are invented. All results of programs were measured by running them.

## Selection as constrained optimization

### Six candidates in a table

The team of the store has built six ranking models. For each one, they measured three things. The *gain* is the relative increase of purchases compared with the simplest model. The *p99* is a measure of slowness: 99 percent of the requests are answered within this time, and one in a hundred takes longer. The *cost* is the price of the computers for one million requests.

| Model | Gain | p99 | Cost per million requests |
|---|---|---|---|
| Boosted trees (the baseline) | 0 | 8 ms | USD 2.00 |
| Small neural network | 0.4% | 10 ms | USD 3.50 |
| Network with learned vectors for users and products | 0.9% | 18 ms | USD 9.00 |
| Transformer | 1.2% | 45 ms | USD 40.00 |
| Small copy of the transformer (distilled) | 1.0% | 20 ms | USD 12.00 |
| Average of three models (ensemble) | 1.1% | 50 ms | USD 60.00 |

Why do we look at the p99 and not at the average time? A page often needs several services, and it is complete only when the slowest one has answered. If a page waits for 20 services and each of them is slow in 1 percent of its calls, then $1-0.99^{20}=18$ percent of the pages are slow. So the rare slow call is an everyday experience for the visitor. In addition, the average can look fine while some visitors wait for a second.

First look for models that nobody should ever choose. Compare the last row with the transformer. The ensemble is slower, more expensive *and* less accurate. Whatever the store values, the transformer is better. We say that the transformer **dominates** the ensemble. In general, a model is dominated if another one is at least as good in every respect and strictly better in at least one. The models that are not dominated form the **Pareto frontier**. Here five of the six models remain.

The frontier does not make the decision. It only removes the bad options. To choose among the rest, we need two more things: hard limits and a price.

### Limits first

Suppose that the page has room for 40 milliseconds of ranking. The transformer needs 45 at the p99, so it is out, however good it is. A limit of this kind is not negotiable by adding quality. In symbols, let $\mathcal M$ be the set of candidate models. We look for

```math
m^\star=\arg\max_{m\in\mathcal M}\ \text{Quality}(m)\quad\text{subject to}\quad
\text{Latency}_{p99}(m)\le L,\ \ \text{Cost}(m)\le C,\ \ \text{Memory}(m)\le M,\ \dots
```

The sign $\arg\max$ means “the model for which the quality is largest”, and “subject to” introduces the limits $L$, $C$ and $M$ for time, cost and memory. This is called **constrained optimization**. The limits come from the requirements that you collect at the beginning of the interview (Chapter 69). Typical further limits are the number of requests per second, the size of a phone's memory, or a law that demands an explanation for each decision.

The quality must be measured with a number that predicts what the business wants. If the store wants purchases and you compare the models by clicks, you solve the wrong problem perfectly.

The number of requests per second also decides how many computers you need. Thirty billion requests per year are $3\cdot10^{10}/31{,}536{,}000=951$ per second on average. Assume that the busiest hour has three times as many, 2,854. If one server answers 8 requests at the same time and each takes 20 milliseconds, it can do $8/0.020=400$ per second. We should not load it more than 70 percent, because waiting lines grow quickly near the maximum, so we count 280. The store needs $2854/280=10.2$, so 11 servers, and some more so that one may fail.

### What is a gain worth?

Among the models within the limit, quality still has a price. Let us calculate it for the network with learned vectors. It increases purchases by 0.9 percent. Each request brings 2 cents, so the increase is worth $0.009\cdot0.02=0.00018$ dollars per request. With 30 billion requests this is 5.4 million dollars per year. The extra cost is USD 7 per million requests, and 30 billion are 30,000 millions, so it is 210,000 dollars. The model earns 5.19 million more than it costs.

Now in general. Let $\Delta$ be the improvement of the offline metric. Let $v$ be the value that one unit of this improvement brings per request, and let $Q$ be the number of requests per year. The value is $v\Delta$ per request and $v\Delta Q$ per year. On the other side stand the costs of answering, of training and of care by people. The model is worth it if

```math
v\thinspace\Delta\thinspace Q > \Delta\text{Cost}_{\text{serving}}+\Delta\text{Cost}_{\text{training}}+\Delta\text{Cost}_{\text{maintenance}}.
```

Look at which terms contain $Q$. The value grows with the number of requests, and so does the cost of serving. The costs of training and care do not. This explains why the same model can be right for one company and wrong for another. A shop with one thousandth of the traffic would gain $5190$ dollars per year with the same network, while a single engineer who looks after it costs much more. The hardest number in the formula is $v$, because an offline metric is not money. It comes from an online experiment or from the history of earlier launches, and we shall see below how to calculate it and how uncertain it is.

The next program finds the frontier, calculates the net value for each model and checks the time limit.

```python
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, log_loss
rng = np.random.default_rng(6)

# 1. Pareto frontier and the value of incremental quality.
models = {  # name: (relative conversion gain vs baseline, p99 ms, cost per 1M requests in $)
    "baseline GBDT": (0.000, 8, 2.0), "small MLP": (0.004, 10, 3.5), "DLRM-style": (0.009, 18, 9.0),
    "transformer ranker": (0.012, 45, 40.0), "transformer distilled": (0.010, 20, 12.0),
    "ensemble of three": (0.011, 50, 60.0),
}
def dominated(a, b):  # b dominates a
    return b[0] >= a[0] and b[1] <= a[1] and b[2] <= a[2] and b != a
frontier = [m for m, v in models.items() if not any(dominated(v, w) for w in models.values())]
print("Pareto frontier:", frontier)
requests_per_year, value_per_request = 3e10, 0.02     # $ of margin per request at baseline
for m in frontier:
    gain, p99, cost = models[m]
    net = gain * value_per_request * requests_per_year - (cost - 2.0) * requests_per_year / 1e6
    print(f"{m:22s} p99 {p99:3d} ms  net annual value vs baseline ${net/1e6:7.2f}M  within 40 ms: {p99 <= 40}")
```

| Model | Within 40 ms? | Net value per year |
|---|---|---|
| Boosted trees | yes | 0 |
| Small network | yes | USD 2.35 M |
| Network with learned vectors | yes | USD 5.19 M |
| Transformer | no | USD 6.06 M |
| Distilled transformer | yes | USD 5.70 M |

The transformer would earn the most, but it is too slow. Among the models that are allowed, its small copy wins. But look at the distance to the network with learned vectors: half a million dollars. The program does not know the cost of the people. If the distilled model needs a teacher, a second training pipeline and two more engineers, the simpler network may be the better choice. An interviewer likes to hear this sentence, because it shows that you do not stop at the last line of a table.

### Two traps of the frontier

**Mixing two models can beat a third one.** Consider three models without a time limit. A has quality 0.70 and costs 1 cent. B has 0.74 and costs 4. C has 0.80 and costs 5. None dominates another. Now send half of the requests to A and half to C. On average, the quality is 0.75 and the cost is 3 cents. This is better *and* cheaper than B. So B is useless, although it is on the frontier. A chart shows why: B lies below the straight line from A to C, and all points on this line can be reached by mixing. This is the simplest form of routing, and later in the chapter we shall do much better than a random mixture. Be careful with the time, though. Quality and cost are averages and can be mixed. The p99 cannot. Suppose that half of the requests go to a slow model and that only this model ever needs longer than $t$ milliseconds. The share of all requests beyond $t$ is then $0.5\cdot P(\text{slow}>t)$. It is 1 percent when $P(\text{slow}>t)=0.02$. So the p99 of the mixture is the 98th percentile of the slow model, almost its own p99 and not a value halfway between the two models.

**The numbers in the table are not exact.** The gain of the distilled model is 1.0 percent and that of the simple network 0.9. If each has an error of 0.2 points, we do not know which one is better. The section on comparisons shows how to calculate such errors, and how to include them in the money.

## Always establish a baseline

### Three reasons

Begin each design with the simplest thing that could work. This sounds like modest advice, but there are three hard reasons for it.

First, the baseline tells you how much is left to gain. If an order by popularity already brings 95 percent of the purchases that the best model brings, then the best model fights for the last 5 percent. You should know this before you spend a year on it.

Second, it is your emergency plan. When the large model fails at night, something must still answer. A list of popular products is always there.

Third, it finds mistakes in the data. A simple model that is *too* good is a warning. If logistic regression reaches an AUC of 0.99 at the first attempt, then one of its columns probably contains the answer. (The **AUC** is the probability that a randomly chosen buyer gets a higher score than a randomly chosen non-buyer. A coin reaches 0.5 and a perfect order 1.)

What is a baseline? It may be a rule: the most popular, the newest, the last viewed products. It may be **logistic regression**, or **gradient-boosted decision trees**, which we shall meet in the section on model families.

### Why logistic regression is still alive

Logistic regression calculates a weighted sum of the inputs $x_1,\dots,x_d$ and turns it into a probability:

```math
p=\sigma(w^\top x+b),\qquad \sigma(z)=\frac1{1+e^{-z}},\qquad\text{so}\qquad \ln\frac p{1-p}=w^\top x+b.
```

The last form says what the weights mean. If input $x_j$ grows by one and everything else stays, the logarithm of the odds grows by $w_j$. An example: $w_j=0.7$ multiplies the odds by $e^{0.7}=2.0$. This is easy to explain to a colleague or to an auditor. But read it with care. It describes the model and not the world. If two inputs always move together, the model can divide the weight between them as it likes.

With 50 inputs, an answer needs 50 multiplications. A set of 300 trees with depth 6 needs up to 1,800 comparisons, each with a jump in memory. Both take far less than a millisecond, but on a very hot path the difference counts. In general the work is proportional to $d$ for the linear model, and to the number of trees times their depth for the trees. Logistic regression also copes with billions of columns that are almost always zero, such as one column per product. It can learn from one event after another, which made it the classical tool for the prediction of clicks on advertisements.

A further advantage follows from the training itself. The loss of one example is $\ell=-y\ln p-(1-y)\ln(1-p)$, where $y$ is 1 for a purchase and 0 otherwise. Its derivative with respect to the constant $b$ is $p-y$. At the minimum, the sum of these derivatives over all training rows is zero:

```math
\sum_{i=1}^n(p_i-y_i)=0\qquad\Longrightarrow\qquad\frac1n\sum_{i=1}^np_i=\frac1n\sum_{i=1}^ny_i.
```

So the average prediction equals the share of buyers. If a column says “the device is a phone” with 0 or 1, the same calculation holds for the phones alone. This is why people say that the probabilities of logistic regression are calibrated. The statement is true for these averages, on the training data and without a penalty on $b$. It does not promise that each single group has the right level, and no promise survives a change of the world.

The weakness is just as clear. The sum cannot express “only if”. A product sells well when its price fits what the person usually spends. A cheap product is wrong for a rich buyer and an expensive one for a poor buyer. Neither “price” alone nor “usual spending” alone says anything here. The model needs a column that someone has built by hand, for example the squared distance between the two. Such a built column is called a **cross** or an interaction.

### A ladder of baselines in a program

The next program creates 60,000 products shown to customers of our store. The truth is as described: the purchase depends on the distance between the price and the usual spending, on the popularity and on the rating. Then it climbs the ladder. It also contains two accidents that happen in practice: a column that is known only after the purchase, and a training set from which most non-buyers were removed.

```python
import time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
shop = np.random.default_rng(7411); n = 60_000
# One row per product shown. People buy when the price is close to what they usually spend.
price, budget = shop.normal(3, 1, n), shop.normal(3, 1, n)                # logarithms of euros
popular, rating, device = shop.normal(size=n), shop.normal(size=n), shop.integers(0, 2, n)
chance = 1 / (1 + np.exp(-(-2.2 - 1.0 * (price - budget) ** 2 + 0.7 * popular + 0.3 * rating)))
bought = shop.random(n) < chance
X = np.column_stack([price, budget, popular, rating, device]); cross = np.column_stack([X, (price - budget) ** 2])
invoice = np.where(bought, shop.random(n) < .98, shop.random(n) < .002)  # known only AFTER the purchase
leaky = np.column_stack([X, invoice]); train, test = slice(0, 40_000), slice(40_000, None)
def report(name, model, data):
    model.fit(data[train], bought[train]); start = time.perf_counter(); p = model.predict_proba(data[test])[:, 1]
    print(f"{name:34s} AUC {roc_auc_score(bought[test], p):.3f}  log loss {log_loss(bought[test], p):.4f}"); return p
line = lambda: make_pipeline(StandardScaler(), LogisticRegression())
base = bought[train].mean()
print(f"{'the same chance for everybody':34s} AUC 0.500  log loss {log_loss(bought[test], np.full(20_000, base)):.4f}")
print(f"{'order by popularity alone':34s} AUC {roc_auc_score(bought[test], popular[test]):.3f}")
p_line = report("logistic regression", line(), X)
report("logistic regression + one cross", line(), cross)
p_tree = report("boosted trees, no cross given", HistGradientBoostingClassifier(random_state=0), X)
report("logistic regression with a leak", line(), leaky)
print(f"average prediction on the training rows equals the purchase rate: "
      f"{line().fit(X[train], bought[train]).predict_proba(X[train])[:, 1].mean():.4f} and {base:.4f}")
# Keep all buyers but only one non-buyer in ten, then repair the probabilities.
keep = bought[train] | (shop.random(40_000) < .1); small = line().fit(cross[train][keep], bought[train][keep])
q = small.predict_proba(cross[test])[:, 1]; p = .1 * q / (1 - q + .1 * q)
print(f"thinned training set: average prediction {q.mean():.3f}, repaired {p.mean():.4f}, real rate {bought[test].mean():.4f}; "
      f"AUC {roc_auc_score(bought[test], q):.4f} and {roc_auc_score(bought[test], p):.4f}")
```

| Model | AUC | Log loss |
|---|---|---|
| The same chance for everybody | 0.500 | 0.2181 |
| Order by popularity alone | 0.688 | — |
| Logistic regression | 0.699 | 0.2045 |
| Logistic regression and one cross | 0.808 | 0.1826 |
| Boosted trees, no cross given | 0.791 | 0.1873 |
| Logistic regression with a leak | 0.992 | 0.0155 |

Read the ladder from top to bottom. A list by popularity reaches 0.688, and logistic regression with all columns adds almost nothing. Now one could conclude that the problem is hard. But a single good column lifts the simplest model to 0.808, above the trees. The trees had to discover the interaction alone, and they came close. This is the typical picture. If you *know* the right interaction, a linear model with this column is hard to beat. If you do not know it, trees find most of it for you. So the comparison also tells you whether a column is missing.

The last row shows the leak. The invoice exists only after a purchase. In the training table it stands innocently next to the price. An AUC of 0.992 for a purchase prediction is not a success but a symptom.

The end of the output is about a question that is often asked as a follow-up: *what happens to the probabilities if you remove most of the non-buyers?* This is popular because it makes training fast. Keep each buyer, and each non-buyer only with probability $w$. In the original data, the odds of a purchase for some input are $p/(1-p)$. In the thinned data, the non-buyers are rarer by the factor $w$, so the odds are $q/(1-q)=p/\big(w(1-p)\big)$. Multiply by $w$ and solve for $p$:

```math
\frac p{1-p}=\frac{w\thinspace q}{1-q}\qquad\Longrightarrow\qquad p=\frac{w\thinspace q}{1-q+w\thinspace q}.
```

For $w=0.1$ and $q=0.5$ the true probability is $0.05/0.55=0.091$. In the program, the average prediction jumps to 28.7 percent while only 5.7 percent buy. After the repair it is 5.5. The AUC is the same before and after, because the formula keeps the order. If you keep all rows but give the non-buyers a smaller weight in the loss, the same thing happens with the same cure. Then $w$ is the weight of a non-buyer divided by that of a buyer.

### When may the baseline be replaced?

A colleague reports that boosted trees beat the logistic regression by 0.01 of AUC. Is this enough? Do not answer with yes or no. Ask three questions. Is the difference real, that is, larger than its error, on later data and not on a random part of the old data? What does it change where the decision is made? An AUC counts all pairs of buyers and non-buyers, but the store shows only the first ten products, so look at the top of the list. And what does the difference cost in time, in money and in care? The next section begins with the first of these questions.

In an interview about a table with 50 stable columns and a limit of less than a millisecond, a candidate who immediately proposes a large network shows less judgment than one who says: “I would start with logistic regression. It costs almost nothing, it shows whether the columns already separate the two classes, and its probabilities are easy to understand. I would replace it if trees gain more than the error of the measurement at the top of the list and still answer in time.” Name the evidence that would change your mind. This is what turns a preference into an argument.

## Comparing candidates statistically

Every choice in this chapter ends with a comparison of two measured numbers. Both contain chance. Here we learn to calculate how much, and we meet three traps: treating a paired comparison as an unpaired one, choosing the best of many, and believing that an offline gain arrives online in full.

### Pair the comparison

Two models A and B answer the same five test questions. For each question we write down the loss, where smaller is better.

| Question | Loss of A | Loss of B | Difference A − B |
|---|---|---|---|
| 1 | 0.10 | 0.08 | 0.02 |
| 2 | 0.90 | 0.85 | 0.05 |
| 3 | 0.30 | 0.31 | −0.01 |
| 4 | 1.50 | 1.42 | 0.08 |
| 5 | 0.20 | 0.19 | 0.01 |
| Mean | 0.60 | 0.57 | 0.03 |

Look at the columns of A and B. They jump between 0.1 and 1.5, because some questions are hard and others easy. But both models find the *same* questions hard. The last column hardly jumps at all. So the difference is known much better than each of the two means.

Let us measure this. The **standard deviation** $s$ of a column says how far its values typically lie from their mean. The mean of $n$ independent values has the **standard error** $s/\sqrt n$, the typical distance of the measured mean from the true one. For the last column, $s=0.035$ and the standard error is $0.035/\sqrt5=0.016$. The difference of 0.03 is about twice its error. Now forget that the questions were the same, as if A had answered five questions and B five others. The standard deviations are 0.59 and 0.56, and the standard error of the difference is $\sqrt{(0.59^2+0.56^2)/5}=0.36$. The same data now look like pure noise, with an error 23 times as large.

The general formula explains the gain. Let $\sigma_A$ and $\sigma_B$ be the standard deviations of the losses, and let $\rho$ be their **correlation**, a number between −1 and 1 that is near 1 when both columns rise and fall together. For one question, multiply out the square of the difference of the two deviations from their means. The result has three terms: the variance of A, the variance of B, and minus twice the covariance, which is $\rho\sigma_A\sigma_B$. Averaging over $n$ independent questions divides by $n$:

```math
\mathrm{Var}\big(\bar\ell_A-\bar\ell_B\big)=\frac{\sigma_A^2+\sigma_B^2-2\rho\thinspace\sigma_A\sigma_B}{n}.
```

If both standard deviations are equal, this is $2\sigma^2(1-\rho)/n$. Without pairing, the factor $1-\rho$ is missing. So pairing reduces the standard error by the factor $\sqrt{1-\rho}$. For $\rho=0.98$ this is $0.14$: the error becomes seven times smaller, for free. Expressed in data, you would need 50 times as many questions to reach the same precision without pairing.

How do you proceed in practice? Calculate the loss of each example for both models, subtract, and take the standard error of the differences. Some metrics are not averages over examples. The AUC, for example, compares *pairs* of examples. For these, use the **bootstrap**. Draw $n$ examples from the test set with repetition, calculate the metric of both models on this draw, and note the difference. Repeat this 1,000 times. The middle 95 percent of the differences give an interval. The important detail is that both models are always calculated on the *same* draw. Whoever draws separately for A and B destroys the pairing. For the AUC there is also a direct formula by DeLong and colleagues (Chapter 11).

### Rows are not always independent

In our store, one customer produces many rows. If a customer has an unusual taste, all of these rows are unusual in the same way. Ten rows of one person then carry less information than ten rows of ten people.

Write the difference for one row as the sum of a part $u$ that belongs to the user, with standard deviation $\tau$, and a part that belongs to the row, with standard deviation $\sigma$. With $K$ users and $m$ rows each, the row parts are averaged over $Km$ values, but the user parts only over $K$:

```math
\mathrm{Var}(\text{mean})=\frac{\sigma^2}{Km}+\frac{\tau^2}{K},\qquad\text{while the simple formula claims}\qquad\frac{\sigma^2+\tau^2}{Km}.
```

Take 2,000 users with 10 rows each, $\sigma=0.0707$ and $\tau=0.05$. The simple formula gives 0.00061 and the right one 0.00122, twice as much. More rows per user do not help here, because the second term does not contain $m$. More users do. The remedy is easy: first average the differences of each user, and then treat the 2,000 averages as the data. In a bootstrap, draw whole users.

The program does both comparisons with 20,000 examples in which the loss of B is lower by 1 percent on average, on hard and easy examples alike.

```python
import numpy as np, math
# Comparing two models on the same test set. Per-example log losses of the two models are strongly
# correlated (they fail on the same hard examples), so the paired difference has a much smaller variance.
cm_rng = np.random.default_rng(7401)
n = 20_000
hard = cm_rng.gamma(1.0, 0.35, n)                        # per-example difficulty shared by both models
lossA = hard + cm_rng.normal(0, 0.05, n)
lossB = hard * 0.99 + cm_rng.normal(0, 0.05, n)         # model B is 1% better on every example
diff = lossA - lossB
se_paired = diff.std(ddof=1) / math.sqrt(n)
se_unpaired = math.sqrt(lossA.var(ddof=1) / n + lossB.var(ddof=1) / n)
print(f"mean log loss A {lossA.mean():.4f}, B {lossB.mean():.4f}, difference {diff.mean():.4f}")
print(f"standard error of the difference: paired {se_paired:.5f}, as if from independent test sets {se_unpaired:.5f} "
      f"(ratio {se_unpaired / se_paired:.1f}); correlation of per-example losses {np.corrcoef(lossA, lossB)[0, 1]:.3f}")
boot = [diff[cm_rng.integers(0, n, n)].mean() for _ in range(1000)]
print(f"paired bootstrap 95% interval for the difference [{np.quantile(boot, 0.025):.4f}, {np.quantile(boot, 0.975):.4f}]")
# Examples are often not independent: 2,000 users with 10 examples each and a per-user effect on the difference.
users = np.repeat(np.arange(2000), 10)
diff_c = diff + cm_rng.normal(0, 0.05, 2000)[users]
naive = diff_c.std(ddof=1) / math.sqrt(n)
per_user = np.bincount(users, diff_c) / 10
cluster = per_user.std(ddof=1) / math.sqrt(2000)
print(f"with a per-user effect: standard error assuming independent examples {naive:.5f}, by user clusters {cluster:.5f}")
```

| Way of calculating | Standard error |
|---|---|
| Paired | 0.00050 |
| As if from two separate test sets | 0.00355 |
| With an effect per user, rows treated as independent | 0.00061 |
| With an effect per user, calculated from users | 0.00121 |

The difference between the models is 0.0038. With pairing, this is more than seven standard errors, and the bootstrap interval from 0.0029 to 0.0047 is far from zero. Without pairing, it is about one standard error, and a careless team would throw a real improvement away.

There is a last condition that no formula can check. The test set must look like the future. A random tenth of last year's rows contains the same customers and the same weeks as the training data. Take a later period instead (Chapter 72).

### Two models that are right or wrong

*Two classifiers reach 91.2 and 90.8 percent on the same 10,000 examples. Is the difference real?* Many candidates start to calculate with the two percentages. But the answer is not determined by them. We need to know on how many examples *exactly one* of the two is right.

Let $b$ be the number of examples that only A gets right, and $c$ the number that only B gets right. All others do not matter, because both models are right or both are wrong. We know that $b-c=40$, since A has 9,120 right answers and B has 9,080. If the models were equally good, each of the $b+c$ examples would be a fair coin toss. The difference $b-c$ would then have the mean 0 and the standard deviation $\sqrt{b+c}$. So we calculate

```math
z=\frac{b-c}{\sqrt{b+c}}.
```

If the two models disagree on 400 examples, $z=40/20=2.0$, just above the usual limit of 1.96. If they disagree on 1,600, $z=40/40=1.0$, and the difference is unremarkable. This is **McNemar's test**. It is the paired comparison for right and wrong. So the correct answer in an interview is: “I need the table of agreements. If the two models are very similar, 0.4 points can be real.”

Compare this with a case without pairing. *Search model A was used by 100 people and 90 were successful. Model B was used by 100 other people and 85 were successful.* *(Reported: Meta, PracHub, 2025, in our wording.)* Here no pairs exist. If both models are equal, the common rate is $175/200=0.875$. The standard error of the difference is $\sqrt{0.875\cdot0.125\cdot2/100}=0.047$, and $z=0.05/0.047=1.07$. A difference of this size or larger occurs by chance in 28 percent of the cases. For an interval, use the two separate rates: $0.05\pm1.96\cdot0.0466$, from $-0.04$ to $+0.14$. The result does not say that the models are equal. It says that 100 people are too few. How many are enough? To notice a rise from 85 to 90 percent with a chance of 80 percent, one needs 686 per group. And if ten kinds of questions are tested at the same time, the limit for each falls to $0.05/10$, so the conclusion does not change.

### How large must the test set be?

Turn the calculation around. Suppose that the differences have the standard deviation $\sigma_d$, and that a gain of $\delta$ would be worth having. The standard error is $\sigma_d/\sqrt n$. We call a result significant beyond 1.96 standard errors. To pass this line with a chance of 80 percent, the true gain must lie another 0.84 standard errors above it. So we need $\delta=(1.96+0.84)\thinspace\sigma_d/\sqrt n$, and thus

```math
n=\frac{(1.96+0.84)^2\sigma_d^2}{\delta^2}\approx\frac{7.85\thinspace\sigma_d^2}{\delta^2}.
```

In the program above, $\sigma_d=0.0707$. For a gain of 0.0038 we need about 2,700 independent examples. For a gain of 0.001 we need 39,000. Half the gain needs four times the data. Do this calculation *before* the comparison. Otherwise you may compare two models with a test set that could never have shown the difference.

### Luck in the training

So far, chance came from the test examples. But a neural network that is trained twice with different random starts gives two different models. If A beats B with one start each, A may have had the better start. The intervals above do not contain this, because they take the two trained models as given. They answer “is *this* model better than *that* one?”. If you want to know which *method* is better, train each of them several times and show the spread.

With little data, people like to repeat the split as well: divide the rows at random into training and test, train both methods, note the difference, and repeat this 30 times. Then they calculate a standard error from the 30 differences. This is wrong, and the reason is a favourite question. The 30 test sets overlap, and so do the training sets. The 30 differences are not independent, so they agree with each other more than they should.

How can we repair it? Let each difference have variance $\sigma^2$, and let any two have the correlation $\rho$. For $J$ repetitions, the variance of their mean is $\sigma^2\big(\rho+(1-\rho)/J\big)$, because the common part does not average out. The variance $s^2$ that we calculate from the 30 values sees only the part that is *not* common, and its expected value is $\sigma^2(1-\rho)$. Divide the two:

```math
\frac{\mathrm{Var}(\text{mean})}{\mathbb E[s^2]}=\frac{\rho+(1-\rho)/J}{1-\rho}=\frac1J+\frac\rho{1-\rho}.
```

The simple test uses only $1/J$. Nadeau and Bengio (2003) proposed to take $\rho$ as the share of the rows that lie in the test set, $n_{\text{test}}/(n_{\text{test}}+n_{\text{train}})$. Then the second term is $n_{\text{test}}/n_{\text{train}}$, and the corrected test statistic is

```math
t=\frac{\bar d}{\sqrt{\left(\frac1J+\frac{n_{\text{test}}}{n_{\text{train}}}\right)s^2}}.
```

With 40 test rows, 160 training rows and 30 repetitions, the bracket is $1/30+40/160=0.283$ instead of 0.033. The error is $\sqrt{8.5}=2.9$ times as large as the simple one. The value of $\rho$ is a rule of thumb and not a theorem, so we test it. In the program, two methods see different halves of the columns. With an advantage of zero, both halves are equally useful, and each “significant” result is a false alarm. A good test should raise it in 5 percent of the cases.

```python
import numpy as np
from scipy import stats
split_rng = np.random.default_rng(7412)
def compare(datasets=1000, n=200, n_test=40, repeats=30, edge=0.0):
    """Two learners see different halves of the columns. With edge 0, both halves are equally useful."""
    n_train, alarms = n - n_test, np.zeros(2)
    for _ in range(datasets):
        X = split_rng.normal(size=(n, 10)); w = np.r_[np.full(5, .3 + edge), np.full(5, .3)]
        y = X @ w + split_rng.normal(size=n); d = np.empty(repeats)
        for r in range(repeats):
            order = split_rng.permutation(n); te, tr = order[:n_test], order[n_test:]; loss = []
            for cols in (slice(0, 5), slice(5, 10)):
                A = X[tr, cols]; b = np.linalg.solve(A.T @ A, A.T @ y[tr]); loss.append(np.mean((y[te] - X[te, cols] @ b) ** 2))
            d[r] = loss[1] - loss[0]
        v = d.var(ddof=1)
        for k, factor in enumerate((1 / repeats, 1 / repeats + n_test / n_train)):     # naive, corrected
            alarms[k] += 2 * stats.t.sf(abs(d.mean()) / np.sqrt(factor * v), repeats - 1) < .05
    return alarms / datasets
for edge in (0.0, 0.1, 0.2):
    naive, corrected = compare(edge=edge)
    print(f"advantage {edge:.1f}: 'significant' with the simple t-test {naive:.1%}, with the corrected one {corrected:.1%}")
```

| True advantage of A | Simple test finds a difference | Corrected test finds a difference |
|---|---|---|
| None | 48.1% | 3.9% |
| Small | 86.2% | 41.2% |
| Larger | 99.4% | 90.8% |

The first row is the important one. With the simple test, almost every second comparison of two *equally good* methods ends with a winner. The corrected test stays near its 5 percent. Its price is visible in the second row: it finds a small true advantage in fewer than half of the cases. More repetitions do not help much, because the term $40/160$ stays. The 200 rows simply do not contain more information.

### Selection inflates the winner

We try 100 settings and take the one with the best validation score. How good is it really? Suppose that all settings are *equally good* and that each score has a random error with standard deviation $\sigma$. The best score is then the one with the largest error. We have selected luck.

How large is this luck? Start with two settings and errors $Z_1$ and $Z_2$ that follow a standard normal distribution. The larger of two numbers is their mean plus half of their distance: $\max(Z_1,Z_2)=\frac{Z_1+Z_2}2+\frac{\vert Z_1-Z_2\vert}2$. The first part has the mean zero. The difference $Z_1-Z_2$ is normal with variance 2, and the mean size of such a number is $\sqrt2\cdot\sqrt{2/\pi}=2/\sqrt\pi$. Half of it is $1/\sqrt\pi=0.56$. So already with two equal candidates, the winner looks 0.56 standard errors better than it is.

For $k$ candidates, write $m_k$ for the mean of the largest error. There is a short proof that it cannot be larger than $\sqrt{2\ln k}$. For any positive number $t$, the function $e^{tx}$ is convex, which means that it curves upwards. For such a function, the value at the mean is at most the mean of the values (Jensen's inequality), so $e^{t\thinspace m_k}\le\mathbb E[e^{t\max_iZ_i}]$. The largest of $k$ positive numbers is at most their sum, so this is at most $k\thinspace\mathbb E[e^{tZ}]=k\thinspace e^{t^2/2}$. Take logarithms and divide by $t$: $m_k\le\frac{\ln k}t+\frac t2$. The right side is smallest for $t=\sqrt{2\ln k}$, and there it equals $\sqrt{2\ln k}$. The exact values are 1.54 for 10 candidates, 2.51 for 100 and 3.24 for 1,000. The luck grows, but slowly.

Real candidates are not equally good, and this helps. Suppose that their true qualities scatter with standard deviation $\tau$ around a common mean, and the errors with $\sigma$. A measured lead over the mean then consists partly of quality and partly of luck, and if both are normally distributed, the share $\tau^2/(\tau^2+\sigma^2)$ of it is real on average. If quality and noise scatter equally, half of the winner's lead will disappear. This effect is called the **winner's curse** or the optimizer's curse (Chapter 68).

What should one do? Keep a **confirmation set** that nobody touches while choosing. Measure the winner on it once and report this number. If the data are too few for three parts, use **nested cross-validation**: an outer loop holds back one part of the data, an inner loop chooses the settings on the rest, and the held-back part measures the result of the whole procedure. It costs many trainings, but the reported number has never been used for a choice.

And what about a test set that has been used by everybody for ten years? In principle, it becomes a validation set. How bad is this in practice? Recht and colleagues (2019) built new test sets for two famous image collections and found that the accuracies fell by 3 to 15 points on one (CIFAR-10) and by 11 to 14 points on the other (ImageNet). But models that were better on the old set were also better on the new one, and the results suggest, in the authors' reading, that the drops came from slightly harder pictures and not from the repeated use. So reuse is a real danger in theory, and it must be measured and not simply assumed.

### Offline gains are attenuated online

A model improves the offline metric by 2 percent. What will the online experiment show? Take all launches of the last years and draw a point for each: the offline gain to the right, the online gain upwards. Fit a line. Its slope translates offline into online.

Suppose that a launch has the true offline effect $d$ and that its online effect is $y=\beta d$, plus noise that has nothing to do with $d$. We do not know $d$, only the measured value $\hat d=d+e$ with an error $e$ that is independent of $d$. The slope of a fitted line is the covariance of the two columns, divided by the variance of the horizontal one. The covariance of $y$ with $\hat d$ is $\beta\thinspace\mathrm{Var}(d)$, because $e$ has nothing to do with $y$. The variance of $\hat d$ is $\mathrm{Var}(d)+\mathrm{Var}(e)$. So the slope is

```math
\beta\thinspace\frac{\mathrm{Var}(d)}{\mathrm{Var}(d)+\mathrm{Var}(e)}.
```

If the errors scatter as much as the true effects, the slope is only half of $\beta$. This is called **attenuation**: noise in the horizontal direction makes a line flatter. Is the flat slope wrong, then? No. If you want to predict the online effect from the next *measured* offline gain, it is exactly the right factor, because the next measurement will be noisy too. So two things reduce what arrives online. The offline metric measures something else than the business wants, which is contained in $\beta$. And it is noisy, which is contained in the fraction.

One caution belongs here. The history contains mostly changes that somebody *decided* to launch, so weak ones are missing. Record all experiments, also the failed ones, or the line is fitted to a selected past.

The next program checks both the winner's luck and the slope.

```python
# Selecting the best of k candidates on a noisy validation set. All candidates have the same true quality;
# the winner's validation score is optimistic by about sigma * E[max of k standard normals].
wc_rng = np.random.default_rng(7402)
sigma = 0.004                                            # standard error of each validation estimate
for k in [10, 100, 1000]:
    val = wc_rng.normal(0, sigma, (2000, k))
    best = val.max(axis=1)
    fresh = wc_rng.normal(0, sigma, 2000)                 # the winner re-measured on a confirmation set
    m_k = wc_rng.standard_normal((4000, k)).max(axis=1).mean()
    print(f"k={k:5d}: winner's validation gain {best.mean():+.4f} (sigma * E[max] = {sigma * m_k:.4f}; "
          f"sigma*sqrt(2 ln k) = {sigma * math.sqrt(2 * math.log(k)):.4f}); "
          f"on a confirmation set {fresh.mean():+.4f}")
# Offline-online attenuation: true effects d ~ N(0, 0.01^2); offline estimates add noise of sd 0.01; online
# effects equal 0.5 d plus noise. The regression slope of online on offline is 0.5 * 0.5 = 0.25.
d = wc_rng.normal(0, 0.01, 400); off = d + wc_rng.normal(0, 0.01, 400); on = 0.5 * d + wc_rng.normal(0, 0.002, 400)
slope = np.polyfit(off, on, 1)[0]
print(f"slope of online on offline effects across 400 launches: {slope:.3f} (true transfer 0.5, attenuation "
      f"factor Var(d)/(Var(d)+noise) = 0.5, predicted slope 0.25)")
```

| Candidates | Winner's gain on the choice set | Predicted by $\sigma m_k$ | On a confirmation set |
|---|---|---|---|
| 10 | +0.0062 | 0.0062 | +0.0001 |
| 100 | +0.0101 | 0.0100 | 0.0000 |
| 1,000 | +0.0129 | 0.0129 | +0.0001 |

All candidates are equally good, and yet the winner of 1,000 seems to be better by 0.0129. On fresh data, nothing remains. In the second part, the true transfer is 0.5 and half of the offline variance is noise, so the formula predicts 0.25. The 400 simulated launches give 0.280. With 400 points, such a slope has a standard error of about 0.014, so this is two standard errors too high, a normal amount of bad luck. A real company with 40 launches would know the slope only within about 0.05.

### From the measured gain to the money

Now we can close the circle to the first section. We know the offline gain with its error, the slope with its error, and the costs. Multiply them, but with the uncertainty. The next program draws the offline gain and the slope many times from their possible values and calculates the net value for each draw. It uses the numbers of the store: 600 million dollars of margin per year, and extra costs of 210,000 dollars for the network with learned vectors or 1.14 million for the transformer. As the slope, we assume that an improvement of the log loss by 0.001 increases purchases by 0.08 percent, with a standard error of 0.03.

```python
import numpy as np
decide = np.random.default_rng(7423)
def decision(gain, users, slope, slope_error, money_per_gain, extra_cost, draws=20_000):
    """gain: loss of the old model minus loss of the new one, one entry per test row."""
    _, row_user = np.unique(users, return_inverse=True); rows = np.bincount(row_user); total = np.bincount(row_user, gain); k = len(rows)
    est = total.sum() / rows.sum()
    error = np.sqrt(k / (k - 1) * np.sum((total - est * rows) ** 2)) / rows.sum()            # whole users are the unit
    online = decide.normal(est, error, draws) * decide.normal(slope, slope_error, draws)       # both numbers are uncertain
    net = online * money_per_gain - extra_cost
    return est, error, net.mean(), np.quantile(net, [.05, .95]), np.mean(net < 0)
users = np.repeat(np.arange(2000), 10)
gain = decide.normal(.0038, .07, 20_000) + decide.normal(0, .05, 2000)[users]                 # like the two models above
for name, cost in (("210,000 a year", .21e6), ("1,140,000 a year", 1.14e6)):
    est, error, mean, (low, high), bad = decision(gain, users, slope=.8, slope_error=.3, money_per_gain=600e6, extra_cost=cost)
    print(f"extra cost {name:17s} offline gain {est:.4f} +- {error:.4f}; net value {mean / 1e6:+.2f} M a year, 90% between {low / 1e6:+.2f} and {high / 1e6:+.2f}; loses money with chance {bad:.0%}")
```

| Extra cost per year | Net value | 90 percent of the draws | Chance of losing money |
|---|---|---|---|
| USD 0.21 M | USD +2.35 M | from +0.63 to +4.43 | 1% |
| USD 1.14 M | USD +1.43 M | from −0.26 to +3.49 | 9% |

The last column is more useful for a meeting than a significance test. For the cheap model there is almost nothing to discuss. For the expensive one, the answer depends on whether the company can live with a 9 percent chance of a loss, or whether an online test for two weeks is cheaper than the doubt. The table also shows what to measure next. If the interval comes mainly from the slope and not from the offline gain, a larger offline test set is a waste, and the online experiment is what you need.

## Matching model families to problem shapes

### What does the input look like?

The shape of the input and the kind of the decision suggest a family of models. The limits then choose within the family. The table gives a first idea for each shape. The rest of the section explains the reasons, because the reasons are what you are asked for.

| Shape of the problem | Typical first choice | Why |
|---|---|---|
| A table with columns of different kinds, up to millions of rows | Gradient-boosted trees | Copes with outliers, gaps and interactions without much tuning |
| Billions of rows with names that have millions of values (users, products) | Learned vectors followed by a network (DLRM, DCN) | Learns what each name means and grows with the data |
| Find a few among millions or billions of items | Two-tower model with approximate nearest-neighbour search | The item vectors are calculated in advance, and the search looks at a small part of them |
| Put ten to a few hundred candidates into a precise order | Cross-encoder, or a ranker with many features | Reads the question and the candidate together |
| A list of actions whose order matters | Sequence models (transformers, attention over the history) | Uses the order and the content of the last actions |
| Relations between things (friends, shared devices, payments) | Features from the graph, graph neural networks | Information travels along the connections |
| Text, images, sound | Encoders trained in advance, frozen or adapted | Transfers what was learned from huge collections |
| Free answers and reasoning | Large language models with search and tools | General ability; search and tools supply the facts |
| Decisions in a row with late consequences | Bandits, and reinforcement learning only where it is justified | Must try things out and connect late results with early actions |

### Averaging trees and correcting trees

A **decision tree** asks questions of the form “is the price above 50?” and goes left or right until it reaches a leaf with a number. It can express “if the amount is large *and* the device is new” without any help. A single deep tree, however, is unstable. A few different rows can change the first question and then everything below it. There are two ways to build something reliable from trees, and *Compare random forests with gradient-boosted trees* is a common question. *(Reported: TikTok, PracHub, 2025, in our wording.)*

A **random forest** trains many deep trees independently, each on a random draw of the rows, with a random part of the columns at each question. It then averages them. Averaging removes the instability, as we shall calculate in the section on ensembles. The trees can be trained at the same time, and more trees do not cause overfitting. They only cost memory and time.

**Boosting** works one after the other. Each small tree corrects the errors that remain. An example by hand: three products with sizes 1, 2 and 3 have the values 2, 4 and 12. We begin with the mean 6 for all. The remaining errors are $-4$, $-2$ and $6$. A tree with a single question, “is the size above 2?”, predicts the mean error on each side: $-3$ on the left and $6$ on the right. We add only half of it, because small steps generalize better. This factor of 0.5 is the learning rate. The predictions become 4.5, 4.5 and 9, and the errors shrink to $-2.5$, $-0.5$ and $3$. The next tree works on these.

So a forest starts with trees that are right on average but unstable, and reduces the *variance*. Boosting starts with trees that are too simple, and reduces the *bias*. It usually reaches a higher accuracy, but it needs care. Too many rounds follow the noise, so one stops when the validation error rises. With wrong labels, boosting chases the wrong rows, while the forest averages them away. In the service, some hundred shallow trees are small and fast, while a forest of deep ones can need gigabytes. Neither needs scaled columns: a question “above 50 euros?” is the same as “above 5,000 cents?”. Any transformation that keeps the order of the values leaves the possible splits unchanged.

### Why trees often win on tabular data

A table with age, price, country and number of visits has no geometry. In a picture, neighbouring pixels belong together, and a convolution uses this. In a table, “age” is not a neighbour of “country”. Trees fit this world well. They cut one column at a time, at any place, and the cut can be sharp. They do not care about the scale. A column that explains nothing is rarely chosen. Many libraries also handle missing values by learning on which side the gaps belong.

A neural network starts with weighted sums of *all* columns, and small changes of the input lead to small changes of the output. So it prefers smooth functions, needs scaled inputs, and must first learn to ignore the useless columns. Grinsztajn, Oyallon and Varoquaux (2022) compared both on 45 data sets with around 10,000 rows and found trees ahead. From their experiments they derive three tasks for networks: be robust against uninformative columns, respect the orientation of the data, and learn irregular functions easily. McElfresh and colleagues (2023) looked at 176 data sets and give a more balanced picture. On many of them, the difference is negligible, or light tuning of the trees matters more than the choice of the family. Trees were clearly better when columns were skewed or had heavy tails.

Do not take this on trust. The next two programs let you see it. The first is a table with heavy tails, a sharp threshold, an interaction, a set of special values and ten useless columns.

```python
# 2. Trees vs a neural network on heavy-tailed tabular data with interactions and noise features.
n = 40_000
X = np.column_stack([rng.lognormal(0, 2, n), rng.lognormal(1, 1.5, n), rng.normal(size=n),
                     rng.integers(0, 50, n), *[rng.normal(size=n) for _ in range(10)]])
logit = (1.5 * (np.log1p(X[:, 0]) > 2) - 1.0 * (X[:, 1] > 20) * (X[:, 2] > 0)
         + 0.8 * np.isin(X[:, 3], [3, 7, 11, 19]) - 1.0)
y = rng.random(n) < 1 / (1 + np.exp(-logit))
tr, te = slice(0, 30_000), slice(30_000, None)
gbdt = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05).fit(X[tr], y[tr])
scaler = StandardScaler().fit(X[tr])
mlp = MLPClassifier(hidden_layer_sizes=(64, 64), max_iter=200, early_stopping=True,
                    random_state=0).fit(scaler.transform(X[tr]), y[tr])
mlp_log = MLPClassifier(hidden_layer_sizes=(64, 64), max_iter=200, early_stopping=True, random_state=0)
Xl = X.copy(); Xl[:, :2] = np.log1p(Xl[:, :2])
scaler_l = StandardScaler().fit(Xl[tr]); mlp_log.fit(scaler_l.transform(Xl[tr]), y[tr])
for name, p in [("GBDT, raw features", gbdt.predict_proba(X[te])[:, 1]),
                ("MLP, raw features", mlp.predict_proba(scaler.transform(X[te]))[:, 1]),
                ("MLP, log-transformed", mlp_log.predict_proba(scaler_l.transform(Xl[te]))[:, 1])]:
    print(f"{name:22s} AUC {roc_auc_score(y[te], p):.3f}")
```

| Model | AUC |
|---|---|
| Boosted trees, raw columns | about 0.65 |
| Network, raw columns | 0.618 |
| Network, after taking logarithms of the two heavy columns | 0.606 |

(The trees choose a random part for early stopping without a fixed seed, so their value changes between 0.649 and 0.651.) The trees are ahead. Taking logarithms did not help the network, so the heavy tails were not its main problem here.

What was it, then? The second program separates the causes. It builds one target from sharp steps and one from smooth curves, and changes one thing at a time. “Rotated” means that each new column is a mixture of all old ones, so no information is lost, but the columns lose their individual meaning.

```python
from sklearn.model_selection import train_test_split
turn = np.random.default_rng(7414); m = 12_000
def score_pair(data, y):
    a, b, ya, yb = train_test_split(data, y, test_size=4000, random_state=0); s = StandardScaler().fit(a)
    trees = HistGradientBoostingClassifier(max_iter=150, learning_rate=.08, random_state=0).fit(a, ya)
    net = MLPClassifier((64, 64), alpha=1e-3, early_stopping=True, max_iter=100, random_state=0).fit(s.transform(a), ya)
    return roc_auc_score(yb, trees.predict_proba(b)[:, 1]), roc_auc_score(yb, net.predict_proba(s.transform(b))[:, 1])
Z = turn.normal(size=(m, 6)); smooth = 1.2 * np.sin(Z[:, 0]) + Z[:, 1] * Z[:, 2]
steps = 2.0 * (Z[:, 0] > .3) - 2.0 * (Z[:, 1] > 0) * (Z[:, 2] < .5) + 1.5 * (np.abs(Z[:, 3]) < .4)
u = turn.random(m); label = lambda f: u < 1 / (1 + np.exp(-(f - f.mean()) * 1.5))
rotation, _ = np.linalg.qr(turn.normal(size=(6, 6))); noise = turn.normal(size=(m, 60))
for name, data, y in (("steps, original columns", Z, label(steps)), ("steps, columns rotated", Z @ rotation, label(steps)),
                      ("steps, 60 useless columns added", np.c_[Z, noise], label(steps)), ("smooth, original columns", Z, label(smooth)),
                      ("smooth, columns rotated", Z @ rotation, label(smooth)), ("smooth, 60 useless columns added", np.c_[Z, noise], label(smooth))):
    trees, net = score_pair(data, y); print(f"{name:34s} trees {trees:.3f}   network {net:.3f}")
```

| Target and columns | Trees | Network |
|---|---|---|
| Steps, original columns | 0.867 | 0.850 |
| Steps, columns rotated | 0.805 | 0.845 |
| Steps, 60 useless columns added | 0.864 | 0.717 |
| Smooth, original columns | 0.834 | 0.842 |
| Smooth, columns rotated | 0.831 | 0.848 |
| Smooth, 60 useless columns added | 0.801 | 0.785 |

Compare the first two rows. The rotation costs the trees six points and the network almost nothing. The trees lived from the fact that the important question concerns *one* column. The network never used this fact. This is what “respect the orientation” means. The third row shows the other cause. Sixty useless columns barely disturb the trees, and the network loses 13 points. In the smooth world without useless columns, the network is slightly better.

So the honest answer to “trees or network?” is a question back: do the single columns have a meaning, are there many useless ones, is the target rough or smooth? One artificial data set proves nothing in general. It shows a mechanism, and it shows why you should always run the trees.

### Why neural networks become attractive at scale

Now change the problem. The store has 100 million users and 500 million products, and each has a number as its name. A tree can ask “is the product number above 7,213?”, which means nothing. A network gives each name a **learned vector**, also called an embedding: a list of, say, 64 numbers that the training adjusts. Products that are bought by the same people get similar vectors. So the network learns the meaning of a name from behaviour (Chapter 73).

Four more things speak for networks at this size. They read lists, text and pictures directly. They can predict several outcomes at once and share what they have learned. Their vectors can be used again by other teams. And they train on accelerators, one batch after the other, on data that never fit into memory at once. This is why the ranking systems of the largest platforms are networks, while many systems for fraud, credit risk and prices use trees. The two are also combined: a network turns text or history into a vector or a score, and the trees use it as one more column.

### Pretrained models for tables

Since 2022, a third option has appeared. **Tabular foundation models** such as TabPFN are transformers that were trained once, on a large supply of artificial tables. They receive your training table *as input*, together with the rows to be predicted, and give the answer in one pass, without training. The idea is the same as with examples in the prompt of a language model.

How good are they? The benchmark TabArena (Erickson et al., 2025) reports that boosted trees are still strong, that networks have caught up when they get a larger time budget and are combined, and that foundation models excel on smaller data sets. The report on TabPFN-2.5 (Grinsztajn et al., 2025) is made for up to 50,000 rows and 2,000 columns and claims to beat tuned trees clearly on this benchmark. TabICLv2 (Qu et al., 2026) reports results beyond the previous best without tuning, and applies the idea to tables with millions of rows. These are claims of the authors of the models, so test them on your own data.

The weakness is the answer time, because the model reads the training table as part of its input, while trees need only a few hundred comparisons. One paper that is addressed to fraud detection (Tanna et al., 2026) measures 151 to 1,275 milliseconds on a graphics processor for the best of these models, where the application has 2. Its solution is distillation: the large model labels data offline, and boosted trees learn from it. The trees then need 1.9 milliseconds and keep 96.5 percent of the teacher's AUC. The same paper reports that the advantage over tuned trees is small when there are more than 21 columns, and that copying even hurts on data with many columns where the teacher itself is worse than the trees. So the baseline comparison of this chapter has become more important and not less.

### Choose a model when the traffic mix changes

The choice also depends on *who* asks. Our store has a linear model and a large model that finds interactions. In offline tests, the large one improves the accuracy from 90 to 91 percent for known users, and from 60 to 72 percent for new ones. But the servers can run it only 120 times per second, while 1,000 requests arrive.

Which requests should get it? Calculate the gain per call. A call for a new user brings $0.72-0.60=0.12$ additional right answers on average. A call for a known user brings 0.01, twelve times less. So new users come first. If 100 of the 1,000 requests come from new users, all of them get the large model, which gives 12 more right answers per second. Twenty calls remain, and they give 0.2 more. This calculation assumes that the measured gains hold for exactly the requests that we send, and that each right answer is worth the same.

Now a campaign doubles the new users to 200 per second, while the total stays at 1,000. All of them would need 200 calls, 80 more than possible. If we choose 120 of them at random, the accuracy for new users is $`(120\cdot0.72+80\cdot0.60)/200=67.2`$ percent. Perhaps we can choose better, by sending those new users who profit most. But this is a claim, and it needs a signal that is known before the call and a test on data that were not used for finding it.

```python
from fractions import Fraction

large_calls = 120
new_requests = 200
routed_accuracy = (large_calls * Fraction("0.72")
                   + (new_requests - large_calls) * Fraction("0.60")) / new_requests
assert routed_accuracy == Fraction("0.672")
```

Look at the store as a whole. Before the campaign, 88.2 percent of all answers were right. After it, only 85.4 percent are. No model has become worse and no program has a bug. The mixture has changed. If you look only at the total, you will search for a fault that does not exist. Always show the quality for each group next to the total. And even in the quiet state, 120 is less comfortable than it looks. If new users arrive at random with a mean of 100 per second, then in 2.3 percent of the seconds more than 120 come. Decide in advance what happens then: the rest gets the small model, and nobody waits.

### A Compact Mathematical View

It helps to see the families as scoring functions $s$ that can express more and more. Here $u$ is a user, $i$ an item and $x$ a list of features.

| Family | Score | What is new |
|---|---|---|
| Linear model | $s(x)=w^\top x$ | One weight per column |
| Trees | $s(x)=\sum_mf_m(x)$ | Thresholds and interactions between columns |
| Matrix factorization | $s(u,i)=u^\top v_i$ | A learned vector for each user and item |
| Two towers | $s(u,i)=f_\theta(u)^\top g_\phi(i)$ | The vectors are calculated from features, so new items work |
| General ranker | $s(u,i)=h_\psi(u,i)$ | User and item are read together |
| Ranker with history | $s(u,i)=h_\psi(H_u,i)$ with $H_u=f(i_1,\dots,i_t)$ | The order of the last items $i_1,\dots,i_t$ |

The letters $\theta$, $\phi$ and $\psi$ stand for the trained parameters. If we also give the ranker vectors $E$ for the text and the picture of the item, we obtain

```math
s(u,i)=h\big(H_u,\ E_{\text{text}}(i),\ E_{\text{image}}(i),\ x_i\big).
```

From matrix factorization on, each step down contains the one above it as a special case and can express more. As a rule, it also costs more to calculate and to operate. The most important border lies between the two towers and the general ranker. Above it, the item can be prepared without knowing the user. Below it, single inputs such as the text vector can still be prepared, but the score itself cannot, because it needs both sides. The next section is about this border.

## Retrieval and ranking architectures

### A vector for each side

**Matrix factorization** is the oldest of the methods in this section. Imagine a table with a row per user and a column per product, with 1 where something was bought. Give each user a vector $u$ and each product a vector $v$ of $d$ numbers, and choose them so that the **dot product** $u^\top v=\sum_{k=1}^du_kv_k$ is large where the table has a 1. With one million users, 100,000 products and $d=64$, a table of $10^{11}$ entries is described by $(1{,}000{,}000+100{,}000)\cdot64=70$ million numbers. This compression is the point. The model cannot remember each entry, so it must find what users have in common, such as a taste for sports or a low budget. Its limit is that a vector exists only for a known user and a known product. A product that was added this morning has none, and the query, the time and the text are not used (Chapter 54).

A **two-tower model** repairs this. The vectors are not stored but calculated: a network $f_\theta$ turns the features of the user and the query into $u$, and a second network $g_\phi$ turns the features of the product into $v$. A new product has a text and a price, so it has a vector immediately. Matrix factorization is the special case in which the only feature is the name.

How is it trained? For a user who bought product $i^+$, the loss compares it with some products that were not bought. With the scores 2 for the right product and 1 and 0 for two others, the **softmax** gives the right one the probability $e^2/(e^2+e^1+e^0)=0.665$, and the loss is $-\ln0.665=0.41$. The choice of the others matters as much as the network (Chapter 72).

Why is this architecture so important? Not because it is the most accurate one. The point is **separability**: the product vector does not depend on the user. So the vectors of all 500 million products can be calculated in the night. When a request arrives, only one vector is calculated, for the user, and an index for approximate nearest neighbours finds the products with the largest dot products without looking at all of them (Chapter 82). Without this separation, the search would need 500 million runs of a network for one page.

This is a general lesson. Suppose that you must find 20 products among 500 million. One can say “this is binary classification of user and product pairs”. Statistically this is correct, and it is impossible to calculate. A good answer splits the problem into finding and ordering before it names any model.

### What a dot product cannot say

The separation has a price. The two sides meet only once, in one sum of $d$ products. Whatever the network knows about the user must fit into $d$ numbers before it sees the product. Take the query “phone case for model X12, not transparent”. Whether a product fits depends on one word in its description. A vector that was made before anyone knew the query can hardly keep each such word.

Can we say this precisely? Put all scores into a table $S$ with a row for each of $n$ users and a column for each of $n$ products. If $U$ contains the user vectors as rows and $V$ the product vectors as rows, then $S=UV^\top$. The **rank** of a table is the smallest number of columns from which all its columns can be built as weighted sums. Each column of $S$ is a weighted sum of the $d$ columns of $U$. So the rank of $S$ is at most $d$. A table with a higher rank cannot be represented exactly. The smallest example has two users and two products, and each user wants the product with the same number: the scores should be 1 on the diagonal and 0 elsewhere. With $d=1$, each score is a product $u_iv_j$. The two zeros need $u_1v_2=0$ and $u_2v_1=0$, so one factor in each is zero, and then $u_1v_1$ or $u_2v_2$ or both are zero as well. So it is impossible.

But be careful with this argument, because a good interviewer will push here. For *ordering* we do not need the exact scores. We only need the right product at the top. For this, two numbers are enough for any size: put user $i$ and product $i$ at the same point of a circle, with a different angle for each $i$. The dot product of two points on a circle of radius 1 is the cosine of the angle between them. It is 1 for the right product and smaller for all others. So dimension 2 “suffices”. What is the catch? With $n$ points, the neighbour has the score $\cos(2\pi/n)$. For $n=300$, the lead of the right product is only $0.0002$. The smallest error in a vector turns the order around. So the number of dimensions buys not only the possibility of the right order but the *safety* of it.

The next program learns vectors for 300 such pairs, and then adds small random errors of length 0.1 to all vectors, as they would come from new data or from compression.

```python
import numpy as np, torch
torch.manual_seed(7415); torch.set_num_threads(4)
# 300 queries, 300 documents, and exactly one right document per query. What can a dot product of d numbers do?
count = 300; right = torch.arange(count)
def learn(d, steps=1500):
    Q, D = (torch.nn.Parameter(torch.randn(count, d)) for _ in range(2)); opt = torch.optim.Adam([Q, D], lr=.03)
    for _ in range(steps):
        q, v = (torch.nn.functional.normalize(t, dim=1) for t in (Q, D)); opt.zero_grad()
        torch.nn.functional.cross_entropy(30 * q @ v.T, right).backward(); opt.step()
    return q.detach(), v.detach()
print("numbers per vector   right first   smallest lead   right first after small errors in the vectors")
for d in (2, 4, 8, 16, 64):
    q, v = learn(d); s = q @ v.T; other = s.clone(); other.fill_diagonal_(-9); lead = s.diagonal() - other.max(1).values
    blur = lambda t: torch.nn.functional.normalize(t + .1 * torch.randn_like(t) / d ** .5, dim=1)       # length of the error: 0.1
    print(f"{d:12d} {(lead > 0).float().mean():16.1%} {lead.min():13.3f} {((blur(q) @ blur(v).T).argmax(1) == right).float().mean():18.1%}")
angle = np.arange(count) * 2 * np.pi / count; ring = np.c_[np.cos(angle), np.sin(angle)]
print(f"points on a circle: right first {np.mean((ring @ ring.T).argmax(1) == np.arange(count)):.0%}, lead {1 - np.cos(2 * np.pi / count):.5f}")
# Factorization machine: all pairs at once, by the formula with squares.
V = np.array([[1., 2], [0, 1], [3, -1]]); x = np.array([1., 2, 1])
pairs = sum(V[i] @ V[j] * x[i] * x[j] for i in range(3) for j in range(i + 1, 3))
print("sum over pairs", pairs, " by squares", .5 * np.sum((x @ V) ** 2 - (x ** 2) @ (V ** 2)))
```

| Numbers per vector | Right product first | Smallest lead | Right product first after small errors |
|---|---|---|---|
| 2 | 98.7% | 0.000 | 10.3% |
| 4 | 100% | 0.066 | 99.3% |
| 8 | 100% | 0.261 | 100% |
| 16 | 100% | 0.319 | 100% |
| 64 | 100% | 0.372 | 100% |

With two numbers, the order is right on paper and useless in practice. (The last lines of the output belong to the subsection on ranking models below.)

### Reading both together

A **cross-encoder** reads the query and the product description as one text. Each word of the query can look at each word of the description. This is far better for fine differences. The price is that nothing can be prepared: for $N$ candidates it needs $N$ runs. If one run takes 0.2 milliseconds on average in large batches, 100 candidates need 20 milliseconds. All 500 million products need 28 hours, for one request.

Between the two lies **late interaction**, known from the model ColBERT (Khattab and Zaharia, 2020). It stores a vector for each *word* of the document. For the score, each word of the query looks for its most similar word in the document, and these largest similarities are added. A small example: the query has two words, the document three. The similarities are 0.9, 0.1 and 0.2 for the first query word and 0.3, 0.2 and 0.8 for the second. The score is $0.9+0.8=1.7$. The document vectors can be calculated in advance, and the interaction is only a maximum and a sum. The price is memory. A document of 100 words with vectors of 128 numbers in 2 bytes needs 25,600 bytes, against 256 bytes for one vector. For 500 million documents these are 12.8 terabytes instead of 128 gigabytes.

| | Two towers | Late interaction | Cross-encoder |
|---|---|---|---|
| Item side prepared in advance | yes, one vector | yes, one vector per word | no |
| Where both sides meet | one dot product | a maximum per query word | in each layer |
| Suitable for | millions to billions | thousands to millions | ten to a few hundred |
| Main weakness | fine details | memory | time per candidate |

So “two towers or cross-encoder?” is usually the wrong question. Use the first to find and the second to order.

### Cascades

Put the models in a row. The first is cheap and looks at everything, the last is expensive and looks at little. This is a **cascade**:

```math
500\text{ million}\ \xrightarrow{\text{search with vectors}}\ 1000\ \xrightarrow{\text{small ranker}}\ 100\ \xrightarrow{\text{cross-encoder}}\ 20 .
```

If the search takes 2 milliseconds, the small ranker 0.01 per product and the cross-encoder 0.2, the time is $2+1000\cdot0.01+100\cdot0.2=32$ milliseconds. The expensive model sees only $100/(5\cdot10^8)$ of the catalogue. We obtain much of its quality and pay for it on a hundred products.

What can go wrong? First, a product that is lost early never comes back. The first stage limits everything after it, so it is judged by its recall, the share of the good products that it keeps, and not by its order. Second, the stages learn from different worlds. The ranker is trained on products that were shown. The search meets products that were never shown. So the two can disagree about the same product. Third, a better stage can make the system worse. A new search may bring more unusual candidates that the old ranker does not know and scores badly. Fourth, faults are harder to find, because each stage hides the errors of the one before. So measure the recall of each stage *and* the quality of the whole.

### Practice separating candidate count from request latency

A service narrows 500 million products to 1,000. A colleague writes: “our cascade is 500,000 times faster”. Is this right?

The next stage receives $1000/(500\cdot10^6)=2\times10^{-6}$ of the catalogue, a reduction by a factor of 500,000. But this is a statement about the *number of candidates* and not about time. The search itself costs something. And nobody would ever have built a system that scores the whole catalogue, so the comparison is with a phantom. For a fair comparison, give two real designs the same quality target and measure the time of search, features and ranking on the same traffic.

The same care is needed for the quality. Suppose that experts marked 100 products as relevant. The search keeps 95 of them, and the ranker keeps 90 of these 95 in its final list. The recall of the search is $95/100$, that of the ranker is $90/95$, and together they have $(95/100)(90/95)=90/100$. The multiplication works because the second fraction starts from the survivors of the first. Now ask where to improve. A perfect ranker would raise 90 to 95 and no further. If you need 97, you must improve the search or add a second source of candidates.

### Ranking models

When only some hundred candidates are left, the model may use rich features, and interactions between them become the main subject. Should there be a weight for each *pair* of columns? With a million columns, there would be $5\cdot10^{11}$ pairs, and most pairs never occur in the data. A **factorization machine** gives each column $i$ a vector $v_i$ with $k$ numbers and uses $v_i^\top v_j$ as the weight of the pair:

```math
s(x)=w_0+\sum_iw_ix_i+\sum_{i< j}v_i^\top v_j\thinspace x_ix_j.
```

A pair that was never seen still gets a sensible weight, because both vectors were learned from other pairs. The sum over all pairs looks expensive, but there is an elegant shortcut. Take the square of the sum of all $x_iv_i$. It contains each pair twice, and in addition each column with itself. Subtract the latter and halve:

```math
\sum_{i< j}v_i^\top v_j\thinspace x_ix_j=\frac12\left(\Big\Vert\sum_ix_iv_i\Big\Vert^2-\sum_ix_i^2\Vert v_i\Vert^2\right).
```

An example: $x=(1,2,1)$, with the vectors $(1,2)$, $(0,1)$ and $(3,-1)$. The three pairs give $2\cdot2+1\cdot1+(-1)\cdot2=3$. With the shortcut, the sum of the $x_iv_i$ is $(1,2)+(0,2)+(3,-1)=(4,3)$, with square 25. The single squares are $5+4\cdot1+10=19$. Half of $25-19$ is 3. The work now grows with the number of columns and not with its square. The last output line of the program above confirms it.

The later models combine this idea with a network. **DeepFM** adds a factorization machine and a deep network that share the same vectors. **DCN**, the deep and cross network, builds products of columns step by step: each layer calculates $x_{l+1}=x_0\odot(Wx_l+b)+x_l$, where $\odot$ multiplies entry by entry. Since each layer multiplies once more with the input $x_0$, two layers can express products of three columns. **DLRM** calculates the dot products of all pairs of learned vectors and gives them, together with the numerical columns, to a network (Chapter 54).

And should the ranker be a network or a set of trees? If the features are mostly well-built columns and the data are moderate, trees are competitive and run cheaply on normal processors. If names, histories and text carry the signal and the data are plentiful, a network has the higher ceiling. All stages need not belong to the same family: a neural search followed by a ranker made of trees is a common and sensible design.

### Exact Softmax Versus Sampled Objectives

The size of the output can force the choice of the loss. A model that predicts the next word among 50,000 can calculate the full softmax: a score for each word and a division by the sum $Z=\sum_je^{s_j}$. A model that predicts the next product among 500 million cannot do this for each training example. So it draws a **sample** of $K$ products and estimates the sum.

How? If product $j$ is drawn with probability $q_j$, then $e^{s_j}/q_j$ has the expected value $\sum_jq_j\cdot e^{s_j}/q_j=Z$. The mean over the $K$ draws is therefore right on average. This is the reason for the correction “subtract $\ln q_j$ from the score” that one finds in many implementations, because $e^{s_j}/q_j=e^{s_j-\ln q_j}$. Without it, popular products, which are drawn most often as wrong answers, are pushed down too far. The loss contains the *logarithm* of the sum, and the logarithm of an estimate is not right on average, so a small error remains that shrinks with $K$. So: exact if the output is small, sampled and corrected if it is huge.

### Can one model replace the cascade?

A recent line of work gives up the separation of finding and ordering. In **generative retrieval**, each product gets a short sequence of code words, such as (12, 7, 45), in which similar products share the beginning. A transformer reads the history of the user and *writes* the codes of the next product, word by word. The search index disappears, because the model produces the name itself. Rajput and colleagues (2023) introduced these semantic codes for recommendation and report better retrieval of products without earlier interactions. OneRec (Deng et al., 2025) goes further and replaces the whole cascade by one generating model. The authors report 1.6 percent more watch time in the main scene of the video platform Kuaishou.

What would you check before following them? The model must produce only products that exist and are in stock, so the writing must be restricted. New products need codes at once. Business rules that were a filter between two stages must find another place. And the comparison must include the whole cost: one large model for each request against several small ones.

## Sequence and graph models

### When does the order matter?

Two visitors have looked at a tent, a tent, a sleeping bag and a pram. One looked at the pram first, a year ago, and the other just now. A **summary**, such as “views per category”, is the same for both. A **sequence model** sees the difference.

A **recurrent network** reads one event after the other and keeps a state: $h_t=f(h_{t-1},x_t)$. When a new event arrives, one step is enough. This is attractive for a service that must update after each click. Its weakness is that all the past must fit into the state, and that the steps cannot be trained at the same time. A **transformer** lets each event look directly at each other event. It trains quickly on accelerators and finds connections over long distances. The price grows with the square of the length: 100 events have 10,000 pairs, and 10,000 events have 100 million (Chapters 15 to 17).

In recommendation, SASRec (2018) predicts the next product from the ones before it, and BERT4Rec (2019) fills gaps by looking at both sides. HSTU (Zhai et al., 2024) treats recommendation as the generation of a sequence. Its authors report 12.4 percent better metrics in online tests, and quality that keeps growing with the training compute over three orders of magnitude. Such results come from very large platforms. A store with short histories should first ask whether the order matters at all. This can be tested: train the ranker with summaries only and then with summaries and the sequence. If the difference is small, keep the simple model.

The program does this for two artificial worlds. In the first, only the counts of 30 events matter. In the second, the last events matter more. As the simplest “sequence model” we use a fading sum, in which each new event reduces the weight of all older ones by the factor 0.7.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
visits = np.random.default_rng(7416); m = 30_000; kinds, length = 6, 30
# Each visit: 30 events of 6 kinds. In world 1 only the counts matter, in world 2 the last events matter.
events = visits.integers(0, kinds, (m, length)); hot = np.eye(kinds)[events]
counts = hot.sum(1); recent = (hot * .7 ** np.arange(length - 1, -1, -1)[None, :, None]).sum(1)      # newer events weigh more
taste = np.array([1.2, -.8, .5, 0, 0, -.9])
world = {"counts matter": (counts @ taste) / 2.2, "last events matter": recent @ taste * 1.2}
for name, f in world.items():
    y = visits.random(m) < 1 / (1 + np.exp(-(f - f.mean()))); out = []
    for data in (counts, np.c_[counts, recent]):
        fit = LogisticRegression(max_iter=500).fit(data[:20_000], y[:20_000]); out.append(roc_auc_score(y[20_000:], fit.predict_proba(data[20_000:])[:, 1]))
    print(f"{name:20s} counts only: AUC {out[0]:.3f}   counts and order: AUC {out[1]:.3f}")
# The fading sum can be updated with one event, without reading the history again.
state = np.zeros(kinds)
for e in events[0]: state = .7 * state + np.eye(kinds)[e]
print("updated step by step equals the full calculation:", np.allclose(state, recent[0]))
```

| World | Counts only | Counts and order |
|---|---|---|
| Only counts matter | 0.845 | 0.845 |
| The last events matter | 0.619 | 0.784 |

In the first world, the order brings nothing, and a transformer over the raw events would be wasted money. In the second, it brings 16 points. The last line of the output shows why the fading sum is loved in practice: it can be updated with one event, like a recurrent network, and it gives the same value as a calculation over the whole history. So between “counts” and “transformer” there is a cheap step that is worth trying first.

### When do relations matter?

Five accounts use the same phone. Each account, seen alone, looks normal. But one of them was reported for fraud yesterday. The connection

```math
\text{many accounts}\ \rightarrow\ \text{one device}\ \rightarrow\ \text{known fraud}
```

makes all five suspicious. A table with one row per payment does not contain this. A **graph** does: accounts and devices are its nodes, and “uses” is its connection, called an edge.

The simplest way to use a graph is to calculate columns from it: the number of accounts on the same device, the share of reported accounts among them, the number of common friends, or a risk that spreads along the edges. These columns can be given to boosted trees. They are cheap and often bring most of the gain. A **graph neural network** learns the calculation. In each layer, a node $v$ mixes its own vector with those of its neighbours $N(v)$:

```math
h_v^{(l+1)}=\sigma\Big(W_1h_v^{(l)}+\sum_{u\in N(v)}W_2h_u^{(l)}\Big).
```

Here $h_v^{(l)}$ is the vector of the node after $l$ layers, $W_1$ and $W_2$ are trained weights, and $\sigma$ is a simple nonlinear function. A small example with one number per node, both weights 0.5 and no $\sigma$: a node with the value 0 has three neighbours with 0, 1 and 1. After one layer, it has $0.5\cdot0+0.5\cdot(0+1+1)=1$. After two layers, it also contains the neighbours of its neighbours.

The program builds 20,000 accounts on 12,000 devices. Five percent of the devices belong to gangs, and half of the frauds are already known. We want to find the others.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
ring = np.random.default_rng(7424); accounts, devices = 20_000, 12_000
# 5% of the devices belong to gangs. An account uses 1 to 3 devices; accounts on gang devices are mostly fraudulent.
gang = ring.random(devices) < .05; edges = [(a, d) for a in range(accounts) for d in ring.choice(devices, ring.integers(1, 4), replace=False)]
A, D = np.array(edges).T; touched = np.bincount(A, gang[D], accounts) > 0
fraud = ring.random(accounts) < np.where(touched, .6, .01); amount = ring.normal(0, 1, accounts) + .3 * fraud
known = fraud & (ring.random(accounts) < .5)                              # half of the frauds have already been reported
def spread(value):                                                        # account -> device -> account, without counting yourself
    on_device, users = np.bincount(D, value[A], devices), np.bincount(D, minlength=devices)
    others = (on_device[D] - value[A]) / np.maximum(users[D] - 1, 1); return np.bincount(A, others, accounts) / np.bincount(A, minlength=accounts)
one = spread(known.astype(float)); two = spread(one); open_case = ~known; rows = np.flatnonzero(open_case); tr, te = rows[::2], rows[1::2]
for name, X in (("the account alone", np.c_[amount]), ("+ reported frauds on its devices", np.c_[amount, one]), ("+ one more round", np.c_[amount, one, two])):
    fit = LogisticRegression(C=100).fit(X[tr], fraud[tr]); print(f"{name:34s} AUC {roc_auc_score(fraud[te], fit.predict_proba(X[te])[:, 1]):.3f}")
```

| What the model sees | AUC |
|---|---|
| The account alone | 0.550 |
| Also the known frauds on its devices | 0.727 |
| Also one more round of spreading | 0.730 |

One round of information over the shared devices brings almost everything, and the second round almost nothing. In this world the gang shares devices directly, so there is nothing to find further away. Many real projects end here: three good graph columns in a tree model. Note one detail of the code. When we spread the known frauds, each account leaves *itself* out. In this program, only accounts without a report are used for training, so it makes little difference. But as soon as reported accounts are training rows as well, a column that contains their own report would tell them the answer. One more simplification: the simulation knows the truth about the unreported accounts. In reality, some of them would wrongly count as honest in the training.

Graph networks bring problems of size. If each node has $d$ neighbours, the $k$-th round reaches up to $d^k$ nodes. With 50 neighbours and three layers, these are 125,000 nodes for a single prediction. With a billion nodes and tens of billions of edges, the graph does not fit onto one machine, and in the service the neighbours must be fetched within milliseconds. The usual remedies are to draw only some neighbours, to divide the graph between machines, or to calculate the vectors in advance and accept that they are some hours old. These systems questions are often harder than the network itself (Chapter 83).

## One model or many

### Between one for all and one for each

The store sells in 2,000 regions. Should each region get its own model? One **global model** learns from all data and is easy to care for, but it may miss what is special about a region. **Separate models** fit each region, but 2,000 models must be trained and watched, and the small regions have almost no data.

The simplest version of this problem has only one number per region, the average sales per visitor, and it already contains the whole answer. Let the true value of a region be $\theta$. Over all regions, these values scatter around a common mean $\mu$ with standard deviation $\tau$. In one region we see $n$ visitors, whose values scatter around $\theta$ with standard deviation $\sigma$. The regional average $\bar y$ then has the error variance $\sigma^2/n$. The common mean $\mu$, used as an estimate for this region, has the error variance $\tau^2$. The best mixture weights each of the two by the inverse of its error variance, because an estimate that is twice as uncertain deserves half the weight:

```math
\hat\theta=w\thinspace\bar y+(1-w)\thinspace\mu,\qquad w=\frac{n/\sigma^2}{n/\sigma^2+1/\tau^2}=\frac n{n+\sigma^2/\tau^2}.
```

With $\sigma=1$ and $\tau=0.1$, the ratio $\sigma^2/\tau^2$ is 100. So the common mean counts as much as 100 visitors. A region with 25 visitors has $w=25/125=0.2$ and trusts mostly the others. A region with 900 has $w=0.9$ and trusts mostly itself. This is called **partial pooling** or shrinkage, and models that do it for all their weights are **hierarchical models**.

The first half of the next program tests the formula on 2,000 regions with between 5 and 5,000 visitors.

```python
import numpy as np
regions = np.random.default_rng(7417); R = 2000
# Each region has its own true sales rate. Small regions have few observations.
size = np.exp(regions.uniform(np.log(5), np.log(5000), R)).astype(int); tau, sigma = .10, 1.0
true = .5 + regions.normal(0, tau, R); own = true + regions.normal(0, sigma / np.sqrt(size))
total = np.average(own, weights=size); w = size / (size + sigma ** 2 / tau ** 2); pooled = w * own + (1 - w) * total
print("observations   regions   one for all   one each   in between")
for lo, hi in ((5, 30), (30, 100), (100, 300), (300, 5001)):
    g = (size >= lo) & (size < hi); err = lambda e: np.sqrt(np.mean((e - true)[g] ** 2))
    print(f"{lo:5d}-{hi - 1:<5d} {g.sum():9d} {err(total):12.3f} {err(own):10.3f} {err(pooled):12.3f}")
# Two tasks. Purchases are rare (40 rows), clicks are plenty: the direction of the click weights w1 is known.
task = np.random.default_rng(7418); d = 20
def sparse_task(cosine, rows=40, reps=3000):
    e = np.zeros((reps, 3)); w1 = np.zeros(d); w1[0] = 1; w2 = np.zeros(d); w2[0], w2[1] = cosine, np.sqrt(1 - cosine ** 2)
    for r in range(reps):
        X = task.normal(size=(rows, d)); y = X @ w2 + task.normal(size=rows)
        alone = np.linalg.solve(X.T @ X, X.T @ y); z = X @ w1; shared = w1 * (z @ y) / (z @ z)          # only the shared direction
        both = shared + np.linalg.solve(X.T @ X + 20 * np.eye(d), X.T @ (y - X @ shared))              # plus a small private part
        e[r] = [np.sum((w - w2) ** 2) for w in (alone, shared, both)]
    return e.mean(0)
print("similarity   alone   shared only   shared + private")
for c in (1.0, .9, .5, 0.0): print(f"{c:8.1f} {sparse_task(c)[0]:9.3f} {sparse_task(c)[1]:11.3f} {sparse_task(c)[2]:15.3f}")
```

| Visitors in the region | One value for all | Own value for each | In between |
|---|---|---|---|
| 5–29 | 0.107 | 0.334 | 0.101 |
| 30–99 | 0.105 | 0.134 | 0.079 |
| 100–299 | 0.101 | 0.077 | 0.061 |
| 300–5,000 | 0.099 | 0.033 | 0.031 |

The table shows the typical error. For the smallest regions, the common value is three times better than the own one. For the largest, it is the other way round. The mixture is the best in every row, and nobody had to decide who counts as “small”.

How does this look for neural networks? The global model gets the region as an input, so it can learn deviations if there are enough data. A **shared backbone with separate heads** has a large common part and a small last layer for each region. A **mixture of experts** has several common parts and learns for each region which of them to use. In an interview, propose the global model with the region as an input first. Then look at the quality for each region, and add a separate part only where the global model fails *and* where there are enough data to do better.

### Several goals in one model

Our store wants to predict clicks, additions to the basket and purchases. **Multi-task learning** trains one model for all three. This has practical advantages: one model to operate, and the same features for all. It also has a statistical one. Clicks are plentiful and purchases are rare. If the features that explain clicks also explain purchases, then the rare task profits from the many rows of the frequent one.

But the tasks can also disturb each other. This is **negative transfer**. Let us see it in the simplest calculation. The shared weights are changed along the sum of the gradients of all losses. Suppose that the gradient of the purchase loss is $(1,0)$ and that of the loss for sharing is $(-3,1)$. We step against their sum, $(-2,1)$, so the change is a small positive multiple of $(2,-1)$. The purchase loss changes by the product of its gradient with the step, $1\cdot2+0\cdot(-1)=2$ times the small step, so it *rises*. The sharing loss changes by $-3\cdot2+1\cdot(-1)=-7$, so it falls. The louder task has won. With the weight 0.2 for sharing, the sum is $(1,0)+0.2(-3,1)=(0.4,0.2)$, the step is $(-0.4,-0.2)$, and now the purchase loss falls by 0.4 while the sharing loss rises by 1. No weight is free of a decision about what matters.

The second half of the program above measures gain and harm for a rare task with 40 rows and 20 inputs, whose true weights are more or less similar to those of the frequent task. The similarity is the cosine of the angle between the two weight vectors: 1 means the same direction and 0 means nothing in common.

| Similarity | Rare task alone | Only the shared direction | Shared and a private part |
|---|---|---|---|
| 1.0 | 1.055 | 0.025 | 0.223 |
| 0.9 | 1.045 | 0.221 | 0.266 |
| 0.5 | 1.044 | 0.797 | 0.394 |
| 0.0 | 1.052 | 1.054 | 0.446 |

The numbers are squared errors of the weights. If both tasks want the same, the shared model reduces the error by a factor of 40. If they have nothing in common, sharing is as bad as learning alone. The last column has a shared part *and* a small private part. It is never the best when the tasks are nearly identical, but it is never bad. A part of this last column's success comes from the fact that its private part is kept small by a penalty, while the first column has none. With a well-chosen penalty, the first column would improve too. The lesson about the shared direction does not depend on this.

The architectures used in practice have this form. In **MMoE** (Ma et al., 2018), several experts, which are small networks, read the input $x$, and each task has a gate that decides how to mix them:

```math
f_k(x)=\sum_{e=1}^Eg_{k,e}(x)\thinspace h_e(x),\qquad g_{k,e}(x)\ge0,\quad\sum_eg_{k,e}(x)=1 .
```

Here $h_e(x)$ is the output of expert $e$ and $g_{k,e}(x)$ the share that task $k$ gives to it. If two experts say 2 and 10, a click task with the shares 0.9 and 0.1 gets 2.8, and a purchase task with 0.2 and 0.8 gets 8.4. The two tasks see different mixtures and disturb each other less. **PLE** (Tang et al., 2020) goes further and reserves some experts for a single task. Its authors describe what they call a seesaw: one task improves and another one becomes worse.

### How loud may each task be?

The total loss is a weighted sum, $\sum_kw_kL_k$. If one loss is measured in minutes and another as a logarithm of a probability, equal weights make no sense. Many teams choose fixed weights by validation. This is a good beginning. Two methods adapt them automatically.

Kendall, Gal and Cipolla (2018) give each task an uncertainty $\sigma_k$ that is learned together with the model. For a task with a Gaussian error, the loss of one task becomes $\frac{L_k}{2\sigma_k^2}+\ln\sigma_k$. A large $\sigma_k$ makes the task quieter, and the logarithm prevents $\sigma_k$ from growing forever. Where is the balance? The derivative with respect to $\sigma_k$ is $-L_k/\sigma_k^3+1/\sigma_k$. It is zero for $\sigma_k^2=L_k$. So each loss is divided by twice its own present size, and tasks with different units become comparable. A task with the loss 100 and one with the loss 0.01 both contribute $1/2$. This solves the problem of units. It does not know which task is more *important*. **GradNorm** (Chen et al., 2018) looks at the gradients instead. It adjusts the weights so that no task pulls much harder on the shared part than the others, and so that tasks which learn slowly get more weight.

The last word belongs to the business. Tune the weights with the goal that counts, and look at each task separately and not only at the sum.

### Cascaded conversion modelling

Purchases happen only after clicks. A model for “purchase, given a click” can be trained only on clicks. But in the service it must judge *all* shown products, also those that nobody clicks. It is asked about a world that it has never seen. In addition, clicks are few.

The way out uses the product rule. If each purchase needs a click before it,

```math
P(\text{purchase})=P(\text{click})\thinspace P(\text{purchase}\mid\text{click}).
```

The left side and the first factor can both be learned from all shown products. Suppose that 1,000 products were shown, with 100 clicks and 10 purchases. Then $P(\text{click})=0.10$ and $P(\text{click and purchase})=0.01$, and the ratio is $0.10$. The ESMM model (Ma et al., 2018) trains two parts, one for the click and one for the purchase after a click. It compares their *product* with the purchases on all shown products, so the second part learns without a selected data set.

Three limits should be named. First, the rule must fit the events. If customers can buy without a recorded click, for instance in the app after an e-mail, the equation is false, and the model must contain this second way. Second, the ratio is unstable where clicks are very rare: with a click probability of 0.0001, a tiny error in the denominator changes the result greatly. Third, “all shown products” are still only those that the old system decided to show. What would happen with products that were never shown cannot be learned from any division. This needs exploration, or knowledge about how the old system chose.

## Objectives: what the model is trained to predict

### Points, pairs and lists

A ranking can be trained in three ways. **Pointwise**: predict for each product the probability of a purchase, and sort. **Pairwise**: take a product that was bought and one that was not, and train the first to get the higher score. **Listwise**: look at the whole list at once.

Many candidates believe that a ranking problem needs a ranking loss. But sorting by a *correct* probability is already optimal if we want as many purchases as possible among the first positions and the products do not influence each other. The proof exchanges two neighbours. Let the upper position be seen with probability $a$ and the lower one with $b$, where $a>b$, and let the products have the purchase probabilities $p$ and $q$. The order $(p,q)$ brings $ap+bq$ and the reverse order brings $aq+bp$. The difference is $(a-b)(p-q)$, which is positive if $p>q$. So whenever a less likely product stands above a more likely one, exchanging them helps, and only the sorted list cannot be improved. With $a=1$, $b=0.5$, $p=0.10$ and $q=0.04$, the two orders bring 0.12 and 0.09.

Pointwise models have more advantages. They can be combined, because probabilities of several outcomes have a common meaning. They can be used in auctions. They learn from the natural unit of the log, one row for each shown product. So why the other two? Because a model has limited ability and spends it where the loss tells it to. The pointwise loss rewards the difference between 0.001 and 0.002 at the bottom, which nobody will ever see. A pairwise loss cares about the order alone. RankNet uses $\ln(1+e^{-(s_i-s_j)})$ for a pair in which $i$ should stand above $j$. If the scores are equal, the loss is $\ln2=0.69$, and both scores are pushed apart with force 0.5. If $i$ already leads by 3, the force is only $1/(1+e^3)=0.05$.

LambdaRank adds the position. The usual metric NDCG divides the value of position $r$ by $\log_2(r+1)$. Exchanging the products at places 1 and 2 changes this factor by $1-0.631=0.369$. At places 9 and 10 it changes by only $0.301-0.289=0.012$. So LambdaRank multiplies the force of each pair by the change of the metric, and an error at the top counts thirty times as much as one at the end. A softmax over the whole list has a similar aim. All of these are **surrogate losses**: the metric itself jumps when two products change places and has no useful derivative, so one trains something smooth in its place (Chapter 54).

In short: pointwise if somebody uses the *probability*, pairwise or listwise if only the *order* counts and the labels are judgments such as “A is better than B”, as in search. A mixture is common: a listwise loss for the order plus a pointwise loss for the level.

### Regression, classification, or distributions

The store wants to promise a delivery time. A model that minimizes the squared error predicts the *mean*. Promise the mean, and many customers wait longer than promised, about half of them if early and late arrivals are equally common. What the store needs is a time that is kept in 95 percent of the cases: a **quantile**.

Is there a loss whose best answer is a quantile? Yes. Let $y$ be the true time and $q$ the prediction. If the courier comes later than predicted, we pay $\tau$ per minute. If earlier, we pay $1-\tau$ per minute. This is the **pinball loss**:

```math
\rho_\tau(y-q)=\max\big(\tau(y-q),\ (\tau-1)(y-q)\big).
```

With $\tau=0.95$, a delay of 10 minutes costs 9.5 and an arrival 10 minutes early costs 0.5. So the model prefers to promise late. How late exactly? Move $q$ up by one tiny step $\varepsilon$. For all deliveries that take longer than $q$, a share of $1-F(q)$, the cost falls by $\tau\varepsilon$. For the others, a share of $F(q)$, it rises by $(1-\tau)\varepsilon$. Here $F(q)$ is the probability of a time of at most $q$. At the best point, both changes balance:

```math
(1-\tau)\thinspace F(q)=\tau\thinspace\big(1-F(q)\big)\quad\Longrightarrow\quad F(q)=\tau.
```

So the best prediction is the time that is kept with probability $\tau$, for each kind of order separately.

Why not predict the mean and add a safety margin? Because the uncertainty is not the same everywhere. In the program, a courier sometimes serves another customer first, and this happens often in the rush hour and rarely otherwise. The times then have two humps, one for direct rides and one for detours, and the mean lies between them, where hardly any delivery ever is.

```python
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
ride = np.random.default_rng(7419); m = 30_000
# Delivery time in minutes. With a chance that depends on the hour, the courier serves another customer first.
km, rush = ride.uniform(.5, 8, m), ride.random(m) < .4
detour = ride.random(m) < np.where(rush, .35, .08)
minutes = 12 + 3 * km + detour * ride.uniform(12, 25, m) + ride.gamma(4, 1.0, m); X = np.c_[km, rush]; tr, te = slice(0, 20_000), slice(20_000, None)
fit = lambda **k: HistGradientBoostingRegressor(max_iter=120, learning_rate=.05, min_samples_leaf=100, early_stopping=False, **k).fit(X[tr], minutes[tr]).predict(X[te])
mean = fit()
spread = np.std(minutes[te] - mean)
print("promise                        kept (calm)   kept (rush)   kept (all)   average promise")
for name, p in (("predicted mean", mean), ("mean + 1.64 standard deviations", mean + 1.64 * spread),
                ("predicted median", fit(loss="quantile", quantile=.5)), ("predicted 95% quantile", fit(loss="quantile", quantile=.95))):
    ok = minutes[te] <= p; r = rush[te]
    print(f"{name:32s} {ok[~r].mean():8.1%} {ok[r].mean():13.1%} {ok.mean():12.1%} {p.mean():14.1f} min")
```

| Promise | Kept in calm hours | Kept in the rush hour | Average promise |
|---|---|---|---|
| Predicted mean | 73.4% | 65.6% | 32.1 min |
| Mean + 1.64 standard deviations | 93.4% | 83.2% | 43.9 min |
| Predicted median | 50.5% | 51.1% | 29.1 min |
| Predicted 95% quantile | 95.0% | 94.3% | 47.5 min |

The mean is kept in 70 percent of all cases and not in half, because a few long detours pull it up. With a fixed margin, the promise is broken for one customer in six during the rush hour, just when it matters most. The quantile model learns by itself that the rush hour needs a larger margin.

If several decisions depend on the same forecast, predict several quantiles, for example the 50 and the 90 percent ones, or the whole distribution. One can cut the time into small intervals and train a classifier on them. This often trains easily and can express two humps. The rule behind all of this: ask first what will be *done* with the number (Chapter 84).

### Calibration versus ranking

A model gives three products the values 0.99, 0.98 and 0.97. The true probabilities are 0.10, 0.08 and 0.05. The *order* is perfect, so the AUC is perfect as well. As *probabilities*, the values are absurd. Does it matter? If the store only sorts, no. If the number is used in a calculation, very much.

Take an auction. Advertiser A offers 3 euros for a click and has a click probability of 0.02. Advertiser B offers 5 euros with 0.01. The expected values are 0.06 and 0.05, so A should win. Now suppose that the model returns the square root of each probability, 0.141 and 0.100. The order of the probabilities is unchanged, so the AUC is unchanged. But the values are now 0.42 and 0.50, and B wins. The same happens whenever a score is multiplied by a price, added to another score, or compared with a limit that was derived from costs. A model is **calibrated** if, among all cases with the prediction 0.1, about 10 percent really happen (Chapter 11).

The repair takes held-out data and learns a function from the score to the probability. There are three usual ways. **Platt scaling** fits a logistic regression with the score as the only input: $p=\sigma(as+b)$. It has two numbers, so little data suffice, but it can only draw one kind of curve. **Isotonic regression** allows any curve that never falls. Sort the cases by score. Wherever a value is larger than the next one, replace both by their mean, and repeat. For the labels 0, 1, 0, 1, 1 in the order of the scores, the second and third violate the order and become 0.5 each, so the result is 0, 0.5, 0.5, 1, 1. It is more flexible and needs more data, as the certainties 0 and 1 from five cases show. **Temperature scaling** divides all raw scores of a network by one number $T$ before the softmax. For the scores 4, 2 and 0, the probabilities are 0.867, 0.117 and 0.016. With $T=2$ they become 0.665, 0.245 and 0.090. The winner stays the same and the confidence falls.

```python
# 3. Calibration: a well-ranking but overconfident score, fixed by Platt scaling and isotonic regression.
n = 60_000
z = rng.normal(size=n)
p_true = 1 / (1 + np.exp(-(-2.0 + 1.2 * z)))
y = rng.random(n) < p_true
score = 1 / (1 + np.exp(-(-0.5 + 3.0 * z)))           # same ranking, wrong probabilities
cal, test = slice(0, 30_000), slice(30_000, None)
logit_s = np.log(score / (1 - score))
platt = LogisticRegression().fit(logit_s[cal, None], y[cal])
iso = IsotonicRegression(out_of_bounds="clip").fit(score[cal], y[cal])
def ece(p, y, bins=15):
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return sum(abs(p[idx == b].mean() - y[idx == b].mean()) * np.mean(idx == b) for b in range(bins) if np.any(idx == b))
for name, p in [("raw score", score[test]), ("Platt", platt.predict_proba(logit_s[test, None])[:, 1]),
                ("isotonic", np.clip(iso.predict(score[test]), 1e-6, 1 - 1e-6))]:
    print(f"{name:9s} AUC {roc_auc_score(y[test], p):.4f}  log loss {log_loss(y[test], p):.4f}  ECE {ece(p, y[test]):.4f}")
```

| Score | AUC | Log loss | ECE |
|---|---|---|---|
| Raw | 0.7784 | 0.8261 | 0.2804 |
| Platt | 0.7784 | 0.3781 | 0.0053 |
| Isotonic | 0.7782 | 0.3786 | 0.0064 |

The **ECE** in the last column divides the predictions into 15 bins and averages the distance between the predicted and the real frequency. The raw score is wrong by 28 points on average. Both repairs reduce this to half a point, and the AUC does not change. With isotonic regression, it changes a little in the fourth digit, because several scores receive the same value. Here Platt's curve is the right one by construction, since the data were made with a logistic function. With real data, compare both.

Finally, a trap. Region North has a purchase rate of 0.10 and region South of 0.30. A model that says 0.20 everywhere is perfectly calibrated *on average* and wrong in both regions, in opposite directions. So check the calibration for each important group.

## Efficiency: size, latency, and hardware

### The bottleneck decides

“This model has half as many operations, so it is twice as fast.” This is often false. A processor must do two things: bring the numbers from the memory, and calculate with them. Both run at the same time, and the slower one determines the duration:

```math
\text{time}\approx\max\left(\frac{\text{bytes to move}}{\text{memory speed}},\ \frac{\text{operations}}{\text{calculation speed}}\right).
```

Take a language model with 7 billion weights of one byte each. For each new word, all weights are read once, which is 7 gigabytes. With a memory that delivers 1,000 gigabytes per second, this takes 7 milliseconds. The calculation needs one multiplication and one addition per weight, 14 billion operations. A processor with $5\cdot10^{14}$ operations per second finishes them in 0.028 milliseconds. So it waits 99.6 percent of the time for the memory. We call this **memory-bound**. Faster arithmetic does not help here. What helps is smaller weights, or many requests at once: up to 250 requests can share the same reading of the weights before the arithmetic becomes the limit. (In reality, each request also brings its own memory of the text so far, so the limit is reached earlier.) Looking up learned vectors is memory-bound as well. Large batches, and the reading of a long prompt, are **compute-bound** (Chapter 98).

So the number of parameters or operations alone does not determine the speed. A model with few operations that jumps around in memory, or that consists of many tiny steps, can be slower than a larger and more regular one. The number gives a first estimate. A measurement on the real machine decides.

### Architecture Search Should Follow Bottleneck Analysis

Before you change a model, find out where the time goes. In the store, a request takes 60 milliseconds: 45 for fetching features over the network, 12 for the model and 3 for the rest. A new architecture that is twice as fast saves 6 milliseconds, a tenth of the total. Fetching the features with two parallel calls could save 20. In general, if a part has the share $f$ of the time and becomes $r$ times faster, the whole takes $1-f+f/r$ of the old time. Here this is $1-0.2+0.1=0.9$. Even an infinitely fast model leaves 80 percent.

The bottleneck also says which method fits. If the memory is the limit, a network with fewer layers of the same total size helps little, and smaller numbers help much. If arithmetic is the limit, reduce the operations. If the network connection is the limit, leave the model alone.

### Batches

Suppose that one request takes 8 milliseconds, and a batch of 64 takes 20. One after the other, the machine answers 125 requests per second. With batches, it answers $64/0.020=3200$. This property is called **batchability**. A ranker has it by nature, because the 500 candidates of one request form a batch. A model that is called once per request, with inputs of different lengths, does not. Its batch must be collected from several requests, and this costs waiting time. With 200 requests per second, 64 of them arrive in 320 milliseconds, which is too long for a web page.

So the same model can be cheap for a large service and expensive for a small one. It can also be cheap at night and too slow during the day. Many products therefore use two models. A large one works through all users at night in full batches and prepares a list of candidates. A small one puts this list into a fresh order when the user appears.

### Learning from a large model: distillation

In **knowledge distillation**, a small model, the *student*, learns to imitate a large one, the *teacher*. Why should this work better than learning from the original labels? A label says “bought” or “not bought”. The teacher says “0.31”. For a product that is bought in three of ten cases, a label is a lottery ticket and the teacher's answer is close to the truth. In addition, the teacher can label data for which nobody knows the answer. Labels are expensive, but unlabelled requests are free.

For several classes, one uses the softened probabilities of the teacher. Let $z^S$ and $z^T$ be the raw scores of student and teacher for one example, $y$ its true label, and $T$ the temperature from above. A common loss is

```math
L=\alpha\thinspace\text{CE}\big(y,\text{softmax}(z^S)\big)+(1-\alpha)\thinspace T^2\thinspace\text{KL}\big(\text{softmax}(z^T/T)\ \big\Vert\ \text{softmax}(z^S/T)\big).
```

CE is the usual cross-entropy with the true label. KL, the Kullback–Leibler divergence $\sum_kp_k\ln(p_k/q_k)$, measures how far the student's distribution $q$ is from the teacher's $p$. The weight $\alpha$ between 0 and 1 divides the attention. What does the temperature do? With the teacher's scores 4, 2 and 0, the probabilities are 0.867, 0.117 and 0.016. The student sees little more than the winner. With $T=2$ they are 0.665, 0.245 and 0.090, and it becomes visible that the second class is more plausible than the third. And why the factor $T^2$? The derivative of the KL term with respect to a score of the student is $\frac1T$ times the difference of the two softened probabilities. For large $T$, this difference itself shrinks like $\frac1T$. So the gradient shrinks like $1/T^2$, and the factor keeps the balance with the first term when you change $T$ (Hinton, Vinyals and Dean, 2015).

The next program makes the idea visible with the most extreme student: a single decision tree. The teacher consists of 1,000 trees that were trained on 2,000 labelled rows.

```python
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeRegressor
kd = np.random.default_rng(7420)
def rows(m):
    X = kd.normal(size=(m, 8)); f = 1.5 * np.sin(2 * X[:, 0]) + X[:, 1] + (X[:, 2] > .5)
    return X, (kd.random(m) < 1 / (1 + np.exp(-f))).astype(float)
(Xl, yl), (Xu, _), (Xv, yv), (Xt, yt) = rows(2000), rows(40_000), rows(4000), rows(20_000)     # labelled, unlabelled, choose the size, test
teacher = []
for seed in range(10):                                                    # 10 models of 100 trees each: 1,000 trees
    b = kd.integers(0, 2000, 2000); teacher.append(HistGradientBoostingClassifier(max_iter=100, learning_rate=.05, max_leaf_nodes=6, early_stopping=False).fit(Xl[b], yl[b]))
ask = lambda X: np.mean([t.predict_proba(X)[:, 1] for t in teacher], axis=0)
def one_tree(X, target):                                                  # the number of leaves is chosen on the third data set
    fits = [DecisionTreeRegressor(max_leaf_nodes=k, min_samples_leaf=5, random_state=0).fit(X, target) for k in (8, 16, 32, 64, 128, 256)]
    best = max(fits, key=lambda t: roc_auc_score(yv, t.predict(Xv))); return roc_auc_score(yt, best.predict(Xt)), best.get_n_leaves()
print(f"teacher, 1,000 trees               AUC {roc_auc_score(yt, ask(Xt)):.3f}")
print("one tree, 2,000 real labels        AUC {:.3f}  leaves {}".format(*one_tree(Xl, yl)))
for m in (2000, 10_000, 40_000): print("one tree, {:6,d} teacher answers   AUC {:.3f}  leaves {}".format(m, *one_tree(Xu[:m], ask(Xu[:m]))))
print("one tree, 40,000 yes/no answers    AUC {:.3f}  leaves {}".format(*one_tree(Xu, (ask(Xu) > .5).astype(float))))
```

| Model | AUC |
|---|---|
| Teacher, 1,000 trees | 0.809 |
| One tree from 2,000 real labels | 0.768 |
| One tree from 2,000 answers of the teacher | 0.803 |
| One tree from 10,000 answers of the teacher | 0.807 |
| One tree from 40,000 answers of the teacher | 0.808 |
| One tree from 40,000 answers, rounded to yes or no | 0.772 |

A single tree with 256 leaves nearly reaches its teacher, although it asks about ten questions instead of several thousand. Look at the chosen sizes. With real labels, the best tree has only 16 leaves, because a larger one would learn the lottery. With the teacher's answers it may grow. The last row is a warning. If the teacher's answers are rounded to yes and no, most of the advantage is gone, even with 40,000 of them. The information was in the 0.31.

This pattern is called **teacher offline, student online**. It turns cheap calculation at night into quality during the day. In search, a cross-encoder that is too slow for the service judges pairs of query and product, and a two-tower model learns from these judgments. The student cannot learn everything, because it has only one dot product. But it often becomes better than with clicks alone. Remember the limits too. The student copies the errors of the teacher. It is only good where the unlabelled data resemble the real requests. And each new teacher needs a new student.

### Smaller numbers, fewer weights

**Quantization** stores the numbers with fewer bits. A weight with 16 bits needs two bytes, one with 8 bits needs one, and one with 4 bits half a byte. For the memory-bound example above, going from 16 to 8 bits halves the time per word. The loss of quality is often small if the scale of the numbers was set with representative data. Distillation and quantization are different things. Distillation trains *another*, smaller model. Quantization writes *the same* model with coarser numbers. They can be combined: first a small student, then 8 bits.

**Pruning** removes weights. If 90 percent of the single weights are set to zero, is the model ten times faster? Usually not. The hardware multiplies whole blocks of numbers, and the zeros are multiplied too. If one stores only the remaining weights, one must also store their positions, and the memory accesses become irregular. If instead whole rows, channels or layers are removed, the blocks themselves become smaller, and every processor profits. The first is called unstructured and the second structured pruning (Chapter 45).

### Mixtures of experts

A **mixture of experts** (MoE) contains many parallel networks, the experts, and a small router that chooses for each word which of them work. With eight experts of which two are active, the calculation per word is only a quarter of what all experts together would need. So the model knows more for the same number of operations.

The system pays for it in other ways. All experts must lie in memory, whether they work or not. If they lie on different machines, words travel between the machines in each layer. The load is uneven: if 1,000 words are spread over eight experts with two choices each, an expert gets 250 on average. If one popular expert gets 500, all others wait for it, and the layer takes twice as long. An additional loss during training rewards an even use. And with small batches, each expert gets only a few words, and we lose the advantage of batches. So MoE is attractive when training compute is scarce and the service has many simultaneous requests. For a single conversation with a tight time limit, a dense model may be better (Chapter 20).

### Ensembles

An **ensemble** averages the predictions of several models. Why does this help, although no single model has become better? Let the errors of $k$ models have variance $\sigma^2$ each, and let two of them have the correlation $\rho$. The variance of the mean is $\frac1{k^2}$ times the sum of all variances and covariances. There are $k$ variances $\sigma^2$ and $k(k-1)$ covariances $\rho\sigma^2$:

```math
\frac{k\sigma^2+k(k-1)\rho\sigma^2}{k^2}=\sigma^2\left(\rho+\frac{1-\rho}k\right).
```

If the errors are independent, $\rho=0$, and ten models have a tenth of the variance. If they are all the same, $\rho=1$, and the average brings nothing. With $\rho=0.6$ and five models, 0.68 remains, and even infinitely many models would leave 0.6. So the third different model is worth more than the tenth similar one. An ensemble of trees and a network is better than one of five networks that differ only in their random start.

The price is that all models must run. In the first table of this chapter, the ensemble was dominated by a single model for this reason. In practice, ensembles run offline, in competitions, or as teachers.

### Why not use the largest model?

This question is asked in many interviews, and “because it is expensive” is only the beginning. There are six different reasons, and a good answer says which of them applies.

The gain may be real but worth less than its cost at your number of requests. This is the inequality of the first section. The slowest one percent of the answers may break the time limit. The gain may arise in a place that does not limit the system: a better ranker cannot show what the search has not found. The missing thing may be *information*. If nobody has told the model that the customer returned the last three pairs of shoes because of their size, no number of parameters will guess it. A large model takes longer to train, so the team makes fewer attempts per month. And the same money may bring more elsewhere: a small model with better features, more data, or a small student of a large teacher.

### Routing between a small and a large model

If two models have different costs, the best system often uses both. Most questions to a language model are easy, and a small model answers them just as well. How do we decide which ones go to the large one?

For a request $x$, let $q_s(x)$ be the quality of the small model's answer and $q_\ell(x)$ that of the large one. The gain is $g(x)=q_\ell(x)-q_s(x)$. A call of the large model costs $c$ more, expressed in the same units as the quality. To translate, ask: how much quality must the call bring so that we would pay for it? If a right answer is worth 2 cents and the call costs 0.1 cents more, then $c=0.05$ right answers.

Before the call, we do not know $g(x)$. We only see a **router score** $s(x)$, calculated from the request. For all requests with the same score, the average advantage of the large model is $\mathbb E[g(x)\mid s(x)]-c$. The total is a sum over all requests, and each one can be decided for itself. So the best rule calls the large model exactly when its contribution is positive:

```math
\mathbb E\big[g(x)\mid s(x)\big]>c.
```

If the expected gain rises with the score, this is a simple threshold on the score. And if the large model can only take a limited number of requests, sort by expected gain and fill the places from the top. This is what we did with the new users of the store.

Two things decide how much routing brings. The first is how **concentrated** the gain is. If 5 percent of the requests hold all of the gain, sending these 5 percent brings everything. If each request gains the same, no router can be better than a coin. The second is how well the score **recognizes** these requests. The program compares a perfect router, two noisy ones and a random one. The gain is large for a fifth of the 200,000 requests.

```python
# Cost-aware routing between a small and a large model. Per request, the large model's quality gain g
# over the small one is heavy-tailed (most requests are easy); a router sees a noisy estimate of g.
# Rule: route to the large model when the expected gain given the router's score exceeds the extra cost c.
ro_rng = np.random.default_rng(7403)
n = 200_000
g = np.where(ro_rng.random(n) < 0.2, ro_rng.exponential(0.25, n), ro_rng.exponential(0.01, n))   # gain per request
q_small = 0.70
def frontier(score, fracs=(0.1, 0.2, 0.3, 0.5)):
    order = np.argsort(-score)
    return [q_small + g[order[:int(f * n)]].sum() / n for f in fracs]
fracs = (0.1, 0.2, 0.3, 0.5)
for name, score in [("oracle router", g), ("noisy router (noise sd 0.10)", g + ro_rng.normal(0, 0.10, n)),
                    ("noisy router (noise sd 0.30)", g + ro_rng.normal(0, 0.30, n)), ("random routing", ro_rng.random(n))]:
    print(f"{name:30s}: mean quality when routing " + ", ".join(f"{int(f*100)}% -> {v:.4f}" for f, v in zip(fracs, frontier(score))))
print(f"all requests to the large model: {q_small + g.mean():.4f}")
# Threshold from the cost: with c = 0.05 quality units per large call, route if E[g | score] > c.
c = 0.05; score = g + ro_rng.normal(0, 0.10, n)
bins = np.quantile(score, np.linspace(0, 1, 51)); idx = np.clip(np.searchsorted(bins, score) - 1, 0, 49)
cond = np.bincount(idx, g, 50) / np.bincount(idx, minlength=50)          # E[g | score bin], estimated
route = cond[idx] > c
print(f"cost {c}: route {route.mean():.1%} of requests; net value {q_small + (g * route).mean() - c * route.mean():.4f} "
      f"vs all-small {q_small:.4f} and all-large {q_small + g.mean() - c:.4f}")
```

| Router | 10% to the large model | 30% to the large model |
|---|---|---|
| Perfect knowledge of the gain | 0.7423 | 0.7533 |
| Small noise (0.10) | 0.7384 | 0.7476 |
| Large noise (0.30) | 0.7249 | 0.7383 |
| Random | 0.7059 | 0.7176 |

The small model alone has the quality 0.7000 and the large one alone 0.7581. With perfect knowledge, a tenth of the calls brings $0.0423$ of the possible $0.0581$, almost three quarters. The random choice brings a tenth, as expected. The quality of a router is how far its curve lies above the line of the random one. If you draw only the router's own curve, you cannot see whether it is any good.

Now the price. With $c=0.05$, sending everything to the large model gives $0.7581-0.05=0.7081$, a little better than the small one alone. The rule with the threshold sends 16 percent and reaches 0.7347 after costs. The program estimates $\mathbb E[g\mid s]$ from data, by sorting the scores into 50 groups and averaging the gain in each. This calibration of the router has a practical advantage: if the price changes tomorrow, you change the threshold and train nothing.

### Ask before, or ask again?

A **router** decides before any model has answered. A **cascade** lets the small model answer first and asks the large one only if the answer looks doubtful. The cascade sees more, because it knows the small model's answer and its confidence. But it always pays for the small model. Let the small model cost $c_s$ and the large one $c_\ell$, and let the share $p$ be sent on. The cascade costs $c_s+pc_\ell$ per request. This is cheaper than always using the large model if $p< 1-c_s/c_\ell$. With a small model at a tenth of the price, up to 90 percent may be sent on before the cascade becomes more expensive than the large model alone. The time is the real problem. Requests that are sent on wait for both models, one after the other. If this happens to clearly more than one percent of the requests, and the long way is always slower than the short one, then the p99 lies among the requests that took the long way. With 20 percent sent on, the slowest 1 percent of all requests are the slowest 5 percent of these, so the p99 is the 95th percentile of the long way. A quick small model for the other 80 percent does not improve it at all.

The next program builds a cascade on real data, blurred pictures of handwritten digits. The small model is a linear one that sees only half of the pixels. The threshold for its confidence is chosen on one set, and the result is measured on another.

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
mail = np.random.default_rng(7421); X, y = load_digits(return_X_y=True); X = X / 16 + mail.normal(0, .25, X.shape)      # blurred digits
order = mail.permutation(len(y)); a, b, c = order[:800], order[800:1200], order[1200:]                                  # train, choose, confirm
small = LogisticRegression(C=.3, max_iter=500).fit(X[a][:, ::2], y[a]); large = SVC(C=5, gamma=.02).fit(X[a], y[a])
def parts(i): p = small.predict_proba(X[i][:, ::2]); return p.max(1), small.classes_[p.argmax(1)] == y[i], large.predict(X[i]) == y[i]
(conf_b, small_b, large_b), (conf_c, small_c, large_c) = parts(b), parts(c)
print(f"held-out {len(c)} digits: small model alone {small_c.mean():.1%}, large model alone {large_c.mean():.1%}")
print("asked again   threshold   cascade (choice set)   cascade (confirmation)   random share   perfect choice")
for share in (.1, .2, .3, .5):
    t = np.quantile(conf_b, share); mix = lambda conf, s, l: np.where(conf <= t, l, s).mean(); k = int(share * len(c))
    best = small_c.mean() + min(k, (large_c & ~small_c).sum()) / len(c)
    print(f"{share:8.0%} {t:14.3f} {mix(conf_b, small_b, large_b):16.1%} {mix(conf_c, small_c, large_c):22.1%} {(1 - share) * small_c.mean() + share * large_c.mean():19.1%} {best:14.1%}")
print("small model answers alone only when sure:")
for t in (.0, .5, .7, .9):
    keep = conf_c >= t
    print(f"  confidence at least {t:.1f}: answers {keep.mean():.0%}, right in {small_c[keep].mean():.1%} of these, right answers per 100 questions {100 * (small_c & keep).mean():.0f}")
```

| Asked again | Cascade, on the set where the threshold was chosen | Cascade, on fresh data | Random share | Perfect choice |
|---|---|---|---|---|
| 10% | 80.8% | 78.1% | 76.5% | 84.8% |
| 20% | 83.0% | 82.2% | 78.1% | 93.1% |
| 30% | 85.5% | 87.1% | 79.6% | 93.1% |
| 50% | 89.0% | 89.8% | 82.8% | 93.1% |

The small model alone has 74.9 percent and the large one 90.8. With 30 percent of the calls, the cascade already reaches 87.1. The perfect choice is even better than the large model alone, because there are digits that only the small model gets right. It knows the answers, so it is a limit and not a method. With about 600 fresh pictures, a percentage has a standard error of about 1.4 points, so small differences between the columns mean nothing.

What does research say about routing between language models? FrugalGPT (Chen, Zaharia and Zou, 2023) learns which models to ask in a cascade, and reports the quality of the best single model with up to 98 percent less cost on its data. RouteLLM (Ong et al., 2024) trains routers from human preferences between two answers, and reports in certain cases a reduction of the costs by more than a factor of two without loss of quality. Dekoninck and colleagues (2024) join both ideas and prove what the best strategy looks like. They find that everything depends on good estimates of the quality. Recent comparisons are sobering. LLMRouterBench (Li et al., 2026) tested on more than 400,000 examples and 33 models, and reports that many methods perform alike and that several recent ones, including commercial ones, do not reliably beat a simple baseline. Another study (Lu et al., 2026) examined 21 methods and finds that many of them, among them the simple rule “look at the most similar earlier questions”, reach very similar accuracy, far below the perfect choice. The authors suspect that the routers mostly learn which model is better *on average*, and not which one is better for this question. So begin with the simplest baselines here as well: always the best single model for the price, then the nearest neighbours.

## Rules, bandits, and reinforcement learning

### Rules plus models

A law forbids selling alcohol to minors. Should the model learn this from data? No. It would learn it *almost*, and almost is not enough. Rules say exactly what is known exactly. Models estimate what is uncertain. Do not confuse the two tasks.

Rules can stand in two places. **Before** the model, they decide what may be considered at all: products in stock, countries with delivery, users who are not blocked. This also saves work, because the model need not score what cannot be shown. **After** the model, they shape the result: at most two products of one brand among the first ten, not more than three advertisements per page. Such a rule cannot stand before the model, because it needs to know the order. An example: the scores are 0.9, 0.8, 0.7 for brand X and 0.6 for brand Y, and at most two of the same brand are allowed among the first three. The list becomes 0.9, 0.8, 0.6. The price of the rule is visible, 0.1 of score, and somebody can decide whether variety is worth it.

There is a third place where rules grow like weeds: “if the model says A but it is a Tuesday, take B”. Such patches for errors of the model contradict each other after a year, and nobody dares to remove them. Repair the model, or its data, and give each rule an owner and a date on which it is examined again (Chapter 68).

### Who learns about the unknown?

A normal ranker learns from products that were shown. A new product has never been shown, so its predicted value is low, so it is not shown, so nothing is learned about it. The system confirms its own ignorance. **Bandits** are methods that try things on purpose. The name comes from slot machines: which one pays best, and how many coins do you spend to find out?

The simplest one shows a random option in 5 percent of the cases and otherwise the best known one. **Thompson sampling** is smarter. For each option, it keeps not one estimate but a distribution of plausible values. For each request, it draws one value from each distribution and shows the option with the highest draw. An option with few observations has a wide distribution and sometimes draws a high value. So it is tried. After many observations, its distribution is narrow, and it is shown only if it is really good.

```python
import numpy as np
shelf = np.random.default_rng(7422); days, options = 4000, 10
def run(policy, reps=100):
    lost, stuck = 0., 0
    for _ in range(reps):
        true = shelf.beta(2, 18, options); shown, bought = np.zeros(options), np.zeros(options)
        for t in range(days):
            if policy == "greedy": a = np.argmax((bought + 1) / (shown + 10))
            elif policy == "5% at random": a = shelf.integers(options) if shelf.random() < .05 else np.argmax((bought + 1) / (shown + 10))
            else: a = np.argmax(shelf.beta(bought + 2, shown - bought + 18))
            shown[a] += 1; bought[a] += shelf.random() < true[a]; lost += true.max() - true[a]
        stuck += true[np.argmax(shown)] < true.max()
    return lost / reps, stuck / reps
for p in ("greedy", "5% at random", "Thompson sampling"):
    l, s = run(p); print(f"{p:18s} purchases lost against the best option {l:5.0f};  the most shown option was not the best in {s:.0%} of the runs")
```

| Method | Purchases lost against the best option | The most shown option was not the best one |
|---|---|---|
| Always the best known one | 140 | 54% of the runs |
| 5% at random | 108 | 34% |
| Thompson sampling | 69 | 20% |

Ten products with true purchase rates of around 10 percent compete for 4,000 visitors. The method without trying gets stuck with a wrong product in more than half of the runs. Trying costs purchases on some days and wins more on the others. A **contextual bandit** does the same with a model that knows the visitor.

Bandits fit when there are not too many options, when the result is known soon, and when an attempt is harmless: new products, titles, pictures, the time of a message. They do not fit when an attempt can hurt someone, or when the result is known only after months. In each case, store with every decision the probability with which it was made. Without it, the data can hardly be used later to judge another method (Chapter 31).

### When is reinforcement learning justified?

**Reinforcement learning** (RL) optimizes a sum of future rewards, $\mathbb E[r_0+\gamma r_1+\gamma^2r_2+\dots]$, where $\gamma$ between 0 and 1 says how much the future counts. It becomes different from ordinary prediction if an action changes the *situation* of the next decision. An example with $\gamma=0.9$: a sensational headline brings a click worth 1 today, but the reader returns less often, and each following day brings 0.5. An honest one brings 0.8 today and 0.8 on each day. Over all days, the first is worth $1+0.5\cdot0.9/(1-0.9)=5.5$ and the second $0.8/(1-0.9)=8$. Whoever trains on today's click chooses the wrong headline.

Does it follow that every news page needs reinforcement learning? Often not. One could also train a normal model to predict the visits of the next month, which is simpler, and test it in a long experiment. RL is justified if four things come together: decisions follow each other, actions change the later situations strongly, the long-term result differs from the immediate one, *and* there is a safe way to learn, which means a simulator, much room for attempts, or reliable data from another policy. Robots, games, the cooling of a data centre and the training of language models after pretraining fulfil this (Chapters 91 and 94). If nobody can say how a new policy will be tested before it meets people, the project is not ready for RL. This last point is the one that most candidates forget.

## Pretraining, fine-tuning, and retrieval augmentation

### How much of the model should change?

For text, pictures and sound, one almost never starts from zero. A pretrained encoder turns the input into a vector. There are three levels of adapting it.

A **frozen backbone** stays as it is, and only a small last layer is trained. This is cheap and works with a few hundred labels, and one calculation of the vector can serve ten tasks. **Full fine-tuning** changes all weights. It usually gives the best quality if there are enough data, but the result is a separate large model per task. It can also hurt: Kumar and colleagues (2022) found on ten shifted data sets that full fine-tuning was on average 2 percent better on data like the training data, but 7 percent worse on shifted data than training the last layer alone. Training first the last layer and then everything combined the advantages. **Parameter-efficient fine-tuning** stores only small changes. LoRA, for example, adds to a weight matrix with $4096\times4096$ numbers the product of two thin matrices with 8 columns and rows. These have $8\cdot(4096+4096)=65{,}536$ numbers instead of 16.8 million.

The difference is easy to see for a service with 100 customers who each want their own version of a model of 14 gigabytes. Full copies need 1,400 gigabytes. One shared model and 100 small additions of 50 megabytes need 19. In addition, requests of different customers can share a batch.

### RAG, fine-tuning, or long context?

A company wants an assistant that knows its documents. Three ways are open.

**Retrieval-augmented generation** (RAG) searches for matching passages with each question and gives them to the model. It suits facts that change, that must be cited, or that not everybody may see, because the search can respect the rights of the person who asks. **Fine-tuning** changes how the model behaves: its tone, a fixed format, the steps of a procedure. It is a poor way to teach changing facts. If the price list changes on Monday, the model would have to be trained again, and it cannot say where it knows something from, nor reliably forget it. **Long context** puts all documents into the prompt. No search can fail, but the model reads everything with each question.

What does the last way cost? Assume a price of 1 dollar per million input words (tokens). A collection of 500,000 tokens costs 50 cents per question. With ten passages of 400 tokens, the question costs 0.4 cents, 125 times less. If the same long prompt is used again and again, a stored intermediate state makes it cheaper, but it still occupies memory. There is also a question of quality. Liu and colleagues (2023) showed that the models they tested used information at the beginning and at the end of a long context best, and information in the middle clearly worse. Newer models may do better, so test it with your own documents by placing the answer at different positions.

| Need | First choice |
|---|---|
| Facts that change every week and must be cited | Search |
| Different rights for different people | Search with a check of the rights |
| A fixed format or tone, a procedure | Fine-tuning |
| One long contract, asked about twice | Long context |
| Both facts and form | Fine-tune for the form, search for the facts |

A RAG system is not one model either. It has a search, a ranker, a generator and a check, and each of them is a choice like those in this chapter (Chapter 88).

## Data regimes and scaling

### Few labels

Suppose that an expert needs 10 dollars' worth of time per label, and that 20,000 labels are planned. This costs 200,000 dollars. A large model from zero will not learn well from them. Which options are there? Use an encoder that was trained on other data. Learn first from a related task with many labels. Write rules that produce rough labels, and correct for their errors. Let the model choose which examples the expert should see next. Use a simple model with good columns from people who know the subject. The budget for data thus restricts the architecture just as the time limit does (Chapter 72).

Do not forget the test. If 2,000 of the labels are kept for it, an accuracy of 90 percent has a standard error of $\sqrt{0.9\cdot0.1/2000}=0.7$ points. Two models that differ by half a point cannot be separated with it unless the comparison is paired.

### Very many data

With $10^{12}$ examples, the problem is reversed. Nobody fears overfitting. At one million examples per second, a single pass takes 11.6 days. Now the speed of training is the limit, and the quality of the data. A slightly weaker architecture that uses thousands of accelerators evenly can beat a better one that waits for irregular communication, because it sees more data in the same time.

For language models, **scaling laws** describe how the loss falls when parameters, data and calculation grow. Let $N$ be the number of parameters and $D$ the number of training tokens. Why does training cost about $C\approx6ND$ operations? In the forward pass, each token uses each weight once, with one multiplication and one addition, so $2N$. The backward pass needs the derivatives for the inputs and for the weights, about twice as much, $4N$. Together this is $6N$ per token. Hoffmann and colleagues (2022) found that for a fixed amount of calculation, parameters and tokens should grow in the same proportion. Their model used about 20 tokens per parameter. Insert $D=20N$: $C=120N^2$, so $N=\sqrt{C/120}$. For four times the calculation, the model should be twice as large and see twice as much text.

Is this also the best choice for a *product*? Not if it answers many questions. Such a model is trained once and used for years. An answer costs about $2N$ operations per token, so a smaller model is cheaper forever. It pays to train a smaller model on *more* tokens than the rule says, until it is as good as the larger one. Sardana and colleagues (2023) calculate this and recommend it already for about a billion requests (Chapter 90).

### Is it the data or the model?

A model is not good enough. Should you collect more data or build a larger model? The errors on training and validation data tell you a lot.

| Training error | Validation error | Diagnosis | What to try |
|---|---|---|---|
| High | High, close to the training error | Model-limited: it cannot express the pattern, or the inputs lack information | Larger model, better columns, longer training |
| Low | Much higher | Data-limited: it has learned the particular examples | More data, a stronger penalty, pretraining |
| Low | Low, but bad in the service | The test does not resemble the service | Check the data and the features of the service |

A more reliable answer comes from an experiment. Train with a quarter, a half and all of the data, and with two sizes of the model. If the validation error still falls clearly with the data but not with the size, you are **data-limited**. In the opposite case, you are **model-limited**. If it falls with neither, some information is missing, or you have reached the noise of the labels.

### Extrapolating a learning curve

“If we double the data, what do we get?” The curve of the error against the amount of data, the **learning curve**, can answer this, within limits. In a simple case there is even a theory.

Start with a coin. It shows heads with probability $p$. We throw it $n$ times and use the share $\hat p$ as our prediction. What does our ignorance cost in log loss? The loss is smallest for the true $p$. A little beside it, the loss rises like a parabola, and for a coin its second derivative is $\frac1{p(1-p)}$. So the extra loss is about $\frac12\cdot\frac{(\hat p-p)^2}{p(1-p)}$. The mean of $(\hat p-p)^2$ is the variance of the share, $p(1-p)/n$. The unknown $p$ cancels, and what remains is $\frac1{2n}$. With 100 throws, the prediction costs 0.005 on average.

With $d$ parameters, the same happens in $d$ directions. The curvature is now a matrix $I$, the Fisher information per example. The estimate scatters around the truth with the covariance matrix $I^{-1}/n$. The expected value of half the quadratic form is $\frac1{2n}$ times the trace of $I\thinspace I^{-1}$, and the trace of the $d\times d$ identity matrix is $d$. So

```math
\mathbb E[\ell_n]\approx\ell_{\text{Bayes}}+\frac d{2n}.
```

Here $\ell_n$ is the test loss after $n$ examples and $\ell_{\text{Bayes}}$ the loss of someone who knows the true probabilities. The formula holds if the model has the right form, is fitted by maximum likelihood, and $n$ is much larger than $d$. With 100 parameters and 1,000 examples, one pays 0.05.

Real networks usually fulfil none of the three conditions. For them, one fits the curve $a+b\thinspace n^{-\alpha}$ to some measurements. The three numbers answer the practical questions. The value $a$ is the loss that remains with infinitely many data. If it is above your target, more data will *never* suffice, and you must change the model or its inputs. The exponent $\alpha$ says how quickly data help: with $\alpha=1$, doubling halves the rest $b\thinspace n^{-\alpha}$, and with $\alpha=0.5$ it leaves 71 percent of it.

Be careful with $a$. Measurements at small $n$ say little about infinity. Measure at sizes that differ at least by a factor of ten, repeat each one, and do not look further ahead than another factor of ten. And curves need not behave well: the review by Viering and Loog (2021) shows cases in which more data make a method temporarily *worse*. The program fits a logistic regression with 100 columns, for which we know the truth.

```python
# Learning-curve extrapolation. Well-specified logistic regression with d = 100 features: asymptotic theory
# predicts test log loss = Bayes loss + d/(2n). Fit a + b n^(-alpha) on n <= 8,000 and extrapolate to 64,000.
lc_rng = np.random.default_rng(7404)
d = 100; w_true = lc_rng.normal(0, 0.3, d)
def lc_data(n):
    X = lc_rng.normal(size=(n, d)); p = 1 / (1 + np.exp(-X @ w_true))
    return X, (lc_rng.random(n) < p).astype(float)
Xte, yte = lc_data(100_000)
p_true = 1 / (1 + np.exp(-Xte @ w_true))
bayes = -np.mean(p_true * np.log(p_true) + (1 - p_true) * np.log(1 - p_true))
def lc_loss(n):
    X, y = lc_data(n); w = np.zeros(d)
    for _ in range(25):                                    # Newton's method with a fixed, small ridge
        q = 1 / (1 + np.exp(-X @ w)); H = X.T @ (X * (q * (1 - q))[:, None]) + np.eye(d)
        w += np.linalg.solve(H, X.T @ (y - q) - w)
    p = np.clip(1 / (1 + np.exp(-Xte @ w)), 1e-12, 1 - 1e-12)
    return -np.mean(yte * np.log(p) + (1 - yte) * np.log(1 - p))
ns = np.array([1000, 2000, 4000, 8000]); obs = np.array([np.mean([lc_loss(n) for _ in range(3)]) for n in ns])
def fit(ns, ls):                                           # grid over alpha, least squares for a and b
    best = None
    for alpha in np.linspace(0.3, 2.0, 171):
        A = np.c_[np.ones(len(ns)), ns ** -alpha]; coef = np.linalg.lstsq(A, ls, rcond=None)[0]
        r = np.sum((A @ coef - ls) ** 2)
        if best is None or r < best[0]: best = (r, coef[0], coef[1], alpha)
    return best[1:]
a, b, alpha = fit(ns, obs)
actual = lc_loss(64_000)
print(f"Bayes loss {bayes:.4f}; observed: " + ", ".join(f"n={n}: {l:.4f} (theory {bayes + d / (2 * n):.4f})" for n, l in zip(ns, obs)))
print(f"fit a + b n^-alpha: a={a:.4f}, alpha={alpha:.2f}; prediction at n=64,000 {a + b * 64000 ** -alpha:.4f}; "
      f"theory {bayes + d / 128000:.4f}; measured {actual:.4f}")
```

| Examples | Measured loss | Theory $\ell_{\text{Bayes}}+d/(2n)$ |
|---|---|---|
| 1,000 | 0.3944 | 0.3783 |
| 2,000 | 0.3592 | 0.3533 |
| 4,000 | 0.3426 | 0.3408 |
| 8,000 | 0.3339 | 0.3346 |
| 64,000 | 0.3284 | 0.3291 |

With ten examples per parameter, the theory is too optimistic. From about forty per parameter on, it is good. The fitted curve has $\alpha=1.04$, close to the theoretical 1. It predicts 0.3271 for 64,000 examples, and 0.3284 was measured. That is a useful prediction. But its $a$ is 0.3262, *below* the Bayes loss of 0.3283. This is impossible. Nobody can predict better than someone who knows the probabilities. So four points suffice to look ahead by a factor of eight, and they do not suffice to say where the curve ends.

### Research on selection and routing

Three developments since 2022 change how one chooses today, and each of them has been mentioned above. Let us put them side by side with the question that you should ask.

For **tables**, pretrained models compete with boosted trees. The first question is no longer only “trees or network?” but also “may a pretrained model be the teacher and the trees the student?”. Note a trap that Tanna and colleagues (2026) describe. A model that receives its training table as input has *seen* the labels of these rows. If it is asked about the same rows, it repeats the labels, and the student learns nothing new. So the table must be divided: each part is labelled by a teacher that has not seen it.

For **language models**, choosing for each request has become a normal part of a system. The comparisons of 2026 say that the distance between simple and complicated routers is small, and that the distance of both to the perfect choice is large. Use this as a test of your expectation: how much of the distance between “random” and “perfect” does your router recover, on requests that it has never seen?

For **recommendation**, one generating model competes with the cascade. The question here is about the whole system: the cost of the large model against several small ones, the rules, and the new products.

The statistical part of this chapter holds for all three without a change. Compare on the same requests, keep a set for confirmation, and expect that a gain shrinks on its way online.

## Uncertainty, abstention, and humans in the loop

### When should a model stay silent?

A model checks invoices for errors. A wrong decision costs 50 euros on average and a look by an employee costs 2. When should it hand over the case? Let $p$ be the calibrated probability of its best answer. If it decides alone, the expected cost is $50(1-p)$. If it hands over, it is 2, assuming that the employee is right. Deciding alone is cheaper if $50(1-p)<2$, so if $p>0.96$. In general:

```math
\text{decide alone if}\quad p>1-\frac{c_{\text{review}}}{c_{\text{error}}}.
```

This is called **abstention**. The case may go to a person, to a larger model, or to a careful default such as “not automatically approved”. The formula needs calibrated probabilities. If the model says 0.97 and is right in 80 percent of such cases, it decides far too often alone.

The digits program above shows what abstention does to the numbers. If the small model answers only when it is at least 70 percent sure, it answers 40 percent of the questions, and 95 percent of these answers are right. Its accuracy has jumped from 75 to 95 percent, and the model has not become better by a single digit. Of 100 questions, it now answers 38 correctly, where it had 75 before. So when somebody reports a high accuracy, ask *on which share of the cases*. The two numbers together, coverage and accuracy, form a curve, and two models should be compared at the same coverage.

### Where does the uncertainty come from?

The simplest source is a calibrated probability. A second one is an ensemble: if five models say 0.1, 0.9, 0.4, 0.8 and 0.3, they do not know this case. A third is **conformal prediction**, which gives a *set* of answers and a guarantee. It works like this. On held-out cases, calculate for each one a number that says how badly the true answer fits, for example one minus its predicted probability. Sort these numbers. For a new case, accept every answer that fits at least as well as the worst allowed one. With $n$ held-out cases and a target of 90 percent, the limit is the value at place $\lceil0.9(n+1)\rceil$. With 19 cases this is place 18. Why is this right? If the new case is of the same kind as the old ones, its number is equally likely to take any of the 20 places among all 20 numbers. So it is among the first 18 with a probability of $18/20=0.9$. The guarantee holds on average over all cases and not for each group, and it is lost when the world changes (Chapter 11).

### People have limits too

If 100,000 cases arrive per day and 5 percent are handed over, 5,000 must be looked at. With two minutes each, this is 167 hours of work, or more than 20 people. So the threshold follows from the number of people as well as from the cost. If more doubtful cases arrive than people can handle, the most expensive ones come first.

The answers of these people are valuable labels, because they concern exactly the cases that the model does not understand. Learning from them is **active learning**. But they are a selected part. If you calculate the error rate from them, the model looks worse than it is, and if you train only with them, it forgets the easy cases. Let people also check a small random sample of the cases that the model decided alone. It is also the only way to see mistakes that the model makes with great confidence (Chapter 72).

## Operational considerations

### How quickly can the model change?

A model that is trained once is like a photograph. How long does it take until it knows something new? Add up the whole way: collect data, train, check, deliver.

```math
T_{\text{adapt}}=T_{\text{data}}+T_{\text{train}}+T_{\text{validate}}+T_{\text{deploy}}.
```

Suppose that data, checks and delivery take 24, 12 and 12 hours. A model with half an hour of training adapts within two days, one with 72 hours of training needs five. If fraudsters change their method every three days, the better but slower model always fights the previous attack. So the time of adaptation must be shorter than the time in which the world changes.

There is a second effect. A team that can try 20 ideas per week finds more than one that can try two. If one idea in twenty is good, the first team has one success per week and the second one in ten weeks. After a year, the simple architecture with the quick cycle may be ahead of the one that was better at the beginning.

### Searching for settings with a limited budget

Large models are expensive to tune. If one training costs a million dollars, nobody tries 100 settings. What can be done? One idea is to stop bad settings early. Train 81 settings for one unit of time and keep the best 27. Train these until three units and keep nine, then until nine units and keep three, then until 27 units and take the best. Each round pays about the same, because a third of the settings gets three times the training. This is **successive halving** (here it is a third), the building block of the method Hyperband (Li et al., 2016).

The method has one weak point: a setting that starts slowly and ends well is thrown out too early. In the program, each setting has a final quality, a slowness and noise.

```python
import numpy as np
search = np.random.default_rng(7413)
# 81 settings. After t of 27 units of training, a setting shows: final quality - slowness / t + noise.
def one_search(plan, spread=.01, noise=.004):
    final = search.normal(0, spread, 81); slow = search.uniform(.0, .06, 81); alive = np.arange(81); paid, before = 0, 0
    for t, keep in plan:                                             # train the survivors to t units, keep the best
        paid += len(alive) * (t - before); before = t
        seen = final[alive] - slow[alive] / t + search.normal(0, noise, len(alive)); alive = alive[np.argsort(-seen)[:keep]]
    return final[alive[0]], final.max(), paid
def full(count, spread=.01, noise=.004):                             # train a few settings completely
    final = search.normal(0, spread, 81); seen = final[:count] + search.normal(0, noise, count) - .03 / 27
    return final[np.argmax(seen)], final.max(), count * 27
for name, run in (("all 81 to the end", lambda: full(81)), ("12 to the end", lambda: full(12)),
                  ("halving: 81, 27, 9, 3", lambda: one_search([(1, 27), (3, 9), (9, 3), (27, 1)])),
                  ("81 for one unit, best to the end", lambda: one_search([(1, 1), (27, 1)]))):
    r = np.array([run() for _ in range(4000)]).mean(0)
    print(f"{name:34s} units paid {r[2]:6.0f}   quality of the chosen one {r[0]:+.4f}   best available {r[1]:+.4f}")
```

| Plan | Units paid | Final quality of the chosen setting |
|---|---|---|
| All 81 to the end | 2,187 | +0.0227 |
| 12 to the end | 324 | +0.0152 |
| Stop in rounds: 81, 27, 9, 3 | 243 | +0.0221 |
| All for one unit, the best to the end | 107 | +0.0165 |

The rounds find almost the same quality as the full search for a ninth of the price. The best of 12 fully trained settings is clearly worse, because it never saw the other 69. The last plan shows the weak point: after one unit, the quick starters look best. Even the full search misses the best setting on average (0.0244), because it chooses with noise. For very large models, one goes a step further and tunes on small ones, and then transfers the settings by a rule that was tested on several sizes.

### Can you explain it, and does it resist?

In some areas, such as credit, somebody has a right to know *why*. A model is **interpretable** if one can understand how it works by looking at it: a short list of weights or a small tree. **Explanations after the fact** are something else. They describe a complicated model from outside, for instance by estimating how much each column contributed to one answer. Such an explanation may be useful and still be only an approximation of what the model does. If the law or the risk demands understanding, a simple model with a slightly lower accuracy can be the right choice. For the order of products on a home page, this matters less.

**Robustness** means that small changes in the world do little harm. Let two models have the same average quality, and let one of them collapse when a feature is missing. Take the other one. So test with missing columns, new categories, unusual load and other regions, and not only with the average. In areas with an opponent, such as fraud, spam and abuse, the world does not change by chance but *against* you. If a rule looks at the amount, the next attack uses smaller amounts. Then prefer signals that are expensive to fake, such as years of normal behaviour. Mix several kinds of signals, and be able to update quickly (Chapter 81).

Two further limits are easily forgotten. If data must not leave the phone, the model has to fit on it (Chapter 87). And if the serving system does not support an operation, or supports it only slowly, the best architecture is not an option. Ask about this before the training and not after it.

### From the table to the service

A choice on paper is not yet a launch (Chapter 76). A **model registry** stores each version together with everything that belongs to it: weights, code, training data, definitions of the features, settings and test results. It must be able to answer the question “which model made this decision in March?”. It also checks the interfaces. If a model expects vectors with 256 numbers and the feature pipeline suddenly delivers 512, this must be an error at the start and not a strange result at night.

**Champion-Challenger Architecture.** The present model is the champion $M_C$ and the new one is the challenger $M_N$. The challenger must win three times. First offline, on the same data. Then in **shadow** operation: it receives real requests, its answers are recorded, and nobody sees them. This tests what no offline test shows, namely the time, the memory, missing features and strange inputs. If the two models disagree in 80 percent of the cases although the offline test suggested 10, there is probably a bug and not a revolution. Third, in an experiment with a small part of the users. If it wins, $M_N$ becomes the new $M_C$, and the old one stays ready for the way back. So the selection of models does not end with the first launch. It becomes routine. Note each time the offline gain and the online gain. These pairs are the points from which the slope of the section on comparisons is calculated.

And finally the emergency plan. Each model needs something that answers when it fails: the order of the search, the last stored list, the trees, the popular products. If the model is available 99.9 percent of the time, it fails for almost nine hours per year. A shop that shows an empty page in these hours has chosen the wrong architecture, whatever its AUC.

### Practice with a latency budget and a release contract

A request first searches for candidates, which takes 12 milliseconds. Then it fetches features of the user in 9 and features of the products in 16 milliseconds. These two calls do not depend on each other. Then 80 candidates are scored. The ranker takes batches of at most 32 and needs 6 milliseconds for each. The whole service may take 55 milliseconds. How long does it take? And may we use a new ranker that needs 9 milliseconds per batch?

The two feature calls run at the same time, so they take $\max(9,16)=16$ milliseconds, if they do not disturb each other. The 80 candidates need $\lceil80/32\rceil=3$ batches, and the last one is only half full. If a half-full batch takes as long as a full one and the three run one after the other, the present system needs $12+16+3\cdot6=46$ milliseconds. The new one needs $12+16+3\cdot9=55$.

So the new ranker fits exactly? No. The calculation contains no waiting, no network and no packing of data, so 55 on paper is more than 55 in the service. There is a second mistake that is easy to make. If the three numbers were p99 values, their sum would *not* be the p99 of the whole, because the three parts are rarely slow at the same moment. The p99 of the whole must be measured, with real numbers of candidates and with the load of the busiest hour.

What could we do? Score only the first 32 candidates with the new ranker, in one batch. Then $12+16+9=37$ milliseconds remain. But now two things have changed: the ranker, and the number of candidates. So measure the quality of the order among the 32, *and* how many good products were among the 48 that we no longer look at.

For the release, five things must travel together as one package: the version of the search, the definition of the features, the ranker, the calibration and the emergency plan. Let the new package run in the shadow on the same requests, and compare scores and times. Then give it to a random part of the users. Practise the way back, and always go back to a *complete* package. A new ranker on an old set of candidates is another experiment than the one you wanted to make.

## Worked examples

### A Decision Framework You Should Internalize

All sections of this chapter can be ordered into a sequence of questions. Go through them in this order, and the model often follows by itself.

First, what do the inputs consist of? Columns of a table suggest linear models and trees. Names with millions of values suggest learned vectors. Lists whose order matters suggest sequence models, relations suggest a graph, and text, pictures and sound suggest pretrained networks. Second, how many candidates are there? If there are millions, a part of the model must be separable, so that the items can be prepared in advance. If there are a hundred, the model may read everything together. Third, how much time is there, and must the answer come immediately? What can be calculated at night? Fourth, who uses the output? If it is a price, an auction or a threshold, calibration matters. If a person must understand it, simplicity matters. If it is a promise, a quantile is needed. Fifth, how quickly does the world change, and who will care for the model? And at the end of each answer, name the simplest alternative and the measurement that would decide between the two.

### The Single Most Important Model-Selection Interview Skill

“Why this model?” Many candidates answer with a property of the model: “because transformers are good at sequences.” This is true and says nothing about the problem. Connect it to the data, the size and the place in the system. For our store, a complete answer sounds like this:

“Our summaries of the last week lose the order of the events, and I have seen in the data that the last three views predict the purchase best. So I would test a sequence model. The history has about 100 events, and the ranker scores only a few hundred candidates, so a small transformer fits into the time of this stage. It cannot do the search, because it reads user and product together, and there are 500 million products. So the two towers remain in front of it. I would first compare it with a fading sum of the events, which costs almost nothing. If the transformer does not win by more than the error of the measurement, I keep the sum.”

This answer names the information, the model, the size, the place, the simpler rival and the decision rule. This is what is meant by a good answer.

### A product-ranking model for an online store

**Requirements.** A large store needs an order for 500 candidates per request within 40 milliseconds, at 100,000 requests per second. It wants purchases, and it also knows clicks and additions to the basket. There are billions of training rows with names, visits and text.

**The size of the task.** The system must calculate $100{,}000\cdot500=50$ million scores per second. Assume that an accelerator scores a batch of 500 candidates in 4 milliseconds and works on one batch after the other. It then answers 250 requests per second, and at a load of 70 percent 175. So the store needs about 570 accelerators. This number shapes the discussion. A model that is twice as expensive costs hundreds of additional machines, and a small ranker that first reduces 500 candidates to 250 would save almost half of them.

**The way to the model.** Begin with boosted trees on well-built columns. They are the measure for everything else, and later the emergency plan. The main model is a network with learned vectors for user, product, brand and query. An attention layer looks from the candidate at the events of the visit: a tent in the history matters when the candidate is a sleeping bag, and not when it is a kettle. Crosses for price and usual spending are given explicitly. Three heads predict click, basket and purchase, with the purchase trained on all shown products as described above. The order is made from a weighted sum of the three *calibrated* probabilities, and the weights are a decision of the business that is tested online.

**What does not fit.** A cross-encoder over the texts would help with queries such as “without zipper”. For 500 candidates, it is too slow. So it works at night on frequent pairs of query and product. Its scores become a column for the ranker and a target for the training of the search.

**Saving.** All candidates of a request form one batch. The vectors are stored with 8 bits. Everything that depends only on the product is calculated once and kept in memory.

**How would I decide?** Offline on the following week, paired by request, with errors calculated from users. Then in the shadow for the time and the missing features. Then online with purchases as the goal, and with returns and loading time as limits.

### A low-latency robotic grasp predictor

**Requirements.** A robot sees a box of parts through a depth camera. For each proposed grip, it needs the probability that the part will be held. The answer must come within 20 milliseconds on the small computer of the robot. There are a few hundred real attempts, but a simulator can produce millions.

**The choice.** A small convolutional network fits, trained in simulation and adapted with the real attempts, and stored with 8 bits for the accelerator of the robot. A large vision transformer would be better on public benchmarks and would not meet the 20 milliseconds here. The most valuable part is not the network but the data plan. The simulator must vary what it does not know exactly: friction, noise of the camera, weight. Otherwise, the network learns the simulator.

**The output.** The planner compares grips and must sometimes give up. So it needs calibrated probabilities. Suppose that a dropped part costs 10 seconds and a new view of the camera 1 second. Then it is worth looking again if the best grip has a failure probability of more than 0.1, assuming that the new view solves the problem. Calibration is tested on *real* attempts, because the simulator has its own frequencies. With 300 real attempts and a success rate of 80 percent, the standard error is $\sqrt{0.8\cdot0.2/300}=2.3$ points. So a difference of one point between two networks is invisible, and one should compare them on the same parts and grips.

**After the launch.** Each failure is stored with its picture. The failures are the training data for the next month, together with a random sample of the successes. The choice followed from the time and from the scarce real data, and not from a table of benchmark results.

### Worked round: fraud detection within 50 milliseconds

**Task.** “A payment company handles more than 10,000 payments per second, with peaks on days of sales. For each payment, decide within 50 milliseconds: approve, flag for a check, or block. The model must be replaceable without interruption.” *(Reported: NVIDIA, PracHub, 2026, in our wording. The numbers below are ours.)*

**First the decision, then the model.** Let $p$ be the probability of fraud and the payment 100 euros. Approving costs $100p$ on average. Blocking an honest customer costs 10 euros of trouble, so blocking costs $10(1-p)$. A check costs 3 euros and finds 80 percent of the frauds, so flagging costs $3+0.2\cdot100p=3+20p$. When is flagging better than approving? If $3+20p<100p$, so $p>0.0375$. When is blocking better than flagging? If $10(1-p)<3+20p$, so $p>7/30=0.233$. We obtain two limits: approve below 3.75 percent, block above 23.3 percent, and check in between. For a payment of 1,000 euros, the limits are different, so the limits belong to the amount. All of this needs a *calibrated* probability. This is already the first condition for the model.

**The time.** Of the 50 milliseconds, let 10 go to the network, 15 to fetching features and 2 to the rules. We plan 5 for the model and 3 for packing and logging. This leaves a reserve of 15 for the bad moments. With 10,000 payments per second and 35 milliseconds each, 350 payments are in the system at the same time.

**The ladder.** Known attacks and blocked cards are handled by rules. The first model is a logistic regression, and the second are boosted trees with some hundred columns: amount, country, the number of payments in the last minute, the age of the account. At an assumed 0.2 milliseconds per payment on one processor core, 10,000 payments need 2 cores of pure calculation, and with peaks and reserve perhaps 20. This is cheap. So the model is not the problem. The fresh counts are.

**When do I go further?** If many frauds are missed that one could see in the sequence of payments, I train a sequence model. But I do not run it during the payment. It calculates a vector for the card *after* each payment, and this vector is a column for the trees at the next one. The same holds for the graph of devices. So the expensive models work in the background and the cheap one decides.

**Comparison.** Not with the accuracy, because with 0.1 percent of fraud, approving everything is 99.9 percent accurate. I compare the money lost under the three-way rule, on later weeks, with intervals calculated from cards and not from payments. Labels arrive after weeks, when the owner complains, so the newest weeks are not used as if they were clean.

**Replacing without interruption.** The new model runs in the shadow. Then both versions are in memory, and the share of the new one is raised from 1 to 5, 25 and 100 percent. The way back is a change of this share. If features are late, a second set of trees decides that was trained without them. If everything fails, the rules decide, with a lower limit for the amount.

**A follow-up: “Why no neural network?”** “I have no evidence yet that it finds more. With columns of this kind, trees are the stronger start. If the shadow comparison shows a gain that is larger than its error and pays for the additional time, I change my mind.”

### Worked round: which assistant gets the question?

**Task.** “An assistant on the phone handles tasks on the device. A large language model handles open questions. Design the part that decides where a request goes.” *(Reported: Apple, PracHub, 2026, in our wording. The numbers below are ours.)*

**What are the errors?** They are not equal. If “set an alarm for seven” goes to the large model, the alarm is not set, or late, and a private request has left the phone. If “explain this contract” stays on the device, the answer is poor. There is a third possibility between them: ask back. Assume the costs 5 for the first error, 2 for the second and 0.5 for asking back. If $p$ is the probability that the request is a task for the device, sending it to the large model costs $5p$, keeping it costs $2(1-p)$, and asking costs 0.5. Asking is best if $5p>0.5$ and $2(1-p)>0.5$, so between $p=0.10$ and $p=0.75$. We see that this band is very wide. Users would hate a system that asks so often. So the assumption for the cost of asking is too low, or the model must become so good that few requests fall into the band. This is the kind of consequence that one should draw from a calculation.

**Labels.** What would be the right answer? For a sample of requests, let both systems answer, and let people or a tested judge model decide which answer solves the task better. Records alone are misleading, because we see only the result of the system that was chosen. Therefore a small random part of the harmless requests is sent the other way, and the probability of this is stored.

**The model.** First rules for clear commands. Then a small classifier on the phone: a pretrained text encoder with a small last layer. It must run in a few milliseconds and before anything leaves the device, because the decision itself concerns privacy. Its inputs are the text, the previous turn and the list of installed apps. “Send this to Anna and explain it to me” contains two tasks, so the first step must split it. In “and tomorrow?” the previous turn is part of the request.

**Evaluation.** The simple rivals are “always the device”, “always the large model”, the rules alone, and the nearest earlier requests. For each router I draw quality against cost, next to the random line and the perfect choice. I check the calibration, and I look at each kind of request and each accent separately. Online, the *user* is assigned at random and not the request, because people change their habits when the assistant changes. The goal is the share of solved tasks, with repetition of the same question as a sign of failure, and with time, cost and private requests sent away as limits.

**Other languages.** One model for all languages with a check for each of them, and a separate last layer only where the check fails and enough data exist.

## Interview questions with model answers

**“XGBoost or a neural network for this problem?”** It depends on what the inputs are. For a table with columns that mean something, up to some millions of rows, I start with trees. They cope with outliers, gaps and useless columns. If names with millions of values, sequences, text or pictures carry the signal, or if several tasks share what they learn, I expect a network to win. I run the trees in both cases, because they tell me what the network must beat.

**“Why not use a cross-encoder for retrieval?”** It reads the query and the document together, so nothing can be prepared, and it needs one run per candidate. With 0.2 milliseconds each, 500 million documents take 28 hours. I use it to order the best hundred, or as a teacher for the model that searches.

**“How do you choose between one global model and per-region models?”** I start with one model that knows the region. Small regions profit from the large ones. Then I look at the quality for each region. Where the common model fails and there are enough data, I add a separate last layer or a correction that is held near the common value. I do not train a completely separate model for a region with few data.

**“Pointwise or listwise ranking loss?”** Pointwise if somebody uses the probability: in an auction, in a sum of several goals, or for a threshold. Listwise or pairwise if only the order counts and the labels are comparisons. If I need both, I add the two losses.

**“When would you use reinforcement learning instead of supervised learning?”** If an action changes the later situations, if the long-term result differs from the immediate one, and if there is a safe way to test a new policy. If the last point is missing, I predict a long-term outcome with a normal model and add some deliberate exploration.

**“RAG or fine-tuning for a support assistant?”** Search for facts, because they change, must be cited, and may differ by customer. Fine-tuning for tone, format and fixed steps. Usually both, and I begin with search, because it can be corrected within an hour.

**“Why is logistic regression often used as a baseline model?”** *(Listed by PracHub without a company, 2026.)* It is trained in seconds and has hardly any settings to tune. Its weights can be read, and on average its probabilities agree with the frequencies of the training data. Above all, it is a measure. If a complicated model beats it only slightly, the effort is not worth it. If it is suspiciously good, a column probably contains the answer.

**“Is an accuracy of 91.2 percent better than 90.8 on the same 10,000 examples?”** The two numbers do not suffice. I count the examples on which only one of the models is right. With 400 such examples, the difference is 2.0 standard errors, and with 1,600 only 1.0.

**“Two models have the same AUC. Which one do you take?”** Then other things decide: the top of the list, the calibration, the weakest group, the time at the p99, the cost, and how quickly the model can be trained again. If these are equal too, the simpler one.

**“What is the difference between distillation and quantization?”** Distillation trains a second, smaller model to imitate the first. Quantization stores the same model with coarser numbers. The first can change the architecture and needs training, and the second mostly saves memory and its transport. They can be combined.

## Hard interview questions with worked answers

**Q1 (value of accuracy). “A new ranker improves offline NDCG by 2% and costs four times as much to serve. Should you ship it?”** I translate both sides into money. First, what is the measured gain worth online? From earlier launches I take the slope between offline and online gains. Say it is 0.25, so I expect 0.5 percent more purchases and not 2. With 30 billion requests at 2 cents, this is 3 million dollars per year. If serving costs 60,000 now, four times as much means 180,000 more. Then the case is clear, even if the slope is wrong by a factor of five. With a thousandth of the traffic, the gain is 3,000, and I would not discuss it for long. Second, I check the limits, especially the p99. Third, I look for a cheaper way to most of the gain: the new model only for the first 50 candidates, only for the requests that gain most, or as a teacher of the old one. Then a test online decides, because the slope is an average over other launches.

**Q2 (multi-task). “Adding a ‘share’ head to a multi-task ranker improved shares but reduced purchases. Diagnose and fix.”** There are two different explanations, and I separate them first. Either the purchase *prediction* has become worse, or the prediction is as good as before and the *order* has changed because shares now count in the final sum. I test the purchase head offline, on the same data as before. If it is unchanged, the cause is the weight in the sum, and this is a business decision and no fault of the model. If it has become worse, the new task pulls on the shared part. I measure the size of the two gradients and the angle between them. If the share loss is simply too loud, I lower its weight. If the gradients point in opposite directions, each task gets some layers of its own, as in MMoE or PLE. As a check, I train the purchase head alone. The shared model should not be worse than this.

**Q3 (calibration drift). “A conversion model's AUC is stable but advertisers' costs rose 15% last month. What happened?”** The prices depend on the level of the probabilities, and the AUC sees only their order. So I suspect that the predictions have risen while the reality has not. I divide the average prediction by the real rate for each day and each group, and look for the moment of the jump. Typical causes: a new page with fewer purchases, another share of removed non-buyers in the training without a correction, a changed definition of the label, or a label that arrives later than before. As a first aid, a small calibration model is trained on the newest complete days. Then the cause is repaired. And an alarm watches this ratio for each group in the future. I also look at other explanations for higher prices, such as more advertisers, before I blame the model.

**Q4 (MoE). “Your team proposes replacing a 7B dense model with a 47B mixture-of-experts model of similar per-token compute for a latency-sensitive chat product. What do you check?”** First the memory. All 47 billion weights must be present. With one byte each, these are 47 gigabytes instead of 7. The missing 40 gigabytes are not available for the running conversations, so fewer users fit onto a machine. Then the speed for each word. The number of operations is similar, but with few simultaneous requests the machine waits for the memory, and each expert gets only a few words. If the experts lie on several machines, each layer adds a journey over the network. Then the balance: does the most popular expert get much more than the average for *our* texts? At last I compare quality per dollar with our real load, and not on paper. For many requests in large batches, the mixture often wins. For one conversation with a tight limit, I would not be surprised if it loses.

**Q5 (offline comparison). “Model B beats model A by 0.3% in offline log loss on 50,000 test examples. Is that real?”** I calculate the difference for each example and its standard error, by users if a user has several examples. Then I ask for the history of B. Was it the best of 60 variants on this same test set? The best of 60 equally good variants already leads the average one by about 2.3 standard errors, by luck alone. In that case, I test B once on data that nobody has used. If it holds, I multiply the gain with the historical slope to say what we can expect online. And if A and B are networks, I train each three times, to see whether the start of the training makes as much difference as the architecture.

**Q6 (routing). “We pay for a large model on every request. How would you decide which requests need it?”** I take a random sample of requests and let both models answer. A tested judge or people score the answers. Now I have the gain for each request, and I sort it. If a tenth of the requests holds most of the gain, routing pays. If the gain is spread evenly, a smaller model for everybody or a distilled one is the better idea. Then I try simple routers: the kind of request, the length, the average gain of the most similar earlier requests. I turn the score into an expected gain and send a request on if this gain is worth more than the call. I show the curve of quality against cost, between the random line and the perfect choice. In the service, a small random part goes both ways. Otherwise, I would never notice that the router has become worse.

**Q7 (repeated splits). “We split the data 30 times at random, and a paired t-test over the 30 differences says that A is better with p = 0.001. Do you believe it? And why does more splitting not help?”** *(The corrected test is listed as an implementation task by PracHub without a company, 2026.)* No. The splits share most of their rows, so the 30 differences are not independent. In the simulation of this chapter, this test found a winner between two equally good methods in 48 percent of the cases. I replace $1/J$ in the variance by $1/J+n_{\text{test}}/n_{\text{train}}$. With a test share of 20 percent, the second term is 0.25, and it stays however often I split. The reason is that repeated splitting removes the luck of the split, but not the luck of the 200 rows. For more certainty, I need more data. The correction is a rule of thumb. On our simulated data it kept the false alarms at 4 percent.

**Q8 (fraud in 50 ms). “Design a system that approves, flags or blocks each payment within 50 milliseconds, at more than 10,000 per second.”** *(Reported: NVIDIA, PracHub, 2026.)* The worked round above has the details. The points that I would not leave out: the three-way decision comes from costs and needs calibrated probabilities. Trees decide during the payment, and sequence and graph models work in the background and supply columns. The time is spent on fetching features and not on the model. Labels come late. And for each missing part there is a prepared answer, down to the rules alone.

**Q9 (assistant). “Decide for each spoken request whether the device or a large language model should handle it.”** *(Reported: Apple, PracHub, 2026.)* I begin with the unequal costs of the two errors and with the third option, to ask back. The router must run on the device, because it decides what leaves the device. Labels come from a sample that both systems answered. For ambiguous and double requests, I describe the split and the memory of the previous turn. I compare with trivial rules, and I assign users and not requests in the online test.

**Q10 (ranking model). “For the home page of a food delivery service: which ranking model would you choose, and what should it predict?”** *(Part of a design question reported for Uber, PracHub, 2025, in our wording.)* First I remove what cannot be ordered: closed restaurants and those that do not deliver to this address. Then trees on columns such as past orders of the same kitchen, distance, expected time and fees. This is a strong start, because these columns mean something, and distance has thresholds. The target is an order, with a click as a help task, since orders are rare. A deep model comes when the history of the user and the texts of the dishes carry more than the columns. The value of a place is then the probability of an order times its value, minus a penalty for long waiting. Therefore the probabilities must be calibrated. New restaurants get some places through exploration, and I store the probability of it.

**Q11 (a paradox). “Our model has become better in each user group, and yet its total accuracy has fallen. How is this possible?”** The groups have changed their shares. In the store of this chapter, the total falls from 88.2 to 85.4 percent when the share of new users doubles, although no model has changed at all. Even a small improvement in each group cannot make up for this. So I always show the groups. To compare two periods fairly, I weight both with the same shares.

**Q12 (dimension). “Our two-tower model has vectors with 32 numbers. Would 256 be better? How would you find out without rebuilding everything?”** More numbers allow finer differences, and they give the right products a safer lead over the wrong ones. They cost eight times the memory, and the search becomes slower. With 500 million products and 4 bytes per number, 32 numbers need 64 gigabytes and 256 need 512. I train both sizes on the same data and measure the recall on a small part of the catalogue with an *exact* search, so that errors of the index do not play a role. Then I look at whether the recall is still rising from 64 to 128. If the missed products are missed because their text is not used, or because the training compares only with easy wrong products, then no dimension will help. I would look at 50 misses by eye before I train anything.

## Exercises

**Exercise 74.1.** Five models have (quality, cost) of (0.80, 1), (0.82, 3), (0.81, 4), (0.85, 6), (0.84, 8). Which are on the Pareto frontier?

*Solution.* Go through the models from cheap to expensive and remember the best quality so far. A model is on the frontier only if it beats this value. (0.80, 1) starts. (0.82, 3) is better, so it stays. (0.81, 4) costs more than the previous one and is worse, so it is dominated. (0.85, 6) is better than all before. (0.84, 8) is dominated by it. The frontier is (0.80, 1), (0.82, 3) and (0.85, 6). Sorting first makes this quick for thousands of models.

**Exercise 74.2.** An ensemble averages five models with error variance 1 and pairwise error correlation 0.6. What is the ensemble's error variance?

*Solution.* $\sigma^2(\rho+(1-\rho)/k)=0.6+0.4/5=0.68$. The common part of 0.6 cannot be averaged away. Only the individual part of 0.4 is divided by five. With ten models, 0.64 remains, so doubling the cost would bring almost nothing.

**Exercise 74.3.** A delivery-time model must support a promise met 95% of the time. What loss should it be trained with, and what does squared error give instead?

*Solution.* The pinball loss with $\tau=0.95$. Its best prediction is the value that is not exceeded with a probability of 95 percent, for each kind of order. The squared error leads to the mean. If the times are distributed symmetrically, the mean is kept in only half of the cases. If a few times are very long, it is kept a little more often, 70 percent in our program, but far less than 95.

**Exercise 74.4.** A compute budget of $10^{23}$ FLOPs is available for pretraining a language model. Using $C=6ND$ and 20 tokens per parameter, what model size and data size are compute-optimal?

*Solution.* Insert $D=20N$ into $C=6ND$. This gives $120N^2=10^{23}$, so $N=\sqrt{10^{23}/120}\approx2.9\times10^{10}$, or 29 billion parameters. The data are $D=20N\approx5.8\times10^{11}$ tokens. Check: $6\cdot2.9\times10^{10}\cdot5.8\times10^{11}\approx10^{23}$.

**Exercise 74.5.** Retrieval returns 1,000 candidates; a cross-encoder needs 4 ms for a single candidate, or 12 ms for a batch of 64, on one accelerator. How long does re-ranking all 1,000 take, and how many candidates fit a 30 ms budget?

*Solution.* We need $\lceil1000/64\rceil=16$ batches, and they take $16\cdot12=192$ milliseconds. This is too slow. In 30 milliseconds, only two complete batches fit, so 128 candidates in 24 milliseconds. A cheaper ranker must first choose the best 128, or eight accelerators must share the work, which gives two batches each. One candidate at a time, all 1,000 would take 4 seconds. This shows what batches are worth.

**Exercise 74.6.** Two models' per-example losses have standard deviations 0.4 and correlation 0.95 on a test set of 10,000 independent examples. What is the standard error of the difference in mean loss, paired and unpaired?

*Solution.* Paired: the variance of one difference is $0.16+0.16-2\cdot0.95\cdot0.16=0.016$, so the standard error is $\sqrt{0.016/10^4}\approx0.00126$. Unpaired: $\sqrt{0.32/10^4}\approx0.00566$. The ratio is 4.5, the same as $1/\sqrt{1-0.95}$. Without pairing, you would need 20 times as many examples for the same precision.

**Exercise 74.7.** Twenty hyperparameter settings of equal true quality are compared on a validation set with standard error 0.002. What validation advantage does the winner show on average?

*Solution.* It is $\sigma m_{20}$, and $m_{20}\approx1.87$. So the winner seems to be better by 0.0037, and all of this is luck. The simple limit $\sigma\sqrt{2\ln20}=0.0049$ is a little too large, as it should be.

### More practice, from easy to hard

The questions, numbers and solutions below are ours, except where a source is named.

**Exercise 74.8 (easy).** Model A costs 0.00001 dollars per prediction and model B 0.0001. There are 10 billion predictions per month. B brings 5 million dollars more profit per month. Which one do you choose? What if B brings only 100,000 more?

*Solution.* A costs $10^{10}\cdot0.00001=100{,}000$ dollars per month and B costs one million. The difference is 900,000. In the first case, B wins clearly, with a net gain of 4.1 million. In the second, it loses 800,000 per month. The tiny price per prediction becomes visible only after multiplication with the number of requests.

**Exercise 74.9 (easy).** Model A has AUC 0.91 and 5 ms, B has 0.93 and 10 ms, C has 0.929 and 30 ms. Which model is never a good choice? Which one do you take if the limit is 8 ms?

*Solution.* C is slower and less accurate than B, so B dominates it. A and B are on the frontier. With a limit of 8 milliseconds, only A remains. That B is better plays no role then.

**Exercise 74.10 (easy).** A linear model scores 0.83 and a large one 0.84. A colleague says: “The large one is one percent better.” What do you ask?

*Solution.* What the score is, how large its error is, and at which cost the gain comes. The absolute gain is 0.01. Relative to 0.83 it is 1.2 percent. If the score is an accuracy, the errors fall from 17 to 16 percent, so by one seventeenth. All three descriptions are true and sound different.

**Exercise 74.11 (easy).** Your logistic regression reaches an AUC of 0.99 on the first try. What do you check? *(Listed by PracHub as a follow-up question without a company, 2026, in our wording.)*

*Solution.* I look for a column that contains the answer or was created after it. First I train with each column alone, because one of them often reaches 0.99 by itself. Then I ask for each strong column *when* its value was written. Next I look for the same person or the same event in training and test. Then I repeat the test on a later period. If the 0.99 survives all of this, the task is easy, and I need no complicated model.

**Exercise 74.12 (easy).** You trained with all buyers and 5 percent of the non-buyers. The model says 0.40. What is the probability in the real traffic?

*Solution.* With $w=0.05$ and $q=0.4$, it is $0.05\cdot0.4/(0.6+0.05\cdot0.4)=0.02/0.62=0.032$. So 3 percent, not 40. The order of the products is the same with both numbers.

**Exercise 74.13 (easy).** Do trees need standardized columns? Does a logistic regression with a penalty on the weights?

*Solution.* Trees do not. A question compares a value with a threshold, and a change of the scale moves the threshold along. The logistic regression with a penalty does. If a length is given in metres and not in millimetres, its weight must be 1,000 times larger for the same effect, and the penalty then punishes it a million times harder (for the square). So the result would depend on the unit.

**Exercise 74.14 (easy).** A page needs 30 calls at the same time, and each is slow with probability 1 percent. How many pages are slow? How rarely may a call be slow, so that at most 5 percent of the pages are?

*Solution.* $1-0.99^{30}=26$ percent. For 5 percent, we need $(1-x)^{30}\ge0.95$, so $x\le1-0.95^{1/30}=0.0017$. Each call must be quick in 99.83 percent of the cases.

**Exercise 74.15 (easy).** The similarities between two query words and three document words are 0.2, 0.7, 0.4 and 0.6, 0.1, 0.5. Calculate the score of late interaction.

*Solution.* The first word finds 0.7 at best and the second 0.6. The sum is 1.3. The other values play no role.

**Exercise 74.16 (medium).** A user bought in 3 of 12 visits. Over all users, the purchase rate is 0.05. You decide that the common rate counts as much as 60 visits. What is your estimate? What would it be after 600 visits with 150 purchases?

*Solution.* The weight of the own data is $12/(12+60)=1/6$. The estimate is $0.25/6+0.05\cdot5/6=0.083$. After 600 visits, the weight is $600/660=0.91$, and the estimate is $0.91\cdot0.25+0.09\cdot0.05=0.232$. The more we know about the user, the less the others count.

**Exercise 74.17 (medium).** On 5,000 examples, only model A is right in 90 cases and only model B in 60. All other examples are treated equally. Is A better? What is the difference in accuracy?

*Solution.* $z=(90-60)/\sqrt{150}=2.45$. This is above 1.96, so chance is an unlikely explanation. The difference in accuracy is only $30/5000=0.6$ points. So it is probably real and small. Whether it is worth anything is a different question.

**Exercise 74.18 (medium).** You want to detect a gain of 0.002 in the log loss. The differences per example have the standard deviation 0.08. How many independent examples do you need? What changes if each user has 5 examples and the differences of one user have the correlation 0.3?

*Solution.* $7.85\cdot0.08^2/0.002^2=12{,}560$ examples. With groups, the variance grows by the factor $1+(m-1)r=1+4\cdot0.3=2.2$. So we need 27,632 examples, or about 5,530 users.

**Exercise 74.19 (medium).** You divide 500 rows 20 times into 400 for training and 100 for testing. The mean difference is 0.010 and the standard deviation of the 20 differences is 0.020. Calculate the simple and the corrected test statistic.

*Solution.* Simple: $0.010/(0.020/\sqrt{20})=2.24$. Corrected: the bracket is $1/20+100/400=0.30$, so the error is $0.020\cdot\sqrt{0.30}=0.011$, and $t=0.91$. The simple test calls this significant (the limit for 19 degrees of freedom is 2.09), and the corrected one does not.

**Exercise 74.20 (medium).** A search over 100 settings gives a winner that lies 0.030 above the average of all settings. The true qualities scatter with 0.008, and the noise of each measurement with 0.006. What lead do you expect on fresh data?

*Solution.* The real share is $0.008^2/(0.008^2+0.006^2)=0.64$. So we expect $0.64\cdot0.030=0.019$. More than a third of the lead was luck. How would you know the 0.006? Train the same setting several times and measure the spread of its scores.

**Exercise 74.21 (medium).** Prove that two uncorrelated models with equal error variance are best averaged with equal weights. What are the best weights if the variances are 1 and 4?

*Solution.* With the weights $a$ and $1-a$, the variance is $a^2\sigma_1^2+(1-a)^2\sigma_2^2$. The derivative $2a\sigma_1^2-2(1-a)\sigma_2^2$ is zero for $a=\sigma_2^2/(\sigma_1^2+\sigma_2^2)$. The second derivative is positive, so this is the minimum. For equal variances, $a=1/2$. For 1 and 4, $a=0.8$, and the result has the variance $0.64\cdot1+0.04\cdot4=0.8$. So even the bad model helps a little. The plain average would have $(1+4)/4=1.25$, worse than the good model alone.

**Exercise 74.22 (medium).** Show the best constant prediction for the pinball loss with $\tau=0.75$ on the values 1, 2, 3, 10 by trying 2, 3 and 10.

*Solution.* A value above the prediction costs 0.75 per unit and one below it costs 0.25. For 2: $0.25\cdot1+0+0.75\cdot1+0.75\cdot8=7.0$. For 3: $0.25\cdot2+0.25\cdot1+0+0.75\cdot7=6.0$. For 10: $0.25\cdot(9+8+7)=6.0$. All predictions between 3 and 10 are equally good, because exactly three of four values lie at or below them. The size of the largest value does not move the lower end of this range. The mean of 4 would change if we replaced 10 by 100, and the prediction 3 would still be among the best.

**Exercise 74.23 (medium).** A model of 13 billion weights with 2 bytes each runs on a card with 2,000 gigabytes per second. What is the shortest time per word for one conversation? What do 8-bit weights change?

*Solution.* 26 gigabytes must be read, so 13 milliseconds, or at most 77 words per second. With one byte per weight, it is 6.5 milliseconds and 154 words. Faster arithmetic would change nothing, because the memory sets the limit.

**Exercise 74.24 (medium).** A cascade uses a small model for 1 cent and a large one for 12. It sends 35 percent on. What does a request cost? A router that must decide before any answer sends 45 percent to the large model for the same quality. Which is cheaper? Which is faster?

*Solution.* The cascade costs $1+0.35\cdot12=5.2$ cents. The router costs $0.55\cdot1+0.45\cdot12=5.95$. So the cascade is cheaper, although it always pays for the small model. In the difficult cases, however, it is slower, because these requests wait for both models. If the time limit is tight, the router may still be the right choice.

**Exercise 74.25 (medium).** Checking a case costs 4 euros, a wrong automatic decision 80. From which probability may the model decide alone? What changes if the employees are wrong in 5 percent of the cases?

*Solution.* Above $1-4/80=0.95$. With imperfect employees, a check costs $4+0.05\cdot80=8$ euros in total. Then the limit is $1-8/80=0.90$, so the model decides alone more often. Whoever forgets the errors of the people sends them too many cases.

**Exercise 74.26 (medium).** A dot product with vectors of dimension 1 should give two users and three products the scores 2, 4, 6 and 3, 6, 9. Is this possible? And the scores 2, 4, 6 and 3, 6, 10?

*Solution.* The first table is possible. The second row is 1.5 times the first, so the table has rank 1: users 1 and 1.5, products 2, 4 and 6. The second is not possible exactly, because $10\ne1.5\cdot6$, so the rank is 2. But the *order* of the products is the same for both users in both tables. For the ranking, dimension 1 suffices here. It would fail as soon as the two users disagreed about the order while both had a positive number.

**Exercise 74.27 (hard).** Write a function that calculates, for given gains and router scores, the area between the curve of the router and the random line, divided by the same area for the perfect router. What are its values for the perfect and for the random router? What is a trap?

*Solution.* Sort the gains by the score, add them up, and subtract the straight line from zero to the total.

```python
import numpy as np
def recovered(gain, score, seed=0):
    """1 for a perfect router, about 0 for a random one."""
    mixed = np.random.default_rng(seed).permutation(len(gain)); gain, score = gain[mixed], score[mixed]   # breaks ties fairly
    line = gain.sum() * np.arange(1, len(gain) + 1) / len(gain)
    area = lambda s: np.mean(np.cumsum(gain[np.argsort(-s, kind="stable")]) - line)
    return area(score) / area(gain)
test_rng = np.random.default_rng(7425); m = 100_000
gain = np.where(test_rng.random(m) < .2, test_rng.exponential(.25, m), test_rng.exponential(.01, m))
for name, s in (("perfect", gain), ("noise 0.10", gain + test_rng.normal(0, .1, m)), ("noise 0.30", gain + test_rng.normal(0, .3, m)),
                ("the same score for all", np.zeros(m)), ("reversed", -gain)):
    print(f"{name:24s} {recovered(gain, s):+.2f}")
```

The perfect router gives 1, a random one about 0, and a router that prefers the wrong requests gives a negative value. The first trap is ties: if many requests have the same score, the order between them is accidental, so mix the rows before sorting. The second is the test on the same data on which the router was trained. The third is that the area counts all shares equally, although your price picks out a single point of the curve. Show the area to compare routers in general, and the net value at your price for the decision.

**Exercise 74.28 (hard).** The offline gains of 200 launches have a variance of $4\cdot10^{-6}$, and you know that each has a standard error of 0.001. The fitted slope between offline and online is 0.30. What is the slope between *true* offline effects and online effects? Which one do you use for the next launch with a measured gain of 0.004? And if you double the test set for all future launches?

*Solution.* The variance of the noise is $10^{-6}$, so the true effects have $3\cdot10^{-6}$, and the attenuation is $3/4$. The transfer of true effects is $0.30/0.75=0.40$. For the next launch, measured as before, take the fitted slope: $0.30\cdot0.004=0.0012$. With twice the test set, the noise variance halves to $0.5\cdot10^{-6}$, the attenuation becomes $3/3.5=0.857$, and the right slope is $0.40\cdot0.857=0.343$. So the historical slope must be adapted when the precision of the measurement changes.

**Exercise 74.29 (hard).** Three models A, B, C have the qualities 0.70, 0.78, 0.80 and the costs 1, 2, 10. You maximize quality minus $\lambda$ times cost. For which $\lambda$ is each one the best? Find a fourth model that is on the Pareto frontier but is never the best for any $\lambda$.

*Solution.* From A to B, the quality rises by 0.08 per unit of cost, from B to C by $0.02/8=0.0025$. So C is best for $\lambda$ below 0.0025, B between 0.0025 and 0.08, and A above 0.08. A fourth model must lie below the line from B to C, for example with quality 0.785 and cost 6. The line has $0.78+0.0025\cdot4=0.79$ there. No model beats it in both numbers: B is worse and C is more expensive. But a mixture of half B and half C costs 6 and has 0.79. So the hidden assumption behind a single exchange rate is that only the corners of the frontier count.

**Exercise 74.30 (hard).** Two tasks share a single weight $w$. Their losses are $(w-1)^2$ and $4(w+1)^2$. Where does the sum of the losses have its minimum? Which weights for the two losses give both tasks the same loss value, measured without the factor 4? What does the method with the learned uncertainty do?

*Solution.* The derivative $2(w-1)+8(w+1)=0$ gives $w=-0.6$. The first task has the loss 2.56 and the second one only $4\cdot0.16=0.64$. The task with the larger scale has won. The two distances are equal at $w=0$, and this needs equal weights for $(w-1)^2$ and $(w+1)^2$, so the second loss gets the weight $1/4$. With the learned uncertainty, each loss is divided by twice its own value, so the method minimizes $\frac12\ln L_1+\frac12\ln L_2$, apart from a constant. This is $\ln\vert w-1\vert+\ln\vert w+1\vert+\ln2$. The factor 4 has disappeared into a constant, so the units no longer matter. But this function has *no* minimum between the tasks. It falls without limit towards $w=1$ and $w=-1$, where one of the losses becomes zero. In a contradictory case with exactly solvable tasks, the method would give up one task completely. In practice, a floor for $\sigma_k$ prevents this.

**Exercise 74.31 (hard).** Prove that a router score $s$ and any strictly increasing function of it lead to the same quality–cost curve. When does the threshold rule $s>t$ fail to be optimal?

*Solution.* The curve is made by sending the share $f$ of requests with the highest scores to the large model. An increasing function keeps the order, so the same requests are chosen for each $f$. The threshold rule is optimal if $\mathbb E[g\mid s]$ rises with $s$. If it does not, some requests with a high score gain less than others with a lower one. An example is a score that measures the difficulty. Easy questions gain nothing, medium ones gain much, and the hardest are answered wrongly by both models, so they gain nothing either. The best rule then sends the middle. Estimate $\mathbb E[g\mid s]$ in groups, as in the program, and choose the groups above the cost.

**Exercise 74.32 (hard).** Design in ten minutes: a hospital wants a model that sorts X-ray images by urgency. There are 8,000 labelled images from two devices. The result must be there within a minute. Which model do you propose, with which rivals, and what would stop the launch?

*Solution.* A minute is much time, so the serving speed is not the limit. The data are. I take an image encoder that was pretrained on medical images and train the last layer, then compare it with careful fine-tuning. The rivals are the present order by arrival and a simple small network. The model *sorts*, and a doctor sees every image, so a missed case waits longer but is not lost. The goal is therefore the waiting time of the urgent patients, and not the accuracy. I separate the test by patients, because one person has several images, and I look at each device alone: a model can recognize the device and its typical patients. With 400 urgent cases in the test, a sensitivity of 90 percent has a standard error of 1.5 points. I stop the launch if one device or one group of patients is clearly worse, if the calibration on the newest weeks is off, or if the shadow operation shows images that the model cannot read and nobody notices. Images without a result go to the front of the queue, never to the end.

### Check the small calculations of this chapter

The next program repeats the calculations that we did by hand. If a number in the text were wrong, one of the tests would fail.

```python
# The small hand calculations of this chapter.
import math
import numpy as np
from scipy import integrate, stats
near = lambda x, y, tol=6e-3: np.allclose(x, y, atol=tol, rtol=0); ln, sqrt, Phi = math.log, math.sqrt, stats.norm.cdf
# The store: money, servers, mixing, odds.
per_year, margin = 3e10, .02; rate = per_year / 31_536_000
assert near([1 - .99 ** 20, rate / 1e3, 3 * rate / 1e3, 8 / .02 / 1e3, 3 * rate / 280], [.18, .951, 2.854, .4, 10.2], .01)
net = lambda gain, cost: (gain * margin * per_year - (cost - 2) * per_year / 1e6) / 1e6; assert near([net(.009, 9), net(.010, 12), net(.012, 40), net(.004, 3.5)], [5.19, 5.70, 6.06, 2.355]) and near([.01 / .5, .01 / .2], [.02, .05], 1e-9) and near([(.7 + .8) / 2, (1 + 5) / 2, math.exp(.7), .05 / .55], [.75, 3, 2.01, .091])
# Comparisons: five questions, users, right and wrong, two groups, sizes, splits, luck, attenuation.
A, B = np.array([.10, .90, .30, 1.50, .20]), np.array([.08, .85, .31, 1.42, .19]); D = A - B; se = lambda v: v.std(ddof=1) / sqrt(5)
assert near([D.mean(), D.std(ddof=1), se(D), A.std(ddof=1), B.std(ddof=1), math.hypot(se(A), se(B))], [.03, .0354, .0158, .59, .56, .364]) and near(math.hypot(se(A), se(B)) / se(D), 23, .5) and near([sqrt(1 - .98), 1 / (1 - .98)], [.1414, 50])
assert near([sqrt((.0707 ** 2 + .05 ** 2) / 2e4), sqrt(.0707 ** 2 / 2e4 + .05 ** 2 / 2e3)], [.00061, .00122], 1e-5) and near([40 / sqrt(400), 40 / sqrt(1600)], [2, 1])
s0 = sqrt(.875 * .125 * 2 / 100); half = 1.96 * sqrt(.09 / 100 + .85 * .15 / 100); assert near([s0, .05 / s0, 2 * Phi(-.05 / s0), .05 - half, .05 + half], [.047, 1.07, .285, -.041, .141])
group = (1.96 * sqrt(2 * .875 * .125) + .8416 * sqrt(.85 * .15 + .9 * .1)) ** 2 / .05 ** 2; assert math.ceil(group) == 686 and near([7.85 * .0707 ** 2 / .0038 ** 2, 7.85 * .0707 ** 2 / .001 ** 2], [2717, 39239], 2)
assert near([1 / 30 + 40 / 160, sqrt((1 / 30 + .25) * 30)], [.283, 2.92]) and near([1 / sqrt(math.pi), .8416 + 1.96], [.564, 2.80])
top = lambda k: integrate.quad(lambda x: x * k * Phi(x) ** (k - 1) * stats.norm.pdf(x), -10, 10)[0]; assert near([top(2), top(10), top(100), top(1000), top(20), top(60)], [.564, 1.54, 2.51, 3.24, 1.87, 2.32]) and near(top(81) * .01 ** 2 / sqrt(.01 ** 2 + .004 ** 2), .0227, 4e-4)
spread = sqrt((.25 * 1e-4 * .5 + 4e-6)) / (.01 * sqrt(2)); assert near([spread / 20, spread / sqrt(40)], [.0144, .045], 1e-3)
# Families, traffic, vectors, cascades, graphs.
v = np.array([2., 4, 12]); p = np.full(3, 6.); r = v - p; p += .5 * np.array([-3, -3, 6]); assert near(r, [-4, -2, 6]) and near(p, [4.5, 4.5, 9]) and near(v - p, [-2.5, -.5, 3])
assert near([(900 * .9 + 20 * .01 + 72) / 1000, (800 * .9 + 120 * .72 + 80 * .6) / 1000, stats.poisson.sf(120, 100)], [.8822, .8544, .0227], 1e-4) and near([-ln(.665), 1 - math.cos(2 * math.pi / 300), 1.1e6 * 64 / 1e6], [.41, .0002, 70.4])
soft = lambda z, T=1.: np.exp(np.array(z) / T) / np.exp(np.array(z) / T).sum(); assert near(soft([2, 1, 0])[0], .665, 6e-4) and near(soft([4, 2, 0]), [.867, .117, .016], 6e-4) and near(soft([4, 2, 0], 2), [.665, .245, .090], 6e-4)
assert near([5e8 * .2e-3 / 3600, 2 + 10 + 20, 100 * 128 * 2, 5e8 * 25600 / 1e12, 5e8 * 256 / 1e9], [27.8, 32, 25600, 12.8, 128], .03) and 50 ** 3 == 125_000 and 1000 / 5e8 == 2e-6 and near((95 / 100) * (90 / 95), .9)
# Regions, tasks, order, quantiles, calibration.
assert near([25 / 125, 900 / 1000, .9 * 2 + .1 * 10, .2 * 2 + .8 * 10], [.2, .9, 2.8, 8.4]) and near(np.array([1, 0]) + .2 * np.array([-3, 1]), [.4, .2]) and near([.1 + .5 * .04, .04 + .5 * .1, ln(2), 1 / (1 + math.exp(3)), 1 - 1 / math.log2(3), 1 / math.log2(10) - 1 / math.log2(11)], [.12, .09, .693, .047, .369, .012], 6e-4)
assert near([.02 * 3, .01 * 5, sqrt(.02) * 3, sqrt(.01) * 5], [.06, .05, .42, .5]); from sklearn.isotonic import IsotonicRegression as Iso; assert near(Iso().fit_transform(range(5), [0, 1, 0, 1, 1]), [0, .5, .5, 1, 1])
# Machines, ensembles, routing, long horizons, adapting, budgets.
assert near([7e9 / 1e12 * 1e3, 14e9 / 5e14 * 1e3, 7 / .028, 64 / .02 / 1e3, 64 / 200, .6 + .4 / 5, .6 + .4 / 10], [7, .028, 250, 3.2, .32, .68, .64]) and near([.0423 / .0581, .7581 - .05], [.73, .7081])
assert near([1 + .5 * .9 / .1, .8 / .1, 8 * 8192, 14 + 100 * .05, .5 / .004, 1e6 / 86400, .5 ** .5], [5.5, 8, 65536, 19, 125, 11.57, .707]) and near([sqrt(.9 * .1 / 2000), sqrt(.25 / 1e2) ** 2 / (2 * .25), 1 - 2 / 50, 5000 * 2 / 60, 24 + .5 + 24, 24 + 72 + 24, 8.76], [.0067, .005, .96, 166.7, 48.5, 120, .001 * 8760], .04)
assert 81 + 27 * 2 + 9 * 6 + 3 * 18 == 243 and max(9, 16) + 12 + 3 * 6 == 46 and 12 + 16 + 27 == 55 and 12 + 16 + 9 == 37
# Worked designs.
assert near([1e5 / 175, 3 / 80, 7 / 30, 1e4 * .035, sqrt(.16 / 300), .5 / 5, 1 - .5 / 2], [571.4, .0375, .2333, 350, .023, .1, .75], .03) and near([.25 * .02 * .02 * per_year / 1e6, 5e8 * 128 / 1e9, 5e8 * 1024 / 1e9], [3, 64, 512])
# Exercises.
assert near([sqrt(.016 / 1e4), sqrt(.32 / 1e4), .002 * top(20), .002 * sqrt(2 * ln(20))], [.00126, .00566, .0037, .0049], 6e-5) and near([sqrt(1e23 / 120) / 1e10, 20 * sqrt(1e23 / 120) / 1e11], [2.89, 5.77], .01) and near([.02 / .62, 1 - .99 ** 30, 1 - .95 ** (1 / 30)], [.032, .26, .0017], 6e-4 * 2)
assert near([.25 / 6 + .25 / 6, 600 / 660 * .25 + 60 / 660 * .05, 30 / sqrt(150), .010 / (.020 / sqrt(20)), .010 / (.020 * sqrt(.3)), stats.t.ppf(.975, 19)], [.083, .232, 2.449, 2.236, .913, 2.093]) and near([7.85 * 6400 / 4, 7.85 * 6400 / 4 * 2.2, 27632 / 5], [12560, 27632, 5526], 1)
pin = lambda q: sum(max(.75 * (y - q), -.25 * (y - q)) for y in (1, 2, 3, 10)); assert near([pin(2), pin(3), pin(10), 1 + .35 * 12, .55 + .45 * 12, .64 + .16, .3 / .75, .4 * 3 / 3.5, .02 / 8, sqrt(.09 / 400)], [7, 6, 6, 5.2, 5.95, .8, .4, .343, .0025, .015])
w = -.6; assert near([(w - 1) ** 2, 4 * (w + 1) ** 2, 2 * (w - 1) + 8 * (w + 1), 1000 / 13, 1000 / 6.5], [2.56, .64, 0, 76.9, 153.8], .06)
print("all small calculations confirmed")
```

## Fundamentals and follow-up

### Model cost under constraints

**Fundamentals.** A linear model scores 0.83 and a larger model scores 0.84. Their evaluation uses the same fixed metric. What is the absolute score gain?

**Follow-up.** A larger model satisfies the average latency budget but violates the 99th-percentile budget. Propose a selective routing design and an experiment.

### Worked solutions

**Fundamentals.** The larger model gains 0.01 score units. This number alone decides nothing. First ask whether it is larger than its error, calculated from the differences on the same examples. Then ask what 0.01 is worth in the product, and whether the larger model stays within the limits for time and cost.

**Follow-up.** The small model answers every request. If its answer is doubtful, the request goes to the large model, but only if enough time is left and a place is free. Otherwise the answer of the small model is used. The average budget was met before, so the problem lies in the slow one percent. Therefore the number of requests waiting for the large model must be limited, and not only their average share.

For the experiment, choose the threshold on one set of requests and measure on another. Replay the requests with their real times, including the bursts, because a long quiet hour hides the waiting lines. Compare with three simple rivals: the small model for all, the large one for all, and a random choice with the same share. Report quality, p99, the share that was sent on, and the quality for each group of users. The design fails if the p99 is still too high in the bursts, or if the gain over the random choice is not larger than its error.

## Further reading

Léo Grinsztajn, Edouard Oyallon and Gaël Varoquaux, "Why do tree-based models still outperform deep learning on typical tabular data?" (NeurIPS 2022 Datasets and Benchmarks). Maxim Naumov et al., "Deep learning recommendation model for personalization and recommendation systems" (2019), introduces DLRM. Jiaqi Ma et al., "Modeling task relationships in multi-task learning with multi-gate mixture-of-experts" (KDD 2018), and Hongyan Tang et al., "Progressive layered extraction" (RecSys 2020), address negative transfer. Omar Khattab and Matei Zaharia, "ColBERT" (SIGIR 2020), introduces late interaction. Geoffrey Hinton, Oriol Vinyals and Jeff Dean, "Distilling the knowledge in a neural network" (2015). Jordan Hoffmann et al., "Training compute-optimal large language models" (2022). Alex Kendall, Yarin Gal and Roberto Cipolla, "Multi-task learning using uncertainty to weigh losses" (CVPR 2018). Patrick Lewis et al., "Retrieval-augmented generation for knowledge-intensive NLP tasks" (NeurIPS 2020). Chapters 9, 11, 20, 45 and 54 develop the models, metrics and compression methods compared here. For the theory added in this edition: Elizabeth DeLong, David DeLong and Daniel Clarke-Pearson (Biometrics, 1988) on paired AUC comparison; Lingjiao Chen, Matei Zaharia and James Zou, "FrugalGPT" ([arXiv:2305.05176](https://arxiv.org/abs/2305.05176)); and Isaac Ong et al., "RouteLLM" ([arXiv:2406.18665](https://arxiv.org/abs/2406.18665)), the last two read at the level of their abstracts; the asymptotic excess-loss result is standard large-sample theory (Chapter 4).

**Primary course material (Appendix E).** [D01: Machine Learning Systems, Volume I: Introduction to Machine Learning Systems](source:D01); [D04: CMU 10-414/714 Deep Learning Systems: Algorithms and Implementation, Fall 2026 slides](source:D04); [D05: MIT 6.5940 TinyML and Efficient Deep Learning Computing, Fall 2024 slides](source:D05).

*Added in December 2026.* What was read for this revision, and how far:

Read as abstracts, and compared with the sentences of this chapter: on tables, Grinsztajn et al., [Why do tree-based models still outperform deep learning on tabular data?](https://arxiv.org/abs/2207.08815) (2022); McElfresh et al., [When do neural nets outperform boosted trees on tabular data?](https://arxiv.org/abs/2305.02997) (2023); Hollmann et al., [TabPFN](https://arxiv.org/abs/2207.01848) (2022); Erickson et al., [TabArena](https://arxiv.org/abs/2506.16791) (2025); Grinsztajn et al., [TabPFN-2.5](https://arxiv.org/abs/2511.08667) (2025); Qu et al., [TabICLv2](https://arxiv.org/abs/2602.11139) (2026); Tanna et al., [Pocket foundation models: distilling TFMs into CPU-ready gradient-boosted trees](https://arxiv.org/abs/2605.18654) (2026).

On routing, also as abstracts: Dekoninck et al., [A unified approach to routing and cascading for LLMs](https://arxiv.org/abs/2410.10347) (2024); Li et al., [LLMRouterBench](https://arxiv.org/abs/2601.07206) (2026); Lu et al., [The routing plateau](https://arxiv.org/abs/2606.07587) (2026); FrugalGPT and RouteLLM, both in the list above. A further starting point is Li, [Rethinking predictive modeling for LLM routing: when simple kNN beats complex learned routers](https://arxiv.org/abs/2505.12601) (2025).

On recommendation and several tasks, also as abstracts: [SASRec](https://arxiv.org/abs/1808.09781) (2018); [BERT4Rec](https://arxiv.org/abs/1904.06690) (2019); Zhai et al., [Actions speak louder than words](https://arxiv.org/abs/2402.17152) (2024), which introduces HSTU; Rajput et al., [Recommender systems with generative retrieval](https://arxiv.org/abs/2305.05065) (2023); Deng et al., [OneRec](https://arxiv.org/abs/2502.18965) (2025); Ma et al., [Entire space multi-task model](https://arxiv.org/abs/1804.07931) (2018); Chen et al., [GradNorm](https://arxiv.org/abs/1711.02257) (2018); [DeepFM](https://arxiv.org/abs/1703.04247) (2017); [DCN V2](https://arxiv.org/abs/2008.13535) (2020); ColBERT, DLRM, MMoE, PLE and Kendall et al., all in the list above.

On evaluation, data and scaling, also as abstracts: Recht et al., [Do ImageNet classifiers generalize to ImageNet?](https://arxiv.org/abs/1902.10811) (2019); Li et al., [Hyperband](https://arxiv.org/abs/1603.06560) (2016); Viering and Loog, [The shape of learning curves: a review](https://arxiv.org/abs/2103.10948) (2021); Sardana et al., [Beyond Chinchilla-optimal](https://arxiv.org/abs/2401.00448) (2023); Kumar et al., [Fine-tuning can distort pretrained features and underperform out-of-distribution](https://arxiv.org/abs/2202.10054) (2022); Liu et al., [Lost in the middle](https://arxiv.org/abs/2307.03172) (2023); Hoffmann et al. and Hinton et al., both in the list above.

Named as standard references and not read again: Nadeau and Bengio, “Inference for the generalization error” (Machine Learning, 2003), whose formula was compared with the public description of the PracHub task below; McNemar's test; DeLong et al.; and the formulas inside GradNorm, DLRM and the DCN layers, which go beyond the abstracts.

The questions marked as reported come from PracHub: [payments within 50 milliseconds](https://prachub.com/interview-questions/design-real-time-fraud-detection-under-50ms) (NVIDIA), [device or large model](https://prachub.com/interview-questions/design-siri-vs-gpt-query-routing) (Apple), [forests and boosted trees](https://prachub.com/interview-questions/compare-random-forests-and-boosted-trees-bias-variance-speed) (TikTok), [two search models](https://prachub.com/interview-questions/test-two-models-proportions-for-significance) (Meta) and [restaurant recommendation](https://prachub.com/interview-questions/design-a-restaurant-recommendation-system) (Uber). Three more are listed there without a company: [logistic regression as a baseline](https://prachub.com/interview-questions/why-is-logistic-regression-often-used-as-a-baseline-model), [the corrected resampled t-test](https://prachub.com/interview-questions/implement-the-nadeau-bengio-corrected-resampled-t-test-to-compare-two-models) and [the paired bootstrap](https://prachub.com/interview-questions/why-is-a-paired-bootstrap-more-powerful-than-independent-bootstrapping-for-model-comparison). The pages were read through a tool that extracts and summarizes them. Their origin was not verified, and the wording here is ours.

