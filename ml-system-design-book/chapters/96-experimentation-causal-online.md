# Experimentation, causal inference, and online decisions

A shop tests a new ranking of its products. After two weeks the dashboard says: revenue per customer +4 percent, “significant”. Should the shop launch it?

Not yet. Some customers saw the new ranking on their phone and the old one on their computer. The new page is slower, and some visits never reached the log. Somebody looked at the numbers every morning and stopped on the first good day. And both groups bought from the same stock, so what one group bought was missing for the other. Each of these points can produce “+4 percent” without any improvement.

This chapter explains how to ask such a question so that the answer can be trusted. We begin with what an effect is. Then we plan a test, check it, look at it while it runs, and make it more sensitive. After that we treat the hard cases: people who influence each other, effects that take months, models that learn from both groups, language models as products, and situations in which no test is possible.

## Potential outcomes and the assumptions behind an experiment

### What is an effect?

Take four customers. For each there are two numbers: what they would spend with the old ranking and what they would spend with the new one.

| Customer | Old, $`Y(0)`$ | New, $`Y(1)`$ | Effect |
|---|---|---|---|
| 1 | 10 | 12 | +2 |
| 2 | 0 | 5 | +5 |
| 3 | 20 | 18 | −2 |
| 4 | 10 | 10 | 0 |

These are the **potential outcomes**. The average effect is $(2+5-2+0)/4=1.25$. It is called the **average treatment effect** (ATE), where “treatment” means the new version. In reality we never see this table. Each customer gets one version, so in each row one number is missing. This is the basic difficulty of every question about causes.

A coin solves it on average. Give the new version to two customers chosen at random and compare the means. If customers 1 and 2 get it, we see $(12+5)/2-(20+10)/2=-6.5$. This is far from the truth. But there are six ways to choose two of four customers, and the average of the six results is exactly 1.25. The reason is simple: the randomly chosen group is a fair sample of all customers, so its mean is on average the mean of all $Y(1)$. The same holds for the other group and $Y(0)$. So random assignment gives an estimate that is right on average, and with many customers it is also close.

Compare this with “before and after”. Revenue was 100 last month and is 105 now with the new ranking. Without the change it might have been 110, because of a holiday. Only a group that lives through the same days without the change can show this.

It also differs from **prediction**. A model can predict very well who will buy. This does not tell whom a coupon would *change*. The best customer may buy in any case.

### Three things that must hold

**Each unit stays in its group.** If a customer sees both versions, the difference becomes smaller, and we no longer know what we compare.

**Nobody influences the other group.** The result of a customer must depend only on their own version. This fails when customers share a stock, drivers or a budget, or when they talk to each other. In the literature this belongs to the **stable unit treatment value assumption** (SUTVA). The word **interference** names the violation.

**We count what we randomized.** If we assign customers and then count page views, the views of one customer are similar. A thousand views of ten customers are not a thousand independent observations. Take the extreme case: ten customers behave in exactly the same way on each of 14 days. The table has 140 rows, but we know only ten things. The standard error from 140 rows is too small by a factor of $\sqrt{14}=3.7$, and pure noise looks “significant” most of the time.

The simplest repair is to add up the rows of each customer first and then calculate with one number per customer. If a regression needs the single rows, use **clustered standard errors**. They add up the errors of all rows of a customer before squaring them, so that similar rows no longer count as independent. If the rows are similar within customers *and* within sellers, both must be taken into account.

### Which unit?

The unit can be a click, a visit, a customer, a shop, or a city for one hour. A smaller unit gives more observations. A larger one keeps those together who influence each other. For a change of the page, take the customer. If customers use several devices, use the login. For a conversation with an assistant, the smallest sensible unit is the whole conversation, because the first answers influence the later ones. If people *learn* how to use the assistant, take the person.

## The experimentation platform

A large company runs hundreds of tests at the same time. Figure 96.1 shows the parts of the system.

![Figure 96.1. An experimentation platform. Hash-based assignment in layers gives stable, independent randomization for concurrent experiments; exposure logs and outcome events are joined into per-unit metrics; the analysis service runs validity checks before reporting effects with confidence intervals.](../diagrams/sd-experimentation-platform.pdf)

**Assignment.** We could draw a random number for each customer and store it. A **hash** is simpler. It turns a text into a number that looks random but is always the same for the same text. Take the text “customer 8412 + ranking test 17”, calculate the hash, and divide by 1,000. The rest is a number from 0 to 999. Below 500 means old, the others get the new version. No storage is needed, every server comes to the same result, and the same customer always gets the same version. The name of the test must be part of the text. Without it, the same people would be in the “new” group of every test.

**Layers.** Two tests that change the same thing must not meet in one customer. They are put into the same **layer** and share its customers: one gets the numbers 0 to 499, the other 500 to 999. A test of the button colour has probably nothing to do with the ranking. It goes into another layer with its own hash. Then each customer is in both tests, and the groups of one are spread evenly over the groups of the other. In this way all tests can use all customers (Tang et al., 2010).

If we expect that two changes influence each other, we can test all four combinations. This is a **factorial design**. Suppose that revenue is 10.0 without both, 10.4 with the ranking alone, 10.3 with the page alone, and 10.3 with both. Together we would expect $10.0+0.4+0.3=10.7$. The **interaction** is $10.3-10.7=-0.4$: the two changes disturb each other.

**Exposure.** The assignment says what a customer *should* get. The **exposure log** says when a customer really met the changed place. Store the customer, the test, the group, the time and the version of the software.

**Measures and analysis.** The events, such as purchases, are joined with the groups. Late events must be waited for. The definition of each measure has a version. If somebody changes the query in the middle of the test, all days must be calculated again for both groups.

## Metrics

### Three kinds

The **primary metric** decides. It is written down before the start. **Guardrail metrics** must not get worse: time to load, errors, complaints, cancellations, safety. **Diagnostic metrics** explain what happened, for example clicks per position.

Choose the primary metric as close as possible to what the company wants, but it must also move within the time of the test. “Customers who still buy after a year” is what we want and cannot be seen in two weeks. “Clicks” move quickly and can be bought with bad headlines.

Always say whether a change is **absolute** or **relative**. From 10 to 10.5 percent is half a percentage point, or 5 percent relative.

And look at the whole house. A new recommendation box brings 1.00 per customer. At the same time the search page loses 0.80, because people buy through the box what they would have found anyway. The gain is 0.20. This is called **cannibalization**.

### Ratios

The click rate is clicks divided by impressions. Both can change. Suppose that the new version shows fewer bad items. Before: 5 clicks on 100 impressions. After: 4 clicks on 60. The rate has risen from 5.0 to 6.7 percent, and the customer clicks less. So always read the upper and the lower number together.

Ratios have a second problem, their uncertainty. Four customers have these impressions and clicks: 10 and 1, 10 and 3, 20 and 2, 40 and 2. The rate is $8/80=0.10$. If all 80 impressions were independent, the standard error would be $\sqrt{0.1\cdot0.9/80}=0.034$. But we assigned customers, and customers differ. The **delta method** gives the right value. For customer $i$ with clicks $x_i$ and impressions $y_i$, calculate how many clicks they have more than expected, $d_i=x_i-Ry_i$ with $R=0.1$. The values are 0, 2, 0 and $-2$.

Why does this help? The error of the estimated rate is $\bar x/\bar y-R=(\bar x-R\bar y)/\bar y$. The upper part is just the mean of the $d_i$. The lower part changes little when there are many customers, so we treat it as fixed. So the variance is that of a mean of independent numbers, divided by $\bar y^2$:

```math
\mathrm{Var}(R)\approx\frac{\mathrm{Var}(d)}{n\thinspace\bar y^2}=\frac{\sigma_x^2-2R\thinspace\sigma_{xy}+R^2\sigma_y^2}{n\thinspace\bar y^2}.
```

Here $\mathrm{Var}(d)=8/3$ and $\bar y=20$. The standard error is $\sqrt{(8/3)/(4\cdot400)}=0.041$. In the laboratory with 20,000 customers, the naive value is 0.00037, and the right one is 0.00052. A **bootstrap** confirms it: draw whole customers again and again, calculate the rate each time, and look at the spread.

### A few very large customers

A few customers spend a thousand times more than the others. One such person in the new group can create a “gain”. We can **cap** the values, for example count at most 500 per customer. Then we test the effect on the capped revenue and must say so. The uncapped total is shown next to it. A logarithm also tames large values, but it answers a different question, because it measures relative changes. The median says nothing if most customers spend zero.

### See how an imbalanced split changes precision

The spending of customers has a standard deviation of 10. The variance of a group mean is $100/n$, and the variances of two independent groups add up. With 500 and 500 customers it is $0.2+0.2=0.4$, so the standard error is 0.63. With 100 and 900 it is $1+0.11=1.11$, and the standard error is 1.05. To get the old precision with the 10 percent split, we need $1.11/0.4=2.78$ times as many customers.

The small group determines the precision. So a 10 percent group is good for a careful start and bad for the decision.

```python
from fractions import Fraction

equal = Fraction(100, 500) + Fraction(100, 500)
skewed = Fraction(100, 100) + Fraction(100, 900)
assert equal == Fraction(2, 5)
assert skewed / equal == Fraction(25, 9)
```

## Power and the minimum detectable effect

### Deriving the number of customers

A test can fail in two ways. It can see an effect where there is none. We allow this with probability $\alpha$, usually 5 percent. Or it can miss a real effect. The probability of finding it is called the **power**, usually 80 or 90 percent.

Suppose that each of two groups has $n$ customers, and one value has the variance $\sigma^2$. The difference of the means has the standard error $\mathrm{SE}=\sqrt{2\sigma^2/n}$. We call the result significant if the difference is larger than $1.96\thinspace\mathrm{SE}$, because pure chance exceeds this in either direction in only 5 percent of the cases.

Now let the real effect be $\Delta$. The measured difference spreads around $\Delta$ with the same standard error. In 80 percent of the cases it is larger than $\Delta-0.84\thinspace\mathrm{SE}$. If this point is just at the limit, we find the effect in 80 percent of the cases:

```math
\Delta-0.84\thinspace\mathrm{SE}=1.96\thinspace\mathrm{SE}\quad\Longrightarrow\quad\Delta=2.80\thinspace\mathrm{SE}\quad\Longrightarrow\quad n=\frac{2\cdot2.80^2\sigma^2}{\Delta^2}\approx\frac{16\thinspace\sigma^2}{\Delta^2}.
```

This $\Delta$ is the **minimum detectable effect**. For 90 percent power, 0.84 becomes 1.28, and 16 becomes 21. Half the effect needs four times the customers.

Two examples. A conversion of 5 percent should rise by 2 percent relative, so $\Delta=0.001$. For a yes-or-no value, $\sigma^2=0.05\cdot0.95=0.0475$. We need about 745,000 customers per group. If we are satisfied with finding 7 percent relative, $\Delta=0.0035$, it is only about 63,000. This second example is a reported question from Thumbtack, and we continue it in the exercises.

### Before the start

Divide the number by the customers per day. If the answer is 90 days and the decision is due next week, the test is impossible in this form. Look for a more sensitive metric, a larger change, or less noise (below).

If the answer is one day, still run the test for one or two full weeks. People behave differently on Sundays. A long test of a very popular page also has a limit: the same customers come back, so after some weeks there are hardly any new ones.

Choose $\Delta$ by the decision. Which gain would pay for the work? With 100 million customers, a gain of 0.01 percent can be “significant” and worth nothing. **Statistical significance** says that chance is a poor explanation. It does not say that the effect matters. So report the interval and compare it with the smallest gain that is worth a launch.

### Showing that nothing got worse

A new version of the software should not change the loading time. The test says: “no significant difference”. This is no proof. Perhaps the test was too small to see anything.

Turn the question around. State a limit, for example 5 milliseconds. Then show that the slowdown is smaller than the limit. If the measured slowdown is 1 millisecond with a standard error of 1.5, it is below $1+1.645\cdot1.5=3.5$ with 95 percent confidence. The limit holds. With a standard error of 4, the upper end is 7.6, and we cannot say it. This is a **non-inferiority test**. If a change in both directions must be small, both ends of the interval must lie inside the limits. This is an **equivalence test**, and it is the right tool for moving to a new infrastructure.

If only gains matter, a one-sided test is possible. But it must be chosen before the results are seen, and never because the two-sided one has just failed.

### Many metrics

With 20 metrics and no effect at all, the probability of at least one false alarm is $1-0.95^{20}=64$ percent if they are independent. So one primary metric decides, and all others are hints.

If several must decide, use a correction. **Bonferroni** divides 5 percent by the number of metrics. **Benjamini–Hochberg** limits the expected share of false discoveries among all discoveries. Sort the p-values, for example 0.001, 0.012, 0.021, 0.040 and 0.300. Compare the $k$-th with $k\cdot0.05/5$, that is, with 0.01, 0.02, 0.03, 0.04 and 0.05. The last one that is not above its limit is the fourth. So the first four are accepted. Bonferroni, with the limit 0.01, would accept only the first. Chapter 4 proves both.

## Validity checks

### Are the groups as large as they should be?

A test should split 100,000 customers evenly. The log shows 50,600 and 49,400. Is this chance? For each group, take the squared difference from the plan, divided by the plan: $600^2/50000=7.2$. The sum of both is 14.4. By chance, a sum this large occurs in about 1.5 of 10,000 tests. So something is broken. This is a **sample ratio mismatch** (SRM).

Why is this so serious? The missing people are not random. Suppose that the new page crashes for some customers before the visit is logged, and that these are mostly customers with old phones who rarely buy. If one of 100 customers disappears and would not have bought, 5 buyers of 100 become 5 of 99. The conversion rises from 5.00 to 5.05 percent. This is a relative gain of 1 percent, made of nothing. More customers do not help. The error stays.

Then search step by step. Is the number right directly after the assignment? After the first log entry? After the filter for robots? By browser, country and day? Typical causes are a redirect that only one group has, a filter for robots that reacts to the new behaviour, and logs that are lost in crashes. Do not repair the result by weights. Repair the cause and start again.

### Other checks

In an **A/A test**, both groups get the same version. In many such tests, about 5 percent should be significant. If there are 12 percent, the standard errors are too small, probably because the wrong unit was counted.

One can also add a known effect to old data and see whether the analysis finds it.

Compare the groups **before** the test. They should have bought equally much in the weeks before. And check that late events are treated equally. If purchases of the last seven days are still missing, compare only customers whose time is complete.

### When not everybody uses the feature

In the treatment group only 70 percent open the new feature. It is tempting to compare them with the control group. In our laboratory, eager customers open it more often, and they also buy more anyway. The true effect of using it is 1.0. The comparison of users with the control group gives 1.60, and the comparison of users with non-users gives 1.91. Both compare different *people*.

The safe comparison uses all assigned customers. This is the **intention-to-treat** effect (ITT). It gives 0.72 here, and it answers the question “what happens if we offer it?”.

The effect of using it can be calculated too, under two conditions. Nobody in the control group can use the feature, and the mere offer changes nothing. Then the offer works only through the 70 percent who use it, so 0.72 is 0.70 times their effect, and $0.72/0.70=1.03$. This is the effect for those who use it when it is offered. It is also called the **local average treatment effect** (LATE). It says nothing about the others.

### Only those who can be affected

A new ranking for hotels in Iceland affects 1 of 10 customers. If we compare all customers, the effect is diluted to a tenth, and by the formula above we need 100 times as many for the same noise per customer. If we compare only customers who searched for Iceland, we need the original number of them, which means only 10 times as many visitors. This is **triggered analysis**.

The condition must be the same in both groups. Suppose that the new version writes “affected” when its new box is shown, and the old version writes it for each search. Then different people are compared. The right rule: log in *both* groups the moment at which the versions would differ. For the company, multiply the effect by the share of affected customers.

### Never select by something that the change influences

With the old page, 100 people click and 20 of them buy. With the new page, the same 100 click, and 50 curious people click too. Of these, 5 buy. So the purchases rise from 20 to 25. But somebody compares only the clickers and finds 20 percent before and $25/150=16.7$ percent now. The page looks worse although it is better. The clickers of the two groups are different people, and this destroys the random draw. The click is a consequence of the version, and a selection by a consequence always has this danger. (In causal graphs, something that is caused by two things is called a **collider**. Here the version and the interest of the person both cause the click.)

**Missing answers** are a selection too. We ask for satisfaction. In the new group 80 of 100 people answer, and 56 of them are satisfied. In the old group 90 of 100 answer, and 63 are satisfied. Both have 70 percent among the answers. What if all who are silent are dissatisfied, or all satisfied? In the new group the true share lies between 56 and 76 percent, in the old one between 63 and 73. So the difference lies between $56-73=-17$ and $76-63=+13$ points. Without a further assumption, the survey says almost nothing. So try to get the same number of answers in both groups, and always report how many are missing.

## Peeking and sequential testing

### Why looking is dangerous

A test runs for 20 days, and there is no effect. On the last day, chance gives a significant result with probability 5 percent. Now somebody looks every day and stops at the first significant one. Each day is a new chance to be fooled. If the days were independent, the probability would be $1-0.95^{20}=64$ percent. They are not independent, because each day contains all data of the days before. The laboratory finds 27 percent. So more than a quarter of all useless changes would be “winners”.

Looking is not the mistake. Everybody must look, because a test that harms customers must be stopped. The mistake is to use the limit of 1.96, which is made for one look, for many.

There are three ways to handle this. We can plan a few looks with stricter limits. Or we can use a test that stays valid for any number of looks. Or we can use Bayesian statistics, which answers a different question. We begin with this one, because it is short.

### The Bayesian view

Bayesian statistics asks how probable a gain is. It starts from an assumption about which effects are usual and combines it with the data. The result is a curve for the effect. Suppose that this curve is normal with the mean 0.3 percent and the standard deviation 0.4. Then the probability of a gain is 77 percent.

For a decision, the size of a possible mistake matters more than its probability. If we launch and the effect is negative, how much do we lose on average? For a normal curve with mean $m$ and standard deviation $s$, let $a=m/s$. Then the **expected loss** is $s\big(\varphi(a)-a\thinspace P(z>a)\big)$, where $\varphi$ is the density of the standard normal curve. Here $a=0.75$, and we get $0.4\cdot(0.301-0.75\cdot0.227)=0.052$ percent. If we do *not* launch, we miss 0.352 percent on average. So launching is the better decision now, although 95 percent certainty is far away. And 0.052 is also the most that further testing could be worth: a perfect test would save us exactly this loss. If two more weeks cost more, decide today.

Two warnings. The result depends on the assumption about usual effects. And stopping whenever the probability reaches 95 percent produces more than 5 percent false alarms among useless changes. If this number matters to you, measure it for your rule by simulation.

## Sequential tests that remain valid under continuous monitoring

### A few planned looks

Suppose that we look five times, each time after another fifth of the customers. We want a limit $c_k$ for each look $k$ such that chance crosses any of them with only 5 percent.

For this we must know how the looks belong together. Let $Z_k$ be the result at look $k$ in units of its standard error. It is the sum of all values so far, divided by its standard deviation. At look 4, two fifths more data have been added since look 2. The old part has half the variance of the whole. So $Z_4=\sqrt{2/4}\thinspace Z_2+\sqrt{2/4}\thinspace(\text{new part})$. In general, the correlation of two looks is $\sqrt{t_j/t_k}$, where $t_j$ is the share of the data at the earlier look and $t_k$ at the later one. With this we can simulate many tests without effect and adjust the limits until 5 percent cross.

**O'Brien and Fleming** use limits that are very strict at first: $c_k=2.04\sqrt{5/k}$ for five looks. These are 4.56, 3.23, 2.63, 2.28 and 2.04. Early, only a very large effect stops the test. At the end, the limit is almost 1.96, so hardly any power is lost. **Alpha spending** by Lan and DeMets makes this more flexible. One decides in advance how much of the 5 percent may be used up until each point, for example 0.1 percent at a quarter of the data. The exact days can then change.

One can also plan to stop because success has become unlikely. This is **futility**. If half of the data show no effect and even the hoped-for effect in the second half would rarely lead to a success, use the customers for another test.

### A test for any number of looks

The second idea comes from a game. We doubt that a coin is fair. We start with 1 euro. Before each toss we bet: heads multiplies our money by 1.2, tails by 0.8. If the coin is fair, the average factor is $(1.2+0.8)/2=1$. So we neither win nor lose on average, whatever we do and whenever we stop.

How likely is it that we ever reach 20 euros with a fair coin? Suppose that we stop at once when we reach 20. Then our average money is still 1. If we reach 20 with probability $P$, the average is at least $20P$. So $20P\le1$, and $P$ is at most 5 percent. This is **Ville's inequality**. So the rule “the coin is unfair as soon as we have 20 euros” makes at most 5 percent false alarms, no matter how often we look.

The factors 1.2 and 0.8 are not chance. If heads has the probability 0.6 instead of 0.5, they are $0.6/0.5$ and $0.4/0.5$. The money is a **likelihood ratio**: how much better does the other assumption explain the data than the fair coin?

For a test with averages we do not know the size of the effect. So we divide our money over all sizes, small ones with much and large ones with little. This is the **mixture sequential probability ratio test** (mSPRT). Let each value have the variance 1 and let $S$ be the sum of $n$ values. For the effect $\theta$, the likelihood ratio is $e^{\theta S-n\theta^2/2}$. We weight each $\theta$ by a normal curve with the standard deviation $\tau$. The integral of a normal curve times the exponential of a square is again of this kind, and the result is

```math
\Lambda_n=\int e^{\theta S-n\theta^2/2}\thinspace\frac{e^{-\theta^2/(2\tau^2)}}{\tau\sqrt{2\pi}}\thinspace d\theta=\frac1{\sqrt{1+n\tau^2}}\exp\Big(\frac{\tau^2S^2}{2(1+n\tau^2)}\Big).
```

(Collect the terms with $\theta^2$: they are $-\theta^2(n+1/\tau^2)/2$. Then complete the square. For a variance $\sigma^2$, divide the values by $\sigma$ first and use $\tau/\sigma$.) A mixture of fair games is a fair game. So we may stop as soon as $\Lambda_n\ge20$.

An example: with $n=10{,}000$ and $\tau=0.02$, we have $n\tau^2=4$. The limit 20 is reached if $S=308$, which is $308/\sqrt{10000}=3.08$ standard errors. A single planned look needs 1.96. This is the price of being allowed to look at any time.

The same method gives an interval at each moment, a **confidence sequence**. With at least 95 percent probability, *all* its intervals contain the truth.

### The comparison

The laboratory simulates 30 days with 1,000 pairs per day. The size of the effect is chosen so that the ordinary test finds it in 80 percent of the cases.

```python
import numpy as np
from scipy import stats

# Lab 96.A: continuous monitoring. Fixed horizon, naive daily peeking, O'Brien-Fleming looks and a mixture SPRT.
r96a_rng = np.random.default_rng(9601)
R96A_DAYS, R96A_PER_DAY, R96A_SIGMA = 30, 1000, 1.0       # 30 daily looks, 1,000 paired differences per day
R96A_NMAX = R96A_DAYS*R96A_PER_DAY
R96A_MDE = (stats.norm.ppf(0.975) + stats.norm.ppf(0.8))*R96A_SIGMA/np.sqrt(R96A_NMAX)
R96A_TAU = R96A_MDE                                         # mixing scale of the mSPRT prior on the effect

def r96a_paths(theta, reps=20_000):
    inc = r96a_rng.normal(theta*R96A_PER_DAY, R96A_SIGMA*np.sqrt(R96A_PER_DAY), (reps, R96A_DAYS))
    return np.cumsum(inc, axis=1), R96A_PER_DAY*np.arange(1, R96A_DAYS + 1)

def r96a_msprt_log(S, n):                                   # log of the normal-mixture likelihood ratio
    s2, t2 = R96A_SIGMA**2, R96A_TAU**2
    return 0.5*np.log(s2/(s2 + n*t2)) + (t2*S**2)/(2*s2*(s2 + n*t2))

def r96a_evaluate(theta):
    S, n = r96a_paths(theta)
    z = S/(R96A_SIGMA*np.sqrt(n))
    out = {}
    out['fixed horizon'] = (np.abs(z[:, -1]) > 1.96, np.full(len(z), R96A_NMAX))
    peek = np.abs(z) > 1.96
    out['peek daily at 1.96'] = (peek.any(1), np.where(peek.any(1), n[peek.argmax(1)], R96A_NMAX))
    looks = np.array([5, 11, 17, 23, 29])                   # five equally spaced looks (days 6, 12, ..., 30)
    obf = 2.040*np.sqrt(5/np.arange(1, 6))                  # O'Brien-Fleming boundaries, two-sided alpha 0.05, K = 5
    hit = np.abs(z[:, looks]) > obf
    out["O'Brien-Fleming, 5 looks"] = (hit.any(1), np.where(hit.any(1), n[looks][hit.argmax(1)], R96A_NMAX))
    ms = r96a_msprt_log(S, n) > np.log(1/0.05)
    out['mSPRT, daily'] = (ms.any(1), np.where(ms.any(1), n[ms.argmax(1)], R96A_NMAX))
    return out

r96a_null, r96a_alt = r96a_evaluate(0.0), r96a_evaluate(R96A_MDE)
print(f"MDE of the fixed-horizon test: {R96A_MDE:.4f} (in units of sigma), n_max = {R96A_NMAX}")
for r96a_k in r96a_null:
    print(f"{r96a_k:26s} type I error {r96a_null[r96a_k][0].mean():.3f}; at the MDE: power {r96a_alt[r96a_k][0].mean():.3f}, "
          f"mean sample {r96a_alt[r96a_k][1].mean()/R96A_NMAX:.2f} of n_max")
r96a_big = r96a_evaluate(2*R96A_MDE)
print(f"at twice the MDE, mean sample: O'Brien-Fleming {r96a_big[chr(79)+chr(39)+'Brien-Fleming, 5 looks'][1].mean()/R96A_NMAX:.2f}, "
      f"mSPRT {r96a_big['mSPRT, daily'][1].mean()/R96A_NMAX:.2f} of n_max")
```

| Method | False alarms | Finds the effect | Data used, if the effect is real |
|---|---|---|---|
| One look at the end | 4.9 % | 80 % | 100 % |
| Daily look with 1.96 | 28.2 % | 90 % | 42 % |
| O'Brien–Fleming, five looks | 4.9 % | 79 % | 80 % |
| mSPRT, daily | 1.2 % | 51 % | 80 % |

O'Brien–Fleming saves a fifth of the data almost without loss. The mSPRT finds less at this size of effect. If the effect is twice as large, it needs only 36 percent of the data, and O'Brien–Fleming 48 percent. So take planned looks for the primary metric, and the test for any time for guardrails, which must be watched all the time.

A stopped test has one more trap. We stop early when the effect *looks* large. So the measured effect is too large on average. Report this, or let a part of the customers run on.

For harm, do not wait for 5 percent. If the error rate triples, stop. A useless stop costs little, and a late stop costs much.

## Variance reduction

### Subtract what we knew before

Some customers buy much every week and others nothing. This difference existed before the test. It is noise for our question. **CUPED** (Deng et al., 2013) removes a part of it.

Let $Y$ be the purchases during the test and $X$ the purchases in the four weeks before. By chance, the new group contains slightly better customers: before the test, they bought 0.20 more on average. During the test, the new group buys 0.30 more. How much of this comes from the better customers? If one more purchase before means 0.8 more purchases now, it is $0.8\cdot0.20=0.16$. So the adjusted effect is $0.30-0.16=0.14$.

In general, we subtract $\theta$ times the difference in $X$. Which $\theta$ is best? For one customer, the variance of $Y-\theta X$ is $\sigma_Y^2-2\theta\sigma_{XY}+\theta^2\sigma_X^2$. The derivative is zero for $\theta=\sigma_{XY}/\sigma_X^2$. Insert this, and the variance is

```math
\sigma_Y^2-\frac{\sigma_{XY}^2}{\sigma_X^2}=\sigma_Y^2(1-\rho^2),
```

where $\rho=\sigma_{XY}/(\sigma_X\sigma_Y)$ is the correlation. With $\rho=0.7$ the factor is 0.51, so half of the customers are enough. With $\rho=0.8$ it is 0.36.

Does the subtraction falsify the effect? No. The groups were drawn at random, so the average difference in $X$ is zero, and we subtract zero on average. This holds only if $X$ was measured **before** the start. If the four weeks overlap with the test, $X$ contains a part of the effect, and we subtract it.

New customers have no history. Set $X=0$ for them and add a second column “new, yes or no”.

### Strata

Half of our customers are companies with an average of 10, and half are private with an average of 2. Inside each half the variance is 1. The variance of a random customer is 1 plus the variance of the two averages around 6, which is 16, together 17. If we split each half separately into two equal groups, the difference between companies and private customers can no longer disturb the comparison. Only the variance 1 remains. This is **stratification**. If it was forgotten, the comparison can still be made inside each half afterwards and then averaged (**post-stratification**).

## Regression adjustment beyond CUPED

CUPED uses one old number with a straight line. Three extensions follow directly.

**Any prediction from old data may be used as** $X$. A model predicts from the history of each customer how much they will buy. This number was fixed before the test, so the groups are equal in it on average. The better the prediction, the larger $\rho$. This is **CUPAC**. The model must not be trained on the results of the test itself. Otherwise it contains the effect. Think of the extreme case: a model that has learned the results by heart predicts each $Y$ exactly. Then we subtract everything, and the measured effect is zero. Either train it on earlier months, or divide the customers into parts and predict each part with a model from the other parts (**cross-fitting**).

**Several columns** are used in a linear regression: the outcome is explained by the group and by the old data.

**Different slopes for the two groups** are needed when the change works differently for good and weak customers. Lin (2013) showed that a regression with the group, the centred old data and their products is never less precise than the simple difference when there are many customers. The standard errors must allow for different variances (“robust” errors). An example: old activity has the mean 5. For the old version, the outcome is $2+1.0\thinspace X$, and for the new one $1+1.3\thinspace X$. A customer without activity loses 1, and a very active one with $X=10$ gains 2. The average effect is the difference at the mean: $(1+6.5)-(2+5)=0.5$. This is why the old data are centred: the difference of the two lines is read at the mean.

The laboratory compares the methods. The outcome depends on the old activity along a curve and on a type of customer.

```python
# Lab 96.B: regression adjustment. Difference in means, CUPED (linear in the pre-period metric) and CUPAC
# (a prediction of the outcome from pre-period features, fitted on separate historical data).
r96b_rng = np.random.default_rng(9611)
R96B_TAU = 0.05                                          # true treatment effect

def r96b_population(n, rng):
    x = rng.lognormal(0.0, 1.0, n)                       # pre-period activity
    c = rng.integers(0, 4, n)                            # a categorical feature (platform)
    g = 2.0*np.log1p(x) + 0.6*(c == 2) - 0.4*(c == 3)    # nonlinear expected outcome
    return x, c, g

def r96b_fit_predictor(rng, n=200_000):
    """Binned-mean predictor of the outcome from (x, c), fitted on historical data (no treatment)."""
    x, c, g = r96b_population(n, rng)
    y = g + rng.normal(0, 1.0, n)
    edges = np.quantile(x, np.linspace(0, 1, 41)[1:-1])
    table = np.zeros((40, 4))
    for b in range(40):
        for k in range(4):
            sel = (np.searchsorted(edges, x) == b) & (c == k)
            table[b, k] = y[sel].mean()
    return lambda xx, cc: table[np.searchsorted(edges, xx), cc]

r96b_predict = r96b_fit_predictor(r96b_rng)
r96b_est = {'difference in means': [], 'CUPED on x': [], 'CUPAC (prediction)': [], 'Lin (interacted OLS on prediction)': []}
for _ in range(400):
    x, c, g = r96b_population(20_000, r96b_rng)
    t = r96b_rng.random(x.size) < 0.5
    y = g + R96B_TAU*t + r96b_rng.normal(0, 1.0, x.size)
    r96b_est['difference in means'].append(y[t].mean() - y[~t].mean())
    for name, cov in (('CUPED on x', x), ('CUPAC (prediction)', r96b_predict(x, c))):
        theta = np.cov(y, cov)[0, 1]/cov.var(ddof=1)    # pooled across arms: fine under randomization
        ya = y - theta*(cov - cov.mean())
        r96b_est[name].append(ya[t].mean() - ya[~t].mean())
    p = r96b_predict(x, c); pc = p - p.mean()
    X = np.column_stack([np.ones(x.size), t, pc, t*pc])
    r96b_est['Lin (interacted OLS on prediction)'].append(np.linalg.lstsq(X, y, rcond=None)[0][1])
r96b_base = np.var(r96b_est['difference in means'])
for k, v in r96b_est.items():
    print(f"{k:36s} mean {np.mean(v):.4f} (true {R96B_TAU}), variance relative to difference in means {np.var(v)/r96b_base:.3f}")
x, c, g = r96b_population(200_000, r96b_rng); y = g + r96b_rng.normal(0, 1, x.size)
print(f"1 - corr(y, x)^2 = {1 - np.corrcoef(y, x)[0, 1]**2:.3f}; 1 - corr(y, prediction)^2 = "
      f"{1 - np.corrcoef(y, r96b_predict(x, c))[0, 1]**2:.3f}")
```

All four methods are right on average: 0.049 instead of the true 0.050, within the accuracy of the simulation. The remaining variance is 0.66 with CUPED and 0.49 with the prediction. So the prediction halves the number of customers. The regression with different slopes gains nothing more here, because the effect is the same for all.

## Long-term effects and surrogates

### Novelty and learning

A new feed brings +3 percent in the first week, +1 percent in the second and −0.5 percent in the fourth. People looked at it because it was *new*. This is a **novelty effect**. The opposite exists too: a new keyboard makes everybody slower at first. This is a **learning effect**.

Do not look only at the calendar. Sort the customers by the number of days since they first saw the change. If the effect falls with these days, it is novelty. A second help is to compare with customers who are new to the product. They have no old habit.

### Holdouts

Each of 40 launches claimed +0.5 percent. Is the product now 20 percent better? To find out, keep 1 percent of the customers on the old version for half a year. The difference between this **holdout** and all others is the total effect. It costs something, because these customers miss improvements, and old software must be kept alive.

The precision must be planned as well. With 1 percent of 10 million customers, the holdout has 100,000. For a value with a coefficient of variation of 3, the standard error of the relative difference is about $3/\sqrt{100000}=0.95$ percent. So this holdout can show whether the total is 3 or 20 percent, but not whether it is 1 or 2. Draw a new holdout from time to time, because the people in it become unusual: they use a product that nobody else has.

### Surrogates

We want to know whether customers stay for a year, and we have two weeks. A **surrogate** is an early number that stands for the late one. For example, a model learns from old customers how the first 14 days predict the first year. In the test, we calculate the prediction for each customer and compare the two groups.

This works only if the change influences the late result *through* the early numbers. More notifications bring more visits in two weeks, and annoyed people leave after three months. The early number rises and the late one falls. The surrogate fails exactly here, because the annoyance is not part of it.

How well does it work in practice? Netflix compared both for 200 tests with 1,098 groups (Zhang et al., 2023). A linear model used the first 14 days to predict the result after 63 days. The conclusions agreed in about 95 percent of the comparisons. Among those that should be launched according to the full time, the short time found 65 percent, and 79 percent of its launches were right.

There is a trap in choosing a surrogate from old tests. For each old test, plot the measured effect on the early number against the measured effect on the late one. The points lie on a nice line. But both numbers come from the *same customers*. If by chance more active customers were in one group, both effects are too high. So the line can come from noise alone. In our laboratory the true slope is 0.5, and the measured points give 0.82. The cure is simple: we know the noise and its correlation from the individual customers. For the averages of two equal groups with $n$ customers in total, it is $4/n$ times the covariance of the customers. Subtract it from the covariance of the measured effects, and the slope comes back to about 0.5. Bibaut et al. (2024) treat this for many weak tests.

## Interference and the designs that address it

### A gain that does not exist

A town has 60 free hotel rooms tonight and 100 customers. With the old page, 70 percent want to book. With the new one, 90 percent want to. If everybody gets the old page, 70 people want a room and 60 get one. If everybody gets the new page, 90 want one and 60 get one. The hotel sells 60 rooms in both cases. The true effect is zero.

Now the test. 50 customers see the new page, and 45 of them want a room. 50 see the old page, and 35 want one. Together 80 people want 60 rooms, so each gets one with probability 0.75. In the new group $45\cdot0.75/50=67.5$ percent book, and in the old group $35\cdot0.75/50=52.5$ percent. The test shows +15 percentage points. The calculation is right, the assignment was random, and more customers would only make the wrong number more precise. The new group took the rooms from the old one.

The same happens with drivers, with the budget of an advertiser, and with friends. If a treated person posts more, the friends in the control group see more posts too. In this case both groups improve, and the test shows too little.

### Randomize larger units

**Clusters.** Give a whole city, shop or circle of friends the same version. Then most of the influence stays inside. The price is precision. Suppose that a cluster has $m$ customers, and that the results of two customers of the same cluster have the correlation $\rho$. The variance of the cluster mean is

```math
\frac1{m^2}\big(m\sigma^2+m(m-1)\rho\sigma^2\big)=\frac{\sigma^2}m\big(1+(m-1)\rho\big),
```

because there are $m$ variances and $m(m-1)$ pairs. The factor $1+(m-1)\rho$ is the **design effect**. For 500 customers and $\rho=0.02$ it is 11. So 100,000 customers in 200 cities are worth only about 9,100 independent ones. Many small clusters are better than a few large ones. For graphs, a program looks for groups with few connections to the outside.

**Time.** If there is only one market, change the version of the *whole market* every two hours, by random draw. This is a **switchback**. Everybody in the market lives under the same rule at the same time. A worked example follows below.

**Regions.** Some regions get the change, others do not. Their development before the change is used for comparison (see below).

**Separate budgets.** Each group gets its own part of what is scarce. For advertising, half of each budget is reserved for each group. Then neither can take from the other.

**One person after the other version.** In a **crossover** test, each person gets both versions one after the other, in random order. Each person is compared with themselves, which removes much noise. It works for a keyboard layout only if the first does not leave habits, so usually it does not work for products that people learn.

**Both sides.** In a market, draw customers *and* hotels. A pair gets the new version only if both were chosen. The comparison of the four combinations shows how much is taken from others. In a **saturation design**, some cities treat 10 percent of the customers, others 50 or 90. If the control customers do worse where more are treated, interference is proved and measured.

If only small effects are expected, the ordinary test can still be right. A test that is slightly wrong and precise can lead to better decisions than one that is right on average and very noisy. Say which error you accept.

## Interference in a market, modelled

The hotel example was extreme. The laboratory uses a small market with 100 offers. A customer sees the free offers and books one with a probability that grows with its attractiveness, or leaves. A booked offer is gone for a while. The change makes offers 50 percent more attractive (Johari et al., 2022).

We can draw customers. A treated customer sees all offers as more attractive. Or we can draw offers. Half of the offers are improved for all customers.

```python
# Lab 96.C: a booking market with limited supply. Customer-side (CR) and listing-side (LR) randomization
# against the global treatment effect (GTE) of making every listing more attractive.
R96C_LISTINGS, R96C_V, R96C_EPS, R96C_DELTA = 100, 0.3, 30.0, 0.5   # listings, attractiveness, outside option, treatment lift

def r96c_market(lam, design, customers=80_000, seed=9621, mu=1.0):
    """Customers arrive at rate lam; each chooses among available listings by multinomial logit or leaves;
    a booked listing is unavailable for an exponential time with rate mu."""
    rng = np.random.default_rng(seed)
    treat_listing = np.zeros(R96C_LISTINGS, bool)
    if design == 'all treated': treat_listing[:] = True
    if design == 'LR': treat_listing[rng.permutation(R96C_LISTINGS)[:R96C_LISTINGS//2]] = True
    free_at = np.zeros(R96C_LISTINGS)
    t, book = 0.0, {True: [0, 0], False: [0, 0]}          # arm -> [bookings, customers or listings]
    lbook = np.zeros(R96C_LISTINGS)
    horizon = customers/lam
    while t < horizon:
        t += rng.exponential(1/lam)
        avail = free_at <= t
        cust_treated = design == 'CR' and rng.random() < 0.5
        v = np.where(treat_listing | cust_treated, R96C_V*(1 + R96C_DELTA), R96C_V)*avail
        total = R96C_EPS + v.sum()
        book[cust_treated][1] += 1
        u = rng.random()*total
        if u < v.sum():
            j = np.searchsorted(np.cumsum(v), u)
            free_at[j] = t + rng.exponential(1/mu)
            book[cust_treated][0] += 1; lbook[j] += 1
    if design == 'CR':
        return book[True][0]/book[True][1] - book[False][0]/book[False][1]
    if design == 'LR':                                   # per-listing booking rates scaled to a per-customer effect
        n_cust = book[False][1]
        return (lbook[treat_listing].mean() - lbook[~treat_listing].mean())*R96C_LISTINGS/n_cust
    return book[False][0]/book[False][1]                 # booking probability per customer (global designs)

for r96c_name, r96c_lam in (('demand-constrained (supply plentiful)', 5.0), ('supply-constrained', 200.0)):
    r96c_gte = r96c_market(r96c_lam, 'all treated') - r96c_market(r96c_lam, 'none')
    r96c_cr, r96c_lr = r96c_market(r96c_lam, 'CR'), r96c_market(r96c_lam, 'LR')
    print(f"{r96c_name:38s} booking probability {r96c_market(r96c_lam, 'none'):.3f}; GTE {r96c_gte:+.4f}; "
          f"CR estimate {r96c_cr:+.4f}; LR estimate {r96c_lr:+.4f}")
```

| | True effect | Drawing customers | Drawing offers |
|---|---|---|---|
| Many free offers | +0.100 | +0.098 | +0.208 |
| Few free offers | +0.040 | +0.086 | +0.047 |

If there are many free offers, customers do not disturb each other, and drawing customers is right. Drawing offers doubles the effect, because a customer who takes an improved offer would often have taken another one. If offers are scarce, it is the other way round. Treated customers take offers from the others. Drawing offers is now nearly right, because each free offer is booked soon in any case.

So first ask: what is scarce? This can change from hour to hour. Then no simple test is right all the time, and clusters, switchbacks or draws on both sides are needed.

## A worked switchback: assignment units, carryover and uncertainty

### The design

A city has one pool of drivers. We divide the time into 16 blocks of 20 minutes, in 8 pairs. For each pair a coin decides whether the order is new–old (AB) or old–new (BA). So both versions occur once in each pair, and a slow change during the day affects both almost equally.

When the version changes, the drivers are still where the old rule sent them. This is **carryover**. Suppose that we know from earlier data that the influence is gone after five minutes. Then we throw away the first five minutes of *every* block. We decide this before we see results. In the other 15 minutes we count finished rides per 100 requests.

### The result

The eight differences, new minus old, are 2, 3, 1, 2, 4, 2, 3 and 1 percentage points. The mean is 2.25. How sure is this? We made eight random draws. The millions of requests inside the blocks do not matter for this count. The standard deviation of the eight numbers is 1.04, so the standard error is $1.04/\sqrt8=0.37$.

With eight numbers, a normal curve is a weak basis. A direct method is better, the **randomization test**. Suppose that the change had no effect in any block. Then the measured results would have been the same with any other coin tosses, and only the sign of each difference would change. There are $2^8=256$ possible results of the coins. How many give a mean of at least 2.25 in absolute size? Only two: all signs plus, or all minus. So the probability is $2/256=0.8$ percent. We needed no assumption about curves, only the coins that we really threw.

Note what was tested: “no effect in any block”. This is stronger than “no effect on average”.

### What can go wrong

If the influence lasts twelve minutes and we drop five, the blocks are mixed. No formula for the standard error repairs this. Use longer blocks and drop more. Or measure the influence: compare blocks that follow the same version with blocks that follow the other one.

How long should a block be? Longer than the time in which the city settles, and as short as possible beyond that, because each block is one draw. If the settling takes 20 minutes, blocks of 2 hours lose a sixth of the time.

And the answer belongs to its question. We have measured the settled effect for these hours in this city. After a real launch, drivers may change their working hours. No switchback of a day shows this.

```python
import itertools
import numpy as np

p96_schedule = ['AB', 'BA', 'AB', 'AB', 'BA', 'BA', 'AB', 'BA']
p96_differences = np.array([2., 3., 1., 2., 4., 2., 3., 1.])
assert len(p96_schedule) == len(p96_differences)
p96_mean = p96_differences.mean()
p96_pair_se = p96_differences.std(ddof=1)/np.sqrt(len(p96_differences))

def p96_fisher_constant_effect_pvalue(effect):
    residual = p96_differences-effect
    observed = abs(residual.mean())
    randomization_statistics = [abs(np.dot(signs, residual)/len(residual))
        for signs in itertools.product((-1, 1), repeat=len(residual))]
    return np.mean(np.asarray(randomization_statistics) >= observed-1e-12)

assert p96_mean == 2.25
assert p96_fisher_constant_effect_pvalue(0) == 2/256
print('Pair-level mean', p96_mean, 'pair-level SE', p96_pair_se,
      'sharp-null exact p', p96_fisher_constant_effect_pvalue(0),
      'constant-effect-two exact p', p96_fisher_constant_effect_pvalue(2))

# Same-row nuisance fitting defeats a finite-sample DR unbiasedness claim even
# with exact logging propensities. An independently fixed model restores it.
p96_reused_scores, p96_fixed_scores = [], []
for p96_logged_action in [0, 1]:
    reused_model = np.zeros(2)
    reused_model[p96_logged_action] = 1.
    fixed_model = np.array([.2, .8])
    for model, scores in [(reused_model, p96_reused_scores), (fixed_model, p96_fixed_scores)]:
        score = model[0] + (p96_logged_action == 0)/.5*(1-model[p96_logged_action])
        scores.append(score)
assert np.mean(p96_reused_scores) == .5
assert np.isclose(np.mean(p96_fixed_scores), 1.)
print('Exact OPE nuisance-reuse counterexample and fixed-fit comparison: pass')
```

### Practice with inventory that remains after a switch

In a shop with few items, the new ranking sells the popular ones in the first ten minutes. Then the old ranking starts, and the popular items are still gone. Dropping five minutes does not help, because the shelves are filled only at night. The old ranking looks bad because of the new one.

Measure how long the stock needs to recover, and record the stock at each change. Here the block must be a whole day, or we need several independent markets. If the shop will really switch often, then the sequence itself is the thing to be tested.

## Quasi-experiments

Sometimes we cannot draw at random. The law has changed for everybody, or the change has already happened. Then we look for a comparison that is *almost* like a random one, and we say which assumption we need. No data can prove these assumptions completely.

**Difference-in-differences.** In the changed cities, bookings rose from 100 to 120 per day. In the other cities, they rose from 80 to 90. The first rise contains the general trend, and the second shows it. The estimate is $20-10=10$. The assumption is that without the change both groups would have risen by the same amount (**parallel trends**). Plot the difference between the groups for each month before and after the change. This is an **event study**. Before the change, the difference should stay constant. After it, one sees whether the effect comes at once or grows. A second check is a **placebo**: pretend that the change came three months earlier. If the method finds an “effect” there, it is not reliable. Parallel lines before the change help, but they are no proof for the time after.

**Synthetic control.** If one large city was changed and no other is like it, mix several: perhaps 50 percent Milan, 30 percent Turin and 20 percent Bologna follow the old curve of our city closely. The same mixture then shows how the city would have developed. To judge the uncertainty, do the same for each unchanged city as if it had been changed. If 3 of 20 of them show an “effect” as large as ours, it is not remarkable.

**A threshold.** Customers with a score of 600 or more get a loan. Those with 599 and 601 are almost the same people. A jump in the outcome at 600 is the effect of the loan (**regression discontinuity**). It holds only near 600, and only if nobody can push their score over the line.

**A lucky push.** Some customers got an invitation at random. The invitation itself does nothing, but it makes the use of the feature more likely. We divide the effect of the invitation by the additional share of users. This is what we did with $0.72/0.70$. The push is called an **instrumental variable**. It must fulfil three conditions. It is as good as random. It really changes the use. And it influences the outcome *only* through the use. The third cannot be tested. If the invitation contains a coupon, it is violated.

**Weights.** Who used the coupon? Among 100 eager customers 80 did, and among 100 calm customers 20 did. Of the eager ones, 50 percent buy with a coupon and 40 percent without. Of the calm ones, it is 20 and 10 percent. The coupon helps by 10 points in both groups. The simple comparison gives $(40+4)/100=44$ percent against $(8+8)/100=16$ percent, or 28 points. Weight each user by one divided by the probability that such a person uses the coupon, and each non-user by one divided by the probability of not using it. Then both groups look like all 200 people, and the difference is 10 again. This probability is the **propensity score**. The method corrects only for what we have measured. A hidden difference remains. And if a type of person *always* uses the coupon, there is nobody to compare with. This violates **positivity**.

## Heterogeneous effects and uplift

An average can hide opposite effects: +5 percent for new customers and −3 percent for old ones. So look at groups that were named before the test.

Be careful with the conclusion “it works for new customers and not for old ones” when one is significant and the other is not. If the effects are $3\pm1.2$ and $2\pm1.5$ (standard errors), the first is significant and the second is not. But the difference is $1\pm1.9$. This is nothing. Always test the *difference*.

The effect for a person with the properties $x$ is written $\tau(x)$. How can we learn it when we never see both outcomes of a person? The simplest way trains one model on the treated and one on the others and subtracts the predictions (**T-learner**). If one group is small, its model is poor. The **X-learner** fills in what we did not see. A treated person bought (1), and the model of the untreated predicts 0.6 for such a person. The estimated effect is 0.4. An untreated person did not buy (0), and the model of the treated predicts 0.7. The estimated effect is 0.7. Then a new model learns these effects from the properties.

A **causal forest** is built from trees that look for differences in the *effect*. Suppose that rich customers buy more than poor ones, but the coupon helps both by 5 points. A normal tree would split by income. If the coupon helps young people by 8 points and old people by 2, the causal tree splits by age. One half of the data chooses the splits and the other half measures the effects, because otherwise each tree would be proud of its own noise. Methods with **doubly robust** scores combine an outcome model with the probability of treatment (below).

What is it good for? A coupon costs 2 euros. Person A buys with 90 percent without it and 91 percent with it. Person B buys with 20 and 35 percent. A normal model recommends the coupon for A, who buys most. But the coupon changes only B. This is **uplift modelling**: treat if $\tau(x)$ times the profit is larger than the cost. With a profit of 20 euros, A brings $0.01\cdot20=0.20$ and B brings $0.15\cdot20=3.00$. Only B should get it. Some people even react negatively, for example when a letter reminds them to cancel.

Test the targeting in a new experiment. Give the coupon at random to a part of the selected and of the non-selected people and compare.

## Off-policy evaluation and the experimentation cascade

### Learning from old decisions

A recommender has shown two items in the past: A with probability 0.8 and B with 0.2. Would a new rule with 0.4 and 0.6 be better? If the old probabilities were logged, we can estimate this without a test (Chapter 31).

Four log entries: A clicked, A not clicked, A clicked, B clicked. The new rule would show A half as often, so each A counts $0.4/0.8=0.5$. It would show B three times as often, so B counts 3. The estimate is $(0.5+0+0.5+3)/4=1.0$. This is **inverse propensity scoring** (IPS). It is right on average, but one entry with weight 3 dominates. We can divide by the sum of the weights instead of 4: $4/4.5=0.89$. This is the **self-normalized** version. It is steadier and has a small error.

A model can help. It predicts a click rate of 0.6 for A and 0.7 for B. For the new rule this gives $0.4\cdot0.6+0.6\cdot0.7=0.66$. Then we correct the model with the weighted errors that it makes on the log: $0.5\cdot0.4-0.5\cdot0.6+0.5\cdot0.4+3\cdot0.3=1.0$, divided by 4 gives 0.25. Together 0.91. This is the **doubly robust** estimate. If the model is right, the errors are zero on average. If the probabilities are right, the correction repairs any error of the model. So one of the two is enough. If both are wrong, it fails, and hidden causes remain. The model should be trained on other entries than those that it corrects.

If the old rule never showed an item, no weight helps, because $1/0$ does not exist. So a large variance is often a sign of a deeper problem: the old rule has almost never done what the new one wants. Cutting off large weights hides this and creates an error. The real cure is more variety in the log. So let the product make a few random choices, for example in 5 percent of the cases, and store the probability. This is cheap and makes later learning possible.

### From cheap to expensive

A new model passes through a **cascade**: tests on old data, off-policy estimates, a direct comparison in which the results of two rankings are mixed (**interleaving**, Chapter 79), a small test for safety, the full test, and a holdout. Each stage removes bad candidates. Keep a list of how often the stages agree. A gain of 5 percent on old data may have meant a gain online in only one of three cases. Then you know how much to trust it.

### Bandits

A test gives half of the customers the worse version until the end. A **bandit** changes the shares while it runs. **Thompson sampling** keeps for each version a curve of its possible success rates. For each customer it draws one number from each curve and shows the version with the larger one. A version that may still be best is chosen from time to time, and a clearly worse one hardly ever. Another rule, the **upper confidence bound** (UCB), chooses the version whose optimistic value is largest. If A has 50 successes in 1,000 and B has 3 in 50, the rates are 5 and 6 percent, and two standard errors are 1.4 and 6.7 points. The optimistic values are 6.4 and 12.7 percent, so B is shown, because we know little about it. A **contextual bandit** makes the choice depend on the person, with a model instead of one rate per version.

In the laboratory the versions have success rates of 5.0 and 5.5 percent, with 20,000 customers. With Thompson sampling, 75 percent of the customers get the better version instead of 50, and there are 1,075 successes instead of 1,050.

This has a price. The worse version is seen by about 3,600 customers instead of 10,000, so its rate is less certain. And its estimate is too low on average: 4.75 instead of 5.00 percent. The reason: if a version has bad luck at the start, it is shown less, and the bad luck is never corrected. If it has good luck, it is shown more, and the luck averages out. So a usual test on bandit data is wrong. Store the probability of each choice and weight by it, or keep a small group with fixed shares.

Take a test when you want to *know* something and keep the decision for a long time. Take a bandit when the choice is short-lived, such as a headline for today, and the result comes quickly. If today's choice changes what people want tomorrow, neither is enough. This is the subject of reinforcement learning.

## Experimenting with machine-learning models

### What is really compared?

A new model ranks better and is 50 milliseconds slower. The test shows no gain. Is the model bad? Perhaps the better ranking brings +1 percent and the waiting −1 percent. For the launch, the total counts, because customers get both. For the research, we want to know the parts. So test a third group: the old model with an artificial delay of 50 milliseconds. The difference to the old model is the effect of the waiting, and the difference to the new model is the effect of the ranking.

If the new model, new features and a new page start together, the test can only say whether the *package* works. A factorial design separates the parts.

Fix the versions. If the old model is trained again every day and the new one is not, we compare fresh with stale.

And watch the machines. If both groups share the same servers and the new model needs twice as much computing, everything becomes slower, for the old group too. Then the comparison hides the damage. Reserve separate machines in proportion to the groups.

### When both groups train the same model

Recommenders learn from clicks. In a test, the clicks of both groups usually go into one collection, and both models are trained on it. This breaks the rule that nobody influences the other group.

In our laboratory, recommender A always shows the item that looks best. B shows a random item in 10 percent of the cases. A alone gets stuck with a mediocre item. B finds better ones. If everybody got B, the click rate would be 0.147 higher than with A for everybody. But in the test with shared data, A learns from what B has discovered. A gets the benefit without paying for the search. The test says that B is *worse* by 0.023. The sign is wrong.

If each model learns only from its own group, the test shows +0.139, close to the truth. This is a **data-diverted** test. Its price is that each model sees only half of the data. A test with 5 percent for the new model would starve it. Brennan et al. (2023) compare such designs. They call the error **symbiosis bias**. Another idea trains each model on all data with weights that make them look like the data of its own group (Si, 2023).

## Experiments with language models and agents

### Units and measures

“How would you test two prompts for our support assistant?” This is asked in interviews today. The parts are known, but each has a new difficulty.

**The unit.** Give each *user* one prompt. If single messages were drawn at random, the second prompt would continue the conversation of the first. One user has several conversations, and they are similar. So calculate one number per user, or use the delta method.

**The measure.** What do we want? “The problem is solved, and the user does not come back with it within three days.” This is close to the goal and late. A thumb up is quick, but only few users click it. The length of the conversation can mean interest or despair. Guardrails are the cost per conversation, the time to the first word, the share handed over to a person, and safety violations.

**The judge.** A model reads the conversations and says “solved” or “not solved”. It makes mistakes. Suppose that it recognizes 90 percent of the solved ones and also calls 20 percent of the unsolved ones solved. The true rates are 0.60 and 0.64. The judge reports $0.9\cdot0.60+0.2\cdot0.40=0.62$ and $0.9\cdot0.64+0.2\cdot0.36=0.648$. The difference has shrunk from 0.040 to 0.028. In general, it is multiplied by $0.90-0.20=0.70$. So we need about $1/0.7^2=2$ times as many users.

This was the harmless case. If the judge likes the style of the new prompt, its mistakes differ between the groups, and it can create a difference from nothing. So let people check a random sample *of each group* and do not tell them which group it is.

**Correcting the judge.** The judge has read 10,000 conversations of a group and reports 0.62. For 400 of them we also have human answers. There the judge says 0.64 and the people 0.61. So the judge is 0.03 too high, and the corrected value is $0.62-0.03=0.59$. This is the idea of **prediction-powered inference** (Angelopoulos et al., 2023). It is right on average even if the judge is bad, because the people correct it. If the judge is good, the interval is shorter than with 400 human answers alone. With a variance of 0.13 for the single corrections, the standard error is $\sqrt{0.2356/10000+0.13/400}=0.019$ instead of $\sqrt{0.24/400}=0.024$.

**Five prompts at once.** Choose the best two on stored conversations first. Then test these against the old one with a correction for two comparisons.

### Can models play the users?

It is tempting to ask a language model to act as 10,000 customers. Then a test takes an hour. Researchers at Spotify examined this in 2026 with a public collection of old headline tests. The raw answers of the model showed only 39 percent of the human effect. After calibration with human data by a flexible method, the size was right.

Two assumptions are necessary. The change must influence people only through what the model’s answer already contains. And the relation between model and people must be the same for the new idea as for the old ones. The second fails exactly for ideas that are really new. So use simulated users to sort out weak ideas and to find broken pages, or as an additional $X$ in CUPED. The decision needs people.

### Does a coding assistant make people faster?

METR tested this in 2025. The unit was the *task*. Sixteen experienced programmers described 246 tasks in advance, and a random draw decided for each whether AI was allowed. With AI they needed 19 percent *longer* (95 percent interval from 2 to 39). They had expected to be 24 percent faster, and afterwards they still believed that they had been 20 percent faster. So a survey is no test.

The next round shows how a good design can break. There were 57 programmers and more than 800 tasks. By then, many did not want to work without AI. Between 30 and 50 percent of them said that they had left out tasks for this reason. Others did not take part at all. The estimates were 18 percent faster for the old participants (from 38 percent faster to 9 percent slower) and 4 percent faster for the new ones (from 15 faster to 9 slower). METR calls this very weak evidence.

Why is this a problem, if the draw itself was random? A small calculation: there are two kinds of tasks, equally many, and both take 4 hours without AI. With AI, the first kind takes 2 hours and the second still 4. On average AI saves 25 percent. Now half of the tasks of the first kind are never handed in, because nobody wants to risk doing them by hand. Then only a third of the tasks are of the first kind, and the average with AI is $(2+4+4)/3=3.33$ hours. The test shows 17 percent. The comparison is fair for the tasks that were handed in. They are no longer the tasks that we wanted to know about.

If whole persons are assigned instead of tasks, nobody can hide single tasks. But fewer persons will take part, and people differ more than tasks, so the test is less precise.

## Governance

### Ramps

A new version does not go to everybody at once. First come the employees, then 1, 5, 25 and 50 percent. Each step has a purpose. At 1 percent we look for crashes. At 50 percent we measure.

The first people are often not typical: employees, or a single small country. Their results show crashes and not the average effect, so they are not mixed with the random groups. Those who have the new version keep it at the next step. Otherwise people switch back and forth.

A trap is hidden in the evaluation. On Friday 10 percent of 1,000 customers get the new version, and on Saturday 50 percent. On both days the two versions are equally good: 10 percent buy on Friday and 20 percent on Saturday. Together the new version has $10+100=110$ buyers among 600 customers, or 18.3 percent. The old one has $90+100=190$ among 1,400, or 13.6 percent. The gain of 4.7 points is only the Saturday. This is **Simpson's paradox**. Compare within each day and average the differences, or use only the days with the final shares.

If the effect shrinks from step to step, this can be a sign of interference: with 1 percent the new group had the whole stock for itself.

### Rules

Before the start, write down the question, the primary metric, the guardrails with their limits, the number of customers, the length, and the rule for the decision. Then nobody can choose the metric after the results.

Some tests need a review by other people: prices, health, children, and everything that could harm somebody. A test is also a treatment.

Most ideas do not work. So the negative results must be stored and found. Otherwise the same idea is tested every two years, until it succeeds by chance.

### From result to decision

| Primary metric | Guardrails | Decision |
|---|---|---|
| Clearly better, interval above the smallest useful gain | Within limits | Launch, with a holdout |
| Clearly better | One clearly broken | No launch; repair the cause and test again |
| Clearly better | One uncertain | Continue until the limit is shown to hold |
| Interval contains zero and useful gains | Within limits | Not decided: more data or a more sensitive test, if it is worth it |
| Interval contains only useless values | Within limits | Stop; keep the simpler version |
| Clearly worse | | Stop, and look for errors and for groups that were named in advance |

The fourth and the fifth row are often confused. “Not significant” can mean “we do not know” or “we know that it is small”. Only the interval tells which. More data are worth their cost if they could still change the decision. If the launch is right for every value in the interval, stop measuring.

### One test from beginning to end

We return to the shop from the beginning of the chapter and do it properly.

**Plan.** The primary metric is purchases per customer in 14 days. Today it is 0.20 with a standard deviation of 0.60. A gain of 4 percent, or 0.008, would pay for the work. We need $16\cdot0.36/0.008^2=90{,}000$ customers per group. With 15,000 customers per day, this takes 12 days, so we take 14. The guardrail is the loading time, which may rise by at most 50 milliseconds. Customers are recognized by their login.

**Day 3.** There are 22,900 customers in the old group and 22,100 in the new one. The sum is $2\cdot400^2/22500=14.2$, so something is broken. The new page is reached by a redirect, and on slow phones some visits end before they are logged. We do not look at the purchases. We repair the page so that both groups load in the same way, and start again with a new name for the test and therefore a new draw.

**Day 14.** The groups have 105,100 and 104,900 customers, which is fine. The new group has 0.210 purchases per customer, the old one 0.205. The difference is 0.005 with a standard error of $0.60\cdot\sqrt{2/105000}=0.0026$. The interval goes from $-0.0001$ to $+0.0101$. This is just not enough. But the plan said that we subtract the purchases before the test. The correlation is 0.6, so the standard error shrinks by $\sqrt{0.64}=0.8$ to 0.0021. The adjusted difference is 0.0052, with an interval from 0.0011 to 0.0093. This is a relative gain of 2.5 percent, with a range from 0.5 to 4.5. We may use this result only because the adjustment was written down before.

**Checks.** Loading takes 20 milliseconds longer, with a standard error of 6. The upper end is 30, below 50. The effect is the same in both weeks, so there is no sign of novelty. Did the groups take goods from each other? Only 2 percent of the products were sold out. Without them, the effect is unchanged.

**Decision.** The gain is probably smaller than the hoped-for 4 percent, but the change costs little and nothing got worse. We launch it for 95 percent and keep 5 percent as a holdout for three months. In the report, we write 2.5 percent, and we add that launched effects are usually overestimated.

## The portfolio of experiments: winner's curse and shrinkage

### Why launched effects are too large

The company adds up the gains of all launches: +8 percent. The revenue has grown by 3 percent. Nobody has cheated.

Take a change with a true effect of exactly 1 standard error. It is launched only if the measured value is above 1.96. This happens in 17 percent of the tests. In these cases the measured value is 2.5 on average. So each launch claims two and a half times its real effect. We see only the lucky measurements. This is the **winner's curse**.

### Pulling the estimates back

How large is an effect probably, if we have measured 2.5? This depends on what is usual. Suppose that the true effects of our ideas spread around zero with the standard deviation 0.5, and that the measurement has the standard error 1. For two normal curves, the best estimate is a weighted average of zero and the measured value. The weight of the measurement is $0.5^2/(0.5^2+1^2)=0.2$. So the estimate is $0.2\cdot2.5=0.5$. This is **shrinkage**.

Where does the weight come from? The measured value is truth plus noise. The variance of the truth is 0.25 and the variance of the sum is 1.25. If we predict the truth from the sum with a straight line, the slope is the covariance divided by the variance, $0.25/1.25$.

The usual spread of effects can be learned from all old tests together. The measured effects spread more than the noise explains, and the rest is the spread of the truth. This is **empirical Bayes**. Real effects are rarely normal. Most are zero, and very few are large. A normal curve would shrink the rare large one too much.

```python
from scipy.optimize import minimize
# Lab 96.D: the portfolio of experiments. Winner's curse among launches, and empirical-Bayes shrinkage.
r96d_rng = np.random.default_rng(9631)
R96D_N = 5000                                        # experiments, each measured with standard error 1 (z units)
r96d_true = np.where(r96d_rng.random(R96D_N) < 0.6, 0.0, 0.8*r96d_rng.standard_t(3, R96D_N))   # most ideas do nothing
r96d_obs = r96d_true + r96d_rng.normal(0, 1, R96D_N)
r96d_launch = r96d_obs > 1.96
print(f"launched {r96d_launch.sum()} of {R96D_N}; sum of estimated effects {r96d_obs[r96d_launch].sum():.0f}, "
      f"sum of true effects {r96d_true[r96d_launch].sum():.0f} (inflation x{r96d_obs[r96d_launch].sum()/r96d_true[r96d_launch].sum():.2f}); "
      f"launches with true effect <= 0: {np.mean(r96d_true[r96d_launch] <= 0):.3f}")

# Empirical Bayes: prior = point mass pi0 at zero + N(0, s^2); fit (pi0, s) by maximum marginal likelihood.
def r96d_negll(par):
    pi0, s = 1/(1 + np.exp(-par[0])), np.exp(par[1])
    dens = pi0*stats.norm.pdf(r96d_obs) + (1 - pi0)*stats.norm.pdf(r96d_obs, scale=np.sqrt(1 + s*s))
    return -np.sum(np.log(dens))
r96d_par = minimize(r96d_negll, [0.0, 0.0], method='Nelder-Mead').x
r96d_pi0, r96d_s = 1/(1 + np.exp(-r96d_par[0])), np.exp(r96d_par[1])
r96d_w0 = r96d_pi0*stats.norm.pdf(r96d_obs)
r96d_w1 = (1 - r96d_pi0)*stats.norm.pdf(r96d_obs, scale=np.sqrt(1 + r96d_s**2))
r96d_post = r96d_w1/(r96d_w0 + r96d_w1)*(r96d_s**2/(1 + r96d_s**2))*r96d_obs      # posterior mean
print(f"fitted prior: P(zero) {r96d_pi0:.2f}, sd of non-zero effects {r96d_s:.2f} (truth: 0.60 and t3 scaled by 0.8)")
print(f"launched set: shrunken estimates sum to {r96d_post[r96d_launch].sum():.0f} against true {r96d_true[r96d_launch].sum():.0f}")
R96D_COST = 0.3                                      # cost of a launch (maintenance, complexity) in effect units
print(f"net value with launch cost {R96D_COST}: z > 1.96 rule {np.sum(r96d_true[r96d_launch] - R96D_COST):.0f}")
for r96d_cut in (R96D_COST, 0.6):
    r96d_l2 = r96d_post > r96d_cut
    print(f"launch if posterior mean > {r96d_cut}: {r96d_l2.sum()} launches, net value {np.sum(r96d_true[r96d_l2] - R96D_COST):.0f}, "
          f"share with true effect <= 0 {np.mean(r96d_true[r96d_l2] <= 0):.3f}")
```

In the laboratory, 60 percent of 5,000 ideas have no effect. The rule “launch if above 1.96” launches 290. They claim 811 together, and the truth is 405, half of it. 29 percent of the launches have no positive effect. After shrinkage, the sum is 381, close to the truth, although the assumed curve was too simple. As a rule for *launching*, shrinkage was not better here: with a cost of 0.3 per launch, it brings a net value of 300 instead of 318. So use it for honest accounts first.

## Research state, 2023–2026

**Valid at any time.** Intervals that may be checked at any moment now work together with variance reduction (Lindon et al., 2022). The theory behind them, with fair games as evidence, is described by Ramdas et al. (2022).

**Markets.** Johari et al. (2022) calculated which side to draw. Bojinov, Simchi-Levi and Zhao (2023) derived the best plan for switchbacks when the length of the carryover is known. Ugander et al. (2013) started the use of clusters in graphs.

**Models that learn during the test** are a new source of interference, as described above. No design solves it without a cost in data or variance.

**Surrogates** are tested on hundreds of old experiments. The open question is how to notice that a surrogate has stopped working because the product has changed.

**Generated users and judges.** Calibration makes them useful. When this may replace people is not settled.

**Measuring the use of AI at work** has become harder, because there are fewer and fewer people who will work without it.

## Worked design: an experimentation platform

**Task.** “Design the system for 2,000 tests at the same time.”

**Numbers.** 100 million users per day meet 20 tests each. This is 2 billion exposures per day, or 23,000 per second on average and perhaps three times as many at the peak. At 100 bytes each, it is 200 GB per day. One entry per user, test and day is enough, so repeated exposures are dropped early.

**Assignment.** A small library in each service calculates the hash. The list of tests is sent to all servers and has a version. If the list cannot be loaded, the last one stays in use. No request waits for a central service. If a test is stopped, all servers must know it within a minute.

**Data.** Exposures and events go into a stream. For the guardrails, a quick path calculates errors and times every minute. It may be slightly wrong. The official path runs once per day, removes duplicates, waits for late events, and produces one row per user and test: group, day of the first exposure, metrics, and the same metrics from before the start.

**Analysis.** First the checks: sample ratio, comparison before the start, share of missing data. If they fail, the effects are *not shown*. Otherwise people will use them. Then the effects with intervals, with CUPED as the standard, the delta method for ratios, planned looks for the primary metric and tests for any time for the guardrails. The page shows whether the test can still find the useful effect, and it marks results of groups that nobody named before.

**Trust.** Every night, hundreds of A/A tests run on old data. The share of false alarms must be close to 5 percent for each metric. A known effect is added to test data, and the system must find it.

**What can fail.** Two tests disturb each other: compare their combinations. The hash is not even: the sample ratio shows it. Robots create thousands of views: they are removed by rules that were fixed before the test and that work equally in both groups. A metric is changed: old versions stay available. The fast path is confused with the official one: it carries no decision and says so.

## Worked design: testing a marketplace ranking change

**Task.** Customers look for a craftsman. A new ranking should bring more bookings. Today 12 percent of 50,000 requests per day lead to a booking. We want to find a relative gain of 5 percent with 90 percent power. (This follows a reported question from Thumbtack.)

**The simple plan.** The gain is from 12.0 to 12.6 percent. For two different rates, we need $(1.96+1.28)^2\cdot(0.12\cdot0.88+0.126\cdot0.874)/0.006^2\approx63{,}000$ requests per group. This takes 2.5 days. We would run it for two weeks because of the weekdays.

**The problem.** A good craftsman can serve only a few customers per week. If the new ranking sends the requests to the best ones, the old group finds them busy. So the simple test would probably show too much. And the same customer asks several times, so we draw at least customers and not requests.

**Drawing regions.** Customers and craftsmen of a region rarely leave it. Suppose that we have 400 regions. In two weeks, each has 1,750 requests. Even a small correlation of 0.003 gives the design effect $1+1749\cdot0.003=6.2$. The 700,000 requests are worth 112,000 independent ones, but we need 126,000. Would four weeks help? The design effect grows to 11.5, and the value rises only to 122,000. The limit for endless time is $400/0.003=133{,}000$. More time hardly helps, because the regions themselves differ. What helps is to remove this difference: subtract the booking rate of each region from before the test. If this removes 30 percent of the variance, 88,000 are enough, and two weeks suffice.

**Metrics.** The primary metric is finished jobs per request and not only bookings, since a booking can be cancelled. Guardrails are the time until the first answer, cancellations, complaints, the time to load, and the share of jobs that go to the top tenth of the craftsmen. New craftsmen must still get jobs.

**Looks.** Two planned looks with O'Brien–Fleming limits. A guardrail for complaints can stop the test at any time.

**In addition** we run a small test by customers. The difference between the two results shows how strong the interference is. This helps to choose the design next time.

**Decision.** If finished jobs rise and the share of the top tenth goes above its limit, we do not launch. We limit how many requests one craftsman gets per week and test again.

## Implementation laboratory

The first program calculates the number of customers and tests the power by simulation. It finds 745,644 per group for the example with 5 percent, and a power of 80 percent.

```python
import numpy as np
from scipy.stats import norm
rng = np.random.default_rng(28)

# 1. Sample size per arm and a simulation check of power.
def n_per_arm(sigma2, mde, alpha=0.05, power=0.8):
    return int(np.ceil(2 * (norm.ppf(1 - alpha / 2) + norm.ppf(power)) ** 2 * sigma2 / mde ** 2))
p0 = 0.05; mde = 0.001
n = n_per_arm(p0 * (1 - p0), mde)
print(f"conversion 5%, MDE 0.1 pp: {n:,} users per arm")
hits = 0
for _ in range(400):
    a = rng.binomial(n, p0); b = rng.binomial(n, p0 + mde)
    pa, pb = a / n, b / n; se = np.sqrt(pa * (1 - pa) / n + pb * (1 - pb) / n)
    hits += abs(pb - pa) / se > 1.96
print(f"simulated power {hits / 400:.2f}")
```

The second shows CUPED. The correlation is 0.75, and the variance falls to 0.44, exactly $1-0.75^2$.

```python
# 2. CUPED: pre-period metric X correlated with outcome Y; treatment adds 0.02 to Y.
n = 50_000
X = rng.gamma(2, 1, 2 * n)
Y = 0.8 * X + rng.normal(0, 1, 2 * n)
T = np.r_[np.zeros(n), np.ones(n)].astype(bool); Y[T] += 0.02
theta = np.cov(Y, X)[0, 1] / np.var(X, ddof=1)
Yadj = Y - theta * (X - X.mean())
for name, y in [("raw", Y), ("CUPED", Yadj)]:
    est = y[T].mean() - y[~T].mean(); se = np.sqrt(y[T].var() / n + y[~T].var() / n)
    print(f"{name:5s}: effect {est:+.4f} +/- {1.96 * se:.4f}")
rho = np.corrcoef(X, Y)[0, 1]
print(f"correlation {rho:.2f}; variance ratio {np.var(Yadj) / np.var(Y):.2f} (theory 1 - rho^2 = {1 - rho ** 2:.2f})")
```

The third compares three standard errors for a click rate. The naive one is about 30 percent too small.

```python
# 3. Ratio metric (CTR = clicks / impressions): naive per-impression SE vs delta method vs bootstrap.
users = 20_000
imps = rng.poisson(rng.gamma(2, 10, users)) + 1
user_ctr = rng.beta(2, 30, users)                               # users differ: impressions are correlated
clicks = rng.binomial(imps, user_ctr)
R = clicks.sum() / imps.sum()
naive = np.sqrt(R * (1 - R) / imps.sum())
mx, my = clicks.mean(), imps.mean()
sxx, syy, sxy = clicks.var(ddof=1), imps.var(ddof=1), np.cov(clicks, imps)[0, 1]
delta = np.sqrt((sxx - 2 * R * sxy + R ** 2 * syy) / (users * my ** 2))
boot = [clicks[i].sum() / imps[i].sum() for i in (rng.integers(0, users, users) for _ in range(400))]
print(f"CTR {R:.4f}; SE naive per-impression {naive:.5f}, delta method {delta:.5f}, user bootstrap {np.std(boot):.5f}")
```

The fourth looks every day for 20 days at a test without effect. It finds a “success” in 27 percent.

```python
# 4. Peeking: A/A test checked every day for 20 days, stopping at the first p < 0.05.
def peeking_false_positive(days=20, per_day=2_000, reps=2_000):
    stops = 0
    for _ in range(reps):
        xa = rng.normal(0, 1, days * per_day); xb = rng.normal(0, 1, days * per_day)
        for d in range(1, days + 1):
            m = d * per_day
            z = (xb[:m].mean() - xa[:m].mean()) / np.sqrt(2 / m)
            if abs(z) > 1.96: stops += 1; break
    return stops / reps
print(f"false-positive rate with daily peeking over 20 days: {peeking_false_positive():.3f} (nominal 0.05)")
```

### Use of a feature, shared data, surrogates and bandits

The last program contains four experiments from the text: offer and use of a feature, two recommenders with shared or separate data, the slope between two metrics from many weak tests, and a bandit against an even split.

```python
# Laboratory: people who do not use the feature, models that share training data, proxies from weak tests, and bandits.
import numpy as np
rng = np.random.default_rng(9696)

# 1. 70% of the people in the treatment group use the feature. Eager people use it more and buy more anyway. True effect of use: 1.0.
n = 400_000; eager = rng.random(n) < 0.5; z = rng.random(n) < 0.5
use = z & (rng.random(n) < np.where(eager, 0.9, 0.5)); y = 10 + 4 * eager + 1.0 * use + rng.normal(0, 5, n)
itt = y[z].mean() - y[~z].mean(); share = use[z].mean()
print(f"all assigned: {itt:.2f}; divided by the share of users {share:.2f}: {itt / share:.2f}; users against the control group: {y[use].mean() - y[~z].mean():.2f}; "
      f"users against non-users: {y[use].mean() - y[~use].mean():.2f}")

# 2. Two recommenders for 200 items of unknown quality. A always shows the item that looks best; B explores 10% of the time.
# Each day the click rates are estimated again. "shared": both learn from all clicks. "separate": each only from its own.
def days(share_b, shared, seed, T=30, m=4000):
    r = np.random.default_rng(seed); q = r.beta(2, 18, 200); K = 1 if shared else 2
    clicks, shown = np.ones((K, 200)), np.full((K, 200), 10.0); out = []
    for _ in range(T):
        res = []; new = []
        for b in (0, 1):
            k = 0 if shared else b; users = int(m * (share_b if b else 1 - share_b))
            if users == 0: res.append(np.nan); continue
            pick = np.full(users, (clicks[k] / shown[k]).argmax())
            if b: e = r.random(users) < 0.1; pick[e] = r.integers(0, 200, e.sum())
            c = r.random(users) < q[pick]; new.append((k, pick, c)); res.append(q[pick].mean())
        for k, pick, c in new: np.add.at(clicks[k], pick, c); np.add.at(shown[k], pick, 1.0)
        out.append(res)
    return np.array(out)[-10:].mean(0)
full = np.mean([days(1, True, s)[1] - days(0, True, s)[0] for s in range(60)])
for name, sh in (("shared training data", True), ("separate training data", False)):
    d = np.array([np.diff(days(0.5, sh, s))[0] for s in range(60)]); print(f"{name:23s}: B minus A in the test {d.mean():+.4f}; at a full launch {full:+.4f}")

# 3. 20,000 weak tests. A short-term proxy S and a long-term result Y (true slope 0.5). Both are measured on the same people, so their noise is correlated.
K = 20_000; tS = rng.normal(0, 0.5, K); tY = 0.5 * tS + rng.normal(0, 0.2, K)
noise = np.array([[1.0, 0.9], [0.9, 1.0]]); e = rng.multivariate_normal([0, 0], noise, K); S, Y = tS + e[:, 0], tY + e[:, 1]
C = np.cov(S, Y); D = C - noise
print(f"slope from the measured effects {C[0, 1] / C[0, 0]:.2f}; after subtracting the known noise {D[0, 1] / D[0, 0]:.2f}; truth 0.50")

# 4. Two versions with success 5.0% and 5.5%, 20,000 users in 40 rounds: an even split against Thompson sampling.
def run(thompson, seed, p=(0.05, 0.055), rounds=40, m=500):
    r = np.random.default_rng(seed); s, f = np.ones(2), np.ones(2)
    for _ in range(rounds):
        share = np.mean(r.beta(s[1], f[1], 400) > r.beta(s[0], f[0], 400)) if thompson else 0.5
        nb = r.binomial(m, share); cnt = np.array([m - nb, nb]); ok = r.binomial(cnt, p); s += ok; f += cnt - ok
    n = s + f - 2; rate = (s - 1) / np.maximum(n, 1); return n[1] / n.sum(), (s - 1).sum(), rate[0], rate[1], n.min()
for name, th in (("even split", False), ("Thompson sampling", True)):
    v = np.array([run(th, i) for i in range(2000)]); print(f"{name:18s}: {v[:, 0].mean():.2f} of the users get the better version, {v[:, 1].mean():.0f} successes; "
          f"mean estimates {v[:, 2].mean():.4f} and {v[:, 3].mean():.4f} (truth 0.0500, 0.0550); smaller group {np.median(v[:, 4]):.0f} users")
```

## Interview questions with model answers

**“How do you choose the randomization unit?”** I take the smallest unit that keeps those together who influence each other and that sees only one version. Usually it is the user. With shared drivers or stock it is a region or a block of time. The analysis counts the same units.

**“Your CTR went up but clicks per user fell. What happened?”** There are fewer impressions. Perhaps bad items are no longer shown, or the page is slower. I look at both parts and decide by clicks or, better, by satisfied visits per user.

**“How do you get results faster without more traffic?”** I subtract what was known before the test. I compare only those who could be affected. I choose a less noisy metric. And I plan several looks, so that a large effect ends the test early.

**“What is sample ratio mismatch and why does it matter?”** The groups do not have the planned sizes, by more than chance. Then people are missing, and the missing ones are usually special. The effect cannot be trusted, however large the test is. I look for the step at which they disappear.

**“How do you test a change in a two-sided marketplace?”** First I ask what is scarce. If customers take the same offers from each other, I draw regions or blocks of time, or both sides. A small test by customers shows how strong the influence is.

**“When would you use difference-in-differences?”** If a change came to some places and not to others, without a draw. It assumes that both would have developed equally. I check the time before, and I know that this is no proof for the time after.

**“The p-value is 0.20. Has the change no effect?”** I cannot say this. I look at the interval. If it contains gains that would matter, the test was too small. If it contains only tiny values, the effect is small enough to ignore.

**“Why not just compare users of the feature with non-users?”** They are different people. I compare all assigned users, and from this I can calculate the effect of the use if the offer alone does nothing.

**“A/B test or bandit?”** A test if I want a reliable number and a lasting decision. A bandit if the choice is short-lived, the result is quick, and losing customers to the worse version is expensive.

## Hard interview questions with worked answers

**Q1 (novelty). “A new feed ranker shows +3% engagement in week one, +1% in week two and −0.5% in week four. What do you conclude?”** The average of the test is positive, and the answer is still no. I sort users by days since their first contact. If each group of users starts high and falls, it is novelty. I also look at new users, who cannot feel novelty. Then I exclude a change in the outside world: did the control group move, and did another launch happen? For the decision I use the later level, with its interval, and satisfaction. If it is uncertain, I keep the test running for a part of the users.

**Q2 (interference). “A user-level A/B test of a ride-hailing pricing change shows riders in treatment get shorter waits. Is that the effect of the policy?”** Not necessarily. Both groups share the drivers. If the new price makes treated riders order less, more drivers are free for everybody, so the control group also improves, and the test shows too little. If the price attracts drivers to treated riders, the control group loses, and the test shows too much. I would change the price for a whole city in blocks of time and measure finished rides, waiting times and the income of the drivers.

**Q3 (power). “The team wants to detect a 0.5% relative change in revenue per user, which has a coefficient of variation of 5. How many users are needed, and what can you do?”** The coefficient of variation is the standard deviation divided by the mean. So $n\approx16\cdot5^2/0.005^2=16$ million per group. This is too many for most products. Capping the largest values may bring the 5 down to 3, which gives 5.8 million. A correlation of 0.7 with old purchases halves this to 2.9 million. If only a third of the users can be affected, we compare only these. And I ask whether 0.5 percent is really the smallest gain that matters.

**Q4 (OPE). “Can off-policy evaluation replace the A/B test for a new recommender?”** Only for a first selection. It needs the logged probabilities, and the old system must sometimes have shown what the new one wants to show. For very different systems, a few log entries get enormous weights. And the log does not contain how users would change over time. I use it to remove weak candidates and compare its forecasts with later tests.

**Q5 (monitoring). “Product wants to look at the dashboard every day and stop as soon as it is significant. Give them a valid procedure.”** I separate two wishes. For harm, they may look at any time, with a test that is valid at any time. For success, we plan about five looks with strict early limits. This costs almost no power and saves about 20 percent of the time if the effect is real. The daily look with 1.96 would call 28 percent of the useless changes a success in our simulation. I also tell them that an effect that stopped a test early is probably overestimated.

**Q6 (marketplace). “Should we randomize buyers or listings for a ranking change?”** It depends on what is scarce. With many free listings, buyers do not disturb each other, and I draw buyers. With few, treated buyers take listings from the others, and drawing listings is better. In our model, the wrong choice doubles the effect in each case. If this changes during the day, I use regions, blocks of time, or draws on both sides.

**Q7 (portfolio). “Our launched experiments claimed 8% total revenue lift last year, but revenue grew 3%. Why?”** The main reason is selection. We launch what looked good, so chance has helped each launched result. In our simulation the claims were twice the truth. Other reasons are novelty that has faded, launches that take from each other, and a market that would have fallen without them. So 3 percent growth alone does not prove small effects. I would shrink the estimates with the experience of all tests and compare them with a holdout.

**Q8 (diagnosis). “Conversion is 5.0 percent. We hoped for +7 percent relative. The test shows a significant −2 percent. 80,000 users come per day. How large should the test have been, and what do you do now?”** *(Reported: Thumbtack, PracHub, 2025.)* From 5.00 to 5.35 percent with 80 percent power, I need $7.85\cdot(0.0475+0.0506)/0.0035^2\approx63{,}000$ users per group. If 10 percent are lost, 72,000 per day remain, so this takes less than two days. We should still run it for one or two weeks.

For the negative result, I first doubt the test. Is the split right? Do both groups log the same way? Was the loading time worse? Then I look at the days: a constant loss from the first hour looks like an error, and a loss that shrinks looks like learning. Then I look at groups by country and device. If one browser has all the loss, it is a bug. Did somebody stop at a bad moment? If all is in order, the change is worse, and I do not launch. I repair and repeat only if I have found a concrete cause.

**Q9 (no switchback). “We want to know what happens if customers get a car sooner. You cannot use a switchback. What do you do?”** *(Reported: Uber, PracHub, 2026.)* First I separate two things: the *displayed* waiting time and the *real* one. If only the display changes, I can draw riders. But a wrong display is a promise that we break, so I would test it only within honest limits, such as different rounding.

The real waiting time needs more drivers or a better dispatch. This affects everybody in the city. So I would draw cities or separate districts, choose pairs of similar cities, and subtract their earlier values. With few cities, I would use a synthetic control and test by permutation: how large is the “effect” in cities where nothing happened? As a further source I would look for lucky pushes. For example, a request that arrives just before or just after a driver becomes free gets a different waiting time almost by chance. I would name the assumption for each method and see whether they agree.

**Q10 (language models). “How would you test two prompts for a support assistant that is in use?”** *(Listed on PracHub without a company, 2026.)* I draw users, because one conversation must not switch, and because users learn. The primary metric is “solved and not returned within three days”. Guardrails are cost, waiting time, handovers and safety. If a model judges the conversations, people check a random sample from both groups without knowing the group, because the judge may prefer one style. A judge with 90 percent hits and 20 percent false hits shrinks the difference to 70 percent, so I need twice the users. I calculate one number per user. Before the test I remove weak prompts on stored conversations, so that five candidates become two.

**Q11 (shared learning). “A new recommender explores more. In the A/B test it loses. The research team says that the test is unfair. Are they right?”** They can be. If both systems learn from the same clicks, the old one profits from the discoveries and does not pay for them. In our simulation, such a test showed −0.02, while a complete change would have brought +0.15. I would let each system learn only from its own users, with equal group sizes, and run it for several training rounds. But the claim must be tested and not only believed. If the new system also loses with separate data, it is worse.

**Q12 (participation). “We drew tasks at random and compared them with and without an AI tool. Still the result may be wrong. Why?”** The draw makes the comparison fair for the tasks that were handed in. If people leave out exactly those tasks that they do not want to do without the tool, these tasks are missing, and the result describes the rest. Other problems: tasks without the tool are given up more often, time is measured badly when several things run at once, and people behave differently because they know their group. I would collect the tasks before anybody knows the draw, count how many are withdrawn, and report the range that the missing ones could produce.

## Exercises

**Exercise 96.1.** A metric has standard deviation 4 per user. How many users per arm are needed to detect a change of 0.05 at 5% significance and 80% power?

*Solution.* $16\cdot4^2/0.05^2=102{,}400$ per group. The factor 16 is a rounded $2\cdot2.80^2=15.7$, which gives about 100,500.

**Exercise 96.2.** A pre-period covariate has correlation 0.6 with the outcome. By what factor does CUPED reduce the required sample size?

*Solution.* The variance is multiplied by $1-0.6^2=0.64$. The number of users is proportional to the variance, so 36 percent fewer are needed.

**Exercise 96.3.** A cluster experiment uses 200 clusters of 500 users with intracluster correlation 0.02. What is the design effect and the effective sample size?

*Solution.* The design effect is $1+499\cdot0.02=10.98$. The 100,000 users are worth $100000/10.98\approx9{,}100$ independent ones. With twice as many users per cluster, it would be only 9,500. With twice as many clusters, it would be 18,200.

**Exercise 96.4.** Treated cities' bookings rose from 100 to 120 per day after a change, untreated cities' from 80 to 90. What is the difference-in-differences estimate, and what must hold?

*Solution.* $(120-100)-(90-80)=10$ bookings per day. Without the change, both groups must have risen by the same *number*. If they would have risen by the same *percentage*, the expected value is $100\cdot90/80=112.5$, and the effect is only 7.5. So the choice of the scale matters, and it must be justified.

**Exercise 96.5.** With $\sigma=1$ and $\tau=0.02$, what value of $S_n$ makes the mixture likelihood ratio reach 20 at $n=10{,}000$?

*Solution.* $n\tau^2=4$, so the factor in front is $1/\sqrt5=0.447$. The exponential must be $20/0.447=44.7$, and its logarithm is 3.80. From $0.0004\thinspace S^2/(2\cdot5)=3.80$ follows $S=308$. This is $308/100=3.08$ standard errors.

**Exercise 96.6.** A pre-period prediction has correlation 0.7 with the outcome. How many users does CUPAC save for a fixed MDE?

*Solution.* The factor is $1-0.49=0.51$. So about 49 percent of the users are saved.

**Exercise 96.7.** Estimates have standard error 1 and true effects are drawn from $N(0,0.5^2)$. What is the posterior mean of an effect estimated at 2.5?

*Solution.* The weight of the measurement is $0.25/(0.25+1)=0.2$, so the best estimate is 0.5. If our ideas were usually much better, with a spread of 2, the weight would be $4/5$ and the estimate 2.0. The same measurement means different things in different companies.

### More practice, from easy to hard

All questions, numbers and solutions below are ours. The label “interview topic” marks subjects that public interview reports or guides name.

**Exercise 96.8 (easy).** Use the table with the four customers. What does the test show if customers 1 and 3 get the new version? What if 2 and 4 do?

*Solution.* First case: $(12+18)/2-(0+10)/2=10$. Second case: $(5+10)/2-(10+20)/2=-7.5$. The mean of these two opposite choices is 1.25, the true effect.

**Exercise 96.9 (easy).** Conversion rises from 4.0 to 4.2 percent. Give the absolute and the relative change. How many more buyers are there among 50,000 visitors?

*Solution.* 0.2 percentage points, or 5 percent relative. These are 100 more buyers.

**Exercise 96.10 (easy).** You test 10 independent metrics without any effect. What is the probability of at least one significant result at 5 percent? What is it with Bonferroni?

*Solution.* $1-0.95^{10}=40$ percent. With the limit 0.5 percent per metric it is $1-0.995^{10}=4.9$ percent.

**Exercise 96.11 (easy).** The plan is 50 to 50. The log shows 10,150 and 9,850. Is this suspicious?

*Solution.* $150^2/10000\cdot2=4.5$. A value this large occurs by chance in about 3.4 percent of the tests. This is a hint and not a proof. Platforms use a stricter limit, such as 0.1 percent, because thousands of tests are checked. With ten times as many users and the same shares, the value would be 45, and this would be a clear fault.

**Exercise 96.12 (easy).** Every page view is assigned at random to one of two versions. What goes wrong when you test a new menu?

*Solution.* A visitor sees the menus in turn. This confuses, and nobody can get used to the new one. Effects on the following pages belong to both versions. Assign the visitor and not the view.

**Exercise 96.13 (medium).** A dashboard computes a request-level standard error with ten million rows, although the version was drawn in eight pairs of time blocks. What is the main mistake?

*Solution.* It treats the requests as ten million independent draws, but there were eight. More requests make the result of each block more precise. They do not make the number of blocks larger, and they do not remove carryover.

**Exercise 96.14 (medium).** The randomization test of a switchback gives a small probability. Is it proved that the permanent launch brings 2.25 points?

*Solution.* No. The test excludes “no effect in any block”. The value 2.25 has its own uncertainty and holds for these hours. After a launch, drivers and customers adapt.

**Exercise 96.15 (medium).** The new group bought 1.0 more before the test and buys 1.5 more during it. The standard deviations are 10 before and 12 during the test, and the correlation is 0.5. Calculate the CUPED estimate and the remaining variance.

*Solution.* $\theta=0.5\cdot12/10=0.6$. The estimate is $1.5-0.6\cdot1.0=0.9$. The remaining variance is $1-0.25=0.75$ of the original.

**Exercise 96.16 (medium).** 60 percent of the people who were offered a course take part. After a year, the offered group earns 90 more per month than the others. What is the effect of the course for those who took part? Which conditions do you need?

*Solution.* $90/0.6=150$. Nobody without an offer may take the course, and the offer alone must not change anything. If 10 percent of the others found the course themselves, the difference in participation is only 0.5, and the result is $90/0.5=180$ for those who take part because of the offer.

**Exercise 96.17 (medium).** A slowdown must stay below 10 milliseconds. You measure 4 with a standard error of 3. Is the limit shown at 95 percent, one-sided? How small must the standard error be?

*Solution.* $4+1.645\cdot3=8.9$, which is below 10. So yes. In general, it must be below $(10-4)/1.645=3.6$. “Not significantly slower” would have been the wrong question, although the answer is also yes ($4/3=1.33$).

**Exercise 96.18 (medium).** Limits for five p-values with Benjamini–Hochberg at 10 percent: 0.015, 0.018, 0.070, 0.075 and 0.500. Which are accepted?

*Solution.* The limits are 0.02, 0.04, 0.06, 0.08 and 0.10. The fourth, 0.075, is below 0.08, so the first four are accepted. The third is accepted although 0.070 is above its own limit of 0.06. The last value below its limit decides.

**Exercise 96.19 (medium).** You play the coin game with the factors 1.2 and 0.8 and see eight heads and two tails. How much money do you have? Is the coin unfair by the rule with 20? How many heads in a row would be enough?

*Solution.* $1.2^8\cdot0.8^2=2.75$. This is far from 20. For heads only, $1.2^k\ge20$ needs $k=17$. The bet was made for a coin with 60 percent heads. A bet for 90 percent, with factors 1.8 and 0.2, would need only six heads in a row, but it is ruined by a few tails. This is why one mixes bets.

**Exercise 96.20 (medium).** A market has 80 rooms and 100 customers. 60 percent want one with the old page and 75 percent with the new one. What are the true effect and the result of an even test? What changes with 60 rooms?

*Solution.* With 80 rooms, everybody who wants a room gets one, even at 75. The true effect is 15 points. In the test, $37.5+30=67.5$ rooms are wanted, which is no problem, and the result is 15 points. With 60 rooms, the true effect is 0, because 60 are sold in both cases. In the test, 67.5 people want 60 rooms, so 89 percent of them are lucky. The groups have 66.7 and 53.3 percent, and the test shows 13.3 points.

**Exercise 96.21 (medium).** A log contains: A with probability 0.5, clicked; B with probability 0.5, not clicked; A, clicked; B, clicked. Estimate a rule that always shows A with IPS and with the self-normalized version.

*Solution.* The weights are $1/0.5=2$ for A and 0 for B. IPS gives $(2+0+2+0)/4=1.0$, and the self-normalized version $4/4=1.0$. Only the two entries with A count. With so few entries, the result means nothing, but the way is right.

**Exercise 96.22 (medium).** A judge recognizes 80 percent of the good answers and also accepts 30 percent of the bad ones. It reports 55 percent for the old and 60 percent for the new version. What are the true rates and the true difference? Which assumption is made?

*Solution.* The report is $0.3+0.5p$, where $p$ is the true rate. So $p=(0.55-0.30)/0.5=0.50$ and $p=0.60$. The true difference is 10 points instead of 5. The assumption is that the judge makes the same errors in both groups. If the new version writes longer answers and the judge likes length, this is wrong.

**Exercise 96.23 (hard).** Derive the number of users per group if the new version gets only a share $q$ of all $N$ users. How many more users in total does 90 to 10 need than 50 to 50?

*Solution.* The variance is $\sigma^2/(qN)+\sigma^2/((1-q)N)=\sigma^2/(Nq(1-q))$. For $q=0.5$ the denominator has 0.25, for $q=0.1$ it has 0.09. So we need $0.25/0.09=2.78$ times as many. For 1 percent it would be 25 times.

**Exercise 96.24 (hard).** Show that the average of the IPS estimate is right if the logged probabilities are right and never zero. Where does the proof use “never zero”?

*Solution.* For one entry, the average over the old choices is the sum over all items $a$ of $\mu(a)\cdot\pi(a)/\mu(a)\cdot r(a)$. The $\mu(a)$ cancels, and what remains is the sum of $\pi(a)r(a)$, the value of the new rule. If $\mu(a)=0$ for an item with $\pi(a)>0$, this item never occurs in the sum. Its part $\pi(a)r(a)$ is missing, and no other weight replaces it.

**Exercise 96.25 (hard).** A true effect is one standard error large. It is launched if the measured value is above 1.96. Calculate the probability and the average measured value of the launched tests. Use: for a standard normal number, the average above $a$ is $\varphi(a)/P(z>a)$, where $\varphi$ is the density.

*Solution.* The noise must be above 0.96. This has the probability 0.169. The density is $e^{-0.96^2/2}/\sqrt{2\pi}=0.252$. So the noise is $0.252/0.169=1.49$ on average, and the measured value is 2.49. The claim is two and a half times the truth.

**Exercise 96.26 (hard).** In a test, a third of all sessions use the new search. The new group has 2 percent more revenue, with a standard error of 1.5 percent. A colleague calculates “6 percent for users of the search, so it is significant”. Judge this.

*Solution.* Dividing by one third is allowed if the offer alone does nothing. But the standard error is divided by one third too. It becomes 4.5 percent. The ratio is $6/4.5=1.33$, just as before with $2/1.5$. The division changes the scale and not the evidence. More evidence comes from comparing only sessions in which the search could have been used, in *both* groups, because then the noise of the others is gone.

**Exercise 96.27 (hard, interview topic).** Revenue per user rises by 1.5 percent and is significant. The share of users who come back after 28 days falls by 0.4 percent, with an interval from −1.0 to +0.2. What do you recommend?

*Solution.* Not a launch for everybody yet. The guardrail is not shown to be safe, because the interval still contains a loss of 1 percent. What would this cost? If a user who does not return means the loss of a year of revenue, 1 percent fewer returning users can cost more than 1.5 percent gain. So first calculate which loss would cancel the gain. If the interval reaches it, continue the test or increase it until the question is decided. Meanwhile, look at *where* the revenue comes from. More advertising or higher prices would explain both changes, and then the danger is real.

**Exercise 96.28 (hard, interview topic).** Users of the new version write 10 percent more posts. Their friends in the control group read more and also write 4 percent more than they would without the test. What does the user-level test show? What could a full launch bring? Design a better test.

*Solution.* The test shows $1.10/1.04-1=5.8$ percent. A full launch could bring more than 10, because treated users would also be influenced by their friends. Divide the network into groups with few connections to the outside, and give each group one version. Analyse whole groups. The effect of the friends can be measured in addition: in some groups, treat only half of the people, and compare the untreated ones there with people in untreated groups.

**Exercise 96.29 (hard, programming, interview topic).** Write the assignment function for a test platform. What must it guarantee, and how do you test it?

*Solution.* Input: the user, the name of the layer, and for each test its range of numbers and its shares. Calculate a hash of “layer : user”, take the rest after division by 1,000, and look up the test with this number. Then calculate a *second* hash of “test : user” for the version. With only one hash, the version would depend on the position in the layer. Tests: the same user always gets the same result, also on another server. The shares are right for 100,000 invented users, checked with the chi-square sum. The versions of two layers are independent: count all four combinations. When the share grows from 5 to 25 percent, everybody who had the new version keeps it. An unknown test returns the old version and writes an error.

**Exercise 96.30 (hard, design).** You can run 40 tests per year with 80 percent power, or 80 tests with 50 percent power. 10 percent of your ideas have a useful effect of the size for which the tests are planned. Compare the discoveries and the false alarms (2.5 percent of the useless ideas appear as gains). Which other points matter?

*Solution.* With 40 tests, there are 4 good ideas, of which 3.2 are found, and $36\cdot0.025=0.9$ false gains. With 80 tests, there are 8 good ideas, of which 4 are found, and 1.8 false ones. So more tests find more, although each is weaker. The share of false launches rises from 22 to 31 percent, and the claimed effects are more exaggerated, because weak tests need more luck. If a false launch is cheap, prefer more tests. If each launch makes the software harder to maintain, prefer fewer and stronger ones. And ask whether there are really 80 ideas of the same quality.

### Check the small calculations of this chapter

The next program repeats the calculations that we did by hand. If a number in the text were wrong, one of the tests would fail.

```python
# The small hand calculations of this chapter.
import math, itertools
import numpy as np
from scipy import stats
near = lambda x, y, tol=6e-3: np.allclose(x, y, atol=tol, rtol=0)
N = stats.norm; s = math.sqrt
Y0, Y1 = np.array([10, 0, 20, 10]), np.array([12, 5, 18, 10])
diff = {c: Y1[list(c)].mean() - np.delete(Y0, c).mean() for c in itertools.combinations(range(4), 2)}
assert np.mean(list(diff.values())) == 1.25 == (Y1 - Y0).mean() and [diff[0, 1], diff[0, 2], diff[1, 3]] == [-6.5, 10, -7.5]
assert near(10.3 - 10.7, -.4) and near([400 / 60, 1 - .95 ** 20, 1 - .95 ** 10, 1 - .995 ** 10], [6.67, .64, .40, .049])
y, x = np.array([10, 10, 20, 40]), np.array([1, 3, 2, 2]); d = x - .1 * y
assert near(d, [0, 2, 0, -2]) and near([s(d.var(ddof=1) / 4) / 20, s(.09 / 80)], [.041, .034], 6e-4)
# Sizes of tests.
z = lambda p: N.ppf(p); size = lambda v, D, pw=.8: (z(.975) + z(pw)) ** 2 * v / D ** 2
assert near([z(.975) + z(.8), 2 * 2.8 ** 2, 2 * (z(.975) + z(.9)) ** 2], [2.80, 15.68, 21.0], .02) and round(size(2 * .0475, .001) / 1e3) == 746
a, b = size(.05 * .95 + .0535 * .9465, .0035), size(.12 * .88 + .126 * .874, .006, .9); assert near([a / 1e3, b / 1e3], [63, 63], .3) and near([2 * b / 5e4, 2 * a / 72000], [2.52, 1.75], .02)
assert near([1 + 1.645 * 1.5, 1 + 1.645 * 4, 4 + 1.645 * 3, 6 / 1.645], [3.47, 7.58, 8.94, 3.65]) and near([s(100 / 500 * 2), s(1 + 1 / 9), (10 / 9) / .4, .25 / .0099], [.632, 1.054, 2.78, 25.25])
def bh(p, q): p = np.array(p); ok = np.where(p <= q * np.arange(1, len(p) + 1) / len(p) + 1e-12)[0]; return 0 if len(ok) == 0 else ok[-1] + 1
assert bh([.001, .012, .021, .04, .3], .05) == 4 and bh([.015, .018, .07, .075, .5], .1) == 4
assert near([600 ** 2 / 5e4 * 2, 150 ** 2 / 1e4 * 2], [14.4, 4.5]) and near([stats.chi2.sf(14.4, 1) * 1e4, stats.chi2.sf(4.5, 1)], [1.48, .034], .01) and near(100 * 5 / 99, 5.05)
assert near([.72 / .7, 90 / .6, 90 / .5], [1.03, 150, 180])
# Looks, games, adjustment.
assert near([2.04 * s(5 / k) for k in range(1, 6)], [4.56, 3.23, 2.63, 2.28, 2.04]) and near([1.2 ** 8 * .8 ** 2, ln := math.log(20) / math.log(1.2), math.log(20) / math.log(1.8)], [2.75, 16.43, 5.10])
S = s(math.log(20 * s(5)) * 10 / .0004); assert near([S / 100, math.exp(.0004 * S ** 2 / 10) / s(5)], [3.08, 20])
th = np.linspace(-.3, .3, 200001); g = np.exp(th * S - 1e4 * th ** 2 / 2 - th ** 2 / .0008) / (.02 * s(2 * math.pi)); assert near(g.sum() * (th[1] - th[0]), 20)
assert near([.3 - .8 * .2, 1 - .7 ** 2, 1 - .8 ** 2, 1 - .36, 1.5 - .5 * 12 / 10], [.14, .51, .36, .64, .9]) and 1 + 16 == 17
# Markets, clusters, switchback, quasi-experiments.
def rooms(n, old, new): w1, w0 = 50 * new, 50 * old; luck = min(1, n / (w1 + w0)); return min(n, 100 * new) - min(n, 100 * old), 100 * (new - old) * luck
assert near(rooms(60, .7, .9), [0, 15]) and near(rooms(80, .6, .75), [15, 15]) and near(rooms(60, .6, .75), [0, 13.33]) and near(60 / 67.5, .89)
eff = lambda n, m, r: n / (1 + (m - 1) * r); assert near([eff(1e5, 500, .02) / 1e3, eff(2e5, 1000, .02) / 1e3, eff(2e5, 500, .02) / 1e3], [9.1, 9.53, 18.2], .02)
assert near([1 + 1749 * .003, eff(7e5, 1750, .003) / 1e3, 1 + 3499 * .003, eff(1.4e6, 3500, .003) / 1e3, 400 / .003 / 1e3, 126 * .7], [6.25, 112, 11.5, 121.8, 133.3, 88.2], .1)
v = np.array([2, 3, 1, 2, 4, 2, 3, 1.]); allm = [abs(np.dot(sg, v)) / 8 for sg in itertools.product([1, -1], repeat=8)]
assert v.mean() == 2.25 and near([v.std(ddof=1), v.std(ddof=1) / s(8)], [1.04, .366]) and sum(m >= 2.25 for m in allm) == 2
naive = 44 / 100 - 16 / 100; w1 = (40 / .8 + 4 / .2) / 200; w0 = (8 / .2 + 8 / .8) / 200; assert near([naive, w1 - w0], [.28, .10]) and near(120 - 112.5, 7.5)
assert near(s(1.2 ** 2 + 1.5 ** 2), 1.92) and near([.01 * 20, .15 * 20], [.2, 3])
# Old logs, judges, tasks, ramps, shrinkage.
w, r, q = np.array([.5, .5, .5, 3]), np.array([1, 0, 1, 1]), np.array([.6, .6, .6, .7]); dr = .4 * .6 + .6 * .7
assert near([w @ r / 4, w @ r / w.sum(), dr, dr + w @ (r - q) / 4], [1, .889, .66, .91])
rep = lambda p, h=.9, f=.2: h * p + f * (1 - p); assert near([rep(.6), rep(.64), rep(.64) - rep(.6), 1 / .49], [.62, .648, .028, 2.04], 5e-4 * 2) and near([(.55 - .3) / .5, (.6 - .3) / .5], [.5, .6])
assert near([s(.2356 / 1e4 + .13 / 400), s(.24 / 400)], [.0187, .0245], 1e-4) and near([10 / 3, 1 - 10 / 12], [3.33, .167]) and near([110 / 600, 190 / 1400, 110 / 600 - 190 / 1400], [.183, .136, .047])
p = N.sf(.96); assert near([p, N.pdf(.96), 1 + N.pdf(.96) / p], [.169, .252, 2.49]) and near([.25 / 1.25 * 2.5, 4 / 5 * 2.5], [.5, 2])
assert near([16 * 25 / .005 ** 2 / 1e6, 16 * 9 / .005 ** 2 / 1e6, 16 * 9 / .005 ** 2 / 1e6 * .51], [16, 5.76, 2.94]) and near(1.1 / 1.04 - 1, .058)
assert near([4 * .8, 36 * .025, 8 * .5, 72 * .025, .9 / 4.1, 1.8 / 5.8], [3.2, .9, 4, 1.8, .22, .31]) and near([2e9 / 86400 / 1e3, 2e9 * 100 / 1e9], [23.1, 200], .06)
m, sd = .3, .4; loss = sd * (N.pdf(m / sd) - m / sd * N.sf(m / sd)); assert near([N.cdf(m / sd), loss, loss + m], [.773, .0525, .3525], 6e-4) and near([s(14), 3 / s(1e5) * 100], [3.74, .949])
assert near([25 / 150, 56 / 80, 63 / 90, 56 - 73, 76 - 63], [.167, .7, .7, -17, 13]) and near((1 + 1.3 * 5) - (2 + 5), .5) and (1 + 13) - 12 == 2
ucb = lambda k, n: (k / n, 2 * s(k / n * (1 - k / n) / n)); assert near([sum(ucb(50, 1000)), sum(ucb(3, 50)), ucb(50, 1000)[1], ucb(3, 50)[1]], [.0638, .127, .0138, .067], 6e-4)
se = .6 * s(2 / 105000); assert near(16 * .36 / .008 ** 2, 90000, 1) and near(2 * 400 ** 2 / 22500, 14.2, .03) and near([se, .005 - 1.96 * se, .005 + 1.96 * se], [.0026, -.0001, .0101], 5e-5)
assert near([.8 * se, .0052 - 1.96 * .8 * se, .0052 + 1.96 * .8 * se], [.0021, .0011, .0093], 5e-5) and near([.0052 / .205, .0011 / .205, .0093 / .205], [.025, .005, .045], 6e-4) and near(20 + 1.645 * 6, 29.9, .05)
print("all small examples of this chapter: passed")
```

## Fundamentals and follow-up

### Experiments and assignment

**Fundamentals.** A test assigns 1,000 users per group. Outcomes occur for 50 in control and 65 in treatment. Find the absolute rate difference.

**Follow-up.** Only 70% of users assigned treatment actually see the feature. Explain which comparison estimates the effect of assignment.

### Worked solutions

**Fundamentals.** The rates are 5.0 and 6.5 percent, a difference of 1.5 percentage points, or 30 percent relative. The standard error is $\sqrt{0.05\cdot0.95/1000+0.065\cdot0.935/1000}=1.04$ points. So the result is 1.4 standard errors from zero, and the evidence is weak.

**Follow-up.** Compare all users as they were assigned. This is the effect of offering the feature, 1.5 points. If the offer alone does nothing and nobody in the control group can use the feature, the effect for users is $1.5/0.7=2.1$ points. A comparison of users with non-users would compare different kinds of people.

## Further reading

Ron Kohavi, Diane Tang and Ya Xu, *Trustworthy Online Controlled Experiments* (Cambridge, 2020). Diane Tang et al., "Overlapping experiment infrastructure: more, better, faster experimentation" (KDD 2010). Alex Deng et al., "Improving the sensitivity of online controlled experiments by utilizing pre-experiment data" (CUPED, WSDM 2013); Alex Deng, Ulf Knoblich and Jiannan Lu, "Applying the delta method in metric analytics" (KDD 2018). Ramesh Johari et al., "Always valid inference: continuous monitoring of A/B tests" (Operations Research, 2022). Susan Athey et al., "The surrogate index" (2019). Johan Ugander et al., "Graph cluster randomization" (KDD 2013); Iavor Bojinov, David Simchi-Levi and Jinglong Zhao, "Design and analysis of switchback experiments" (Management Science, 2023). Stefan Wager and Susan Athey, "Estimation and inference of heterogeneous treatment effects using random forests" (JASA 2018). Miroslav Dudík, John Langford and Lihong Li, "Doubly robust policy evaluation and learning" (ICML 2011). Chapters 4 and 31 develop the statistical foundations.

*Added for the theory sections (November 2026):* Robbins (1970) and Ville (1939) on mixture martingales and the maximal inequality; O'Brien and Fleming (1979); Lan and DeMets (1983); Johari et al., "Always valid inference" (2015, arXiv:1512.04922); Howard et al., "Time-uniform, nonparametric, nonasymptotic confidence sequences" (Annals of Statistics 2021); Lindon et al., "Anytime-valid linear models and regression adjusted causal inference in randomized experiments" (2022, arXiv:2210.08589); Ramdas et al., "Game-theoretic statistics and safe anytime-valid inference" (2022, arXiv:2210.01948); Lin, "Agnostic notes on regression adjustments to experimental data" (Annals of Applied Statistics 2013); Johari et al., "Experimental design in two-sided platforms: an analysis of bias" (Management Science 2022, arXiv:2002.05670); Bojinov, Simchi-Levi and Zhao, "Design and analysis of switchback experiments" (Management Science 2023, arXiv:2009.00148); Ugander et al., "Graph cluster randomization" (KDD 2013, arXiv:1305.6979); Azevedo et al., "A/B testing with fat tails" (Journal of Political Economy 2020); Efron, *Large-Scale Inference* (2010).

**Primary course material (Appendix E).** [D12: Online experimentation: variance reduction with pre-experiment data (CUPED)](source:D12).

*Added in December 2026.* Read as full pages or detailed summaries: METR, [We are changing our developer productivity experiment design](https://metr.org/blog/2026-02-24-uplift-update/) (February 2026), and the [first study](https://metr.org/blog/2025-07-10-early-2025-ai-experienced-os-dev-study/) (July 2025, search extract); Spotify, [When can LLMs replace humans in A/B tests?](https://engineering.atspotify.com/2026/8/when-can-llms-replace-humans-in-a-b-tests/) (August 2026); Si, [Tackling interference induced by data training loops in A/B tests](https://arxiv.org/abs/2310.17496) (2023); Zhang et al., [Evaluating the surrogate index as a decision-making tool using 200 A/B tests at Netflix](https://arxiv.org/abs/2311.11922) (2023); Bibaut et al., [Learning the covariance of treatment effects across many weak experiments](https://arxiv.org/abs/2402.17637) (2024). Read as an abstract: Brennan et al., [Reducing symbiosis bias through better A/B tests of recommendation algorithms](https://arxiv.org/abs/2309.07107) (2023). Named as the standard reference and not read again: Angelopoulos et al., [Prediction-powered inference](https://arxiv.org/abs/2301.09633) (2023). The questions marked as reported come from PracHub: [power and unexpected results](https://prachub.com/interview-questions/explain-power-drivers-and-resolve-unexpected-a-b-results) and [test of a ranking of professionals](https://prachub.com/interview-questions/design-a-robust-pro-ranking-a-b-test) (Thumbtack), [shorter pickup times without a switchback](https://prachub.com/interview-questions/estimate-the-impact-of-lower-pickup-eta-when-switchback-testing-is-unavailable) (Uber), and [two prompts in production](https://prachub.com/interview-questions/how-would-you-a-b-test-two-llm-prompts-in-production) (no company). Their origin was not verified, and the wording here is ours.

