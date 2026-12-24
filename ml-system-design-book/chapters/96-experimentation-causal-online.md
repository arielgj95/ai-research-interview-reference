# Experimentation, causal inference, and online decisions

A shop tests a new ranking of its products. After two weeks the dashboard says: revenue per customer +4 percent, “significant”. Should the shop launch it?

Not yet. Some customers saw the new ranking on their phone and the old one on their computer. The new page is slower, and some visits ended before they reached the log. Somebody looked at the numbers every morning and stopped the test on the first good day. And both groups bought from the same stock, so what one group bought was missing for the other. Each of these points alone can produce “+4 percent” without any improvement, and the number on the dashboard looks the same in every case.

This chapter explains how to ask such a question so that the answer can be trusted. We begin with what an effect *is*, which is less obvious than it sounds. Then we go through the life of a test: choose what to measure, calculate how many customers are needed, check that nothing is broken, look at it while it runs, and make it more sensitive. After that we treat the hard cases: people who influence each other, effects that take months, models that learn from both groups, language models as products, and situations in which no test is possible at all. At the end we return to the shop and do its test properly, and we design the platform on which such tests run.

## Potential outcomes and the assumptions behind an experiment

### What is an effect?

Take four customers. For each of them there are two numbers: what they would spend with the old ranking and what they would spend with the new one.

| Customer | Old, $`Y(0)`$ | New, $`Y(1)`$ | Effect |
|---|---|---|---|
| 1 | 10 | 12 | +2 |
| 2 | 0 | 5 | +5 |
| 3 | 20 | 18 | −2 |
| 4 | 10 | 10 | 0 |

These numbers are called the **potential outcomes**, because each of them could happen. The effect for a customer is the difference of the two, and the average effect is $(2+5-2+0)/4=1.25$. It is called the **average treatment effect** (ATE). The word “treatment” comes from medicine and here means the new version.

In reality nobody ever sees this table. Each customer gets *one* version, so in each row one of the two numbers is missing. We can never observe the effect for a single person. This is the basic difficulty of every question about causes.

A coin solves it on average. Give the new version to two customers chosen at random and compare the means of the two groups. If customers 1 and 2 get it, we see $(12+5)/2=8.5$ for the new version and $(20+10)/2=15$ for the old one, a difference of $-6.5$. This is far from the truth. But this was only one of the possible draws. There are six ways to choose two of four customers, and the first lines of the next program calculate all of them.

```python
import itertools
import numpy as np
old, new = np.array([10, 0, 20, 10.]), np.array([12, 5, 18, 10.])         # the table that nobody ever sees in reality
results = {}
for treated in itertools.combinations(range(4), 2):                       # every possible draw of two customers
    t = np.isin(range(4), treated); results[tuple(i + 1 for i in treated)] = float(new[t].mean() - old[~t].mean())
print("result of each possible draw:", results); print(f"their average {np.mean(list(results.values())):.2f}, true effect {(new - old).mean():.2f}")

# Many views of few customers. There is no effect; how often does a test at 5 percent say "significant"?
unit = np.random.default_rng(9601)
def false_alarms(customers, days, repetitions=2000):
    wrong = right = 0
    for _ in range(repetitions):
        habit = unit.normal(0, 1, (2, customers, 1)); y = 5 + habit + .3 * unit.normal(size=(2, customers, days))      # 2 groups; every customer has a habit
        d = y[1].mean() - y[0].mean()
        rows = np.sqrt(sum(g.var(ddof=1) / g.size for g in y)); persons = np.sqrt(sum(g.mean(1).var(ddof=1) / customers for g in y))
        wrong += abs(d) > 1.96 * rows; right += abs(d) > 1.96 * persons
    return wrong / repetitions, right / repetitions
for customers, days in ((100, 1), (100, 14), (100, 60)):
    w, r = false_alarms(customers, days); print(f"{customers} customers per group, {days:2d} days: false alarms {w:.0%} if rows are counted, {r:.0%} if customers are counted")
```

The six results are $-6.5$, 10, 1, 1.5, $-7.5$ and 9. Single draws are terrible, and yet their average is exactly 1.25, the true effect. The reason is simple. Each customer is in the new group in three of the six draws, so on average the mean of the new group is the mean of *all* $Y(1)$. The same holds for the old group and $Y(0)$. A randomly chosen group is a fair sample of everybody. So random assignment gives an estimate that is right on average, and with many customers the single result is also close to this average. How close, we will calculate soon.

Compare this with the popular “before and after”. Revenue was 100 last month, and it is 105 now with the new ranking. Is that +5 percent? Without the change it might have been 110, because of a holiday. Only a group that lives through the same days *without* the change can show this.

The question about an effect also differs from **prediction**. A model can predict very well who will buy. This does not tell us whom a coupon would *change*. The best customer may buy in any case, and then the coupon is a present.

### Three things that must hold

The coin does its work only under three conditions.

**Each unit stays in its group.** If a customer sees the new version at noon and the old one in the evening, their purchases belong to neither. The two groups become more similar, and the measured difference becomes smaller than the real one.

**Nobody influences the other group.** The result of a customer must depend only on their *own* version. This fails when customers share a stock, drivers or a budget, or when they talk to each other. In the literature this belongs to the **stable unit treatment value assumption** (SUTVA). The word **interference** names its violation.

**We count what we randomized.** This is the condition that is violated most often without anybody noticing. If we assign customers and then count page views, the views of one customer are similar to each other. A thousand views of ten customers are not a thousand independent observations. Take the extreme case: ten customers behave in exactly the same way on each of 14 days. The table has 140 rows, but we know only ten things, each written down 14 times. A standard error falls with the square root of the number of observations, so the one from 140 rows is too small by a factor of $\sqrt{14}=3.7$.

The second part of the program shows the consequence. There is no effect at all, and each customer has a personal habit. With 14 days of data, a calculation that counts rows says “significant” in 58 percent of the tests, although 5 percent are intended. With 60 days it is 78 percent. More data make the error *worse*. A calculation that counts customers stays at 5 percent in every case.

So the simplest repair is to add up the rows of each customer first and then to calculate with one number per customer. If a regression needs the single rows, use **clustered standard errors**. They add up the errors of all rows of a customer before squaring them, so that similar rows no longer count as independent. If the rows are similar within customers *and* within sellers, both must be taken into account.

### Which unit?

The unit that we draw can be a click, a visit, a customer, a shop, or a city for one hour. A smaller unit gives more observations and therefore more precision. A larger one keeps those together who influence each other. So the rule is: take the smallest unit for which the three conditions hold.

For a change of the page, this is the customer. If customers use several devices, use the login and not the device. For a conversation with an assistant, the smallest sensible unit is the whole conversation, because the first answers influence the later ones. If people *learn* how to use the assistant from one conversation to the next, take the person.

## The experimentation platform

A large company runs hundreds of tests at the same time. Figure 96.1 shows the parts of the system that makes this possible.

![Figure 96.1. An experimentation platform. Hash-based assignment in layers gives stable, independent randomization for concurrent experiments; exposure logs and outcome events are joined into per-unit metrics; the analysis service runs validity checks before reporting effects with confidence intervals.](../diagrams/sd-experimentation-platform.pdf)

**Assignment.** We could draw a random number for each customer and store it. But then each page request would have to look it up. A **hash** is simpler. It turns a text into a number that looks random but is always the same for the same text. Take the text “ranking test 17: customer 8412”, calculate the hash, and take the rest after a division by 1,000. This is a number from 0 to 999. Below 500 means old, and the others get the new version. No storage is needed, every server comes to the same result, and the same customer always gets the same version.

Why must the name of the test be part of the text? Without it, customer 8412 would get the same number in every test. The same people would always be in the “new” group, and the effect of the last test would still be visible in the groups of the next one.

**Layers.** Two tests that change the same thing, for example two different rankings, must not meet in one customer. They are put into the same **layer** and share its customers: one test gets the numbers 0 to 499, the other 500 to 999. A test of the button colour has probably nothing to do with the ranking. It goes into *another* layer with its own hash. Then each customer takes part in both tests, and the groups of one are spread evenly over the groups of the other. If half of the “new ranking” group also gets the new colour, and half of the “old ranking” group too, then the colour cannot create a difference between the rankings. In this way all tests can use all customers (Tang et al., 2010).

If we expect that two changes influence each other, we can test all four combinations on purpose. This is a **factorial design**. Suppose that revenue is 10.0 without both, 10.4 with the ranking alone, 10.3 with the page alone, and 10.3 with both. If the effects simply added up, we would expect $10.0+0.4+0.3=10.7$ for both together. The difference between what we see and what we expected is the **interaction**, $10.3-10.7=-0.4$. The two changes disturb each other.

**Exposure.** The assignment says what a customer *should* get. The **exposure log** says when a customer really met the changed place. It stores the customer, the test, the group, the time and the version of the software. The difference matters: a customer who never opened the search page cannot have been influenced by the new ranking.

**Measures and analysis.** The events, such as purchases, are joined with the groups. Late events must be waited for (Chapter 72). The definition of each measure has a version. If somebody changes the query in the middle of the test, all days must be calculated again for both groups.

## Metrics

### Three kinds

Not all numbers of a test have the same role, and one should say *before* the start which has which. The **primary metric** decides. There is only one, and it is written down. **Guardrail metrics** must not get worse: time to load, errors, complaints, cancellations, safety. **Diagnostic metrics** decide nothing. They help to explain what happened, for example clicks per position.

How does one choose the primary metric? There are two wishes that pull in different directions. It should be close to what the company really wants, and it must move within the time of the test. “Customers who still buy after a year” is what we want, and it cannot be seen in two weeks. “Clicks” move quickly, and they can be bought with bad headlines. A good choice lies between, for example “visits that ended with a purchase that was not returned”.

Always say whether a change is **absolute** or **relative**. A rise from 10 to 10.5 percent is half a percentage *point*, or 5 percent relative. Many misunderstandings between teams come from this.

And look at the whole house. A new recommendation box brings 1.00 euro per customer. At the same time the search page loses 0.80, because people now buy through the box what they would have found anyway. The real gain is 0.20. This is called **cannibalization**. It is the reason why the primary metric should count everything that a customer buys and not only what comes through the new box.

### Ratios

The click rate is clicks divided by impressions, and both parts can change. Suppose that the new version shows fewer bad items. Before, there were 5 clicks on 100 impressions, and after there are 4 clicks on 60. The rate has risen from 5.0 to 6.7 percent, and yet the customer clicks *less*. So always read the upper and the lower number together with the ratio.

Ratios have a second problem, their uncertainty. Four customers have these impressions and clicks: 10 and 1, 10 and 3, 20 and 2, 40 and 2. The rate is $8/80=0.10$. If all 80 impressions were independent, the standard error would be $\sqrt{0.1\cdot0.9/80}=0.034$. But we assigned customers, and customers differ in how much they click. We know that we must count customers. The difficulty is that the rate is not a mean of one number per customer. It is a quotient of two sums, and both are uncertain.

The **delta method** solves this with a small trick. For customer $i$ with clicks $x_i$ and impressions $y_i$, calculate how many clicks they have *more than expected*, $d_i=x_i-Ry_i$ with $R=0.1$. The values are $1-1=0$, $3-1=2$, $2-2=0$ and $2-4=-2$. Now we have one number per customer.

Why does this help? Let $R$ be the true rate and $\hat R=\bar x/\bar y$ the measured one, where the bars mean averages over customers. The error is

```math
\hat R-R=\frac{\bar x}{\bar y}-R=\frac{\bar x-R\bar y}{\bar y}=\frac{\bar d}{\bar y}.
```

The upper part is just the mean of the numbers $d_i$. The lower part changes little when there are many customers, so we treat it as fixed. Then the variance is that of a mean of $n$ independent numbers, divided by $\bar y^2$:

```math
\mathrm{Var}(\hat R)\approx\frac{\mathrm{Var}(d)}{n\thinspace\bar y^2}=\frac{\sigma_x^2-2R\thinspace\sigma_{xy}+R^2\sigma_y^2}{n\thinspace\bar y^2}.
```

(The second form multiplies out the variance of $x-Ry$.) For our four customers, $\mathrm{Var}(d)=(0+4+0+4)/3=8/3$ and $\bar y=20$. The standard error is $\sqrt{(8/3)/(4\cdot400)}=0.041$, larger than the naive 0.034.

One can check such formulas without any theory by a **bootstrap**: draw whole customers from the data at random, with repetition, calculate the rate, repeat this many times, and look at the spread. The third program of the laboratory at the end of this chapter compares the three for 20,000 customers. The naive value is 0.00037, while delta method and bootstrap agree on 0.00052. With the naive one, we would believe that we know the rate 40 percent better than we do.

### A few very large customers

A few customers spend a thousand times more than the others. One such person in the new group can create a “gain” that has nothing to do with the ranking. We can **cap** the values, for example count at most 500 euros per customer. Then the noise falls strongly. But we now test the effect on the *capped* revenue and must say so, and the uncapped total is shown next to it. If the change works mainly on the largest customers, capping hides it. A logarithm also tames large values, but it answers a different question, because it measures relative changes. The median says nothing at all if most customers spend zero.

### See how an imbalanced split changes precision

Suppose that the spending of customers has a standard deviation of 10, so its variance is 100. The mean of a group with $n$ customers has the variance $100/n$, and the variances of two independent groups add up. With 500 and 500 customers this is $0.2+0.2=0.4$, so the standard error is 0.63. With 100 and 900 it is $1+0.11=1.11$, and the standard error is 1.05. To get the old precision with the 10 percent split, we need $1.11/0.4=2.78$ times as many customers in total.

The small group determines the precision, and making the large one still larger hardly helps. So a 10 percent group is good for a careful start and bad for the decision.

```python
from fractions import Fraction

equal = Fraction(100, 500) + Fraction(100, 500)
skewed = Fraction(100, 100) + Fraction(100, 900)
assert equal == Fraction(2, 5)
assert skewed / equal == Fraction(25, 9)
```

## Power and the minimum detectable effect

### Deriving the number of customers

“How many users do you need?” is probably the most frequent question on this subject. Many people know the number 16 by heart. It is better to be able to derive it, because interviewers change the assumptions.

A test can fail in two ways. It can see an effect where there is none. We allow this with probability $\alpha$, usually 5 percent. Or it can miss a real effect. The probability of *finding* a real effect is called the **power**, usually 80 or 90 percent.

Suppose that each of two groups has $n$ customers, and one value has the variance $\sigma^2$. Each mean has the variance $\sigma^2/n$, so the difference of the means has the variance $2\sigma^2/n$ and the standard error $\mathrm{SE}=\sqrt{2\sigma^2/n}$. With many customers, the difference follows a normal curve. We call the result significant if it is larger than $1.96\thinspace\mathrm{SE}$ in either direction, because pure chance exceeds this in only 5 percent of the cases.

Now let the real effect be $\Delta$. The measured difference spreads around $\Delta$ with the same standard error. For a normal curve, 80 percent of the values lie above the centre minus $0.84\thinspace\mathrm{SE}$. So in 80 percent of the cases the measured difference is larger than $\Delta-0.84\thinspace\mathrm{SE}$. If this point lies exactly at the limit $1.96\thinspace\mathrm{SE}$, we find the effect in 80 percent of the cases:

```math
\Delta-0.84\thinspace\mathrm{SE}=1.96\thinspace\mathrm{SE}\quad\Longrightarrow\quad\Delta=2.80\thinspace\mathrm{SE}.
```

The real effect must be 2.8 standard errors large. Square this, insert $\mathrm{SE}^2=2\sigma^2/n$, and solve for $n$:

```math
\Delta^2=2.80^2\cdot\frac{2\sigma^2}n\quad\Longrightarrow\quad n=\frac{2\cdot2.80^2\sigma^2}{\Delta^2}\approx\frac{16\thinspace\sigma^2}{\Delta^2}.
```

This $\Delta$ is the **minimum detectable effect** (MDE), and $n$ is the number *per group*. For 90 percent power, 0.84 becomes 1.28, and the factor becomes $2\cdot3.24^2=21$. The formula also shows the most painful fact of testing: half the effect needs *four* times the customers.

Two examples. A conversion of 5 percent should rise by 2 percent relative, so $\Delta=0.02\cdot0.05=0.001$. A yes-or-no value with probability $p$ has the variance $p(1-p)=0.05\cdot0.95=0.0475$. So $n\approx16\cdot0.0475/0.001^2=760{,}000$ per group, and with the exact factor 15.7 it is about 745,000. If we are satisfied with finding 7 percent relative, $\Delta=0.0035$, it is only about 63,000. This second example is a reported question from Thumbtack, and we continue it in the exercises.

The first program of the laboratory calculates the first example and then checks the power by simulation: it invents many tests with this effect and counts how often the result is significant. It is 80 percent, as planned.

### Before the start

Divide the number by the customers per day. If the answer is 90 days and the decision is due next week, the test is impossible in this form. Then look for a more sensitive metric, a larger change, or less noise (below). It is better to say this before the test than after.

If the answer is one day, still run the test for one or two full weeks, because people behave differently on Sundays. A long test of a very popular page also has a limit: the same customers come back, so after some weeks there are hardly any new ones, and the number of customers stops growing.

Choose $\Delta$ by the *decision*. Which gain would pay for the work? With 100 million customers, a gain of 0.01 percent can be “significant” and worth nothing. **Statistical significance** says that chance is a poor explanation. It does not say that the effect matters. So report the interval and compare it with the smallest gain that is worth a launch.

### Showing that nothing got worse

A new version of the software should not change the loading time. The test says: “no significant difference”. Many teams take this as a proof that all is well. It is none. Perhaps the test was too small to see anything.

Turn the question around. State a limit, for example 5 milliseconds, and then show that the slowdown is *smaller* than the limit. If the measured slowdown is 1 millisecond with a standard error of 1.5, the true one is below $1+1.645\cdot1.5=3.5$ with 95 percent confidence. (The factor is 1.645 and not 1.96, because only one side matters.) The limit holds. With a standard error of 4, the upper end is 7.6, and we cannot say it, although the measured value is the same. This is a **non-inferiority test**. If a change in *both* directions must be small, both ends of the interval must lie inside the limits. This is an **equivalence test**, and it is the right tool for moving to a new infrastructure.

If only gains matter for the primary metric, a one-sided test is possible too. But it must be chosen before the results are seen, and never because the two-sided one has just failed.

### Many metrics

With 20 metrics and no effect at all, the probability of at least one false alarm is $1-0.95^{20}=64$ percent if they are independent. Somebody will find the one “success” and tell a story about it. So one primary metric decides, and all others are hints.

If several must decide, use a correction. **Bonferroni** divides 5 percent by the number of metrics. **Benjamini–Hochberg** limits the expected share of false discoveries among all discoveries, which is less strict. Sort the p-values, for example 0.001, 0.012, 0.021, 0.040 and 0.300. Compare the $k$-th with $k\cdot0.05/5$, that is, with 0.01, 0.02, 0.03, 0.04 and 0.05. The last one that is not above its limit is the fourth. So the first four are accepted. Bonferroni, with the limit 0.01 for all, would accept only the first. Chapter 4 proves both.

## Validity checks

### Are the groups as large as they should be?

A test should split 100,000 customers evenly. The log shows 50,600 and 49,400. Is this chance? For each group, take the squared difference from the plan, divided by the plan: $600^2/50000=7.2$. The sum of both is 14.4. This is the chi-square statistic with one degree of freedom, and by chance such a large sum occurs in about 1.5 of 10,000 tests. So something is broken. This is called a **sample ratio mismatch** (SRM).

A difference of 1.2 percent looks harmless. Why is it so serious? Because the missing people are not random. Suppose that the new page crashes for some customers before the visit is logged, and that these are mostly customers with old phones who rarely buy. If one of 100 customers disappears and would not have bought, 5 buyers of 100 become 5 of 99. The conversion rises from 5.00 to 5.05 percent. This is a relative gain of 1 percent, made of nothing, and many real improvements are smaller. More customers do not help, because the error stays the same.

The size of the test decides whether a deviation is suspicious. With 1,000 customers and a plan of 90 to 10, a split of 92 to 8 gives $20^2/900+20^2/100=4.4$, which happens by chance in 3.5 percent of the tests. With 100,000 customers, the same shares give 444, which chance never produces. So “is 92 to 8 a problem?” cannot be answered without the number of customers.

Then search step by step. Is the number right directly after the assignment? After the first log entry? After the filter for robots? By browser, country and day? Typical causes are a redirect that only one group has, a filter for robots that reacts to the new behaviour, and logs that are lost in crashes. Do not repair the result by weights, because the weights bring back the number of the missing people and not their behaviour. Repair the cause and start again.

### Other checks

In an **A/A test**, both groups get the same version. In many such tests, about 5 percent should be significant. If there are 12 percent, the standard errors are too small, probably because the wrong unit was counted. One can also add a known effect to old data and see whether the analysis finds it. The first check finds false alarms, and the second finds blindness.

Compare the groups **before** the test. They should have bought equally much in the weeks before. And check that late events are treated equally. If purchases of the last seven days are still missing, compare only customers whose time is complete.

### When not everybody uses the feature

In the treatment group only 70 percent open the new feature. It is tempting to compare these users with the control group, because only they have “really” got the treatment. In the last program of the laboratory, eager customers open the feature more often, and they also buy more anyway. The true effect of using it is 1.0. The comparison of users with the control group gives 1.60, and the comparison of users with non-users gives 1.91. Both compare different *people*. The coin made the two whole groups comparable, and nothing else.

So the safe comparison uses *all* assigned customers. This is the **intention-to-treat** effect (ITT). It gives 0.72 here, and it answers the question “what happens if we offer the feature?”, which is usually the question of the company.

The effect of *using* it can be calculated too, under two conditions. Nobody in the control group can use the feature, and the mere offer changes nothing. Then the offer works only through the 70 percent who use it. The effect of the offer is a mixture, $0.70\cdot(\text{effect of use})+0.30\cdot0=0.72$, so the effect of use is $0.72/0.70=1.03$. This is the effect for those who use it when it is offered. It is also called the **local average treatment effect** (LATE). It says nothing about the others, who might dislike the feature.

### Only those who can be affected

A new ranking for hotels in Iceland affects 1 of 10 customers. If we compare all customers, nine of ten bring only noise. The effect is diluted to a tenth, and by the formula above we need 100 times as many customers for the same noise per customer. If we compare only customers who searched for Iceland, we need the original number of *them*, which means only 10 times as many visitors. This is **triggered analysis**, and it saves a factor of ten here.

The condition must be the same in both groups. Suppose that the new version writes “affected” when its new box is shown, and the old version writes it for each search. Then different people are compared. The right rule: log in *both* groups the moment at which the versions *would* differ. For the company, multiply the effect by the share of affected customers.

### Never select by something that the change influences

With the old page, 100 people click and 20 of them buy. With the new page, the same 100 click, and 50 curious people click too. Of these, 5 buy. So the purchases rise from 20 to 25, and the page is better. But somebody compares only the clickers and finds 20 percent before and $25/150=16.7$ percent now. The page looks worse.

What went wrong? The clickers of the two groups are different people, although the groups themselves were drawn at random. The click is a *consequence* of the version, and a selection by a consequence always has this danger. (In causal graphs, something that is caused by two things is called a **collider**. Here the version and the interest of the person both cause the click.) The triggered analysis of the last section was allowed, because searching for Iceland is not influenced by the ranking that comes afterwards.

**Missing answers** are a selection too. We ask customers whether they are satisfied. In the new group 80 of 100 people answer, and 56 of them are satisfied. In the old group 90 of 100 answer, and 63 are satisfied. Both have 70 percent among the answers. But what about the silent ones? If all of them are dissatisfied, the new group has 56 percent, and if all are satisfied, 76. In the old group the true share lies between 63 and 73. So the difference lies between $56-73=-17$ and $76-63=+13$ points. Without a further assumption, the survey says almost nothing. So try to get the same number of answers in both groups, and always report how many are missing.

### The whole analysis as a program

Now we can write the function that a platform runs for each test. It first checks the split, and if it is broken, it *refuses to show an effect*, because a visible number will be used by somebody. Then it compares the groups before the test, calculates the effect, reduces the noise with the purchases before the test (the section on variance reduction derives this), and turns the interval into a decision.

```python
import hashlib
import numpy as np
from scipy import stats

def bucket(customer, test, places=1000):                                  # always the same number for the same customer and test
    return int.from_bytes(hashlib.sha256(f"{test}:{customer}".encode()).digest()[:8], "big") % places
def group(customer, test, share_new=0.5): return int(bucket(customer, test) >= 1000 * (1 - share_new))

def analyse(g, y, x, plan=0.5, useful=0.0, alpha=0.05):
    """g: 0 old, 1 new. y: outcome per customer. x: the same metric before the test. Refuses to answer if the draw is broken."""
    g, y, x = np.asarray(g), np.asarray(y, float), np.asarray(x, float); n1, n0 = (g == 1).sum(), (g == 0).sum(); n = n0 + n1
    p_split = stats.chisquare([n0, n1], [n * (1 - plan), n * plan]).pvalue
    if p_split < 0.001: return {"decision": "broken split, no effect is shown", "p of the split": p_split}
    c = stats.norm.ppf(1 - alpha / 2)
    def difference(v): return v[g == 1].mean() - v[g == 0].mean(), np.sqrt(v[g == 1].var(ddof=1) / n1 + v[g == 0].var(ddof=1) / n0)
    before, before_se = difference(x); theta = np.cov(x, y)[0, 1] / x.var(ddof=1)
    raw, raw_se = difference(y); d, se = difference(y - theta * (x - x.mean())); low, high = d - c * se, d + c * se
    decision = "launch" if low > useful else "worse" if high < 0 else "gain too small to matter" if high < useful else "not decided"
    return {"before the test": round(before / before_se, 1), "raw": (round(raw, 4), round(raw_se, 4)), "adjusted": (round(d, 4), round(se, 4)),
            "interval": (round(low, 4), round(high, 4)), "decision": decision}

shop = np.random.default_rng(9602); N = 210_000; names = np.arange(N)
g = np.array([group(i, "ranking 17") for i in names]); habit = shop.gamma(.15, 1, N)
x = shop.poisson(habit); y = shop.poisson(habit * np.where(g, 1.06, 1.0))  # the new version really brings 6 percent
print("good test:       ", analyse(g, y, x))
lost = (g == 1) & (x + y == 0) & (shop.random(N) < .03)                    # slow phones: some visits without a purchase never reach the log
print("lost log entries:", analyse(g[~lost], y[~lost], x[~lost]))
other = np.array([group(i, "colour 4") for i in names]); print("share of 'new' in a second test, among old and new of the first:", [round(float(other[g == k].mean()), 3) for k in (0, 1)])
p = [analyse([group(i, f"A/A {k}") for i in range(5000)], y[:5000], x[:5000]).get("decision") for k in range(400)]
print(f"400 tests without any difference: {np.mean([d in ('launch', 'worse') for d in p]):.1%} say something else")
```

The new version really brings 6 percent, about 0.009 purchases per customer, and the function says “launch”. Look at the two standard errors: the adjustment lowers it from 0.0025 to 0.0021. In the second case, 3 percent of the customers without a purchase have disappeared from the log of the new group. The function notices it and stops. The third line shows that a second test with another name has the same mixture of groups inside both groups of the first. And among 400 tests without any difference, 5.8 percent give a false alarm, close to the intended 5.

## Peeking and sequential testing

### Why looking is dangerous

A test runs for 20 days, and in truth there is no effect. On the last day, chance gives a significant result with probability 5 percent. Now somebody looks every day and stops at the first significant one. Each day is a new chance to be fooled. If the days were independent, the probability of at least one false success would be $1-0.95^{20}=64$ percent. They are not independent, because each day contains all data of the days before. In the simulation of our laboratory, it is 27 percent. So more than a quarter of all useless changes would be “winners”.

Looking is not the mistake. Everybody must look, because a test that harms customers must be stopped. The mistake is to use the limit of 1.96, which is made for *one* look, for many.

There are three ways to handle this. We can plan a few looks with stricter limits. We can use a test that stays valid for any number of looks. Or we can use Bayesian statistics, which answers a different question. We begin with this one, because it is short.

### The Bayesian view

Bayesian statistics asks directly how probable a gain is. It starts from an assumption about which effects are usual and combines it with the data by the rule of Bayes (Chapter 1). The result is a curve that shows how plausible each size of the effect is. Suppose that this curve is normal with the mean 0.3 percent and the standard deviation 0.4. Then the zero lies $0.3/0.4=0.75$ standard deviations below the mean, and the probability of a gain is 77 percent.

For a decision, the size of a possible mistake matters more than its probability. If we launch and the effect is negative, how much do we lose on average? This number is called the **expected loss**. We have to average the losses over the negative part of the curve, $\int_{-\infty}^0(-x)\thinspace f(x)\thinspace dx$. For a normal curve with mean $m$ and standard deviation $s$, let $a=m/s$. The integral gives

```math
s\big(\varphi(a)-a\thinspace P(z>a)\big),
```

where $\varphi$ is the density of the standard normal curve and $z$ a standard normal number. (Write $x=m+sz$. The loss is $-m-sz$ for $z<-a$. The first part gives $-m\thinspace P(z<-a)=-sa\thinspace P(z>a)$. The second gives $s\varphi(a)$, because $-z\varphi(z)$ is the derivative of $\varphi(z)$.) Here $a=0.75$, and we get $0.4\cdot(0.301-0.75\cdot0.227)=0.052$ percent.

If we do *not* launch, we miss the gains of the positive part, 0.352 percent on average. So launching is the better decision now, although 95 percent certainty is far away. And 0.052 percent is also the most that further testing could be worth, because a perfect test would save us exactly this loss. If two more weeks of testing cost more, decide today.

Two warnings belong to this. The result depends on the assumption about usual effects. And it is a myth that Bayesian methods make looking harmless in every sense. Stopping whenever the probability reaches 95 percent produces more than 5 percent false alarms among useless changes. If this number matters to you, measure it for your rule by simulation.

## Sequential tests that remain valid under continuous monitoring

### A few planned looks

Suppose that we look five times, each time after another fifth of the customers. We want a limit $c_k$ for each look $k$ such that pure chance crosses *any* of them with only 5 percent.

For this we must know how the looks belong together. Let $Z_k$ be the result at look $k$ in units of its standard error. It is the sum of all values so far, divided by its standard deviation. At look 4 there are twice as many data as at look 2. The old data and the new data each contribute half of the variance. So

```math
Z_4=\sqrt{\tfrac24}\thinspace Z_2+\sqrt{\tfrac24}\thinspace(\text{new part}),
```

where the new part is independent and also has the variance 1. The correlation of $Z_4$ and $Z_2$ is the factor of $Z_2$, $\sqrt{2/4}=0.71$. In general, the correlation of two looks is $\sqrt{t_j/t_k}$, where $t_j$ is the share of the data at the earlier look and $t_k$ that at the later one. With this we can simulate many tests without effect and adjust the limits until 5 percent of them cross.

There are many sets of limits with this property, because one can be strict early or late. **O'Brien and Fleming** are very strict at first: $c_k=2.04\sqrt{5/k}$ for five looks. These are 4.56, 3.23, 2.63, 2.28 and 2.04. Early, only a very large effect stops the test. At the end, the limit is almost 1.96, so hardly any power is lost by the looks before. This is why it is the usual choice. **Alpha spending** by Lan and DeMets makes the method more flexible. One decides in advance how much of the 5 percent may be used up until each point, for example 0.1 percent at a quarter of the data. The exact days of the looks can then change.

One can also plan to stop because success has become unlikely. This is called **futility**. If half of the data show no effect, and even the hoped-for effect in the second half would rarely lead to a success, use the customers for another test.

### A test for any number of looks

The second idea comes from a game, and once one has seen the game, the mathematics is easy. We doubt that a coin is fair. We start with 1 euro. Before each toss we bet: heads multiplies our money by 1.2, tails by 0.8. If the coin is fair, the average factor is $(1.2+0.8)/2=1$. So with a fair coin we neither win nor lose on average, whatever we do and whenever we stop.

How likely is it that we *ever* reach 20 euros with a fair coin? Suppose that we stop at once when we reach 20. Our average money is still 1, because the game is fair. If we reach 20 with probability $P$, the average is at least $20\cdot P$, since money is never negative. So $20P\le1$, and $P$ is at most 5 percent. This is **Ville's inequality**. The rule “the coin is unfair as soon as we have 20 euros” makes at most 5 percent false alarms, no matter how often we look. Our money is the evidence, and we may look at our money at any time.

The factors 1.2 and 0.8 are not chosen by chance. If heads had the probability 0.6 instead of 0.5, they would be $0.6/0.5$ and $0.4/0.5$. After many tosses, the money is the product of these factors, which is a **likelihood ratio**: how much better does the other assumption explain the data than the fair coin? If the coin really is unfair in this way, the money grows quickly.

For a test with averages, let each value have the variance 1 and the mean $\theta$, and let $S$ be the sum of $n$ values. The likelihood ratio between the effect $\theta$ and no effect is $e^{\theta S-n\theta^2/2}$. (For one value $x$, it is $e^{-(x-\theta)^2/2}/e^{-x^2/2}=e^{\theta x-\theta^2/2}$, and the exponents add up.) But we do not know the size $\theta$ of the effect. So we divide our money over all sizes: much on small effects, little on large ones, according to a normal curve with the standard deviation $\tau$. This is the **mixture sequential probability ratio test** (mSPRT):

```math
\Lambda_n=\int e^{\theta S-n\theta^2/2}\thinspace\frac{e^{-\theta^2/(2\tau^2)}}{\tau\sqrt{2\pi}}\thinspace d\theta .
```

Let us solve the integral. Collect the terms with $\theta^2$ in the exponent, and write $A=n+1/\tau^2$. The exponent is $\theta S-\frac A2\theta^2$. Complete the square: this equals $-\frac A2\big(\theta-\frac SA\big)^2+\frac{S^2}{2A}$. The first part is a normal curve in $\theta$ with the variance $1/A$, whose integral is $\sqrt{2\pi/A}$. The second part does not depend on $\theta$. So

```math
\Lambda_n=\frac1{\tau\sqrt A}\thinspace e^{S^2/(2A)}=\frac1{\sqrt{1+n\tau^2}}\exp\Big(\frac{\tau^2S^2}{2(1+n\tau^2)}\Big),
```

because $\tau^2A=1+n\tau^2$. A mixture of fair games is a fair game. So we may stop as soon as $\Lambda_n\ge20$. (For a variance $\sigma^2$, divide the values by $\sigma$ first and use $\tau/\sigma$.)

An example: with $n=10{,}000$ and $\tau=0.02$, we have $n\tau^2=4$. The limit 20 is reached if $S=308$, which is $308/\sqrt{10000}=3.08$ standard errors. A single planned look needs 1.96. This is the price of being allowed to look at any time.

The same method gives an interval at each moment, a **confidence sequence**. With at least 95 percent probability, *all* its intervals together contain the truth, so one may stop at any of them.

### The comparison

The next program simulates 30 days with 1,000 pairs of customers per day. The size of the effect is chosen so that the ordinary test finds it in 80 percent of the cases.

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

The second row seems attractive, because it finds the most effects with the least data. But this is the behaviour of somebody who cries “success” at every opportunity. O'Brien–Fleming saves a fifth of the data almost without loss. The mSPRT finds less at this size of effect. If the effect is twice as large, it needs only 36 percent of the data, and O'Brien–Fleming 48 percent. So take planned looks for the primary metric, and the test for any time for guardrails, which must be watched all the time.

A stopped test has one more trap. We stop early when the effect *looks* large, so the measured effect is too large on average. Report this, or let a part of the customers run on.

For harm, do not wait for 5 percent. If the error rate triples, stop. A useless stop costs little, and a late stop costs much.

## Variance reduction

### Subtract what we knew before

Some customers buy much every week and others nothing. This difference existed before the test and has nothing to do with it. For our question it is noise, and it is usually the largest part of the noise. **CUPED** (Deng et al., 2013) removes a part of it. The name stands for “controlled experiment using pre-experiment data”.

Let $Y$ be the purchases of a customer during the test and $X$ the purchases in the four weeks before. By chance, the new group contains slightly better customers: before the test, they bought 0.20 more on average. During the test, the new group buys 0.30 more. How much of this comes only from the better customers? If one more purchase before means 0.8 more purchases now, it is $0.8\cdot0.20=0.16$. So the adjusted effect is $0.30-0.16=0.14$.

In general, we subtract $\theta$ times the difference in $X$. Which $\theta$ is best? For one customer, the variance of $Y-\theta X$ is

```math
\sigma_Y^2-2\theta\sigma_{XY}+\theta^2\sigma_X^2 ,
```

where $\sigma_{XY}$ is the covariance. The derivative $-2\sigma_{XY}+2\theta\sigma_X^2$ is zero for $\theta=\sigma_{XY}/\sigma_X^2$. This is the slope of the straight line that predicts $Y$ from $X$ (Chapter 7). Insert it:

```math
\sigma_Y^2-2\frac{\sigma_{XY}^2}{\sigma_X^2}+\frac{\sigma_{XY}^2}{\sigma_X^2}=\sigma_Y^2-\frac{\sigma_{XY}^2}{\sigma_X^2}=\sigma_Y^2(1-\rho^2),
```

where $\rho=\sigma_{XY}/(\sigma_X\sigma_Y)$ is the correlation. With $\rho=0.7$ the factor is 0.51. Since the number of customers is proportional to the variance, half of the customers are enough. With $\rho=0.8$ it is 0.36. No other method in this chapter gives so much for so little work. The second program of the laboratory confirms the formula.

Does the subtraction falsify the effect? No. The groups were drawn at random, so the average difference in $X$ over all possible draws is zero, and we subtract zero *on average*. In a single test we subtract exactly the bad or good luck of this draw. But this holds only if $X$ was measured **before** the start. If the four weeks overlap with the test, $X$ contains a part of the effect, and we subtract it.

New customers have no history. Set $X=0$ for them and add a second column “new, yes or no”.

### Strata

Half of our customers are companies with an average of 10, and half are private with an average of 2. Inside each half the variance is 1. How large is the variance of a customer who is picked at random? It is the variance inside plus the variance of the two averages around their middle 6. The second is $4^2=16$, so together it is 17. Almost all of the noise comes from the question “company or private?”, which we know in advance.

If we split each half *separately* into two equal groups, the difference between companies and private customers can no longer disturb the comparison, because both groups contain equally many of each. Only the variance 1 remains, and we need 17 times fewer customers. This is **stratification**. If it was forgotten, the comparison can still be made inside each half afterwards and then averaged (**post-stratification**).

## Regression adjustment beyond CUPED

CUPED uses one old number, the purchases before the test, and one straight line. Both can be improved. We can use a better old number, we can use several, and we can let the line be different in the two groups. Each of these ideas keeps the rule that made CUPED safe: everything that we subtract must have been fixed *before* the test began.

### A prediction as the old number

The saving depends only on the correlation $\rho$ between the outcome $Y$ and the number $X$ that we subtract. So we should look for the $X$ with the largest correlation. This is an ordinary prediction problem: from everything that we knew about a customer on the day before the test, predict what this customer will buy during the test. The old purchases are one input, and others are the age of the account, the device, the country and the last visit. The prediction of the model takes the place of $X$, and all formulas of the last section stay as they are. The method is called **CUPAC**, for “control using predictions as covariates”. (A **covariate** is a column of data that is not the group and not the outcome.)

Is it dangerous to subtract the output of a complicated model? No, even if the model is bad. Its prediction was fixed before the coin was thrown, so on average over all draws both groups have the same mean prediction, and we subtract zero on average. A bad model only saves little. It cannot falsify the effect.

This changes completely if the model has seen the results of the test itself. Take the extreme case. Customers in the new group bought 3 and 5, those in the old group 2 and 4. The effect is $4-3=1$. A model that has learned these four results by heart predicts exactly 3, 5, 2 and 4. The remaining errors are all zero, and the measured effect is zero. A real model does not learn everything by heart, but a part of the effect disappears in the same way. There are two safe ways. Either train the model on earlier months, when nobody had the new version. Or divide the customers into, say, five parts and predict each part with a model that was trained on the other four. This is **cross-fitting**. The model for part 1 has never seen the results of part 1, so it cannot have learned them by heart.

### Several columns, and a line for each group

With several old columns we do not need a new formula. A linear regression explains the outcome by a constant, by the group ($T=1$ for new, $T=0$ for old) and by the old columns. The number in front of $T$ is the adjusted effect.

There is a finer point, and good interviewers ask about it. The regression uses the *same* slope for both groups. What happens if the change works differently for weak and for strong customers? Take old activity $X$ with the mean 5. With the old version the outcome is $2+1.0\thinspace X$ on average, and with the new one it is $1+1.3\thinspace X$. A customer without any activity loses 1 by the change, because $1-2=-1$. A very active one with $X=10$ gains 2, because $14-12=2$. The average effect is the distance of the two lines at the average customer, $(1+1.3\cdot5)-(2+1.0\cdot5)=7.5-7=0.5$.

Which slope should we now use to remove the luck of the draw? Let the new group be a share $q$ of all customers, and let $d$ be the lucky difference, the mean of $X$ in the new group minus the mean in the old group. The mean of all customers lies between the two group means, nearer to the larger group. So the new group lies $(1-q)d$ above the common mean, and the old group lies $q\thinspace d$ below it. With the slope $\theta_1$ in the new group and $\theta_0$ in the old one, the luck changes the two group results by $\theta_1(1-q)d$ and by $-\theta_0q\thinspace d$. So the luck in the difference is

```math
\theta_1(1-q)\thinspace d+\theta_0\thinspace q\thinspace d=\big((1-q)\thinspace\theta_1+q\thinspace\theta_0\big)\thinspace d .
```

The slope that removes it is the weighted average in brackets, and the weights are surprising: the slope of the *new* group is weighted with the share of the *old* one. A common regression does the opposite. It mostly follows the group with the most customers, so its slope is about $q\theta_1+(1-q)\theta_0$. For an even split, both are the same, $1.15$ in our example, and nothing is lost. For a test with $q=0.1$, the right slope is $0.9\cdot1.3+0.1\cdot1.0=1.27$, and the common regression takes about 1.03.

Here the harm is small. But let the slopes be $\theta_1=-1$ and $\theta_0=+1$, again with $q=0.1$. The right slope is $-0.9+0.1=-0.8$, and the common regression takes $-0.1+0.9=+0.8$. After its “correction”, a luck of $-1.6\thinspace d$ remains, where there was only $-0.8\thinspace d$ before. The adjustment has doubled the noise. This is the core of a famous critique by Freedman.

The repair is simple. Fit each group with its own line and read the distance of the two lines at the common mean of $X$. In one regression this means: use the group, the old column minus its mean, and the *product* of the two. The product allows a second slope. Subtracting the mean has the effect that the number in front of the group is the distance at the average customer and not at a customer with $X=0$. In our example it is 0.5 and not $-1$. Lin (2013) showed that with these products the adjustment cannot make the result less precise when the number of customers is large. He also showed which standard errors to use, the **robust** ones, also called sandwich estimator. The usual formula assumes that all customers have the same variance. The robust one uses the squared error of each customer instead.

### The comparison in a program

The laboratory compares the methods. The outcome depends on the old activity along a curve and not along a line, and it depends on the kind of device. The prediction is trained on 200,000 older customers who are not part of the test. Then 400 tests with 20,000 customers are invented. Look at two things in the output: whether the mean result is the true 0.05, and how much of the variance remains.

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

| Method | Mean result (truth 0.050) | Remaining variance |
|---|---|---|
| Simple difference | 0.0489 | 1.00 |
| CUPED with the old activity | 0.0489 | 0.66 |
| CUPAC, with the prediction | 0.0492 | 0.49 |
| Prediction, own line for each group | 0.0493 | 0.49 |

All four methods are right on average, within the accuracy of the simulation. The prediction knows the curve and the device, which a straight line in the activity does not know, and so it removes more. With it, half of the customers are enough. The own line for each group gains nothing here, because the effect is the same for everybody and the split is even.

The last line of the output shows what the formula $1-\rho^2$ promises: 0.62 for the old activity and 0.46 for the prediction. The simulated values, 0.66 and 0.49, are a little larger. With only 400 tests, a variance is known only to about 7 percent ($\sqrt{2/400}=0.07$), so this difference is not remarkable.

What does one say in an interview? Start with the old value of the same metric, because it is one line of code and brings most of the gain. Add a prediction if the metric is important enough to maintain a model for it. Write down the method before the test. A regression with twenty possible columns also offers a million ways to search for a pleasant result.

## Long-term effects and surrogates

A test runs for two weeks, and the company wants to know what happens in a year. Between the two lie three different problems, and it helps to keep them apart. People may *change* how they react during the weeks. Many launches *together* may do something that no single test shows. And the result that matters may simply not have *happened* yet.

### Novelty and learning

A new feed brings +3 percent in the first week, +1 percent in the second and −0.5 percent in the fourth. People looked at it because it was *new*, and then it was new no longer. This is a **novelty effect**. The opposite exists too. A new keyboard makes everybody slower at first, and after two weeks they are faster than before. This is a **learning effect**, also called a primacy effect, because people are still used to the first version.

The obvious picture is the effect for each week of the calendar. It is not quite the right one. People do not all come on the first day. In the third week, some customers have known the new feed for 20 days, and others see it for the first time. So the third week mixes old and fresh reactions, and the novelty seems to live longer than it does. The better picture sorts by the *number of days since the first contact*. For this, the comparison must be fair: the customers of the old version are sorted by the day at which they would first have met the feed, exactly as in the triggered analysis above.

The first part of the next program shows both pictures for an effect that starts at 0.10 and falls to a lasting 0.02.

```python
import numpy as np
late = np.random.default_rng(9606)

# 1. Novelty. People meet the new feed for the first time on different days. The effect is 0.10 on the first day and falls to a lasting 0.02.
n, days = 80_000, 28
first = np.minimum(late.geometric(.12, n) - 1, days - 1); new = late.random(n) < .5; habit = late.normal(0, .3, n)
age = np.arange(days)[None, :] - first[:, None]                          # days since the first contact; negative: not in the test yet
effect = .02 + .08 * np.exp(-age / 5)
minutes = 1 + habit[:, None] + np.where(new[:, None], effect, 0) + late.normal(0, .5, (n, days))
def gain(rows): return minutes[rows & new[:, None]].mean() - minutes[rows & ~new[:, None]].mean()
calendar = np.broadcast_to(np.arange(days), age.shape)
for w in range(4):
    a, b = 7 * w, 7 * w + 7
    print(f"week {w + 1}: by calendar {gain((age >= 0) & (calendar >= a) & (calendar < b)):+.3f}; by days since first contact {gain((age >= a) & (age < b)):+.3f}")

# 2. An early number that stands for a late one. In the past, one more visit in 14 days went together with b more purchases in a year.
def people(n, more_visits=0., annoyance=0., eager=0.):
    e = late.normal(0, 1, n)                                              # a trait that nobody records
    visits = 5 + more_visits + e + late.normal(0, 1, n); return visits, 2 * visits - annoyance + eager * e + late.normal(0, 3, n)
def index(eager): v, y = people(400_000, eager=eager); return np.polyfit(v, y, 1)
for name, change in (("only through visits", {}), ("visits and annoyance", {"annoyance": 1.}), ("eager people buy more", {"eager": 2.})):
    slope, start = index(change.get("eager", 0.)); v1, y1 = people(400_000, .3, **change); v0, y0 = people(400_000, eager=change.get("eager", 0.))
    print(f"{name:22s}: slope learned {slope:.2f}; forecast after 14 days {slope * (v1.mean() - v0.mean()):+.2f}; measured after a year {y1.mean() - y0.mean():+.2f}")
```

| Week | By calendar | By days since the first contact |
|---|---|---|
| 1 | +0.071 | +0.066 |
| 2 | +0.047 | +0.031 |
| 3 | +0.032 | +0.021 |
| 4 | +0.026 | +0.024 |

In the second column, the effect has reached its lasting level after two weeks. (The small rise at the end is noise, because few customers have been in the test for four weeks.) By calendar, it still seems to be falling in the fourth week.

A second help is to look at people who are *new to the product*. They have no old habit, so nothing can feel new to them in this sense, and nothing must be unlearned. If the change helps them from the first day and at a constant level, but helps the old customers only for a week, novelty is the likely explanation. New people may differ from old ones in other ways too, so this is a hint and no proof.

For the decision, use the level at the end with its interval, and not the average over the whole test. If the curve is still moving when the test ends, the honest report is that the lasting effect is not known yet.

### Holdouts

Each of 40 launches claimed +0.5 percent. Is the product now 20 percent better? Probably not. The claims may be exaggerated, as we will see in the section on the portfolio, the launches may take from each other, and some gains may have faded. To find out, keep a small group of customers on the old version for half a year, for example 1 percent. The difference between this **holdout** and all others is the total effect of all launches together, with every interaction in it.

The precision must be planned, as for each test. Suppose that the standard deviation of the metric is three times its mean, which is usual for purchases. With 1 percent of 10 million customers, the holdout has 100,000 people. The mean of this group has a relative standard error of $3/\sqrt{100000}=0.95$ percent. The other group is so large that it adds almost nothing. By the rule of 2.8 standard errors, such a holdout finds a total effect of $2.8\cdot0.95=2.7$ percent with 80 percent power. So it can tell whether the total is 3 or 20 percent, but not whether it is 1 or 2. Four times as many people would halve the error.

A holdout costs something. Its customers miss half a year of improvements, and the old software must be kept alive and repaired. It also grows old. After a year, its people live with a product that nobody else has, their friends use functions that they do not see, and the comparison becomes strange. So one usually releases the group after six or twelve months and draws a new one. And some things must never be held back, such as repairs of security holes.

### Surrogates

Will the customers stay for a year? We have two weeks. The natural idea is to look at an early number that announces the late one. Such a number is called a **surrogate**. The number of visits in the first 14 days could be one. If several early numbers are combined by a model into a forecast of the late result, one speaks of a **surrogate index** (Athey et al., 2016). The recipe has three steps. From old customers, whose whole year is known, learn how the first 14 days predict the year. In the test, calculate this forecast for each customer of both groups. Then compare the mean forecasts as if they were the result.

When is this right? Write the late result as

```math
Y=\beta S+\delta T+(\text{everything else}),
```

where $S$ is the early number and $T$ the group. Here $\beta$ says how much one more visit really brings, and $\delta$ is the part of the effect that does *not* pass through the visits. If the change raises $S$ by $\Delta_S$ on average, the true late effect is $\beta\Delta_S+\delta$. The index reports $b\thinspace\Delta_S$, where $b$ is the slope learned from old customers. So two things must hold. First, $\delta=0$: the whole effect passes *through* the early number. This is the **surrogacy assumption**. Second, $b=\beta$: the slope in the old data is the true one.

The second part of the program breaks each of them once. In all three cases, the change brings 0.3 more visits, and one visit really brings 2 purchases in a year.

| Case | Learned slope | Forecast after 14 days | Measured after a year |
|---|---|---|---|
| The effect passes only through the visits | 2.00 | +0.59 | +0.58 |
| The change also annoys people | 2.00 | +0.59 | −0.42 |
| Eager people visit more and buy more | 3.01 | +0.91 | +0.60 |

The second row is the classic danger. More notifications bring more visits in the first two weeks, and annoyed people leave after three months. The early number rises, the late one falls, and the forecast sees nothing of it, because the annoyance is not part of $S$. So the repair is to put the annoyance *into* the surrogate: the number of people who switch notifications off, or complaints. A surrogate index with many early numbers is safer than a single one for exactly this reason.

The third row is less known. Nobody has recorded who is eager, and eager people both visit more and buy more. So in the old data a visit seems to be worth 3 purchases, although one additional visit that is *caused* by a change brings only 2. A strong correlation in the past is therefore no proof. The best check is a list of old tests that ran for the full time: does the forecast from their first 14 days agree with what they finally showed?

Netflix has published such a check with 200 tests and 1,098 groups (Zhang et al., 2023). The forecast used a linear model of the first 14 days of the same metric, and the truth was the measured effect after 63 days. The statistical conclusions agreed in about 95 percent of the cases. This number alone sounds better than it is, because about 79 percent of the full tests showed nothing significant, and it is easy to agree on nothing. More informative are the launches. Of the changes that the 63 days would have launched, the 14 days found 65 percent, and 79 percent of the launches chosen after 14 days were confirmed. No change was launched after 14 days that was significantly harmful after 63. So the early number saves seven weeks and loses a third of the winners. The authors calculate that about 53 percent more tests make up for this loss, since $1/0.65=1.54$, and that the shorter cycle leaves room for more than that. It is a good bargain only if enough ideas are waiting. The result belongs to this company and this metric.

### Learning a surrogate from many old tests

There is a trap when old tests are used to *find* a good surrogate. For each old test, draw a point: the measured effect on the early number to the right, the measured effect on the late number upwards. The points lie nicely along a line, and somebody concludes that the early number is an excellent guide.

But both effects were measured on the *same customers*. If by chance more active customers were in the new group, both numbers are too high in this test. If fewer were in it, both are too low. So the points lie on a line even if none of the tests had any effect at all. The line shows the noise and not the connection between the true effects.

How large is this? Write each measured effect as truth plus noise. Then the covariance of the measured effects is the covariance of the true effects plus that of the noise, and the same holds for the variance. In our laboratory, the true early effects have the variance 0.25, and the true slope is 0.5, so the true covariance is $0.5\cdot0.25=0.125$. The noise has the variance 1 and the covariance 0.9. The measured slope is the measured covariance divided by the measured variance:

```math
\frac{0.125+0.9}{0.25+1}=\frac{1.025}{1.25}=0.82\qquad\text{instead of}\qquad\frac{0.125}{0.25}=0.5 .
```

The last program of the laboratory finds the same 0.82 in 20,000 invented tests. The cure follows from the formula. We know the noise, because we can measure it with the individual customers. Suppose that a test has $n$ customers in two equal groups, and that $c$ is the covariance of the early and the late number of one customer. Each group mean has the covariance $c/(n/2)=2c/n$, and the difference of two groups has twice this, $4c/n$. Subtract this from the covariance of the measured effects, do the same with the variance, and divide. In the program, the slope comes back to 0.49.

The weaker the tests, the worse is the trap, because the noise is then large compared with the truth. More tests do not help. They only make the wrong line sharper. Bibaut et al. (2024) treat this problem for many weak tests and describe the use at Netflix. A related result says that there is no single best surrogate: which combination of early numbers is best depends on the size of the test, because in a small test a quiet number is worth more than a faithful one (Tripuraneni et al., 2023).

## Interference and the designs that address it

### A gain that does not exist

A town has 60 free hotel rooms tonight and 100 customers. With the old page, 70 percent want to book. With the new one, 90 percent want to. If everybody gets the old page, 70 people want a room and 60 get one. If everybody gets the new page, 90 want one and 60 get one. The hotel sells 60 rooms in both cases. The true effect is zero.

Now the test. 50 customers see the new page, and 45 of them want a room. 50 see the old page, and 35 want one. Together 80 people want 60 rooms, so each gets one with probability 0.75. In the new group $45\cdot0.75/50=67.5$ percent book, and in the old group $35\cdot0.75/50=52.5$ percent. The test shows +15 percentage points. The calculation is right, the assignment was random, and more customers would only make the wrong number more precise. What has happened? The new group took the rooms from the old one. Each additional booking on one side was a lost booking on the other, so the test counts the same room twice, once as a gain and once as a loss.

The same happens with drivers, with the budget of an advertiser, and with friends. If a treated person posts more, the friends in the control group see more posts too. In this case both groups improve, and the test shows too little.

### Randomize larger units

The common idea of the following designs is to choose the unit so large that the influence stays *inside* it. The influence does not disappear. It is only no longer an influence of one group on the other.

**Clusters.** Give a whole city, shop or circle of friends the same version. Then the groups can be compared again. The price is precision, because the customers of one city resemble each other. Suppose that a cluster has $m$ customers, and that the results of two customers of the same cluster have the correlation $\rho$. How much does a cluster tell us? The variance of the sum of its $m$ results consists of $m$ variances and of the covariances of all pairs. So the variance of the cluster mean is

```math
\frac1{m^2}\big(m\sigma^2+m(m-1)\rho\sigma^2\big)=\frac{\sigma^2}m\big(1+(m-1)\rho\big),
```

because there are $m(m-1)$ ordered pairs with the covariance $\rho\sigma^2$ each. For independent customers it would be $\sigma^2/m$. The additional factor $1+(m-1)\rho$ is called the **design effect**, and $\rho$ the **intracluster correlation**. For 500 customers and $\rho=0.02$ the factor is 11. So 100,000 customers in 200 cities are worth only about 9,100 independent ones. A tiny correlation has destroyed nine tenths of the information, because it acts on so many pairs.

What happens if each city has more and more customers? With $C$ clusters there are $Cm$ customers, and they are worth $Cm/(1+(m-1)\rho)$ independent ones. For a very large $m$ this approaches $C/\rho$, in our example $200/0.02=10{,}000$, and never more. So a longer test in the same cities soon stops helping, and more cities help fully. This is why many small clusters are better than a few large ones.

### A cluster test as a program

How does one know $\rho$ before the test? One measures it in old data. The variance of the city means has two sources: real differences between the cities, and the luck of the $m$ customers, which is the variance inside a city divided by $m$. Subtract the second from the first, and what remains is the variance between cities. The correlation $\rho$ is the share of this variance in the total. The first part of the next program does this.

The second part invents 4,000 tests without any effect, in which whole cities are drawn, and analyses each of them in three ways. The third part belongs to the next section and shows a network of friends.

```python
import numpy as np
town = np.random.default_rng(9607)
C, m, icc = 200, 500, .02                                                 # cities, customers per city, correlation inside a city

# 1. One data set: measure the correlation inside the cities, and from it the design effect.
y = town.normal(0, np.sqrt(icc), (C, 1)) + town.normal(0, np.sqrt(1 - icc), (C, m))
inside = y.var(axis=1, ddof=1).mean(); between = y.mean(axis=1).var(ddof=1) - inside / m
r = between / (between + inside); print(f"correlation inside a city {r:.3f}, design effect {1 + (m - 1) * r:.1f}, so {C * m:,} customers count like {C * m / (1 + (m - 1) * r):,.0f}")

# 2. 4,000 tests of whole cities without any effect. Which calculation gives 5 percent of false alarms?
R = 4000; past = town.normal(0, np.sqrt(icc), (R, C)); old = past + town.normal(0, np.sqrt((1 - icc) / m), (R, C))
now = .8 * past + town.normal(0, .6 * np.sqrt(icc), (R, C)) + town.normal(0, np.sqrt((1 - icc) / m), (R, C))   # city means; the past explains a part
g = np.argsort(town.random((R, C)), 1) < C // 2
def compare(v): return (v * g).sum(1) / (C // 2) - (v * ~g).sum(1) / (C // 2)
def error(v): return np.sqrt(sum(v.var(axis=1, ddof=1, where=k) for k in (g, ~g)) / (C // 2))
x = old - old.mean(1, keepdims=True); better = now - ((x * now).sum(1) / (x ** 2).sum(1))[:, None] * x
for name, d, se in (("customers counted", compare(now), np.full(R, np.sqrt(2 / (C // 2 * m)))), ("cities counted", compare(now), error(now)), ("cities, minus the past", compare(better), error(better))):
    print(f"{name:23s}: stated error {se.mean():.4f}, real spread {d.std():.4f}, false alarms {np.mean(np.abs(d) > 1.97 * se):.0%}")

# 3. Friends. Own version +0.20, all friends treated +0.10 more. 80 percent of the friends live in the same city.
n = 20_000; home = np.arange(n) // 100; k = 20                            # 200 small towns of 100 people, 20 friends each
near = home[:, None] * 100 + town.integers(0, 100, (n, k)); friends = np.where(town.random((n, k)) < .8, near, town.integers(0, n, (n, k)))
def result(t): z = .2 * t + .1 * t[friends].mean(1) + town.normal(0, 1, n); return z[t].mean() - z[~t].mean()
single = [result(town.random(n) < .5) for _ in range(400)]; whole = [result((town.permutation(200) < 100)[home]) for _ in range(400)]
print(f"everybody treated: +0.300; people drawn one by one {np.mean(single):+.3f}; whole towns drawn {np.mean(whole):+.3f}")
```

| Analysis of the same city test | Stated standard error | Real spread | False alarms |
|---|---|---|---|
| All customers counted as independent | 0.0063 | 0.0210 | 54 % |
| One number per city | 0.0210 | 0.0210 | 5 % |
| One number per city, minus its past | 0.0143 | 0.0142 | 5 % |

The first row is the most frequent mistake with such tests. The draw was made for cities, and somebody counts customers, because the database has one row per customer. The stated error is too small by the factor 3.3, which is $\sqrt{11}$, and every second test without an effect is called a success. The simple repair is again to calculate one number for each unit that was drawn. The third row uses CUPED for whole cities: a city that booked much in the month before books much now, and we subtract this. It lowers the error by a third, which here is worth more than doubling the number of cities.

With few clusters one more caution is needed. With 200 cities the normal curve is good enough. With 10 cities the factor 1.96 must be replaced by the larger value of the $t$ distribution (2.31 for two groups of five), or by the randomization test that we will meet in the switchback.

### Friends in a network

In a network there are no natural borders like those of a city. Suppose that somebody posts more and that their friends read more. We would like to compare a world in which everybody is treated with one in which nobody is. A person sees such a world only if *all* their friends have the same version as they have. If each person is drawn separately, this almost never happens. With 20 friends, the probability is $0.5^{20}$, one in a million.

So a program first divides the network into groups with many connections inside and few to the outside, and each group gets one version. If the 20 friends of a person lie in only two groups besides their own, the probability is $0.5^2=1/4$. People with friends in fewer groups reach the pure state more often, and this must be corrected by weights, one divided by the probability, as in the section on weights below. This is **graph cluster randomization** (Ugander et al., 2013).

Usually some influence still crosses the border. How much does this falsify the result? Suppose that the own version brings $0.20$, and that a person whose friends are all treated gains another $0.10$, with the part growing in proportion to the share of treated friends. A full launch brings $0.30$. If people are drawn one by one, both groups have on average half of their friends treated. The influence of the friends is equal in both groups and cancels, and the test shows only 0.20. Now draw whole towns, with 80 percent of the friends in the same town. A treated person has $0.8+0.2\cdot0.5=90$ percent treated friends, and an untreated one has $0.2\cdot0.5=10$ percent. The test shows $0.20+0.10\cdot(0.9-0.1)=0.28$. The last line of the program finds 0.201 and 0.281. So the cluster test is closer to the truth and still a little too low, and the difference between the two tests is itself a proof that friends influence each other. Facebook has described a system that runs such tests in practice. Its authors report that a regression adjustment for whole clusters improves the precision substantially, and that clusters of very *different* sizes can catch the influence better than equal ones (Karrer et al., 2020).

A related design draws single people (called *egos*) together with their direct friends, and only the egos are analysed. It needs no division of the whole network, but the circles of two egos must not overlap.

### Other ways to separate the groups

**Time.** If there is only one market, change the version of the *whole market* every two hours, by random draw. This is a **switchback**. Everybody in the market lives under the same rule at the same time. A worked example follows below.

**Regions.** Some regions get the change, others do not. This is a cluster test with few and very large clusters. The regions are too different for a simple comparison, so one compares how each has *developed*. The two methods for this, difference-in-differences and synthetic control, are explained in the section on quasi-experiments.

**Separate budgets.** An advertiser has 100 euros per day, and each click costs 1 euro. A new way of bidding buys clicks faster. In a test by users with one common budget, the new version takes 70 of the 100 euros and the old one 30, so we see 70 clicks against 30. But if everybody had the new version, there would still be 100 euros and 100 clicks. The effect is zero. If each group gets its own budget of 50 euros, both buy 50 clicks, and the test shows zero, as it should. This is a **budget-split** test. Its weakness is that a budget of 50 behaves differently from one of 100. A small budget may not reach the price of a single good place, so small advertisers must be left out or watched separately.

**One person after the other version.** In a **crossover** test, each person gets both versions one after the other, in random order. Each person is compared with themselves, and the differences between people disappear from the noise. It works for a sleeping pill, whose effect is gone after a day. It does not work if the first version leaves a trace, for example a habit, a new friend or a product that has been bought already. So it is rarely right for products that people learn.

**Both sides.** In a market, draw customers *and* offers, for example half of each. A customer sees the new version of an offer only if both were chosen. Now there are four combinations. Look at the customers of the old group. For them, all offers look old, whether an offer was chosen or not. So without any influence they would book both kinds of offers equally often. If they book fewer of the chosen ones, there is only one reason: the customers of the new group have already taken them. This difference measures directly how much one group takes from the other. This is **two-sided randomization**.

**Different shares.** In a **saturation design**, whole cities are drawn, and each draw decides *how many* of the customers in the city get the new version: 10 percent in some, 50 or 90 in others. Then compare the *untreated* customers of these cities. Suppose that they buy 0.01, 0.05 and 0.09 more than people in a city without any treatment. They did not get the new version themselves, so all of this is the influence of others, about 0.1 per full share of treated people. The comparison of treated and untreated people inside a city gives the direct effect. So one design measures both.

If only small effects are expected, the ordinary test by customers can still be the better choice. Suppose that the true effect is 1.0. The ordinary test shows 1.2 on average with a standard error of 0.3, and the test by cities is right on average with a standard error of 1.5. The typical error of the first is $\sqrt{0.2^2+0.3^2}=0.36$, that of the second is 1.5. The biased test leads to better decisions here. Say which error you accept and why, and check from time to time with a design that removes the influence.

## Interference in a market, modelled

The hotel example was extreme, because every room was sold in any case. In a real market the truth lies somewhere between “plenty for everybody” and “everything is taken”, and the best design depends on where. A small model shows this clearly. It follows Johari et al. (2022).

A market has 100 offers. Customers arrive one after the other. Each looks at the offers that are free at this moment, and either books one or leaves. The more attractive the free offers are together, the more likely is a booking. In numbers: each free offer has the attractiveness 0.3, leaving has the weight 30, and the probability of a booking is the attractiveness of all free offers, divided by itself plus 30. If all 100 offers are free, this is $30/(30+30)=0.5$. A booked offer is gone for a while, on average for one unit of time. The change that we test makes an offer 50 percent more attractive, 0.45 instead of 0.3.

We can draw customers: a treated customer sees *all* offers as more attractive. Or we can draw offers: half of the offers are improved, for *all* customers. Which one is right?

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
| Many free offers (5 customers per unit of time) | +0.100 | +0.098 | +0.208 |
| Few free offers (200 customers per unit of time) | +0.040 | +0.086 | +0.047 |

Each design is right in one market and doubles the effect in the other. We can recalculate all of this by hand, and then we see why.

**Many free offers.** Almost all 100 are free, whatever happens. With the old version a customer books with probability 0.5. With the new one, the attractiveness is 45, and the probability is $45/75=0.6$. The true effect is 0.1. If we draw customers, the treated ones have 0.6 and the others 0.5, because nobody takes anything away from anybody. This is right.

Now draw offers. Each customer sees 50 improved and 50 ordinary offers, with the attractiveness $22.5+15=37.5$. The probability of taking an improved one is $22.5/67.5=0.333$, and of an ordinary one $15/67.5=0.222$. To compare with the effect for the whole market, we must double both numbers, because each group has only half of the offers. The difference is $0.667-0.444=0.222$, more than twice the truth. (The program finds 0.208, because a few offers are always taken.) What happened? A customer books at most one offer. Who takes an improved offer would often have taken an ordinary one instead. So the improved offers win bookings *from the control group*, and the test counts each of them twice, exactly as with the hotel rooms, only on the other side of the market.

**Few free offers.** Now 200 customers arrive in the time in which one booking ends. In the balance, as many offers are booked per unit of time as become free. If $a$ offers are free, $100-a$ are taken and become free again at this rate, and new bookings come at the rate $200\cdot0.3a/(30+0.3a)$. Setting both equal gives $a=41.4$ for the old version. Then a customer books with probability $12.4/42.4=0.293$. For the new version the balance is $a=33.3$, and the probability is $15/45=0.333$. The true effect is only 0.04, because the new version empties the market faster.

If we draw customers, both groups live in the *same* market, whose balance lies between the two, at $a=37.1$. There, a treated customer books with probability 0.358 and an untreated one with 0.271, a difference of 0.087. The treated customers do not pay for the emptier market alone. They share this cost with the others. If we draw offers, the result is nearly right, because each free offer is booked soon in any case, so an improved offer hardly takes anything away from the others.

So the first question in such a design is: *what is scarce?* It can change from hour to hour. On a rainy Friday evening there are too few drivers, and on Tuesday morning too few passengers. Then no simple test is right all the time. The authors of the model propose to draw both sides, and they show that a suitable choice can be right in both extremes and has a small error between them. The alternatives are clusters and switchbacks, which avoid the problem and pay with precision.

## A worked switchback: assignment units, carryover and uncertainty

### The design

A city has one pool of drivers, and all passengers draw from it. We cannot give half of the passengers another rule for sending the cars without touching the other half. So the whole city gets the same rule at each moment, and the rule changes over time.

Let us divide the time into 16 blocks of 20 minutes and put neighbouring blocks together into 8 pairs. For each pair a coin decides whether the order is new–old (AB) or old–new (BA). This gives, for example, AB, BA, AB, AB, BA, BA, AB, BA. Why pairs, and not a coin for each block? Because demand changes during the day. With one coin per block, the new rule could by chance get most of the evening hours. In pairs, both versions occur once in each 40 minutes, and a slow change affects both almost equally.

When the rule changes, the drivers are still where the old rule sent them. For some minutes, the new rule is judged by the work of the old one. This is **carryover**. Suppose that we know from earlier data that this influence is gone after five minutes. Then we throw away the first five minutes of *every* block, also of those in which the rule did not change, so that all blocks are treated alike. We decide this before we see results. In the other 15 minutes we count finished rides per 100 requests. (Finished rides and not requests, because a rule that makes people cancel must not look good.)

### The result

The eight differences, new minus old, are 2, 3, 1, 2, 4, 2, 3 and 1 percentage points. The mean is 2.25. How sure is this? We made eight random draws. There may have been a million requests inside the blocks, but they do not count here. They make each of the eight numbers more precise, and they do not make them more than eight. The standard deviation of the eight numbers is 1.04, so the standard error is $1.04/\sqrt8=0.37$.

With only eight numbers, a normal curve is a weak basis. A direct method is better, the **randomization test**. It needs only one idea. Suppose that the change had no effect in any block. Then the rides in each block would have been the same with any other coin tosses. If the coin of the first pair had fallen the other way, the same two blocks would have been named the other way round, and the difference would be $-2$ instead of $+2$. So under this assumption we know what the result *would have been* for every possible sequence of coins: each of the eight differences keeps its size, and only its sign changes. There are $2^8=256$ sequences. How many of them give a mean of at least 2.25 in absolute size? Only two, all signs plus or all minus. So the probability is $2/256=0.8$ percent. We needed no assumption about curves, only the coins that we really threw.

Note what was tested: “no effect in *any* block”. This is stronger than “no effect on average”. A change that helps in the morning and harms in the evening has no average effect, and yet the first statement is false.

The same method gives an interval. Suppose that the effect is $c$ points in every block. Subtract $c$ from all eight differences, and what remains should behave like numbers without an effect, so we can test them with the 256 sequences. For $c=2$ this gives a probability of 75 percent, as the next program shows, so an effect of 2 points fits the data very well. All values of $c$ with a probability above 5 percent form an interval, here from 1.34 to 3.00.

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

(The last lines of this program belong to another subject, the doubly robust estimate. The section on off-policy evaluation explains them.)

### How long should a block be?

Long blocks are clean and few. Short blocks are many and dirty. The best length lies between, and it can be calculated if we know how fast the old state disappears.

Suppose that the settled effect is 4 points, and that after a change of the rule the old state fades like $e^{-t/8}$, where $t$ counts minutes. After 8 minutes 37 percent of it are left, after 20 minutes 8 percent. What does a test with blocks of 60 minutes show if we drop nothing? In each pair, the second block always follows a change. The first block follows a change in half of the cases, because the previous pair ends with either version. So $3/4$ of all blocks begin in the wrong state. In such a block, the average of $e^{-t/8}$ over 60 minutes is $\frac8{60}(1-e^{-7.5})=0.133$. A new block after an old one is too low by $4\cdot0.133$, and an old block after a new one is too high by the same amount. So the difference is too small by $\frac34\cdot2\cdot4\cdot0.133=0.80$, and we expect 3.20 instead of 4. If we drop the first 20 minutes, the average of $e^{-t/8}$ over the other 40 is only 0.016, and we expect 3.90.

The next program simulates a day of 16 hours, minute by minute, with this fading, with a slow change of demand, and with noise in each minute.

```python
import itertools
import numpy as np
road = np.random.default_rng(9608)
# 16 hours of a city, minute by minute. The settled effect is 4 points. After a switch, the old state fades like exp(-minutes / 8).
def day(block, drop, T=960, reps=4000, effect=4., fade=8., noise=12.):
    pairs = T // (2 * block); first = road.random((reps, pairs)) < .5      # one coin per pair: new-old or old-new
    order = np.stack([first, ~first], 2).reshape(reps, -1); state = np.zeros(reps); total = np.zeros((reps, 2 * pairs)); keep = block - drop
    slow = 5 * np.sin(np.arange(T) / T * 2 * np.pi + 1)                        # demand changes slowly during the day
    for t in range(2 * pairs * block):
        b = t // block; state += (effect * order[:, b] - state) * (1 - np.exp(-1 / fade))
        if t % block >= drop: total[:, b] += state + slow[t] + road.normal(0, noise, reps)
    mean = (total / keep).reshape(reps, pairs, 2); d = np.where(first, mean[:, :, 0] - mean[:, :, 1], mean[:, :, 1] - mean[:, :, 0])
    return d.mean(1).mean(), d.mean(1).std(), pairs
print("block  dropped  pairs   mean result   spread   typical error")
for block, drop in ((20, 0), (20, 5), (20, 15), (60, 0), (60, 20), (120, 20), (240, 20)):
    m, s, p = day(block, drop); print(f"{block:5d} {drop:7d} {p:7d} {m:12.2f} {s:9.2f} {np.hypot(m - 4, s):12.2f}")

# All constant effects that the coins do not contradict: this set is an interval for the effect.
v = np.array([2., 3, 1, 2, 4, 2, 3, 1]); signs = np.array(list(itertools.product((-1, 1), repeat=8)))
def p_value(c): r = v - c; return np.mean(np.abs(signs @ r) / 8 >= abs(r.mean()) - 1e-9)
fits = [c for c in np.arange(0, 5, .01) if p_value(c) > .05]; print(f"effects with p above 5 percent: from {min(fits):.2f} to {max(fits):.2f}")
```

| Block | Dropped at the start | Pairs per day | Mean result (truth 4) | Spread | Typical error |
|---|---|---|---|---|---|
| 20 min | 0 | 24 | 1.99 | 0.79 | 2.16 |
| 20 min | 5 | 24 | 2.68 | 0.90 | 1.60 |
| 20 min | 15 | 24 | 3.37 | 1.55 | 1.67 |
| 60 min | 0 | 8 | 3.23 | 0.93 | 1.21 |
| 60 min | 20 | 8 | 3.91 | 1.06 | 1.07 |
| 120 min | 20 | 4 | 3.98 | 1.57 | 1.57 |
| 240 min | 20 | 2 | 3.96 | 4.02 | 4.02 |

The typical error in the last column is $\sqrt{\text{bias}^2+\text{spread}^2}$, where the bias is the distance of the mean result from 4. In the first row, half of the effect has disappeared, and the result looks precise. This is the dangerous case, because nothing in the data gives a warning. In the last row, the mean is right, but the slow change of demand no longer cancels, because the two halves of a pair lie four hours apart. The best plan of this table has blocks of an hour of which a third is thrown away. For such a city, one day is then not enough. A spread of 1.06 against an effect of 4 is fine, but against an effect of 1 we would need about $(2.8\cdot1.06)^2\approx9$ days.

The block should therefore be longer than the time in which the city settles, and as short as possible beyond that. If the settling takes 20 minutes, blocks of 2 hours lose a sixth of the time. Bojinov, Simchi-Levi and Zhao (2023) derive the best plan for a given length of the carryover, and they describe how this length can be found from the data.

### What can go wrong

**The carryover is longer than expected.** If the influence lasts twelve minutes and we drop five, the blocks are mixed. No formula for the standard error repairs this, because the mean itself is wrong. Use longer blocks and drop more. The influence can also be measured. Compare the blocks that follow the *same* version with the blocks that follow the *other* one. If they differ, something was carried over. In our design such pairs of neighbours occur, because the coin of the next pair is independent.

**The block changes the world that we want to measure.** If a daily budget is set back at the start of each block, we test a product with many small budgets, and the launch would have one large budget. The rules for budgets, stock and waiting lists at the border of a block belong to the design.

**Rides cross the border.** A ride is ordered under the old rule and ends under the new one. Decide beforehand to which block it belongs, usually to the one in which it was ordered, and wait until it is finished.

**The answer belongs to its question.** We have measured the settled effect for these hours in this city. After a real launch, drivers may change their working hours, or more of them may come to the city. No switchback of a day shows this, because nobody changes their working hours for a rule that will be gone in an hour. For such effects one needs whole cities and months.

### Practice with inventory that remains after a switch

In a shop with few items, the new ranking sells the popular ones in the first ten minutes. Then the old ranking starts, and the popular items are still gone. The old ranking looks bad because of the new one. This is carryover too, but of another kind. The old state does not fade by itself in a few minutes. It stays until somebody fills the shelves, which happens at night. Dropping five minutes, or fifty, does not help.

What would you do? First measure how long the stock needs to recover, and record the stock at each change of the version, so that the problem becomes visible. Here this shows that a block must be a whole day and must begin after the shelves have been filled. Then there are only seven blocks per week, so the test takes many weeks. The alternative is to have several independent markets, for example twenty shops in different cities, and to draw a version for each shop and day. A third possibility changes the outcome that is counted: revenue per item that was in stock at the beginning of the block, which removes a part of the difference.

If the shop will really switch often between the two rankings, for example every hour depending on the demand, then the sequence itself is the product. In this case, the whole history of versions belongs to the treatment, and one compares days with one plan of switching with days with another plan.

## Quasi-experiments

Sometimes we cannot draw at random. The law has changed for everybody, a city has already introduced the new system, or it would be wrong to refuse somebody a treatment. Then we look for a comparison that is *almost* like a random one. Each of the following methods replaces the coin by an assumption. The most important part of an answer in an interview is to say what the assumption is, how one can test it a little, and that no data can prove it completely.

### Difference-in-differences

In the cities with the change, bookings rose from 100 to 120 per day. Is the effect 20? In the cities without the change, they rose from 80 to 90 in the same time. So something else pushed the bookings up everywhere. The first rise contains the general trend *and* the effect, and the second contains only the trend. The estimate is $20-10=10$.

The two groups need not be equal. The changed cities are larger, and this does no harm, because we subtract each group's own past. What we need is that *without the change* both groups would have risen by the same amount. This is the assumption of **parallel trends**. It speaks about a world that never existed, so it cannot be proved. But it can be made plausible. Plot the difference between the groups for each month before and after the change. This is called an **event study**. Before the change, the difference should stay constant. After it, one sees whether the effect comes at once or grows. A second check is a **placebo**: pretend that the change came three months earlier than it did. If the method finds an “effect” there, it finds effects where there are none.

The scale matters too. The changed cities grew by 20 percent and the others by 12.5. If the trend acts as a *percentage*, the expected value without the change is $100\cdot1.125=112.5$, and the effect is only 7.5. Decide in advance which kind of trend is plausible.

### Synthetic control

What if one large city was changed and no other city is like it? Then mix several. Perhaps 50 percent Milan, 30 percent Turin and 20 percent Bologna together follow the old curve of our city closely over two years. The weights are chosen so that the mixture fits the time *before* the change. The same mixture then shows how the city would probably have developed after it.

How sure is the result with only one changed city? Do the same for each *unchanged* city, as if it had been changed, and look at the “effects” that come out. They are pure noise. If 3 of 20 of them are as large as ours, our effect is not remarkable.

### A threshold

Customers with a score of 600 or more get a loan. Comparing those with and without a loan would compare good and bad customers. But look only at those with 599 and 601. They are almost the same people, and a tiny accident decided on which side they landed. If the outcome *jumps* at 600, the jump is the effect of the loan. This is **regression discontinuity**. The result holds only for people near 600. And it is wrong if people can push their score over the line, because then those just above it are the clever ones. One can check this by counting: if there are many more people at 601 than at 599, somebody has pushed.

### A lucky push

Some customers got an invitation to a new feature at random. The invitation itself does nothing, but it makes the use of the feature more likely. Then we divide the effect of the invitation by the additional share of users. This is what we did with $0.72/0.70$. Such a push is called an **instrumental variable**. It must fulfil three conditions. It is as good as random. It really changes the use. And it influences the outcome *only* through the use. The third condition cannot be tested. If the invitation contains a coupon, it is violated, because the coupon raises sales also among those who never open the feature.

### Weights

Customers could take a coupon if they liked. Among 100 eager customers 80 took it, and among 100 calm customers 20. Of the eager ones, 50 percent buy with a coupon and 40 percent without. Of the calm ones, it is 20 and 10 percent. So the coupon helps by 10 points in *both* groups. But the simple comparison mixes the groups. Among the 100 people with a coupon there are $80\cdot0.5+20\cdot0.2=44$ buyers. Among the 100 without, there are $20\cdot0.4+80\cdot0.1=16$. The difference is 28 points, almost three times the truth, because the people with a coupon are mostly eager ones.

The repair gives each person a weight. The eager people without a coupon are rare in the data, only 20 of 100, so each of them must stand for five. In general, weight each user of the coupon by one divided by the probability that such a person takes it, and each non-user by one divided by the probability of not taking it. The 80 eager users with the weight $1/0.8$ stand for 100 people, and the 20 calm users with $1/0.2$ also for 100. So the weighted users look like all 200 customers, and they have $50+20=70$ buyers of 200, or 35 percent. The weighted non-users have $40+10=50$ of 200, or 25 percent. The difference is 10 points, as it should be.

The probability of taking the coupon, given what we know about a person, is called the **propensity score**. In practice it is estimated with a model. The next program repeats the example with 200,000 people.

```python
import numpy as np
obs = np.random.default_rng(9603); n = 200_000
# Eager people take the coupon more often and buy more anyway. The coupon helps everybody by 10 points.
eager = obs.random(n) < .5; score = np.where(eager, .8, .2); took = obs.random(n) < score
buy = obs.random(n) < np.where(eager, .4, .1) + .10 * took
naive = buy[took].mean() - buy[~took].mean()
within = np.mean([buy[took & (eager == e)].mean() - buy[~took & (eager == e)].mean() for e in (False, True)])
w = np.where(took, 1 / score, 1 / (1 - score)); weighted = np.average(buy[took], weights=w[took]) - np.average(buy[~took], weights=w[~took])
print(f"simple comparison {naive:.3f}; inside each kind of person {within:.3f}; weighted by the propensity score {weighted:.3f}; truth 0.100")
# A hidden cause: nobody has recorded who is eager. The recorded score is then the same for all, and the weights repair nothing.
print(f"weighted, but the cause was not recorded: {buy[took].mean() - buy[~took].mean():.3f}")
```

The last line of the output is a warning. If nobody has recorded who is eager, the weights cannot repair anything, and the result is 0.279, as wrong as the simple comparison. The method corrects only for what has been *measured*, and nothing in the data tells you what is missing. There is a second limit. If a type of person *always* takes the coupon, there is nobody to compare with, and the weight would be $1/0$. The requirement that every type can be found in both groups is called **positivity**.

## Heterogeneous effects and uplift

### An average can hide two opposite effects

A change may bring +5 percent for new customers and −3 percent for old ones, and the average looks like nothing. So look at groups, but at groups that were named *before* the test. Among 50 groups that one invents afterwards, some will look good by chance.

Be careful with the conclusion “it works for new customers and not for old ones” when one result is significant and the other is not. Suppose that the effects are $3\pm1.2$ and $2\pm1.5$ (standard errors). The first is $2.5$ standard errors from zero and the second only 1.3. But the *difference* of the two is $1\pm1.9$, because $\sqrt{1.2^2+1.5^2}=1.9$. This is nothing. So always test the difference itself.

### Learning the effect for each kind of person

The effect for a person with the properties $x$ is written $\tau(x)$. How can we learn it when we never see both outcomes of anybody? A normal model needs the right answer for each training row, and here the right answer does not exist.

The simplest way trains one model on the treated people and another on the untreated ones, and subtracts the two predictions. This is the **T-learner**, with T for “two”. Its weakness is that the errors of two models are added. If one group is small, its model is poor. The **X-learner** fills in what we did not see. A treated person bought, which counts as 1, and the model of the untreated predicts 0.6 for such a person. So the estimated effect for this person is $1-0.6=0.4$. An untreated person did not buy, 0, and the model of the treated predicts 0.7. The estimated effect is $0.7-0=0.7$. Then a new model learns these estimated effects from the properties.

A **causal forest** goes further. It is built from trees that look for differences in the *effect* and not in the outcome. Suppose that rich customers buy more than poor ones, but the coupon helps both by 5 points. A normal tree would split by income, because this explains the purchases best. If the coupon helps young people by 8 points and old people by 2, the causal tree splits by age. One half of the data chooses the splits and the other half measures the effects, because otherwise each tree would be proud of its own noise. Methods with **doubly robust** scores combine a model of the outcome with the probability of treatment (below).

### Whom should we treat?

What is this good for? A coupon costs 2 euros. Person A buys with 90 percent without it and with 91 percent with it. Person B buys with 20 and 35 percent. A normal model that predicts purchases recommends the coupon for A, who buys most. But the coupon *changes* only B. This way of thinking is called **uplift modelling**: treat a person if $\tau(x)$ times the profit is larger than the cost. With a profit of 20 euros per purchase, A brings $0.01\cdot20=0.20$ and B brings $0.15\cdot20=3.00$. Only B should get the coupon.

The next program learns the effect from a random test with a T-learner and then chooses a fifth of *new* people in different ways. The coupon helps only young people with little activity.

```python
# Whom should we send a coupon? Learn the effect from a random test, choose, and check on NEW people.
from sklearn.ensemble import GradientBoostingClassifier
def people(n):                                                            # age from 0 to 1, activity from 0 to 1; the coupon changes only the inactive young
    P = obs.random((n, 2)); base = .05 + .8 * P[:, 1]; lift = .15 * (P[:, 0] < .4) * (P[:, 1] < .5); return P, base, lift
P, base, lift = people(60_000); t = obs.random(len(P)) < .5; bought = obs.random(len(P)) < base + lift * t
fit = lambda k: GradientBoostingClassifier(max_depth=2, n_estimators=80).fit(P[k], bought[k]); m1, m0 = fit(t), fit(~t)
P2, base2, lift2 = people(60_000); effect = m1.predict_proba(P2)[:, 1] - m0.predict_proba(P2)[:, 1]; likely = m0.predict_proba(P2)[:, 1]
top = lambda v: np.argsort(-v)[:len(v) // 5]                              # money for a fifth of the people
gain = lambda k: (20 * lift2[k] - 2).sum() / len(k)                       # profit of 20 per additional purchase, 2 per coupon
for name, k in (("everybody", np.arange(len(P2))), ("the most likely buyers", top(likely)), ("the largest estimated effect", top(effect))): print(f"coupon for {name:29s}: true effect {lift2[k].mean():.3f}, result per coupon {gain(k):+.2f} euros")
```

| Coupon for | True effect | Result per coupon |
|---|---|---|
| Everybody | 3.0 points | −1.40 euros |
| The most likely buyers | 0.0 | −2.00 |
| The largest estimated effect | 14.7 | +0.95 |

The most natural choice, the likely buyers, is the worst of all. Every coupon is a present to somebody who would have bought anyway. The choice by estimated effect finds almost exactly the right people, and it turns a loss into a gain. Some people even react negatively to a treatment, for example when a letter reminds them to cancel their contract. For them $\tau(x)$ is negative, and they should be left alone.

Before you believe such a model, test the *targeting* in a new experiment. Give the coupon at random to a part of the selected and also to a part of the non-selected people, and compare the effects.

## Off-policy evaluation and the experimentation cascade

### Learning from old decisions

A recommender has shown two items in the past: A with probability 0.8 and B with 0.2. Would a new rule with 0.4 and 0.6 be better? A test costs time. If the old probabilities were written down, we can estimate the answer from the log (Chapter 31).

Take four log entries: A was clicked, A was not clicked, A was clicked, B was clicked. The new rule would show A half as often as the old one, so each entry with A counts $0.4/0.8=0.5$. It would show B three times as often, so the entry with B counts $0.6/0.2=3$. The estimate is $(0.5+0+0.5+3)/4=1.0$. This is **inverse propensity scoring** (IPS), the same idea as the weights for the coupon. It is right on average. But a click rate of 100 percent is hardly believable. The single entry with weight 3 dominates everything. The four weights add up to 4.5 instead of 4, so we have counted more than four entries. If we divide by the sum of the weights, we get $4/4.5=0.89$. This is the **self-normalized** version. It is steadier and has a small error on average.

A model can help. Suppose that it predicts a click rate of 0.6 for A and 0.7 for B. For the new rule this gives $0.4\cdot0.6+0.6\cdot0.7=0.66$, without any weights. But the model may be wrong. So we correct it with the errors that it makes on the log, weighted as before. The errors are $1-0.6=0.4$, $0-0.6=-0.6$, $0.4$ and $1-0.7=0.3$, so

```math
\frac{0.5\cdot0.4-0.5\cdot0.6+0.5\cdot0.4+3\cdot0.3}4=\frac{1.0}4=0.25 .
```

Together the estimate is $0.66+0.25=0.91$. This is the **doubly robust** estimate, and the name says why it is popular. If the model is right, its errors are zero on average, and the correction vanishes, whatever the weights are. If the probabilities are right, the correction repairs any error of the model. So *one* of the two is enough. If both are wrong, it fails, and hidden causes remain a danger.

One more condition is easy to forget: the model must be trained on *other* entries than those that correct it. A tiny example shows why. There are two items, both are clicked always, and the old rule shows each with probability $1/2$. The new rule always shows the first item, so its true value is 1. Our log has a single entry, and the model learns from it: it predicts 1 for the item that it has seen and 0 for the other. If the first item was shown, the estimate is $1+2\cdot(1-1)=1$. If the second was shown, the model predicts 0 for the first item, the new rule never shows the second, and the estimate is 0. The average of the two cases is $1/2$ and not 1, although the probabilities were exactly right. The model has learned its entry by heart, so its error there is zero, and the correction is blind. Now take a model that was fixed before, say with the bad predictions 0.2 and 0.8. The first case gives $0.2+2\cdot(1-0.2)=1.8$, the second 0.2, and the average is 1. The last lines of the switchback program check this example. In practice, one trains the model on a part of the log and corrects it with the rest, in turn, which is cross-fitting again.

If the old rule *never* showed an item, no weight helps, because $1/0$ does not exist. So a very large variance is often a sign of a deeper problem: the old rule has almost never done what the new one wants to do. Cutting off large weights hides this and creates an error. The real cure is more variety in the log. So let the product make a few random choices, for example in 5 percent of the cases, and store the probability. This is cheap and makes later learning possible.

### From cheap to expensive

A new model passes through a **cascade** of tests, from cheap to expensive: tests on old data, off-policy estimates, a direct comparison in which the results of two rankings are mixed into one list (**interleaving**, Chapter 79), a small test for safety, the full test, and a holdout. Each stage removes bad candidates, so that the expensive stages see only a few. Keep a list of how often the stages agree. A gain of 5 percent on old data may have meant a gain online in only one of three cases. Then you know how much to trust it next time.

### Bandits

A test gives half of the customers the worse version until the end. Can we not shift customers to the better version as soon as we suspect which one it is? A **bandit** does this. The name comes from the one-armed bandit, a slot machine: somebody stands before several machines and wants to find the best one without losing too much money on the others.

**Thompson sampling** keeps for each version a curve of its possible success rates, which becomes narrower with more data. For each customer it draws one number from each curve and shows the version with the larger number. A version that may still be the best is chosen from time to time, and a clearly worse one hardly ever. Another rule, the **upper confidence bound** (UCB), chooses the version whose *optimistic* value is largest. If A has 50 successes in 1,000 and B has 3 in 50, the rates are 5 and 6 percent, and two standard errors are 1.4 and 6.7 points. The optimistic values are 6.4 and 12.7 percent, so B is shown, because we know little about it. If B is bad, we will soon know this, and its optimistic value falls. A **contextual bandit** makes the choice depend on the person, with a model instead of one rate per version.

In the last program of the laboratory, the versions have success rates of 5.0 and 5.5 percent, with 20,000 customers. With Thompson sampling, 75 percent of the customers get the better version instead of 50, and there are 1,075 successes instead of 1,050.

This has a price. The worse version is seen by about 3,600 customers instead of 10,000, so its rate is less certain. And its estimate is too low on average: 4.75 instead of 5.00 percent. Why? If a version has bad luck at the start, it is shown less, and the bad luck is never corrected. If it has good luck, it is shown more, and the luck averages out. So only the bad luck stays in the numbers, and a usual test on bandit data is wrong. Store the probability of each choice and weight by it, or keep a small group with fixed shares.

So which one? Take a test when you want to *know* something and keep the decision for a long time. Take a bandit when the choice is short-lived, such as a headline for today, and the result comes quickly. If today's choice changes what people want tomorrow, neither is enough. This is the subject of reinforcement learning (Chapter 30).

## Experimenting with machine-learning models

A new model is a change like any other, and all rules above hold for it. But three things are special. A model brings a bundle of changes that are hard to separate, it uses machines that both groups share, and it *learns*, possibly from the people of the other group.

### What is really compared?

A new model ranks better and is 50 milliseconds slower. The test shows no gain. Is the model bad? Perhaps the better ranking brings +1 percent and the longer waiting costs 1 percent. For the launch, the total counts, because customers would get both. For the research team, the two parts mean very different things: the model is good, and somebody should make it faster.

To separate them, test a third group: the *old* model with an artificial delay of 50 milliseconds. Suppose that revenue is 100 with the old model, 99 with the old model and the delay, and 100 with the new model. The difference between the first two is the effect of waiting, $-1$. The difference between the last two is the effect of the better ranking at equal speed, $+1$. This third group costs money, because it makes the product worse on purpose, so keep it small and short.

The same thought holds for each bundle. If the new model, new features and a new page start together, the test can only say whether the *package* works. A factorial design, with one group for each combination, separates the parts. If this is too expensive, change one thing after the other.

Write down which version each group really uses, and keep this fixed. A typical mistake is a comparison of fresh with stale: the old model is trained again every night by the usual process, and the new one was trained once, three weeks ago, by hand. The new model loses, and the test has only measured the value of fresh data. Either both are trained each night or neither is.

And watch the machines. If both groups share the same servers and the new model needs twice as much computing, everything becomes slower, for the old group too. Then both groups suffer equally, the comparison shows no damage, and after the launch the damage is there. This is interference through hardware. Reserve separate machines for each group, in proportion to its size, and compare the times per group.

### When both groups train the same model

Recommenders learn from clicks. In a test, the clicks of both groups usually go into one collection, and both models are trained on it every night. This breaks the rule that nobody influences the other group. The influence does not go from person to person here. It goes through the training data.

The last program of the laboratory shows how bad this can be. There are 200 items of unknown quality. Recommender A always shows the item that looks best so far. Recommender B does the same but shows a random item in 10 percent of the cases. Alone, A gets stuck with a mediocre item, because it never tries the others. B pays for its search with a tenth of its views, and it finds better items. If everybody got B, the click rate would be 0.147 higher than with A for everybody.

In a test with shared data, something else happens. B finds a good item, the click goes into the common collection, and on the next day A shows this item too. A gets the benefit of the search without paying for it. The test says that B is *worse* by 0.023, which is only the price of its random views. The sign is wrong, and a good idea is thrown away.

If each model learns only from its own group, the test shows +0.139, close to the truth. This is a **data-diverted** test. Its price is that each model sees only a part of the data. With an even split it is half, and most models tolerate this. With 5 percent for the new model, it would learn from a twentieth of what it would have after a launch, and the test would show the result of hunger. So use equal shares, even if this means running both models on, say, 10 percent of the users each, and let the test run over several rounds of training.

Two other ideas are known. One divides not only the users but also the *items*, so that the discoveries of one side do not become visible on the other. Brennan et al. (2023) compare such designs. They call the error **symbiosis bias**, because each model lives partly from the other, and they confirm it in a large real recommender. The second idea keeps all data but weights them (Si, 2023). Suppose that item 7 appears in 3 percent of the views of B and in 1 percent of those of A, with groups of equal size. In the common collection it has 2 percent. To train B on data that look like its own, each view of item 7 gets the weight $3/2=1.5$, and for the training of A the weight $1/2=0.5$. In general the weight is the probability that such a view comes from the own group, here $3/4$, divided by the share of this group, $1/2$. A small classifier can learn this probability. No view is thrown away. The weights repair the *mixture* of the data, and they work only for items that the own group shows at least sometimes.

## Experiments with language models and agents

### Units and measures

“How would you test two prompts for our support assistant?” This is asked in interviews today. The parts are known from the sections above, but each has a new difficulty.

**The unit.** Give each *user* one prompt for the whole test. If single messages were drawn at random, the second prompt would continue a conversation that the first one began, and a good answer would be counted for the wrong prompt. Drawing whole conversations avoids this. But users also learn from one conversation to the next, for example how much they can ask of the assistant, so the user is the safer unit. One user has several conversations, and these are similar. So calculate one number per user, or use the delta method.

**The measure.** What do we want? “The problem is solved, and the user does not come back with it within three days.” This is close to the goal, and it is late. A thumb up is quick, but only few users click it, and those who do are not typical. The length of the conversation can mean interest or despair. Guardrails are the cost per conversation, the time to the first word, the share handed over to a person, and safety violations. The costs have a long tail, because a few conversations are fifty times longer than the usual ones, so cap them or plan with their real variance.

**What must be kept fixed.** The model behind the prompt, its version, its temperature, the documents it can read and the tools it can use must be the same for both groups. If the provider replaces the model in the middle of the test, both groups change, and the result is a mixture of two tests. Log the version with each answer.

**Agents** that act on their own bring back interference. If two agents with different prompts book rooms in the same calendar or change the same code, one group works in the world that the other has left behind. Give each group its own copy of the environment, or draw whole teams or projects.

### A model as judge

Nobody can read a million conversations. So a second model reads them and says “solved” or “not solved”. It makes mistakes, and the question is what they do to the test.

Suppose that the judge recognizes 90 percent of the solved conversations and also calls 20 percent of the unsolved ones solved. The true rates are 0.60 for the old prompt and 0.64 for the new one. The judge reports $0.9\cdot0.60+0.2\cdot0.40=0.62$ and $0.9\cdot0.64+0.2\cdot0.36=0.648$. The difference has shrunk from 0.040 to 0.028. In general, a true rate $p$ is reported as $0.9p+0.2(1-p)=0.2+0.7p$. So each difference is multiplied by $0.90-0.20=0.70$. The number of users grows with one divided by the square of the difference, so we need $1/0.7^2\approx2$ times as many.

This was the harmless case, because the judge made the same mistakes in both groups. It becomes dangerous if the judge likes the *style* of the new prompt. Suppose that it recognizes 95 percent of the solved ones there, because they end with a friendly summary, and is also deceived by 35 percent of the unsolved ones. Then it reports $0.95\cdot0.64+0.35\cdot0.36=0.734$ for the new prompt, and the difference is 0.114, almost three times the truth. It would show a clear gain even if the new prompt were no better at all. So let people check a random sample *of each group*, and do not tell them which group it is.

What do we do with these human answers? Take one group. The judge has read 10,000 conversations and reports 0.62. For 400 other conversations, drawn at random, we have both answers. There, the judge says 0.64 and the people 0.61. So on the same conversations the judge is 0.03 too high. We subtract this and get $0.62-0.03=0.59$. As a formula, with $f$ for the answer of the judge and $Y$ for that of the people,

```math
\hat p=\underbrace{\overline{f}_{\text{all}}}_{\text{judge on 10,000}}+\underbrace{\overline{(Y-f)}_{\text{checked}}}_{\text{correction from 400}} .
```

This is **prediction-powered inference** (Angelopoulos et al., 2023). It is right on average whatever the judge does, because on average the first term is the mean of $f$, the second is the mean of $Y$ minus the mean of $f$, and the mean of $f$ cancels. It has the same form as the doubly robust estimate.

How precise is it? The two terms come from different conversations, so their variances add up. The first is a mean of 10,000 yes-or-no values with the variance $0.62\cdot0.38=0.2356$. For the second, we need the variance of $Y-f$. Suppose that among the 400, the judge said yes and the people no 34 times, and the other way round 22 times. The mean of $Y-f$ is $(22-34)/400=-0.03$. The mean of its square is $56/400=0.14$, so the variance is $0.14-0.03^2=0.139$. The standard error is $\sqrt{0.2356/10000+0.139/400}=0.019$. With the 400 human answers alone it would be $\sqrt{0.61\cdot0.39/400}=0.024$. So the judge saves work if it agrees with the people more often than not. If it is bad, $Y-f$ varies *more* than $Y$ alone, and the correction makes the result worse than no judge at all.

This can be repaired by trusting the judge only a little. Replace $f$ by $\lambda f$ in both terms, with a number $\lambda$ between 0 and 1. The result stays right on average, for the same reason as before, since the mean of $\lambda f$ cancels. With $n$ checked and $N$ other conversations, the variance is

```math
\frac{\lambda^2\sigma_f^2}N+\frac{\sigma_Y^2-2\lambda\sigma_{Yf}+\lambda^2\sigma_f^2}n .
```

Set the derivative with respect to $\lambda$ to zero: $2\lambda\sigma_f^2/N+(2\lambda\sigma_f^2-2\sigma_{Yf})/n=0$. Multiply by $n/2$ and solve:

```math
\lambda=\frac{\sigma_{Yf}}{\sigma_f^2\thinspace(1+n/N)} .
```

If the judge knows nothing, the covariance $\sigma_{Yf}$ is zero, $\lambda=0$, and only the people count. If there are very many judged conversations, $\lambda$ is the slope of the line that predicts $Y$ from $f$. This is CUPED once more, with the judge as the old number. The tuned version is known as PPI++ (Angelopoulos, Duchi and Zrnic, 2023).

The next program compares the four ways for three judges. Look at the last column: a correct 95 percent interval must contain the truth in 95 percent of the repetitions.

```python
import numpy as np
desk = np.random.default_rng(9609)
# Two prompts solve 60 and 64 percent of the conversations. A model judges 10,000 conversations per prompt, people check 400 others.
def conversations(n, solved, hit, false): y = desk.random(n) < solved; return y.astype(float), (desk.random(n) < np.where(y, hit, false)).astype(float)
def one_prompt(solved, hit, false, N=10_000, n=400):
    f_all = conversations(N, solved, hit, false)[1]; y, f = conversations(n, solved, hit, false)
    out = {"judge only": (f_all.mean(), f_all.var() / N), "people only": (y.mean(), y.var(ddof=1) / n)}
    tuned = np.cov(y, f)[0, 1] / (f_all.var() * (1 + n / N))
    for name, lam in (("judge, corrected", 1.), ("corrected, tuned", tuned)): out[name] = (lam * f_all.mean() + (y - lam * f).mean(), lam ** 2 * f_all.var() / N + (y - lam * f).var(ddof=1) / n)
    return out
judges = {"same errors for both prompts": ((.9, .2), (.9, .2)), "likes the style of the new prompt": ((.9, .2), (.95, .35)), "poor judge": ((.6, .4), (.6, .4))}
for title, (old, new) in judges.items():
    runs = [(one_prompt(.60, *old), one_prompt(.64, *new)) for _ in range(3000)]; print(f"judge: {title}")
    for name in runs[0][0]:
        d = np.array([b[name][0] - a[name][0] for a, b in runs]); se = np.sqrt([a[name][1] + b[name][1] for a, b in runs])
        print(f"   {name:17s} difference {d.mean():+.3f} (truth +0.040), standard error {se.mean():.4f}, interval contains the truth in {np.mean(np.abs(d - .04) < 1.96 * se):.0%}")
```

| Judge | Method | Mean difference (truth +0.040) | Standard error | Interval contains the truth |
|---|---|---|---|---|
| Same errors for both prompts | Judge only | +0.028 | 0.0068 | 57 % |
| | People only | +0.041 | 0.0343 | 95 % |
| | Judge, corrected | +0.040 | 0.0271 | 95 % |
| | Corrected, tuned | +0.041 | 0.0247 | 95 % |
| Likes the new style | Judge only | +0.114 | 0.0066 | 0 % |
| | Judge, corrected | +0.040 | 0.0276 | 95 % |
| Poor judge (60 and 40 percent) | Judge, corrected | +0.040 | 0.0447 | 95 % |
| | Corrected, tuned | +0.040 | 0.0336 | 95 % |

The judge alone has by far the smallest standard error, and it is wrong. Many cheap answers make a wrong number precise. The corrected versions are honest, and with a good judge they save about half of the human work: the variance falls from $0.0343^2$ to $0.0247^2$, which is 52 percent. They do not make the test cheap. A difference of 0.04 with a standard error of 0.025 is still not significant, so for this question more than 400 conversations per prompt must be checked by people.

**Five prompts at once.** Do not send five prompts to users at the same time. Choose the best two on stored conversations first, where each candidate answers the same questions and the comparison is made question by question. Then test these two against the old one, with a correction for two comparisons.

### Can models play the users?

It is tempting to ask a language model to act as 10,000 customers. Then a test takes an hour and disturbs nobody. Researchers at Spotify examined this in 2026 with a public collection of old headline tests. A model predicted for each headline how often people would click. Treated as if they were human data, these predictions showed only 39 percent of the human effect. This is a systematic error and not bad luck: the answers of the model pull differences towards zero, so good ideas would be underestimated.

Can one correct this with old tests? The simplest correction, a straight line from the prediction to the human result, failed on tests that had been kept aside. More flexible methods, random forests and boosted trees, came close enough to the human effect that the remaining difference could be chance.

Such a correction rests on two assumptions, and we know both from the section on surrogates. The change must influence people only through what the answer of the model already contains. And the relation between model and people must be the same for the new idea as for the old ones. Old data can support both and never prove them for a new idea. The second fails most easily for ideas that are really new, and exactly for these one would need the simulated users most. The authors also point out that headlines are an easy case, because all changes are short texts. A new layout or a new price is much further away from what the correction has seen.

So use simulated users to sort out weak ideas before a test, or to find pages that are broken. Or use their predictions as an additional $X$ in CUPED, where they can only help or be useless, because the prediction was made without looking at the group. The decision needs people.

### Does a coding assistant make people faster?

This is a question about people and not about a page, and it shows how the design of a test can break although the draw is perfect.

METR tested it in 2025. The unit was the *task*. Sixteen experienced programmers worked on 246 tasks in projects that they knew well, and a random draw decided for each task whether AI was allowed. With AI, a task took 19 percent *longer* (95 percent interval from 2 to 39). The programmers had expected to be 24 percent faster. Afterwards, they still believed that they had been 20 percent faster. The first lesson is about methods: a survey is no test, not even among experts who judge their own work.

The second lesson came with the next round, which began later in 2025 with newer tools. There were 57 programmers and more than 800 tasks. By then, many did not want to work without AI at all. Between 30 and 50 percent of them said that they had left out tasks because they did not want to do them by hand. Others did not take part. The estimates were 18 percent faster for those who had already been in the first study (the interval goes from 38 percent faster to 9 percent slower) and 4 percent faster for the new ones (from 15 faster to 9 slower). METR says that the true gain is probably larger than this and calls its data very weak evidence for its size.

Why is this a problem, if the draw itself was random? Make a small calculation. There are two kinds of tasks, equally many, and both take 4 hours without AI. With AI, the first kind takes 2 hours and the second still 4. On average, AI needs 3 hours instead of 4, so it saves 25 percent. Now half of the tasks of the first kind are never handed in, because nobody wants to risk doing them by hand. Of the tasks in the test, only a third are of the first kind. The average with AI is $(2+4+4)/3=3.33$ hours, and the test shows a saving of 17 percent. The comparison is perfectly fair for the tasks that were handed in. They are no longer the tasks that we wanted to know about. In the words of the field, the **internal validity** is fine and the **external validity** is damaged.

What can be done? One can draw whole persons instead of tasks. Then nobody can hide single tasks. But fewer persons will agree to work without AI for months, and people differ more than tasks, so the test is less precise. One can give everybody the same fixed list of tasks. Or one collects the tasks *before* anybody knows about the draw, and counts how many are withdrawn later. METR discusses the first two ways and also better pay, so that people accept the other group. None of them solves the problem completely.

## Governance

A company with thousands of tests needs rules, because each single test can be wrong in a way that is comfortable for the team that runs it. The rules concern three moments: how a change reaches the users, what is written down before, and how a result becomes a decision.

### Ramps

A new version does not go to everybody at once. First come the employees, then 1, 5, 25 and 50 percent of the users. This is a **ramp**, and each step has its own purpose. At 1 percent we look for crashes and for damage so large that it is visible in a small group. At 5 and 25 percent we see whether the machines can carry the load. At 50 percent we *measure*, because an even split is the most precise one.

Two rules follow. The first people are often not typical: employees, or a single small country. Their results show crashes and not the average effect, so they are not mixed with the random groups. And those who have the new version keep it at the next step. Otherwise people switch back and forth, and nobody stays in their group. With a hash this is simple. Give each user a fixed number from 0 to 999 and the new version to all below a limit. When the limit rises from 50 to 250, everybody below 50 is still below it.

A trap is hidden in the evaluation. On Friday 10 percent of 1,000 customers get the new version, and on Saturday 50 percent. On both days the two versions are equally good: 10 percent buy on Friday and 20 percent on Saturday. Count the new version over both days: $100\cdot0.1+500\cdot0.2=110$ buyers among 600 customers, or 18.3 percent. The old one has $900\cdot0.1+500\cdot0.2=190$ among 1,400, or 13.6 percent. The gain of 4.7 points comes from nothing but the Saturday, which has a larger weight in the new group. This is **Simpson's paradox**: the comparison inside each day shows no difference, and the comparison of the sums shows one. So compare within each day and average the differences, or use only the days with the final shares.

One more thing can be read from a ramp. If the effect shrinks from step to step, this can be a sign of interference: with 1 percent, the new group had the whole stock for itself, and with 50 percent it competes with itself. Novelty would give a similar picture, and the days since the first contact tell the two apart.

### Rules

**Before the start**, write down the question, the primary metric, the guardrails with their limits, the number of customers, the length, the planned looks, the adjustment, and the rule for the decision. This takes ten minutes. It protects against the most natural of all mistakes, which needs no bad intention: after the results are known, there is always *some* metric, some group of customers and some week in which the change looks good.

**Some tests need a second opinion** from people outside the team: tests of prices, tests that touch health, tests with children, and everything that could harm somebody. A test is also a treatment. Nobody asked the users, so ask at least whether they would mind if they knew.

**Negative results must be stored and found.** In many companies, most ideas do not work, and this is normal. If the result disappears in somebody's mail, the same idea is tested again every two years until it succeeds by chance. Suppose that it is useless and tested ten times: with 2.5 percent for a false gain each time, it “works” at least once with a probability of $1-0.975^{10}=22$ percent.

**A guardrail that is broken stops the test without a meeting.** The system does it automatically, with the sequential limits from above, and a person decides whether it may start again.

### From result to decision

| Primary metric | Guardrails | Decision |
|---|---|---|
| Clearly better, interval above the smallest useful gain | Within limits | Launch, with a holdout |
| Clearly better | One clearly broken | No launch; repair the cause and test again |
| Clearly better | One uncertain | Continue until the limit is shown to hold |
| Interval contains zero and useful gains | Within limits | Not decided: more data or a more sensitive test, if it is worth it |
| Interval contains only useless values | Within limits | Stop; keep the simpler version |
| Clearly worse | | Stop, and look for errors and for groups that were named in advance |

The fourth and the fifth row are often confused, because both are “not significant”. Suppose that a gain of 1 percent would pay for the work. An interval from −0.5 to +2.5 percent means “we do not know”: a useful gain is possible, and so is a loss. An interval from −0.1 to +0.2 means “we know that it is small”. The first test was too weak and the second was good. Only the interval tells which.

When is more data worth its price? Only if it can still change the decision. If the launch is right for every value in the interval, stop measuring. If it is right for one end and wrong for the other, compare the cost of two more weeks with the expected loss of deciding now, as in the Bayesian section.

### One test from beginning to end

We return to the shop from the beginning of the chapter and do its test properly.

**Plan.** The primary metric is purchases per customer in 14 days. Today it is 0.20 with a standard deviation of 0.60. A gain of 4 percent, or 0.008, would pay for the work. We need $16\cdot0.36/0.008^2=90{,}000$ customers per group. With 15,000 new customers per day in the test, 180,000 take 12 days, so we take 14 and have two full weeks. The guardrail is the loading time, which may rise by at most 50 milliseconds. Customers are recognized by their login, so that phone and computer show the same version. The plan also says that we subtract the purchases of the four weeks before, and that we look at the result once.

**Day 3.** There are 22,900 customers in the old group and 22,100 in the new one. The plan was 22,500 each. The chi-square sum is $2\cdot400^2/22500=14.2$, which by chance is exceeded in fewer than 2 of 10,000 tests. Something is broken. We do not look at the purchases. The numbers per device show that the missing people have old phones. The new page is reached by a redirect, and on slow phones some visits end before they are logged. We repair the page so that both groups load in the same way, and we start again with a new name for the test, which means a new hash and a new draw.

**Day 14.** The groups have 105,100 and 104,900 customers, which is fine. (More came than planned.) The new group has 0.210 purchases per customer, the old one 0.205. The difference is 0.005 with a standard error of $0.60\cdot\sqrt{2/105000}=0.0026$. The interval is $0.005\pm1.96\cdot0.0026$ and goes from $-0.0001$ to $+0.0101$. This is just not enough.

Now comes the adjustment from the plan. The correlation with the earlier purchases is 0.6, so the variance falls by the factor $1-0.36=0.64$ and the standard error by $\sqrt{0.64}=0.8$, to 0.0021. The adjusted difference is 0.0052, with an interval from 0.0011 to 0.0093. Divided by 0.205, this is a gain of 2.5 percent, with a range from 0.5 to 4.5. We may use this result only because the adjustment was written down before. If we had tried it *because* the first interval contained zero, it would be one of several attempts, and the 5 percent would no longer hold.

**Checks.** Loading takes 20 milliseconds longer, with a standard error of 6. The upper end is $20+1.645\cdot6=30$, below 50, so the guardrail holds. Sorted by days since the first contact, the effect is the same in both weeks, so there is no sign of novelty. Did the groups take goods from each other? Only 2 percent of the products were sold out. Without them, the effect is unchanged.

**Decision.** The gain is probably smaller than the hoped-for 4 percent, but the whole interval is above zero, the change costs little, and nothing got worse. We launch it for 95 percent and keep 5 percent as a holdout for three months. In the report we write 2.5 percent with its interval, and we add that launched effects are usually overestimated. The next section shows by how much.

Compare this with the “+4 percent, significant” from the first page. The product was the same, and it was even a good one. What has changed is that we now know what the number means.

## The portfolio of experiments: winner's curse and shrinkage

### Why launched effects are too large

The company adds up the gains of all launches of a year: +8 percent. The revenue has grown by 3 percent. Nobody has cheated, and each single test was done correctly.

The error lies in the *selection*. Each measured value is truth plus noise. We launch the changes with large measured values, and a value is large if the truth is large *or* if the noise was lucky. So among the launched ones, lucky noise is more frequent than unlucky noise. This is the **winner's curse**. The name comes from auctions, where the winner is often the one who has overestimated the value most.

Let us calculate it. We measure in units of the standard error, so the measured value is $\theta+z$, where $\theta$ is the true effect and $z$ standard normal noise. A change is launched if $\theta+z>1.96$, that is, if $z$ is above $a=1.96-\theta$. The launch has the probability $P(z>a)$. We need the average of $z$ among all values above $a$. This is $\int_a^\infty z\varphi(z)\thinspace dz$ divided by the probability. The derivative of $\varphi(z)=e^{-z^2/2}/\sqrt{2\pi}$ is $-z\varphi(z)$, so the integral is $\varphi(a)$. The average measured value of the launched changes is therefore

```math
\theta+\frac{\varphi(a)}{P(z>a)},\qquad a=1.96-\theta .
```

For a true effect of one standard error, $a=0.96$, $\varphi(0.96)=0.252$ and $P(z>0.96)=0.169$. The average measured value is $1+0.252/0.169=2.49$. The table shows more cases.

| True effect, in standard errors | Launched | Average measured value of the launched | Claim divided by truth |
|---|---|---|---|
| 0 | 2.5 % | 2.34 | – |
| 1 | 17 % | 2.49 | 2.5 |
| 2 | 52 % | 2.77 | 1.4 |
| 3 | 85 % | 3.27 | 1.1 |
| 4 | 98 % | 4.05 | 1.01 |

The curse is a disease of weak tests. A test that was planned with 80 percent power has a true effect of 2.8 standard errors, if the plan was right, and exaggerates little. The same rule applied to effects that are smaller than hoped for exaggerates a lot, and disappointed hopes are the usual case in many companies.

### Pulling the estimates back

We can correct for this. How large is an effect probably, if we have measured 2.5? This depends on what is *usual*. If a friend who is a beginner tells you that he has run a marathon in two and a half hours, you suspect his watch.

Suppose that the true effects of our ideas spread around zero like a normal curve with the standard deviation 0.5, and that the measurement has the standard error 1. We want to predict the truth $\theta$ from the measured value $m=\theta+z$ by a line through zero, $\hat\theta=w\thinspace m$. The best slope is the covariance divided by the variance, as in CUPED. The covariance of $\theta$ and $\theta+z$ is the variance of $\theta$, since the noise is independent, and this is $0.5^2=0.25$. The variance of $m$ is the sum of both, $0.25+1=1.25$. So

```math
w=\frac{\text{variance of the true effects}}{\text{variance of the true effects}+\text{variance of the noise}}=\frac{0.25}{1.25}=0.2,
```

and the best estimate is $0.2\cdot2.5=0.5$. We have pulled the measured value towards the usual value, and the name of the method is **shrinkage**. (For two normal curves, this line is also the exact mean of $\theta$ given $m$. For other curves it is only the best *line*.) With a precise measurement the weight is near 1, and the measured value stays almost as it is.

Shrinkage also removes the winner's curse, and this is remarkable, because the formula does not ask whether the change was launched. The reason is that the estimate is right on average for *each* measured value separately, as long as the assumption about the usual effects is right. All changes with the measured value 2.5 have true effects around 0.5, so it does not matter that we look only at the large values.

Where do we get the spread of the true effects? From all old tests together. If the measured effects of 500 tests have the variance 1.25 in units of the squared standard error, and the noise explains 1, then the true effects have the variance 0.25. This is called **empirical Bayes**: the assumption about what is usual is not invented but measured.

One warning belongs to the curve. Real effects are rarely normal. Most ideas do almost nothing, and very few have a large effect. A normal curve treats a measured value of 6 as an exaggeration and shrinks it to 1.2, although such a value is certainly not noise. A better assumption has two parts: with a probability $\pi_0$ the effect is exactly zero, and otherwise it comes from a wide normal curve with the standard deviation $s$. Then the estimate has two steps. First calculate, by the rule of Bayes, the probability that this effect is not zero. Then multiply it by $s^2/(1+s^2)$ and by the measured value.

The next program does this for 5,000 invented ideas. In truth 60 percent of them have no effect, and the others come from a curve with a few very large values. The program does not know this. It searches for the $\pi_0$ and the $s$ under which the measured values are most probable.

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

The rule “launch if above 1.96” launches 290 ideas. They claim 811 together, and the truth is 405, half of it. 29 percent of the launches have no positive effect at all. The fitted curve has $\pi_0=0.92$ and $s=3.23$. This is not the truth (0.60), because the simple curve calls many tiny effects “zero”. For the practical purpose it is good enough: after shrinkage, the claims of the same 290 launches sum to 381, close to the true 405.

It is instructive to see what this curve does with single values. A measured 2.5 becomes 0.70, because the probability that there is any effect is only 31 percent. A measured 4 becomes 3.6, and a measured 6 becomes 5.5. So the doubtful ones are pulled strongly and the clear ones hardly.

Does shrinkage also lead to better *launches*? Here it does not. With a cost of 0.3 per launch, the simple rule brings a net value of 318. Launching when the shrunken estimate is above this cost brings 300 with 242 launches, and a stricter limit of 0.6 lowers the share of useless launches from 29 to 18 percent and the value to 265. The fitted curve is too simple in the region in which the decisions are made. So use shrinkage first for honest accounts: for the report at the end of the year, for the comparison of teams, and for the question whether a program of tests is worth its cost. And compare the sum with a holdout, which needs no assumption about curves.

## Research state, 2023–2026

**Intervals that may be checked at any moment** have left the theory. Lindon et al. (2022) extended them to linear regression, so that they work together with the adjustments of this chapter, and showed their use with test data of Netflix. Ramdas et al. (2022) describe the common theory behind them, in which evidence is the money of a player in a fair game, as in our coin example. What remains is the price: such a test needs more data than one with a few planned looks if the effect has the planned size.

**Markets.** Johari et al. (2022) showed that drawing customers is right when offers are plentiful, that drawing offers is right when they are scarce, and that a draw on both sides can be right in both extremes. Li et al. (2021) add a practical choice that is often forgotten, the *share* of treated people: the share with the smallest error on average is not the one with the smallest noise, so a platform must choose between the two. For switchbacks, the best plan is known if the length of the carryover is known (Bojinov, Simchi-Levi and Zhao, 2023).

**Networks.** Since the first work on clusters in graphs (Ugander et al., 2013), the question has been how to win back precision. One recent idea uses only people whose friends *all* lie in their own cluster. They live in the pure state, and no weights are needed. But they are not typical, since well-connected people have friends everywhere, so a model trained on the whole network corrects the difference (Chen et al., 2026). This is again the idea of prediction-powered inference. The evidence in that paper comes from simulations.

**Models that learn during the test** are a new source of interference, as described above. The known designs reduce it and pay in data, in variance, or with an additional model for the weights.

**Surrogates** have been tested on hundreds of old experiments of single companies, and methods for changes that stay in place for a long time have been checked with two large tests at WeChat (Huang et al., 2023). The open question is how to *notice* that a surrogate has stopped working because the product or the users have changed. The only sure sign is a new long test, which is what one wanted to avoid.

**Generated users and judges.** With a sample of human answers, a judge can be used without trusting it. This is settled as mathematics. When generated users may replace people is not settled, and the tests so far concern easy cases such as headlines.

**Measuring the use of AI at work** has become harder, because there are fewer and fewer people who will work without it. The same will happen with other tools that people like, and it is a problem of the design that no formula in the analysis removes.

## Worked design: an experimentation platform

**Task.** “Design the system in which our company runs 2,000 tests at the same time.” The interviewer wants to see two things: that you can build a system that is fast and does not fail, and that you know how such a system produces wrong *conclusions* while all servers are healthy. Say this at the beginning, and then go through the parts in the order in which a user meets them.

**Requirements and numbers.** Ask first: how many users, which units, how quickly must a result be there? Assume 100 million users per day, each of whom meets 20 tests. This is 2 billion exposures per day, or 23,000 per second on average and perhaps three times as many at the peak. At 100 bytes each, it is 200 GB per day. One entry per user, test and day is enough for the analysis, so the client and the stream drop repeated ones. Results once per day are enough for decisions. For alarms we want a minute.

**Assignment.** The version must be known before the page is built, in much less than a millisecond, and the page must work even if our platform is down. So there is no central service that is asked for each request. A small library in each service calculates the hash. The list of all tests, with their ranges, shares and conditions, is sent to all servers and has a version number. If the list cannot be loaded, the last one stays in use. If a test is stopped, all servers must know it within a minute. The next program is such a library in its simplest form. It uses two different hashes: the first decides *which test* of a layer a user belongs to, and the second decides the version inside this test.

```python
import hashlib
import numpy as np
from scipy import stats

def number(text, places=1000): return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") % places
class Assignment:
    """layers: {layer: {test: {"range": (from, to), "share": share of the new version, "on": bool}}}. The same table lies on every server."""
    def __init__(self, layers, fixed=None):
        self.layers, self.fixed = layers, fixed or {}                      # fixed: versions for testers and for the holdout
        for name, tests in layers.items():
            used = sorted(t["range"] for t in tests.values()); assert all(a[1] <= b[0] for a, b in zip(used, used[1:])), f"tests overlap in layer {name}"
    def version(self, user, test):
        for layer, tests in self.layers.items():
            if test in tests:
                t = tests[test]
                if not t["on"]: return "old", "test is stopped"
                if (user, test) in self.fixed: return self.fixed[user, test], "fixed by hand, not analysed"
                if not t["range"][0] <= number(f"{layer}:{user}") < t["range"][1]: return "old", "not in this test"
                return ("new" if number(f"{layer}/{test}:{user}") < 1000 * t["share"] else "old"), "in the test"      # a second, independent number
        return "old", "unknown test"

def table(share, on=True): return {"ranking": {"rank 17": {"range": (0, 500), "share": share, "on": on}, "rank 18": {"range": (500, 1000), "share": .5, "on": True}},
                                   "page": {"colour 4": {"range": (0, 1000), "share": .5, "on": True}}}
users = range(100_000); small, large, server2 = Assignment(table(.05)), Assignment(table(.25)), Assignment(table(.25))
a, b = [small.version(u, "rank 17") for u in users], [large.version(u, "rank 17") for u in users]
assert b == [server2.version(u, "rank 17") for u in users]                 # another server gives the same answers
assert all(y[0] == "new" for x, y in zip(a, b) if x[0] == "new")           # nobody loses the new version when the share grows
took = [v for v, why in b if why == "in the test"]; new = took.count("new"); print(f"in the test {len(took):,}, new version {new / len(took):.1%}")
print(f"p-value of the planned split: {stats.chisquare([new, len(took) - new], [.25 * len(took), .75 * len(took)]).pvalue:.2f}")
c = [large.version(u, "colour 4")[0] for u in users]; four = np.zeros((2, 2))
for (v, why), w in zip(b, c):
    if why == "in the test": four[int(v == "new"), int(w == "new")] += 1
print(f"new colour among 'old' {four[0, 1] / four[0].sum():.3f}, among 'new' {four[1, 1] / four[1].sum():.3f}; p-value of independence {stats.chi2_contingency(four)[1]:.2f}")
print("after the emergency stop:", Assignment(table(.25, on=False)).version(8412, "rank 17"), "| unknown name:", large.version(8412, "rank 99"))
```

Look at what the program checks, because this list is the best answer to “how would you test it?”. Two servers give the same answer. When the share grows from 5 to 25 percent, nobody loses the new version. The shares are right, with the chi-square test. A test in another layer is split evenly inside both groups. After an emergency stop, and for an unknown name, everybody gets the old version. Why two hashes? Suppose that there were only one. A test uses the numbers 0 to 499 of its layer, and its new version gets 0 to 249. When it ends, the next test takes over the same range, and its new version again gets 0 to 249. These are exactly the same people. Whatever the last test has left behind, for example a habit, would now look like an effect of the next one. A second number that contains the name of the test mixes the people again.

Users who are not logged in have only the number of their browser. If somebody logs in during a visit, there are two numbers for one person. One must decide which one counts, usually the one that was used first in this visit, and exclude people who have seen both versions.

**Exposure and data.** The library writes an exposure at the moment when the versions would *differ*, in both groups, and not when the page is opened. Exposures and events go into a stream. From there two ways lead on. A quick path calculates errors, crashes and times per version every minute, and it stops a test if a guardrail breaks. It may be slightly wrong. The official path runs once per day, removes duplicates, waits for late events, and produces one row per user and test: the group, the day of the first exposure, the metrics since then, and the same metrics from before the start. The metrics are calculated *once* per user and day for all tests and then joined, because calculating 200 metrics separately for 2,000 tests would repeat the same work 2,000 times.

There is a small trap here that experts like to ask about. For a mean it is enough to add up daily sums. For the *variance* it is not. A user who buys on Monday and on Tuesday has the value 2 for the whole test, and its square is 4, while the squares of the two days add up to $1+1=2$. So the system must keep the sum of each user and can only then square it.

**Analysis.** First the checks: sample ratio, comparison before the start, share of missing data. If they fail, the effects are *not shown*. A warning next to a number is not enough, because people copy the number and forget the warning. Then come the effects with their intervals. The standard includes CUPED, the delta method for ratios, planned looks for the primary metric and tests for any time for the guardrails. For tests of cities or blocks of time, the unit of the analysis is taken from the configuration of the draw, so that nobody can choose the wrong one by mistake. The page shows whether the test can still find the useful effect, and it marks results of groups that nobody named before.

**Trust.** Every night, hundreds of A/A tests run on old data. The share of false alarms must be close to 5 percent for each metric. A metric with 12 percent has a wrong standard error, and it is blocked. A known effect is added to test data, and the system must find it. These two tests check the statistics like unit tests check a program.

**What can fail?** Two tests disturb each other: compare their four combinations, and put them into one layer if they do. Robots create thousands of views: they are removed by rules that were fixed before the test and that work equally in both groups. A metric is changed: old versions stay available, and all days are calculated again for both groups. The fast path is confused with the official one: it carries no effect on the primary metric, so nobody can use it for a launch. The list of tests contains a mistake: a new list first goes to one percent of the servers, like any other change of software.

**What would you build first?** The library, the exposure log, one good metric table, the sample ratio check and intervals. These parts serve nine of ten tests. Sequential limits, switchbacks and models for the effect of single people come later. This order is often asked at the end, and a good answer shows that you know which parts carry the weight.

## Worked design: testing a marketplace ranking change

**Task.** Customers look for a craftsman. A new ranking should bring more bookings. Today 12 percent of 50,000 requests per day lead to a booking. We want to find a relative gain of 5 percent with 90 percent power. (This follows a reported question from Thumbtack.)

**The simple plan.** Begin with it, because the interviewer wants to see the formula. The gain is from 12.0 to 12.6 percent, so $\Delta=0.006$. The two rates have different variances, $0.12\cdot0.88=0.1056$ and $0.126\cdot0.874=0.1101$. In the derivation of the number of customers, $2\sigma^2$ becomes the sum of the two, and for 90 percent power the factor is $(1.96+1.28)^2=10.5$:

```math
n=\frac{10.5\cdot(0.1056+0.1101)}{0.006^2}\approx63{,}000\quad\text{requests per group.}
```

With 50,000 requests per day for both groups, this takes 2.5 days. We would run it for two weeks because of the weekdays.

**The problem.** Now say why this plan is probably wrong. A good craftsman can serve only a few customers per week. If the new ranking sends the requests to the best ones, the old group finds them busy. So the new group wins jobs that the old group loses, and the simple test shows too much, as in the hotel. A second, smaller point: the same customer asks several times, so we must draw at least customers and not requests.

**Drawing regions.** Customers and craftsmen of a region rarely leave it, so the influence stays inside. Suppose that we have 400 regions. In two weeks there are 700,000 requests, 1,750 per region. The price is the design effect. Suppose that old data show a correlation of only 0.003 inside a region. Then the design effect is $1+1749\cdot0.003=6.2$, and the 700,000 requests are worth 112,000 independent ones. We need $2\cdot63{,}000=126{,}000$. This is not enough.

Would four weeks help? The region then has 3,500 requests, the design effect grows to 11.5, and the value rises only to 122,000. For endless time, the limit is the number of regions divided by the correlation, $400/0.003=133{,}000$. So more time hardly helps, because the regions themselves differ. What helps is to remove this difference: subtract the booking rate of each region from before the test. If this removes 30 percent of the variance, $0.7\cdot126{,}000=88{,}000$ are enough, and two weeks suffice. If the correlation is larger than assumed, we are in trouble again, so we measure it before we promise a date.

**Metrics.** The primary metric is *finished* jobs per request and not only bookings, since a booking can be cancelled. Guardrails, each with a limit, are the time until the first answer, cancellations, complaints, the time to load, and the share of jobs that go to the top tenth of the craftsmen. New craftsmen must still get jobs, or in a year there will be no good ones.

**Looks.** Two planned looks with O'Brien–Fleming limits, after one week and after two. A guardrail for complaints can stop the test at any time.

**In addition** we run a small test by customers in regions that do not belong to the main test. It is cheap, and we expect it to show too much. The difference between the two results tells how strong the interference is. If it turns out to be small, the next ranking can be tested by customers, with the precise and simple design.

**Decision.** If finished jobs rise and the share of the top tenth goes above its limit, we do not launch, even though the primary metric has won. We limit how many requests one craftsman gets per week and test again. If the result is uncertain, we look at the interval and compare its lower end with the cost of the new system. Say this rule before the test, and the discussion afterwards will be short.

## Implementation laboratory

The following five programs repeat the central calculations of the chapter. The first four belong together and share one source of random numbers, so run them in this order.

### The number of customers

The first program calculates the number of customers for a conversion of 5 percent and an absolute gain of 0.1 points, which is 2 percent relative. The answer is 745,644 per group. Then it invents 400 tests with exactly this effect and counts how many are significant. It is 80 percent, as planned. In an interview, this second step is a quick way to test your own formula. If the simulation shows another power, the formula was applied wrongly, for example with the total number instead of the number per group.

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

### Subtracting the past

The second program shows CUPED with 50,000 customers per group and a true effect of 0.02. The correlation between the purchases before and during the test is 0.75, and the variance falls to 0.44, exactly $1-0.75^2$. Compare the two intervals in the output: ±0.019 becomes ±0.012, a third shorter, without a single additional customer. The raw result, 0.0149, would not have been significant, and the adjusted one, 0.0165, is.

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

### The standard error of a click rate

The third program compares the naive standard error, the delta method and a bootstrap that draws whole customers. The last two agree on 0.00052. The naive one, 0.00037, is about 30 percent too small, because it treats all impressions of a customer as independent. The factor grows if customers differ more or have more impressions each.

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

### Looking every day

The fourth looks every day for 20 days at a test without any effect and stops at the first “success”. This happens in 27 percent of the tests instead of 5. Change the number of days in the call and watch the share grow. It has no upper limit below 100 percent: who looks long enough always finds something.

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

The last program contains four experiments from the text. The first shows that users of a feature cannot be compared with the control group. The second lets two recommenders learn from shared or from separate data. The third finds the wrong slope between two metrics in many weak tests and repairs it. The fourth compares a bandit with an even split, and its last columns show that the rate of the neglected version is estimated too low.

```python
# Laboratory: people who do not use the feature, models that share training data, proxies from weak tests, and bandits.
import numpy as np
lab = np.random.default_rng(9696)

# 1. 70% of the people in the treatment group use the feature. Eager people use it more and buy more anyway. True effect of use: 1.0.
n = 400_000; eager = lab.random(n) < 0.5; z = lab.random(n) < 0.5
use = z & (lab.random(n) < np.where(eager, 0.9, 0.5)); y = 10 + 4 * eager + 1.0 * use + lab.normal(0, 5, n)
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
K = 20_000; tS = lab.normal(0, 0.5, K); tY = 0.5 * tS + lab.normal(0, 0.2, K)
noise = np.array([[1.0, 0.9], [0.9, 1.0]]); e = lab.multivariate_normal([0, 0], noise, K); S, Y = tS + e[:, 0], tY + e[:, 1]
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

**“How do you choose the randomization unit?”** I ask who influences whom, and who would see both versions. Then I take the smallest unit that keeps these together, because more units mean more precision. For a change of a page this is the user, recognized by the login. If users share drivers or stock, it is a region or a block of time for the whole market. The analysis must count the same units. If I draw 200 cities, I have 200 observations, no matter how many people live there.

**“Your CTR went up but clicks per user fell. What happened?”** The click rate is clicks divided by impressions, and the lower part has fallen more than the upper one. Perhaps the new version no longer shows bad items, or the page is slower and people see less of it. In the first case the product may be better, and in the second it is worse. So I look at both parts and at the loading time, and I decide by a number per *user*, for example visits that ended with success.

**“How do you get results faster without more traffic?”** The number of users is proportional to the variance and to one divided by the square of the effect. So I work on both. I subtract what was known about each user before the test. I compare only those who could be affected, chosen in the same way in both groups. I cap extreme values or choose a less noisy metric. And I plan several looks with strict early limits, so that a large effect ends the test early.

**“What is sample ratio mismatch and why does it matter?”** The groups do not have the planned sizes, and the difference is larger than chance allows. Then some people are missing in one group, and they are usually special, for example those with slow phones. So the groups are no longer comparable, and more users do not repair this. I show no effect, look for the step at which they disappear, repair it, and start again with a new draw.

**“How do you test a change in a two-sided marketplace?”** First I ask what is scarce. If customers take the same offers from each other, a test by customers counts each booking twice, once as a gain and once as a loss. Then I draw regions or blocks of time for the whole market, or I draw both sides. In addition, a small test by customers shows how strong the influence is, and this helps to choose the design next time.

**“When would you use difference-in-differences?”** If a change came to some places and not to others, and nobody drew the places at random. I subtract the earlier level of each group and compare the *changes*. This assumes that without the change both would have developed equally. I plot the difference between the groups for the months before, and it should be constant. This makes the assumption plausible, and it does not prove it for the time after.

**“The p-value is 0.20. Has the change no effect?”** I cannot say this. A large p-value means that chance alone could explain the result. It does not mean that chance is the only explanation. I look at the interval. If it goes from −1 to +5 percent, the test was too small to answer. If it goes from −0.1 to +0.2 percent and only 1 percent would matter to us, I can say that the effect is too small to be useful.

**“Why not just compare users of the feature with non-users?”** Because the coin decided who was *offered* the feature, and the people themselves decided whether to use it. Eager people use it more and would have bought more anyway. I compare all assigned users. If the offer alone does nothing and nobody else can get the feature, I divide this effect by the share of users, and this gives the effect for those who use it.

**“A/B test or bandit?”** A test if I want a reliable number and a decision that lasts. A bandit if the choice is short-lived, the result comes quickly, and it is expensive to give people the worse version. The bandit wins more during the test and tells me less afterwards. It shows the worse version rarely, and the estimate for this version is too low on average.

## Hard interview questions with worked answers

**Q1 (novelty). “A new feed ranker shows +3% engagement in week one, +1% in week two and −0.5% in week four. What do you conclude?”** The average of the test is positive, and the answer is still no. The curve says that the product after four weeks is not the product of the first week. Before I call this novelty, I check two things. First, the calendar mixes people who came early and late. So I sort users by days since their first contact with the feed, in both groups. If each group of users starts high and falls, it is novelty. I also look at users who are new to the product, who have no old habit. Second, I exclude a change in the outside world: did the control group move in week four, and did another launch happen?

For the decision I use the level at the end with its interval, and also satisfaction and the share of people who come back. −0.5 percent may be noise or real harm. If the interval contains both, I keep the test running for a part of the users instead of launching. I would add one thing about feeds: a ranker also changes the data from which it will learn next month, so even four weeks do not show everything, and a holdout is worth its price.

**Q2 (interference). “A user-level A/B test of a ride-hailing pricing change shows riders in treatment get shorter waits. Is that the effect of the policy?”** Not necessarily, because both groups share the drivers. I think through two cases. If the new price makes treated riders order less, more drivers are free for *everybody*. Then the control group also waits less, and the test shows too little of the improvement. If the price attracts drivers to treated riders, the control group waits longer, and the test shows too much, because one group's gain is the other's loss. The test alone cannot tell me which case I have.

I would change the price for a whole city in blocks of time, drawn at random in pairs. I drop the first part of each block, because the drivers need time to move. I measure finished rides, waiting times and the income of the drivers for the whole city. And I say what this does not show: over months, drivers change their hours when prices change.

**Q3 (power). “The team wants to detect a 0.5% relative change in revenue per user, which has a coefficient of variation of 5. How many users are needed, and what can you do?”** The coefficient of variation is the standard deviation divided by the mean. In the formula $n\approx16\sigma^2/\Delta^2$ I divide both $\sigma$ and $\Delta$ by the mean. This gives $n\approx16\cdot5^2/0.005^2=16$ million per group, too many for most products.

Now I reduce it step by step. Capping the largest values may bring the 5 down to 3, which gives 5.8 million, and we then measure the effect on capped revenue. A correlation of 0.7 with old purchases multiplies this by 0.51, so 2.9 million remain. If only a third of the users can be affected, I compare only these. The effect among them is three times as large, so I need a ninth of the number of *them*, which means a third of the visitors, about 1 million per group. And I ask whether 0.5 percent is really the smallest gain that matters. For 1 percent, the number falls to a quarter.

**Q4 (OPE). “Can off-policy evaluation replace the A/B test for a new recommender?”** Only for a first selection. It weights each old decision by how much more or less often the new system would have made it. For this it needs the logged probabilities, and the old system must sometimes have shown what the new one wants to show. If the new system is very different, a few log entries get enormous weights, and the estimate rests on them. If it recommends items that were never shown, no weight exists at all. And the log cannot contain how people would *change*, because nobody has lived with the new system yet. So I use it to remove weak candidates before a test. I keep a list of its forecasts and the later results, so that after a year we know how far to trust it.

**Q5 (monitoring). “Product wants to look at the dashboard every day and stop as soon as it is significant. Give them a valid procedure.”** I separate two wishes. For *harm*, they may look at any time, with a test that is valid at any time, and for a crash they do not need statistics at all. For *success*, we plan about five looks with strict early limits after O'Brien and Fleming. In our simulation this has 79 percent power instead of 80 and saves about 20 percent of the time if the effect is real. The daily look with 1.96 would call 28 percent of the useless changes a success.

If they insist on looking for success every day, the test for any time is honest too. It has a price: at the planned size of effect it finds 51 percent instead of 80. I also tell them that an effect that has stopped a test early is probably overestimated. We stop when the numbers look best.

**Q6 (marketplace). “Should we randomize buyers or listings for a ranking change?”** It depends on what is scarce. Suppose that there are plenty of free listings. Then buyers do not disturb each other, and drawing buyers is right. Drawing listings is wrong here: each buyer books only one, so an improved listing wins its booking from another listing in the control group. Now suppose that listings are scarce. Treated buyers take listings from the others, so drawing buyers shows too much, and drawing listings is nearly right, because each free listing is booked soon in any case. In our model, the wrong choice doubles the effect in each case.

For a *ranking* change there is one more point. A ranking orders a whole list, so “this listing is treated” has no clear meaning unless the change concerns single listings, such as a badge. If the balance of the market changes during the day, I use regions, blocks of time, or draws on both sides.

**Q7 (portfolio). “Our launched experiments claimed 8% total revenue lift last year, but revenue grew 3%. Why?”** The main reason is selection. We launch what looked good, and what looked good has often been lucky. In our simulation the claims were twice the truth, and 29 percent of the launches had no positive effect. The weaker the tests, the stronger this is. Other reasons are novelty that has faded, launches that take sales from each other, and tests of single groups whose gains were reported as if they held for everybody.

But 3 percent growth alone does not prove small effects. The market might have fallen by 5 percent without the launches. So I would do two things. I shrink the estimates with the experience of all tests, which gives an honest sum without a new experiment. And I compare this sum with a holdout that has seen none of the launches. For the next year, I would report the shrunken values from the beginning.

**Q8 (diagnosis). “Conversion is 5.0 percent. We hoped for +7 percent relative. The test shows a significant −2 percent. 80,000 users come per day. How large should the test have been, and what do you do now?”** *(Reported: Thumbtack, PracHub, 2025, in our wording.)* From 5.00 to 5.35 percent with 80 percent power, I need $7.85\cdot(0.0475+0.0506)/0.0035^2\approx63{,}000$ users per group. If 10 percent of the users are lost for the analysis, 72,000 per day remain, so this takes less than two days. We should still run it for one or two weeks because of the weekdays. If earlier data explain 30 percent of the variance, 44,000 per group are enough.

For the negative result, I first doubt the test and then the product. Is the split right? Do both groups log the same way, and did somebody change the definition of a conversion? Was the loading time worse? Then I look at the days. A constant loss from the first hour looks like an error, and a loss that shrinks looks like learning. Then I look at groups by country and device. If one browser has all the loss, it is a bug. Did somebody stop at a bad moment? If all is in order, the change is worse, and I do not launch. I repair and repeat only if I have found a concrete cause. Repeating the same test in the hope of a better number is not a diagnosis.

**Q9 (no switchback). “We want to know what happens if customers get a car sooner. You cannot use a switchback. What do you do?”** *(Reported: Uber, PracHub, 2026, in our wording.)* First I separate two things: the *displayed* waiting time and the *real* one. If only the display changes, I can draw riders. But a wrong display is a promise that we break, so I would test it only within honest limits, such as different rounding.

The real waiting time needs more drivers or a better dispatch. This affects everybody in the city. So I would draw cities or separate districts, choose pairs of similar cities, and subtract their earlier values. With few cities, I would use a synthetic control and test by permutation: how large is the “effect” in cities where nothing happened? As a further source I would look for lucky pushes. For example, a request that arrives just before or just after a driver becomes free gets a different waiting time almost by chance.

Each of these ways has its own assumption, and I would name it. For the districts, it is that drivers do not move over the border, which I can check in their positions. For the lucky push, it is that the moment of the request influences the ride only through the waiting time. If the ways agree although their assumptions are different, I trust the result. For the launch I count finished rides and the income of the drivers in *all* districts, because a district can get faster by taking cars from its neighbour.

**Q10 (language models). “How would you test two prompts for a support assistant that is in use?”** *(Listed on PracHub without a company, 2026, in our wording.)* I draw users, because one conversation must not switch, and because users learn. The primary metric is “solved and not returned within three days”. Guardrails are cost, waiting time, handovers and safety. The model, its version and its documents are the same for both prompts. I calculate one number per user, since one user has several conversations.

If a model judges the conversations, two things can happen. If it makes the same mistakes for both prompts, the difference shrinks: with 90 percent hits and 20 percent false hits to 70 percent, so I need twice the users. If it likes the style of one prompt, it can invent a difference. So people check some hundred conversations from *each* group without knowing the group. The mean of “people minus judge” in this sample is added to the result of the judge. This is right on average, however bad the judge is. Before the test I remove weak prompts on stored conversations, so that five candidates become two.

**Q11 (shared learning). “A new recommender explores more. In the A/B test it loses. The research team says that the test is unfair. Are they right?”** They can be. If both systems learn from the same clicks, the old one profits from the discoveries and does not pay for them. In our simulation, such a test showed −0.02, while a complete change would have brought +0.15. So the test did not only show too little. It had the wrong sign.

I would let each system learn only from its own users, with equal group sizes, and run it for several training rounds, because the exploration pays only after the model has learned from it. But the claim must be tested and not only believed. If the new system also loses with separate data, it is worse. And I would write down beforehand which test will count. Otherwise “the test was unfair” becomes the answer to every loss.

**Q12 (participation). “We drew tasks at random and compared them with and without an AI tool. Still the result may be wrong. Why?”** The draw makes the comparison fair for the tasks that were handed in. If people leave out exactly those tasks that they do not want to do without the tool, these tasks are missing, and the result describes the rest. In the example of this chapter, a true saving of 25 percent becomes 17 percent, because half of the best tasks are missing.

There are other problems. Tasks without the tool are given up more often, so the finished ones are the easy ones. Time is measured badly when several things run at once. And people behave differently because they know their group. I would collect the tasks before anybody knows the draw, count how many are withdrawn, and report the range that the missing ones could produce.

**Q13 (split and power). “An advertisement test was planned with 90 percent of the people in the new group and 10 in the old. The log shows 92 to 8. Is this a problem? The result is positive but not significant. What do you tell the advertiser?”** *(Reported: ByteDance, PracHub, 2026, in our wording.)* First I ask what was counted. If people were drawn but *impressions* are counted, 92 to 8 can simply mean that the new advertisement was shown more often per person, and this says nothing about the draw. If people were counted, I need their number. With 1,000 people, the chi-square value is 4.4, which happens by chance in 3.5 percent of the tests. With 100,000 people it is 444, and something is broken. A typical cause: a person is only counted when an advertisement is served, and the new version wins more auctions. Then the counting itself depends on the version, and I go back to the draw and count from there.

To check the balance beyond the number, I compare the groups on data from before the test: purchases, activity, country, device. With 20 such comparisons, one will look significant by chance, so I judge the size of the differences and test all of them together. If the fault lies on a single platform, I can report the others, if I would have made this division also without knowing the result. Then I say clearly that the answer holds only for these platforms.

For the result, I show the interval and not the word “significant”. Suppose that it goes from −1 to +7 percent. Then the data fit a small loss and a large gain. We do not know that it works, and we do not know that it does not. Before the test, one could have calculated the number of people. With 90 to 10, the test needs $1/(4\cdot0.9\cdot0.1)=2.8$ times as many as with 50 to 50. Now, after the end, I can subtract the purchases from before the test if this was planned, or I can plan a new test with an even split. What we must not do is continue until it becomes significant. As the simulation in this chapter shows, daily looks turn 5 percent of false alarms into 27.

**Q14 (spillovers). “We launch a feature with which people invite friends. Design an experiment that measures the effect on the user and the effect on their friends.”** *(Reported: Meta, PracHub, 2025, in our wording.)* I define three numbers first. The **direct** effect is what changes for a person if only *they* get the feature. The **spillover** effect is what changes for a person without it when their friends get it. The **total** effect is what a full launch would bring, both together.

One draw cannot separate them, so I draw twice. First I divide the network into groups with few connections to the outside, and I draw which groups take part. In the others, nobody gets the feature. Then, inside each group that takes part, I draw *half* of the people. Now I have three kinds of people: treated ones in active groups, untreated ones in active groups, and people in groups without anything. The second minus the third is the spillover. The first minus the second is the direct effect in a half-treated group. If the inactive groups have 10.0 actions per week, the untreated people in active ones 10.4 and the treated ones 11.2, the spillover from half of the friends is 0.4 and the direct effect 0.8. If the spillover grew in proportion to the share of treated friends, a full launch would bring $0.8+2\cdot0.4=1.6$. To test this proportion, I use different shares in different groups, say 25, 50 and 75 percent.

The precision comes from the number of *groups*. I calculate the design effect from old data and analyse one number per group and kind of person. Connections between groups remain, so the inactive groups are touched a little, and I report the result also for people whose friends all live in their own group. Not everybody uses the feature, so I compare all assigned people. As guardrails I watch unwanted messages, blocked contacts and reports, because the friends did not ask for the invitations. If the spillover is positive and the direct effect is zero, the feature is still good for the network, and I would launch it on the total effect.

**Q15 (the worried manager). “Your model wins the A/B test on the primary metric. Your manager fears that it harms the user experience in the long term. What do you do?”** *(Reported: Google, PracHub, 2026, in our wording.)* I take the worry seriously, because the test cannot refute it. A significant gain in two weeks says that chance is a poor explanation for the gain in these two weeks. It says nothing about the next six months. I ask what kind of harm is meant, because each kind has its own early signs. If people get tired of the content, the effect falls with the days since the first contact, and variety shrinks. If they lose trust, complaints and hidden posts rise. If the gain comes from more advertising, visits per week fall slowly.

Then I propose a decision that does not wait for certainty. We launch for most users, keep 5 percent on the old model for three months, and agree now on two or three numbers and on the limits at which we go back. Before that, I look into old tests: did launches of this kind keep their gains, and which early number would have warned us? If the possible harm is large and cannot be undone, for example lost trust in a health product, I reverse the order: first the long test with a small group, then the launch. In both cases the manager gets a date and a rule, and not only my opinion.

**Q16 (assignment service). “Design the service that answers for a user and a feature name which version to show. It must work worldwide, for web and phone, also without a login.”** *(Reported: Visa, PracHub, 2025, in our wording.)* The central decision is that there is no question over the network for each page. The answer is a function of the user, the test and a small table: a hash of layer and user decides whether the user is in the test, and a second hash of test and user decides the version. The table with all tests is sent to every server and phone, with a version number. So the answer is the same everywhere, takes microseconds, and survives a failure of our service, since the last table stays in use.

Then I go through the details that make it correct. Without a login, the unit is a number stored in the browser. I log both numbers at the moment of the login, so that people who have seen two versions can be found. Conditions, such as country or version of the app, are checked *before* the hash and must be known before the test. A growing share keeps everybody who has the new version. Overrides for testers and for the holdout come first, and these people are not analysed. A switch turns a test off everywhere within a minute. For an unknown name or an old app, the answer is the old version. The exposure is written when the feature is really shown, once per user, test and day, with an identifier so that a repeated message is not counted twice.

I would close with the tests of the service, because this shows whether somebody has built one: the same user gets the same version on two servers, the shares pass a chi-square test, two layers are independent, and growing the share moves nobody back. The program in the platform section of this chapter checks all four.

## Exercises

**Exercise 96.1.** A metric has standard deviation 4 per user. How many users per arm are needed to detect a change of 0.05 at 5% significance and 80% power?

*Solution.* The formula is $n\approx16\sigma^2/\Delta^2$ per group. Insert the numbers: $16\cdot4^2/0.05^2=256/0.0025=102{,}400$. The factor 16 is a rounded $2\cdot2.80^2=15.7$, which gives about 100,500. The test needs both groups, so about 205,000 users in total.

**Exercise 96.2.** A pre-period covariate has correlation 0.6 with the outcome. By what factor does CUPED reduce the required sample size?

*Solution.* CUPED multiplies the variance by $1-\rho^2=1-0.6^2=0.64$. In the formula above, the number of users is proportional to the variance. So it is also multiplied by 0.64, and 36 percent fewer users are needed. The width of the interval for a fixed number of users shrinks only by $\sqrt{0.64}=0.8$.

**Exercise 96.3.** A cluster experiment uses 200 clusters of 500 users with intracluster correlation 0.02. What is the design effect and the effective sample size?

*Solution.* The design effect is $1+(500-1)\cdot0.02=10.98$. The $200\cdot500=100{,}000$ users are worth $100000/10.98\approx9{,}100$ independent ones. Compare two ways of doubling the test. With twice as many users per cluster, the design effect becomes 20.98, and 200,000 users are worth only 9,500. With twice as many clusters, it stays 10.98, and they are worth 18,200. So look for more clusters and not for larger ones.

**Exercise 96.4.** Treated cities' bookings rose from 100 to 120 per day after a change, untreated cities' from 80 to 90. What is the difference-in-differences estimate, and what must hold?

*Solution.* The treated cities rose by 20, and the untreated ones show that 10 of this would have come anyway. The estimate is $(120-100)-(90-80)=10$ bookings per day. For this, both groups must have risen by the same *number* without the change. If they would have risen by the same *percentage*, the expected value is $100\cdot90/80=112.5$, and the effect is only 7.5. So the choice of the scale matters, and it must be justified with the months before the change.

**Exercise 96.5.** With $\sigma=1$ and $\tau=0.02$, what value of $S_n$ makes the mixture likelihood ratio reach 20 at $n=10{,}000$?

*Solution.* The ratio is $\frac1{\sqrt{1+n\tau^2}}\exp\big(\frac{\tau^2S^2}{2(1+n\tau^2)}\big)$. First, $n\tau^2=10000\cdot0.0004=4$, so the factor in front is $1/\sqrt5=0.447$. The exponential must therefore be $20/0.447=44.7$, and its logarithm is 3.80. From $0.0004\thinspace S^2/(2\cdot5)=3.80$ follows $S^2=95{,}000$ and $S=308$. The sum of 10,000 independent values with variance 1 has the standard deviation 100, so this is 3.08 standard errors. A single planned look needs only 1.96.

**Exercise 96.6.** A pre-period prediction has correlation 0.7 with the outcome. How many users does CUPAC save for a fixed MDE?

*Solution.* CUPAC is CUPED with a prediction as the old number, so the same factor holds: $1-0.7^2=0.51$. About 49 percent of the users are saved. This requires that the prediction was made without the results of the test.

**Exercise 96.7.** Estimates have standard error 1 and true effects are drawn from $N(0,0.5^2)$. What is the posterior mean of an effect estimated at 2.5?

*Solution.* The weight of the measurement is the variance of the true effects divided by the total variance, $0.25/(0.25+1)=0.2$. The best estimate is $0.2\cdot2.5=0.5$. If our ideas were usually much better, with a spread of 2, the weight would be $4/5$ and the estimate 2.0. The same measurement means different things in different companies.

### More practice, from easy to hard

The questions, numbers and solutions below are ours, except where a source is named. The label “interview topic” marks subjects that public interview reports or guides name.

**Exercise 96.8 (easy).** Use the table with the four customers. What does the test show if customers 1 and 3 get the new version? What if 2 and 4 do?

*Solution.* In the first case, we see the new values of 1 and 3 and the old values of 2 and 4: $(12+18)/2-(0+10)/2=15-5=10$. In the second case, it is $(5+10)/2-(10+20)/2=7.5-15=-7.5$. Both are far from the truth. Their mean is 1.25, the true effect, because in two opposite draws each customer is seen once with each version.

**Exercise 96.9 (easy).** Conversion rises from 4.0 to 4.2 percent. Give the absolute and the relative change. How many more buyers are there among 50,000 visitors?

*Solution.* The absolute change is $4.2-4.0=0.2$ percentage points. The relative change is $0.2/4.0=5$ percent. Among 50,000 visitors, $0.002\cdot50000=100$ more people buy.

**Exercise 96.10 (easy).** You test 10 independent metrics without any effect. What is the probability of at least one significant result at 5 percent? What is it with Bonferroni?

*Solution.* Each metric stays quiet with probability 0.95, and all ten do so with $0.95^{10}=0.60$. So at least one gives an alarm with 40 percent. Bonferroni uses the limit $5/10=0.5$ percent for each, and then it is $1-0.995^{10}=4.9$ percent, just below the intended 5.

**Exercise 96.11 (easy).** The plan is 50 to 50. The log shows 10,150 and 9,850. Is this suspicious?

*Solution.* The plan was 10,000 in each group, so both differ by 150. The chi-square sum is $2\cdot150^2/10000=4.5$. A value this large occurs by chance in about 3.4 percent of the tests. This is a hint and not a proof. Platforms use a stricter limit, such as 0.1 percent, because thousands of tests are checked. With ten times as many users and the same shares, the value would be 45, and this would be a clear fault.

**Exercise 96.12 (easy).** Every page view is assigned at random to one of two versions. What goes wrong when you test a new menu?

*Solution.* A visitor sees the two menus in turn. This confuses, and nobody can get used to the new one, so we test a product that nobody would ever launch. In addition, a purchase on the fifth page follows four pages with different menus and cannot be counted for either version. Assign the visitor and not the view, and then calculate one number per visitor.

**Exercise 96.13 (medium).** A dashboard computes a request-level standard error with ten million rows, although the version was drawn in eight pairs of time blocks. What is the main mistake?

*Solution.* It treats the requests as ten million independent draws, but there were eight. All requests of one block share the same version, the same weather and the same hour. More requests make the result of each block more precise. They do not make the number of blocks larger, and they do not remove carryover. The analysis must start from the eight differences.

**Exercise 96.14 (medium).** The randomization test of a switchback gives a small probability. Is it proved that the permanent launch brings 2.25 points?

*Solution.* No, for two reasons. The test excludes the statement “no effect in any block”. It does not confirm the *size*, which has its own uncertainty: in the example, effects from 1.34 to 3.00 fit the data. And the number holds for the settled minutes of these hours. After a launch, drivers and customers adapt over weeks, and no block of 20 minutes can show this.

**Exercise 96.15 (medium).** The new group bought 1.0 more before the test and buys 1.5 more during it. The standard deviations are 10 before and 12 during the test, and the correlation is 0.5. Calculate the CUPED estimate and the remaining variance.

*Solution.* The slope is $\theta=\sigma_{XY}/\sigma_X^2=\rho\thinspace\sigma_Y/\sigma_X=0.5\cdot12/10=0.6$. So 0.6 of each earlier purchase remains now, and the lucky difference of 1.0 explains 0.6 of the result. The estimate is $1.5-0.6\cdot1.0=0.9$. The remaining variance is $1-0.5^2=0.75$ of the original.

**Exercise 96.16 (medium).** 60 percent of the people who were offered a course take part. After a year, the offered group earns 90 more per month than the others. What is the effect of the course for those who took part? Which conditions do you need?

*Solution.* The effect of the offer, 90, passes only through the 60 percent who took part, so for them it is $90/0.6=150$ per month. Two conditions are needed. Nobody without an offer may take the course, and the offer alone must not change anything. If 10 percent of the others found the course themselves, the difference in participation is only $0.6-0.1=0.5$, and the result is $90/0.5=180$. It then holds for those who take part *because of* the offer.

**Exercise 96.17 (medium).** A slowdown must stay below 10 milliseconds. You measure 4 with a standard error of 3. Is the limit shown at 95 percent, one-sided? How small must the standard error be?

*Solution.* The upper end is $4+1.645\cdot3=8.9$ milliseconds, which is below 10. So yes. In general, $4+1.645\thinspace\mathrm{SE}<10$ means a standard error below $6/1.645=3.6$. “Not significantly slower” would have been the wrong question, although the answer is also yes ($4/3=1.33$). A bad test with a standard error of 20 would answer it with yes as well.

**Exercise 96.18 (medium).** Limits for five p-values with Benjamini–Hochberg at 10 percent: 0.015, 0.018, 0.070, 0.075 and 0.500. Which are accepted?

*Solution.* The $k$-th limit is $k\cdot0.10/5$, so the limits are 0.02, 0.04, 0.06, 0.08 and 0.10. We look for the *last* value that is not above its limit. The fifth, 0.500, is above 0.10. The fourth, 0.075, is below 0.08. So the first four are accepted, also the third, although 0.070 is above its own limit of 0.06.

**Exercise 96.19 (medium).** You play the coin game with the factors 1.2 and 0.8 and see eight heads and two tails. How much money do you have? Is the coin unfair by the rule with 20? How many heads in a row would be enough?

*Solution.* The money is $1.2^8\cdot0.8^2=2.75$ euros, far from 20, so the rule does not call the coin unfair. For heads only, $1.2^k\ge20$ needs $k\ge\ln20/\ln1.2=16.4$, so 17 heads. The bet was made for a coin with 60 percent heads. A bet for 90 percent, with factors 1.8 and 0.2, would need only six heads in a row, but it is ruined by a few tails. This is why one mixes bets.

**Exercise 96.20 (medium).** A market has 80 rooms and 100 customers. 60 percent want one with the old page and 75 percent with the new one. What are the true effect and the result of an even test? What changes with 60 rooms?

*Solution.* With 80 rooms, everybody who wants a room gets one, even at 75 requests. The true effect is 15 points. In the test, $37.5+30=67.5$ rooms are wanted, which is no problem, and the result is also 15 points. With 60 rooms, the true effect is 0, because 60 are sold in both cases. In the test, 67.5 people want 60 rooms, so $60/67.5=89$ percent of them are lucky. The groups book with $0.75\cdot0.89=66.7$ and $0.60\cdot0.89=53.3$ percent, and the test shows 13.3 points that do not exist.

**Exercise 96.21 (medium).** A log contains: A with probability 0.5, clicked; B with probability 0.5, not clicked; A, clicked; B, clicked. Estimate a rule that always shows A with IPS and with the self-normalized version.

*Solution.* The new rule shows A with probability 1 and B with 0. The weights are $1/0.5=2$ for A and $0/0.5=0$ for B. IPS gives $(2+0+2+0)/4=1.0$. The sum of the weights is 4, so the self-normalized version is also $4/4=1.0$. Only the two entries with A count. With so few entries, the result means nothing, but the way is right.

**Exercise 96.22 (medium).** A judge recognizes 80 percent of the good answers and also accepts 30 percent of the bad ones. It reports 55 percent for the old and 60 percent for the new version. What are the true rates and the true difference? Which assumption is made?

*Solution.* A true rate $p$ is reported as $0.8p+0.3(1-p)=0.3+0.5p$. So $p=(0.55-0.30)/0.5=0.50$ for the old version and $(0.60-0.30)/0.5=0.60$ for the new one. The true difference is 10 points instead of 5. The assumption is that the judge makes the same errors in both groups. If the new version writes longer answers and the judge likes length, this is wrong, and only a human sample from each group can show it.

**Exercise 96.23 (hard).** Derive the number of users per group if the new version gets only a share $q$ of all $N$ users. How many more users in total does 90 to 10 need than 50 to 50?

*Solution.* The groups have $qN$ and $(1-q)N$ users. The variance of the difference is $\sigma^2/(qN)+\sigma^2/((1-q)N)$. With a common denominator, the upper parts add up to $(1-q)+q=1$, so it is $\sigma^2/(Nq(1-q))$. Set $\Delta=2.8$ standard errors and solve: $N=2.8^2\sigma^2/(q(1-q)\Delta^2)$, with $qN$ and $(1-q)N$ users in the two groups. For $q=0.5$ the product $q(1-q)$ is 0.25, and for $q=0.1$ it is 0.09. So 90 to 10 needs $0.25/0.09=2.78$ times as many. For 1 percent it would be 25 times.

**Exercise 96.24 (hard).** Show that the average of the IPS estimate is right if the logged probabilities are right and never zero. Where does the proof use “never zero”?

*Solution.* Let the old rule show item $a$ with probability $\mu(a)$ and the new one with $\pi(a)$, and let $r(a)$ be the mean result of the item. One entry with item $a$ contributes $\frac{\pi(a)}{\mu(a)}r(a)$ on average, and it occurs with probability $\mu(a)$. So the average over all items is the sum of $\mu(a)\cdot\frac{\pi(a)}{\mu(a)}\cdot r(a)$. The $\mu(a)$ cancels, and what remains is the sum of $\pi(a)r(a)$, the value of the new rule. If $\mu(a)=0$ for an item with $\pi(a)>0$, this item never occurs in the log. Its part $\pi(a)r(a)$ is missing in the sum, and no other weight replaces it.

**Exercise 96.25 (hard).** A true effect is one standard error large. It is launched if the measured value is above 1.96. Calculate the probability and the average measured value of the launched tests. Use: for a standard normal number, the average above $a$ is $\varphi(a)/P(z>a)$, where $\varphi$ is the density.

*Solution.* The measured value is $1+z$, so the noise $z$ must be above 0.96. This has the probability 0.169. The density there is $e^{-0.96^2/2}/\sqrt{2\pi}=0.252$. So the noise of the launched tests is $0.252/0.169=1.49$ on average, and the measured value is 2.49. The claim is two and a half times the truth.

**Exercise 96.26 (hard).** In a test, a third of all sessions use the new search. The new group has 2 percent more revenue, with a standard error of 1.5 percent. A colleague calculates “6 percent for users of the search, so it is significant”. Judge this.

*Solution.* Dividing by one third is allowed if the offer alone does nothing. But the standard error is divided by one third too, and it becomes 4.5 percent. The ratio is $6/4.5=1.33$, just as before with $2/1.5$. The division changes the scale and not the evidence. More evidence comes from comparing only sessions in which the search could have been used, in *both* groups, because then the noise of the other sessions is gone.

**Exercise 96.27 (hard, interview topic).** Revenue per user rises by 1.5 percent and is significant. The share of users who come back after 28 days falls by 0.4 percent, with an interval from −1.0 to +0.2. What do you recommend?

*Solution.* Not a launch for everybody yet. The guardrail is not shown to be safe, because the interval still contains a loss of 1 percent. What would this cost? If a user who does not return means the loss of a year of revenue, 1 percent fewer returning users can cost more than 1.5 percent gain. So first calculate which loss would cancel the gain. If the interval reaches it, continue the test or increase it until the question is decided. Meanwhile, look at *where* the revenue comes from. More advertising or higher prices would explain both changes, and then the danger is real.

**Exercise 96.28 (hard, interview topic).** Users of the new version write 10 percent more posts. Their friends in the control group read more and also write 4 percent more than they would without the test. What does the user-level test show? What could a full launch bring? Design a better test.

*Solution.* The test compares 1.10 with 1.04 and shows $1.10/1.04-1=5.8$ percent. A full launch could bring more than 10, because treated users would also be influenced by *all* their friends, and in the test only a part of the friends is treated. For a better test, divide the network into groups with few connections to the outside, and give each group one version. Analyse whole groups. The effect of the friends can be measured in addition: in some groups, treat only half of the people, and compare the untreated ones there with people in untreated groups.

**Exercise 96.29 (hard, programming, interview topic).** Write the assignment function for a test platform. What must it guarantee, and how do you test it?

*Solution.* The complete program stands in the worked design of the platform. The input is the user, the name of the test, and a table with the range of numbers and the shares for each test of each layer. Calculate a hash of “layer : user”, take the rest after division by 1,000, and look whether this number lies in the range of the test. Then calculate a *second* hash that contains the name of the test for the version. With only one hash, two tests that use the same range one after the other would split the same people in the same way.

Tests: the same user always gets the same result, also on another server. The shares are right for 100,000 invented users, checked with the chi-square sum. The versions of two layers are independent, which one checks by counting all four combinations. When the share grows from 5 to 25 percent, everybody who had the new version keeps it. An unknown test returns the old version and writes an error.

**Exercise 96.30 (hard, design).** You can run 40 tests per year with 80 percent power, or 80 tests with 50 percent power. 10 percent of your ideas have a useful effect of the size for which the tests are planned. Compare the discoveries and the false alarms (2.5 percent of the useless ideas appear as gains). Which other points matter?

*Solution.* With 40 tests, there are 4 good ideas, of which $4\cdot0.8=3.2$ are found, and $36\cdot0.025=0.9$ false gains. With 80 tests, there are 8 good ideas, of which 4 are found, and $72\cdot0.025=1.8$ false ones. So more tests find more, although each is weaker. The share of false launches rises from $0.9/4.1=22$ to $1.8/5.8=31$ percent, and the claimed effects are more exaggerated, because weak tests need more luck. If a false launch is cheap, prefer more tests. If each launch makes the software harder to maintain, prefer fewer and stronger ones. And ask whether there are really 80 ideas of the same quality.

### Practice on time, clusters, judges and portfolios

**Exercise 96.31 (easy).** A test runs with 25 percent of the customers on Monday and with 50 percent on Tuesday. On Monday, 8 percent buy in both groups, and on Tuesday 16 percent. There are 1,000 customers each day. What does the comparison of the sums show, and what is right?

*Solution.* The new group has $250\cdot0.08+500\cdot0.16=20+80=100$ buyers among 750 customers, 13.3 percent. The old one has $750\cdot0.08+500\cdot0.16=60+80=140$ among 1,250, 11.2 percent. The sums show a gain of 2.1 points. Inside each day the difference is zero, and this is right. The new group simply has more of its customers on the better day.

**Exercise 96.32 (easy).** In a table of a switchback with blocks of 20 minutes, the result without any dropped minutes is 1.99, and with 15 dropped minutes 3.37. The spread of the first is smaller. Which one do you trust more?

*Solution.* The second. The smaller spread says only that the first result would come out similarly again. But it is a mixture of the two rules, because each block begins in the state that the last rule has left behind. If the result grows the more minutes one drops, the carryover is not finished, and probably 3.37 is still too low. The next step is a longer block.

**Exercise 96.33 (medium).** The effect of a new page is +6 points in the first week after the contact and +1 point later. In the third week of the test, 30 percent of the views come from people in their first week. What does the calendar show for this week? What do you report?

*Solution.* The calendar shows the mixture $0.3\cdot6+0.7\cdot1=2.5$ points. Somebody could read this as a lasting effect. The lasting effect is about 1 point, if the level after the first week is really stable. I would report the 1 with its interval, together with the curve over the days since the first contact.

**Exercise 96.34 (medium).** One more visit in two weeks goes together with 3 more purchases per year in the old data. A change brings 0.2 more visits. After a year, the real effect is +0.1 purchases. Give two different explanations and a way to tell them apart.

*Solution.* The forecast was $3\cdot0.2=0.6$, six times too high. First explanation: the change also harms in a way that the visits do not show, for example by annoying people. Then 3 purchases per visit may be right, and a negative part $\delta=0.1-0.6=-0.5$ is missing in the forecast. Second explanation: in the old data, eager people visit more and buy more, and an additional visit that is caused by a change is worth much less than 3, here $0.1/0.2=0.5$. To tell them apart, look at other old tests that raised the visits without any annoyance, such as a faster page. If the long-term effect there is also 0.5 per visit, the second explanation is right.

**Exercise 96.35 (medium).** A judge model reports 70 percent solved in 5,000 conversations. In 200 others that people have also read, the judge says 72 percent and the people 65. In 30 of them the judge said yes and the people no, and in 16 it was the other way round. Give the corrected value and its standard error, and compare it with the people alone.

*Solution.* The mean of “people minus judge” is $(16-30)/200=-0.07$, which agrees with $0.65-0.72$. The corrected value is $0.70-0.07=0.63$. The variance of the single corrections is $46/200-0.07^2=0.225$. The standard error is $\sqrt{0.70\cdot0.30/5000+0.225/200}=0.034$. The people alone give 0.65 with $\sqrt{0.65\cdot0.35/200}=0.034$. So this judge, which disagrees with the people in 23 percent of the cases, brings nothing in this form. With the tuned factor $\lambda$ it would bring a little.

**Exercise 96.36 (medium).** The new group is 10 percent of the users. The slope between the old and the new purchases is 1.5 in the new group and 1.0 in the old one. Which slope removes the luck of the draw? Which one does a common regression use, approximately?

*Solution.* The new group lies further away from the common mean, because it is small, so its slope counts more: $(1-0.1)\cdot1.5+0.1\cdot1.0=1.45$. The common regression is dominated by the large group and takes about $0.1\cdot1.5+0.9\cdot1.0=1.05$. For an even split, both would be 1.25. This is why one adds the product of the group and the centred column, which gives each group its own slope.

**Exercise 96.37 (hard).** 90 percent of your ideas have no effect, and the others have effects from a normal curve with the standard deviation 3, in units of the standard error. You measure 3. What is the probability that there is an effect, and what is the best estimate?

*Solution.* Compare how well both assumptions explain the value. Without an effect, the measured value has the standard deviation 1, and the density at 3 is $e^{-4.5}/\sqrt{2\pi}=0.00443$. With an effect, the variance is $9+1=10$, and the density at 3 is $e^{-9/20}/\sqrt{20\pi}=0.0804$. Weighted with the frequencies: $0.9\cdot0.00443=0.00399$ and $0.1\cdot0.0804=0.00804$. The probability of an effect is $0.00804/(0.00804+0.00399)=67$ percent. If there is an effect, the estimate is $\frac9{10}\cdot3=2.7$. Together, the best estimate is $0.67\cdot2.7=1.8$. A “three sigma” result of such a company is wrong in every third case.

**Exercise 96.38 (hard).** *(Reported: Meta, PracHub, 2025, in our wording.)* You choose whole clusters of users for a test of a recommendation algorithm, so that friends have the same version. Explain to a product manager why the test now needs so many more users, and say what you do if one cluster contains a fifth of the network.

*Solution.* To the manager I would say: “People in one circle of friends resemble each other. If I ask ten friends about a film, I do not learn ten independent opinions. We have 2 million users, but they live in 4,000 circles, and the test learns about circles.” With 500 users each and a correlation of 0.01, the design effect is $1+499\cdot0.01=6$, so 2 million users count like 334,000. This is the price for a number that also contains the influence of friends. A test by users would be more precise, and it would answer another question.

A cluster with a fifth of the network is a problem for the draw. Whichever group gets it is dominated by it, and the result is a comparison of this one cluster with the rest. I would cut it into smaller parts and accept that some friendships cross the border, since this error is limited and can be measured. Then I would draw pairs of similar clusters, one for each version, and subtract the earlier activity of each cluster. To see how much influence still crosses the borders, I compare people with many and with few connections to the outside.

**Exercise 96.39 (hard, programming).** Write a function that analyses a test in which whole clusters were drawn. It should not use any normal curve. Check it on data without an effect.

*Solution.* Calculate one mean per cluster, and then throw the coins again many times, as in the randomization test of the switchback. If clusters differ much in size, the mean of the cluster means answers a question about clusters and not about users, and one must say so.

```python
import numpy as np
dice = np.random.default_rng(9611)
def cluster_test(cluster, treated, y, draws=2000):
    """cluster: number of the cluster of each user; treated: version of each CLUSTER; y: result of each user."""
    treated = np.asarray(treated, bool); assert 0 < treated.sum() < len(treated), "one version is empty"
    size = np.bincount(cluster, minlength=len(treated)); assert size.min() > 0, "a cluster has no users"
    mean = np.bincount(cluster, weights=y, minlength=len(treated)) / size                                    # one number per cluster
    effect = mean[treated].mean() - mean[~treated].mean()
    t = np.argsort(dice.random((draws, len(treated))), 1) < treated.sum()                                     # the same number of treated clusters, drawn again
    other = (t * mean).sum(1) / treated.sum() - (~t * mean).sum(1) / (~treated).sum()
    return effect, (1 + np.sum(np.abs(other) >= abs(effect) - 1e-12)) / (1 + draws)                          # the real draw counts as one of them
def example(effect, C=12, m=400):
    cluster = np.repeat(np.arange(C), m); treated = dice.permutation(C) < C // 2
    return cluster, treated, dice.normal(0, .1, C)[cluster] + effect * treated[cluster] + dice.normal(0, 1, C * m)
print(f"false alarms of the cluster test: {np.mean([cluster_test(*example(0.))[1] <= .05 for _ in range(1000)]):.1%}")
def users(cluster, treated, y): g = treated[cluster]; return abs(y[g].mean() - y[~g].mean()) > 1.96 * np.sqrt(y[g].var() / g.sum() + y[~g].var() / (~g).sum())
print(f"false alarms if users are counted: {np.mean([users(*example(0.)) for _ in range(1000)]):.1%}")
print(f"power for a true effect of 0.3: {np.mean([cluster_test(*example(.3))[1] <= .05 for _ in range(1000)]):.0%}")
```

The false alarms are close to 5 percent, although there are only 12 clusters. The same function with single users instead of clusters would call 39 percent of the tests significant. With 12 clusters, a true effect of 0.3 standard deviations is found in 99 percent of the cases, because clusters here differ only by 0.1.

**Exercise 96.40 (hard).** Both recommenders of a test write into one training collection. Group B has a share $s$ of the views. An item has the probability $p_B$ in the views of B and $p_A$ in those of A. Derive the weight with which a view of this item must enter the training of B, and show that it is the probability that the view comes from B, divided by $s$.

*Solution.* In the common collection, the item has the share $p=s\thinspace p_B+(1-s)\thinspace p_A$. We want a weight $w$ with $w\thinspace p=p_B$, so that the weighted collection looks like the views of B. So $w=p_B/p$. By the rule of Bayes, a view of this item comes from B with the probability $s\thinspace p_B/p$. Divide this by $s$, and the result is $p_B/p=w$. With $s=1/2$, $p_B=0.03$ and $p_A=0.01$, the share is $p=0.02$ and $w=1.5$. If B never shows the item, $w=0$. If only B shows it, $w=1/s$, and the training of A gives it the weight zero, so A does not profit from the discovery.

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
assert near([s(.2356 / 1e4 + .1391 / 400), s(.61 * .39 / 400)], [.0193, .0244], 1e-4) and near([10 / 3, 1 - 10 / 12], [3.33, .167]) and near([110 / 600, 190 / 1400, 110 / 600 - 190 / 1400], [.183, .136, .047])
p = N.sf(.96); assert near([p, N.pdf(.96), 1 + N.pdf(.96) / p], [.169, .252, 2.49]) and near([.25 / 1.25 * 2.5, 4 / 5 * 2.5], [.5, 2])
assert near([16 * 25 / .005 ** 2 / 1e6, 16 * 9 / .005 ** 2 / 1e6, 16 * 9 / .005 ** 2 / 1e6 * .51], [16, 5.76, 2.94]) and near(1.1 / 1.04 - 1, .058)
assert near([4 * .8, 36 * .025, 8 * .5, 72 * .025, .9 / 4.1, 1.8 / 5.8], [3.2, .9, 4, 1.8, .22, .31]) and near([2e9 / 86400 / 1e3, 2e9 * 100 / 1e9], [23.1, 200], .06)
m, sd = .3, .4; loss = sd * (N.pdf(m / sd) - m / sd * N.sf(m / sd)); assert near([N.cdf(m / sd), loss, loss + m], [.773, .0525, .3525], 6e-4) and near([s(14), 3 / s(1e5) * 100], [3.74, .949])
assert near([25 / 150, 56 / 80, 63 / 90, 56 - 73, 76 - 63], [.167, .7, .7, -17, 13]) and near((1 + 1.3 * 5) - (2 + 5), .5) and (1 + 13) - 12 == 2
ucb = lambda k, n: (k / n, 2 * s(k / n * (1 - k / n) / n)); assert near([sum(ucb(50, 1000)), sum(ucb(3, 50)), ucb(50, 1000)[1], ucb(3, 50)[1]], [.0638, .127, .0138, .067], 6e-4)
se = .6 * s(2 / 105000); assert near(16 * .36 / .008 ** 2, 90000, 1) and near(2 * 400 ** 2 / 22500, 14.2, .03) and near([se, .005 - 1.96 * se, .005 + 1.96 * se], [.0026, -.0001, .0101], 5e-5)
assert near([.8 * se, .0052 - 1.96 * .8 * se, .0052 + 1.96 * .8 * se], [.0021, .0011, .0093], 5e-5) and near([.0052 / .205, .0011 / .205, .0093 / .205], [.025, .005, .045], 6e-4) and near(20 + 1.645 * 6, 29.9, .05)
# Six draws, a split of 92 to 8, the loss integral, the mixture integral, weights for the coupon, and the variance of strata.
O, N1 = np.array([10, 0, 20, 10.]), np.array([12, 5, 18, 10.]); D6 = [N1[list(c)].mean() - np.delete(O, c).mean() for c in itertools.combinations(range(4), 2)]; assert near(D6, [-6.5, 10, 1, 1.5, -7.5, 9]) and near(np.mean(D6), 1.25)
assert near([20 ** 2 / 900 + 20 ** 2 / 100, stats.chi2.sf(40 / 9, 1), 2000 ** 2 / 90000 + 2000 ** 2 / 10000], [4.44, .035, 444.4], .06) and near([100 * 1.125, 1.5 ** 2 + 1.2 ** 2], [112.5, 3.69])
xs = np.linspace(-6, 0, 600_001); assert near(np.sum(-xs * stats.norm.pdf(xs, .3, .4)) * 1e-5, .4 * (stats.norm.pdf(.75) - .75 * stats.norm.sf(.75)), 1e-5)
th = np.linspace(-.5, .5, 200_001); assert near(np.sum(np.exp(th * 308 - 1e4 * th ** 2 / 2) * stats.norm.pdf(th, 0, .02)) * 5e-6, math.exp(4e-4 * 308 ** 2 / 10) / math.sqrt(5), 1e-3)
assert near([80 * .5 + 20 * .2, 20 * .4 + 80 * .1, (80 / .8 * .5 + 20 / .2 * .2) / 200, (20 / .2 * .4 + 80 / .8 * .1) / 200], [44, 16, .35, .25]) and np.var([10, 2]) + 1 == 17
# Lines for each group, holdout, wrong slopes, friends, budgets.
right, common = lambda q, a, b: (1 - q) * a + q * b, lambda q, a, b: q * a + (1 - q) * b
assert near([right(.1, 1.3, 1), common(.1, 1.3, 1), right(.5, 1.3, 1), right(.1, -1, 1), common(.1, -1, 1), right(.1, 1.5, 1), common(.1, 1.5, 1)], [1.27, 1.03, 1.15, -.8, .8, 1.45, 1.05])
assert near([1.025 / 1.25, 2.8 * .95, 1 / .65, s(2 / 400), s(11), .0143 ** 2 / .0210 ** 2], [.82, 2.66, 1.54, .07, 3.32, .464]) and near([.2 + .1 * .8, .5 ** 20 * 1e6, s(.2 ** 2 + .3 ** 2)], [.28, .954, .36])
assert near([stats.t.ppf(.975, 8), (4 * .75 * 2) * 8 / 60 * (1 - math.exp(-7.5)), (4 * .75 * 2) * 8 / 40 * (math.exp(-2.5) - math.exp(-7.5)), (2.8 * 1.06) ** 2, math.exp(-1), math.exp(-2.5)], [2.31, .80, .098, 8.8, .37, .08], .01)
# The market in balance: as many offers are taken as become free.
book = lambda a, v: v * a / (30 + v * a)
def balance(rate):                                                       # bisection for the number of free offers
    lo, hi = 0., 100.
    for _ in range(60): mid = (lo + hi) / 2; lo, hi = (mid, hi) if rate(mid) < 100 - mid else (lo, mid)
    return lo
a0, a1, a2 = [balance(lambda a, r=r: 200 * r(a)) for r in (lambda a: book(a, .3), lambda a: book(a, .45), lambda a: (book(a, .3) + book(a, .45)) / 2)]
assert near([a0, a1, a2], [41.4, 33.3, 37.1], .05) and near([book(a0, .3), book(a1, .45), book(a2, .45), book(a2, .3)], [.293, .333, .358, .271], 1e-3) and near([22.5 / 67.5, 15 / 67.5, 45 / 75], [.333, .222, .6], 1e-3)
# Judges, tasks, false gains, winner's curse, two-part curve, regions.
assert near([.95 * .64 + .35 * .36, (22 - 34) / 400, 56 / 400 - .03 ** 2, (.0247 / .0343) ** 2, 1 - .975 ** 10], [.734, -.03, .139, .52, .22]) and near([(2 + 4 + 4) / 3 / 4, .03 / .02, .01 / .02], [.833, 1.5, .5])
P = lambda t: N.sf(1.96 - t); claim = lambda t: t + N.pdf(1.96 - t) / P(t); assert near([P(t) for t in (0, 1, 2, 3, 4)], [.025, .17, .52, .85, .98]) and near([claim(t) for t in (0, 1, 2, 3, 4)], [2.34, 2.49, 2.77, 3.27, 4.05])
def two_part(m, zero, sd): w0, w1 = zero * N.pdf(m), (1 - zero) * N.pdf(m, scale=s(1 + sd ** 2)); return w1 / (w0 + w1), w1 / (w0 + w1) * sd ** 2 / (1 + sd ** 2) * m
assert near([*two_part(2.5, .92, 3.23), two_part(4, .92, 3.23)[1], two_part(6, .92, 3.23)[1]], [.31, .70, 3.56, 5.48], .01) and near([*two_part(3, .9, 3)], [.67, 1.80], .01)
assert near([10.5 * (.1056 + .1101) / .006 ** 2 / 1e3, .12 * .88, .126 * .874], [62.9, .1056, .1101], .02) and near([2.8 ** 2 / .0035 ** 2 * (.0475 + .0506) * .7 / 1e3, 16 * 9 / .005 ** 2 * .51 / 9 * 3 / 1e6], [43.9, .98], .1)
# New exercises: days, mixtures, judges, clusters, and the interval of the first test.
assert near([100 / 750, 140 / 1250, .3 * 6 + .7, .1 - 3 * .2, .8 + 2 * .4], [.133, .112, 2.5, -.5, 1.6]) and near([46 / 200 - .07 ** 2, s(.21 / 5000 + .2251 / 200), s(.65 * .35 / 200)], [.225, .034, .034], 6e-4)
assert near([1 + 499 * .01, 2e6 / 5.99 / 1e3], [5.99, 333.9], .1) and near([1.5 - 1.96 * 1.04, 1.5 + 1.96 * 1.04, 1.5 / .7, 1.04 / .7], [-.54, 3.54, 2.14, 1.49]) and near([.05 * .95 / 1000 * 1e5 + .065 * .935 / 1000 * 1e5], [10.83], .02)
print("all small examples of this chapter: passed")
```

## Fundamentals and follow-up

### Experiments and assignment

**Fundamentals.** A test assigns 1,000 users per group. Outcomes occur for 50 in control and 65 in treatment. Find the absolute rate difference.

**Follow-up.** Only 70% of users assigned treatment actually see the feature. Explain which comparison estimates the effect of assignment.

### Worked solutions

**Fundamentals.** The rates are $50/1000=5.0$ and $65/1000=6.5$ percent. The absolute difference is 1.5 percentage points, and the relative one is $1.5/5.0=30$ percent. Is this much? The variance of each rate is $p(1-p)/n$, and the two add up, so the standard error is $\sqrt{0.05\cdot0.95/1000+0.065\cdot0.935/1000}=0.0104$, or 1.04 points. The result is $1.5/1.04=1.4$ standard errors from zero, below 1.96. The interval goes from $-0.5$ to $+3.5$ points. So the measured gain is large, and the evidence for it is weak.

**Follow-up.** Compare *all* users as they were assigned, also the 30 percent who never saw the feature. This is the effect of offering the feature, 1.5 points, and it answers what happens if we launch it. The coin has made only these two whole groups comparable. If the offer alone does nothing and nobody in the control group can use the feature, the effect passes only through the 70 percent who saw it, and for them it is $1.5/0.7=2.1$ points. Its standard error grows in the same way, to $1.04/0.7=1.5$ points, so the evidence is as weak as before. A comparison of people who saw the feature with those who did not would compare different kinds of people.

## Further reading

Ron Kohavi, Diane Tang and Ya Xu, *Trustworthy Online Controlled Experiments* (Cambridge, 2020). Diane Tang et al., "Overlapping experiment infrastructure: more, better, faster experimentation" (KDD 2010). Alex Deng et al., "Improving the sensitivity of online controlled experiments by utilizing pre-experiment data" (CUPED, WSDM 2013); Alex Deng, Ulf Knoblich and Jiannan Lu, "Applying the delta method in metric analytics" (KDD 2018). Ramesh Johari et al., "Always valid inference: continuous monitoring of A/B tests" (Operations Research, 2022). Susan Athey et al., "The surrogate index" (2019). Johan Ugander et al., "Graph cluster randomization" (KDD 2013); Iavor Bojinov, David Simchi-Levi and Jinglong Zhao, "Design and analysis of switchback experiments" (Management Science, 2023). Stefan Wager and Susan Athey, "Estimation and inference of heterogeneous treatment effects using random forests" (JASA 2018). Miroslav Dudík, John Langford and Lihong Li, "Doubly robust policy evaluation and learning" (ICML 2011). Chapters 4 and 31 develop the statistical foundations.

*Added for the theory sections (November 2026):* Robbins (1970) and Ville (1939) on mixture martingales and the maximal inequality; O'Brien and Fleming (1979); Lan and DeMets (1983); Johari et al., "Always valid inference" (2015, arXiv:1512.04922); Howard et al., "Time-uniform, nonparametric, nonasymptotic confidence sequences" (Annals of Statistics 2021); Lindon et al., "Anytime-valid linear models and regression adjusted causal inference in randomized experiments" (2022, arXiv:2210.08589); Ramdas et al., "Game-theoretic statistics and safe anytime-valid inference" (2022, arXiv:2210.01948); Lin, "Agnostic notes on regression adjustments to experimental data" (Annals of Applied Statistics 2013); Johari et al., "Experimental design in two-sided platforms: an analysis of bias" (Management Science 2022, arXiv:2002.05670); Bojinov, Simchi-Levi and Zhao, "Design and analysis of switchback experiments" (Management Science 2023, arXiv:2009.00148); Ugander et al., "Graph cluster randomization" (KDD 2013, arXiv:1305.6979); Azevedo et al., "A/B testing with fat tails" (Journal of Political Economy 2020); Efron, *Large-Scale Inference* (2010).

**Primary course material (Appendix E).** [D12: Online experimentation: variance reduction with pre-experiment data (CUPED)](source:D12).

*Added in December 2026.* What was read for this revision, and how far:

Read as full pages, through a tool that extracts and summarizes them: METR, [We are changing our developer productivity experiment design](https://metr.org/blog/2026-02-24-uplift-update/) (February 2026), and the [first study](https://metr.org/blog/2025-07-10-early-2025-ai-experienced-os-dev-study/) (July 2025); Spotify, [When can LLMs replace humans in A/B tests?](https://engineering.atspotify.com/2026/8/when-can-llms-replace-humans-in-a-b-tests/) (August 2026).

Read in parts, the abstract and the main results: Zhang et al., [Evaluating the surrogate index as a decision-making tool using 200 A/B tests at Netflix](https://arxiv.org/abs/2311.11922) (2023).

Read as abstracts: Athey et al., [Estimating treatment effects using multiple surrogates](https://arxiv.org/abs/1603.09326) (2016), which introduces the surrogate index; Huang et al., [Estimating effects of long-term treatments](https://arxiv.org/abs/2308.08152) (2023); Bibaut et al., [Learning the covariance of treatment effects across many weak experiments](https://arxiv.org/abs/2402.17637) (2024); Tripuraneni et al., [Choosing a proxy metric from past experiments](https://arxiv.org/abs/2309.07893) (2023); Lin, [Agnostic notes on regression adjustments to experimental data](https://arxiv.org/abs/1208.2301) (2013); Johari et al., [Experimental design in two-sided platforms](https://arxiv.org/abs/2002.05670) (2022); Li et al., [Interference, bias, and variance in two-sided marketplace experimentation](https://arxiv.org/abs/2104.12222) (2021); Bojinov, Simchi-Levi and Zhao, [Design and analysis of switchback experiments](https://arxiv.org/abs/2009.00148) (2023); Ugander et al., [Graph cluster randomization](https://arxiv.org/abs/1305.6979) (2013); Karrer et al., [Network experimentation at scale](https://arxiv.org/abs/2012.08591) (2020); Chen et al., [Journey to the centre of cluster](https://arxiv.org/abs/2602.04457) (2026); Brennan et al., [Reducing symbiosis bias through better A/B tests of recommendation algorithms](https://arxiv.org/abs/2309.07107) (2023); Si, [Tackling interference induced by data training loops in A/B tests](https://arxiv.org/abs/2310.17496) (2023); Angelopoulos et al., [Prediction-powered inference](https://arxiv.org/abs/2301.09633) (2023), and Angelopoulos, Duchi and Zrnic, [PPI++](https://arxiv.org/abs/2311.01453) (2023); Lindon et al. (2022) and Ramdas et al. (2022), both in the list above.

The other works of the two older lists are named as the standard references and were not read again. All derivations, examples and programs of this chapter are our own versions, and the numbers of the examples are invented unless a source is named.

The questions marked as reported come from PracHub, whose pages were read in the same way: [power and unexpected results](https://prachub.com/interview-questions/explain-power-drivers-and-resolve-unexpected-a-b-results) and [test of a ranking of professionals](https://prachub.com/interview-questions/design-a-robust-pro-ranking-a-b-test) (Thumbtack), [shorter pickup times without a switchback](https://prachub.com/interview-questions/estimate-the-impact-of-lower-pickup-eta-when-switchback-testing-is-unavailable) (Uber), [a split of 92 to 8](https://prachub.com/interview-questions/ads-split-test-diagnosing-a-92-8-traffic-split-and-an-underpowered-positive-lift) (ByteDance), [network effects and spillovers](https://prachub.com/interview-questions/measure-network-effects-and-spillovers-via-experiments) and [clustered sampling](https://prachub.com/interview-questions/implement-clustered-sampling-to-mitigate-network-effects-in-testing) (Meta), [long-term concerns after a success](https://prachub.com/interview-questions/respond-to-long-term-concerns-after-a-b-success) (Google), [an assignment service](https://prachub.com/interview-questions/design-an-experiment-assignment-service) (Visa), and [two prompts in production](https://prachub.com/interview-questions/how-would-you-a-b-test-two-llm-prompts-in-production) (no company). Their origin was not verified, and the wording here is ours.

