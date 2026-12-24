# Fraud, abuse, trust and safety, and content moderation

Imagine an online marketplace where people sell used things to each other. It has profiles, photos, messages and payments. Most of its users are honest. A few are not. Somebody pays with a stolen card. Somebody has guessed the password of another person and empties the account. Somebody opens three hundred accounts to collect the welcome coupon three hundred times. And somebody writes messages that threaten other people.

The marketplace has 400,000 payments per day, with an average of 50 euros, and about one payment in 400 is fraudulent. We invent these numbers and use them through the whole chapter. For every payment, the service must do something within a fraction of a second: let it pass, ask the customer for an additional confirmation, or refuse it. Refusing an honest customer may lose this customer. Letting a fraud pass loses the money.

Four things make this subject different from other prediction problems, and they organize the chapter. The bad cases are *rare*, so many familiar numbers mislead. The truth comes *late or never*: the owner of a stolen card complains after weeks, and nobody ever learns whether a refused payment was fraud. The number of *people* who can check cases is limited. And there is an *opponent*, who changes his behaviour when we change our model.

The first part is about payments: decisions, labels, features, networks of accounts, people who check, and measurement. The second part is about harmful content, where the same ideas return with other names. Everything here is seen from the side of those who protect users. When we speak of attackers, we ask what they do to our data and our numbers.

## Decisions, costs, and metrics

### A payment, and how the truth arrives

Some words first. When a customer pays online with a card, the shop's payment company sends a request to the bank that has issued the card. The bank says yes or no. This is the **authorization**, and it takes a second or two. The money moves later.

If the owner of the card finds a payment on the monthly bill that he did not make, he tells the bank. The bank takes the money back from the seller's side. This reversal is called a **chargeback**. It can come weeks or months after the payment, because the owner must first look at the bill. For the service that accepted the payment, the chargeback is both the loss and the label: only now does it learn that this payment was fraud.

**Payment fraud** therefore means here that somebody pays with a card or an account that is not his. We will meet other kinds of abuse later, with a table of their signals. For the moment, one kind is enough.

The table shows what the service can do with a payment, and what each choice costs. The numbers in the right column are our assumptions for the marketplace.

| Action | What happens | What it costs |
|---|---|---|
| **approve** | the payment passes | if it is fraud: the amount $L$ |
| **challenge** | the customer must confirm with a code or in the app of the bank | if honest: trouble $f$, here 0.50 euros; if fraud: it stops only a share $r$, here 70 percent |
| **send to manual review** | a person looks at the case while the order waits | the time of the person, and a delay for the customer |
| **decline** | the payment is refused | if honest: the lost sale and perhaps the lost customer, $c$, here 5 euros plus 10 percent of the amount |

The challenge is also called **step-up authentication**: normally the customer is recognized in an easy way, and if something looks odd, the service asks for more. For cards, a common technical form is **3-D Secure**, in which the bank of the card holder does the asking.

So the output of such a system is an *action*. A model gives a probability, and a second step turns it into an action. Keep these two apart in an interview. The probability answers “how likely is fraud?”, and the action answers “what shall we do?”. If the fee for a chargeback rises tomorrow, the second answer changes and the first does not.

### From a probability to an action

**Start With the Decision, Not the Classifier.** Let $x$ be everything that we know about the payment, and let $p=P(\mathrm{fraud}\mid x)$. For each action we can calculate the cost that we expect on average. The rule is then simple: take the action with the smallest expected cost. In symbols, if $C(a,Y)$ is the cost of action $a$ when the truth is $Y$, then

```math
a^*(x)=\arg\min_a\mathbb E[C(a,Y)\mid x],\qquad a\in\lbrace\text{approve},\text{challenge},\text{manual review},\text{decline}\rbrace.
```

The notation $\arg\min_a$ means “the $a$ for which this is smallest”. Leave out the review for a moment, because people need more time than a payment has. For the other three actions, the table gives

```math
\text{approve: } pL,\qquad\text{challenge: }(1-p)f+p(1-r)L,\qquad\text{decline: }(1-p)c .
```

Read the middle one slowly. With probability $1-p$ the customer is honest, and the trouble costs $f$. With probability $p$ it is fraud, and the share $1-r$ of the frauds gets through and costs $L$.

When is a challenge better than approving? If $(1-p)f+p(1-r)L< pL$. Subtract $p(1-r)L$ on both sides, and we have $(1-p)f< prL$. Bring the terms with $p$ together: $f< p(rL+f)$. When is declining better than a challenge? If $(1-p)c<(1-p)f+p(1-r)L$. This is $(1-p)(c-f)< p(1-r)L$, or $c-f< p\left((1-r)L+c-f\right)$. So there are two limits:

```math
p_1=\frac{f}{rL+f},\qquad p_2=\frac{c-f}{(1-r)L+c-f}.
```

Approve below $p_1$, challenge between the two, and decline above $p_2$. Take a payment of 200 euros. Then $c=5+20=25$. The first limit is $0.5/(140+0.5)=0.0036$, and the second is $24.5/(60+24.5)=0.29$. So we already ask for a confirmation when the probability of fraud is about one in 280. That sounds nervous, but asking costs only half a euro and may save 140.

| Amount | $c$ | challenge from | decline from | if only “approve” and “decline” exist: decline from |
|---|---|---|---|---|
| 20 € | 7 € | 3.4 % | 52 % | 26 % |
| 200 € | 25 € | 0.36 % | 29 % | 11 % |
| 2,000 € | 205 € | 0.036 % | 25 % | 9.3 % |

The last column uses the simpler rule for two actions. Declining is better if $(1-p)c< pL$, so if $p>c/(c+L)$. None of the limits is 0.5. The limits also depend on the amount, so *one* limit for all payments is wrong even if it is chosen well. One says that the costs are **instance-dependent**.

Is a challenge always useful? Only if $p_1< p_2$. If one multiplies out $f\left((1-r)L+c-f\right)<(c-f)(rL+f)$, the term $f(c-f)$ appears on both sides, and $L$ can be divided out. What remains is $f(1-r)< r(c-f)$, or simply

```math
f< rc .
```

A challenge has a place between the other two if the trouble it causes is smaller than the share of fraud it stops times the cost of a wrong decline. In our example, $0.5<0.7\cdot25$. If the confirmation were so bad that it stopped only 1 percent of the fraud, it would have no place, because then $0.5>0.25$.

Two more remarks. The payment also has effects that we have left out. A chargeback costs a fee, and part of the money may be recovered. Put them into $L$. And some actions are not a matter of cost at all: a card that is reported stolen must be refused, whatever the calculation says. Such rules stand before the calculation, and we come back to them.

**Severity Modeling.** Sometimes the possible loss is not known in advance. A stolen account may be used for one payment of 10 euros or for ten payments of 1,000. Then a second model estimates the loss *if* it is fraud, and $pL$ is replaced by $P(\mathrm{fraud}\mid x)\cdot\mathbb E[\text{loss}\mid\mathrm{fraud},x]$. A small probability of a huge loss may still deserve a question. A certain fraud of 1 euro may not deserve a reviewer.

### What good decisions are worth

The program below invents one day of the marketplace and compares policies. It knows the true probabilities, so no model is involved, and all differences come from the decision step alone. Look at the column “cost”, and then at the last line, where the same ranking comes with wrong probabilities.

```python
import numpy as np
# One day of payments. Which policy costs least? Every cost is an assumption in euros.
dc_rng = np.random.default_rng(8111)
dc_n = 400_000
dc_amount = dc_rng.lognormal(3.3, 1.1, dc_n)
# The logit of fraud: rare on average, higher for large amounts, and very uneven.
dc_logit = -9.5 + 0.4 * (np.log(dc_amount) - 3.3) + 2.7 * dc_rng.standard_normal(dc_n)
dc_p = 1 / (1 + np.exp(-dc_logit))
dc_y = dc_rng.random(dc_n) < dc_p
friction, stopped = 0.5, 0.7
wrong_decline = 5 + 0.1 * dc_amount

def policy_costs(p):
    """Expected cost of the three actions for every payment."""
    approve = p * dc_amount
    challenge = (1 - p) * friction + p * (1 - stopped) * dc_amount
    decline = (1 - p) * wrong_decline
    return np.c_[approve, challenge, decline]

def judge(action):
    """The bill that really arrives, with the true labels."""
    bill = np.where(dc_y, dc_amount, 0.0)
    asked = np.where(dc_y, (1 - stopped) * dc_amount, friction)
    refused = np.where(dc_y, 0.0, wrong_decline)
    cost = np.choose(action, [bill, asked, refused]).sum()
    passed = np.choose(action, [bill, (1 - stopped) * bill, 0 * bill]).sum()
    good = ~dc_y
    asked_share = (action[good] == 1).mean()
    refused_share = (action[good] == 2).mean()
    return cost, passed / bill.sum(), asked_share, refused_share

single = [judge(np.where(dc_p > t, 2, 0))[0] for t in np.linspace(0.01, 0.9, 90)]
best_t = np.linspace(0.01, 0.9, 90)[int(np.argmin(single))]
costs = policy_costs(dc_p)
policies = {
    "approve everything": np.zeros(dc_n, int),
    "decline above 0.5": np.where(dc_p > 0.5, 2, 0),
    f"decline above {best_t:.2f} (best)": np.where(dc_p > best_t, 2, 0),
    "decline by amount": np.where(costs[:, 2] < costs[:, 0], 2, 0),
    "three actions": costs.argmin(1),
}
print(f"fraud: {dc_y.mean():.3%} of payments, "
      f"{(dc_y * dc_amount).sum() / dc_amount.sum():.3%} of the money")
for name, action in policies.items():
    cost, passed, asked, refused = judge(action)
    print(f"{name:28s} cost {cost:6.0f}  fraud money passed {passed:4.0%}  "
          f"honest: asked {asked:.2%}, declined {refused:.2%}")
# The same ranking, but every odds is ten times too large.
odds = 10 * dc_p / (1 - dc_p)
cost, passed, asked, refused = judge(policy_costs(odds / (1 + odds)).argmin(1))
print(f"{'three actions, odds x 10':28s} cost {cost:7.0f}  fraud money passed "
      f"{passed:5.1%}  honest: asked {asked:.2%}, declined {refused:.2%}")
```

| Policy | Cost per day | Fraud money that passes | Honest customers asked | Honest customers declined |
|---|---|---|---|---|
| approve everything | 72,865 € | 100 % | 0 | 0 |
| decline above 0.5 | 68,444 € | 94 % | 0 | 0.01 % |
| the best single limit, 0.12 | 56,123 € | 62 % | 0 | 0.22 % |
| a limit for each amount | 54,930 € | 63 % | 0 | 0.13 % |
| three actions | 34,232 € | 37 % | 2.83 % | 0.02 % |
| three actions, wrong odds | 71,255 € | 16 % | 11.98 % | 0.53 % |

The limit 0.5 helps almost nothing. Hardly any payment is *more likely fraud than not*, because fraud is so rare. Limits that depend on the amount save a little compared with the best single one, and they decline about 40 percent fewer honest customers. The large step comes from the third action: a cheap question for 3 percent of the customers.

The last line is the most important one. We multiplied all odds by ten. (The **odds** are $p/(1-p)$. This error arises if one trains with only a tenth of the honest payments and forgets to correct for it.) The order of the payments is exactly the same as before, so every measure of ranking is unchanged. But the service now bothers 12 percent of the honest customers and is almost as expensive as doing nothing. **Ranking Can Be Good While Calibration Is Bad.**

A probability is **calibrated** if it can be taken literally: of all payments with a score of 2 percent, 2 of 100 are fraud. To check it, form groups of payments with similar scores and compare the average score with the share of frauds in each group. Do this also by amount, by kind of product and by region. A model can be right on average, too low for expensive phones and too high for books, and the money is in the phones. Chapter 11 explains the methods that repair calibration.

### Which numbers show how good it is?

Suppose that a model has flagged some payments as fraud. Every payment falls into one of four groups. A **true positive** is a fraud that was flagged, a **false negative** a fraud that was missed. A **false positive** is an honest payment that was flagged, a **true negative** an honest payment that was left alone.

**Accuracy** is the share of correct answers. With 0.2 percent of fraud, a model that never flags anything is 99.8 percent accurate and useless. So accuracy is not used here.

**Recall** asks: which share of the frauds did we find? It is also called the true-positive rate, TPR. **Precision** asks: which share of the flagged payments was really fraud? **Example Precision–Recall Trade-Off.** Suppose there are 1,000 frauds. The model finds 900 of them, and it also flags 9,000 honest payments. The recall is $900/1000=0.9$, and the precision is

```math
\mathrm{Precision}=\frac{900}{900+9000}=0.091 .
```

So ten of eleven flagged customers are honest. Is this good? The question has no answer without the action. For refusing payments it would be terrible. For a small additional question it may be fine.

The **false-positive rate**, FPR, is the share of the *honest* payments that was flagged. If the flag means declining, it is the **false-decline rate**. Do not confuse it with precision. Both look at the false positives, but one divides by all honest payments and the other by all flagged ones.

The next number weighs frauds by money. Let there be three frauds of 20, 30 and 950 euros, and let the model find the first two. The recall is two thirds. The **dollar recall**, the share of the fraudulent money that was found, is $50/1000$, or 5 percent. Models that learn from the number of cases tend to find the many small ones. Whoever reports only the recall does not notice.

Finally, the number that we really want is the total cost of the previous section: for each payment, the loss if it was approved and was fraud, the cost of trouble if it was honest and was asked or declined, and the cost of the reviewers' time. All other numbers help us to *understand* this one.

Two curves are common. For every possible limit on the score, the **ROC curve** shows TPR against FPR, and the area under it is the **ROC-AUC**. It is the probability that a randomly chosen fraud has a higher score than a randomly chosen honest payment. The **precision–recall curve** shows precision against recall, and its area is the **PR-AUC**. For rare events the second is more useful, and the next section shows why.

### The statistics of rare events: precision, recall and their uncertainty

**Precision depends on how frequent fraud is.** We calculate it with counts first. Of 400,000 payments, 0.2 percent are fraud, so 800, and 399,200 are honest. A model finds 90 percent of the frauds, which is 720, and flags by mistake 1 percent of the honest payments, which is 3,992. The precision is $720/(720+3992)=0.153$. Only one flag in seven is right, although a false-positive rate of 1 percent sounds good. The reason is that the 1 percent belongs to a huge number.

For the general formula, let $\pi$ be the **prevalence**, the share of frauds among all payments. In $N$ payments there are $\pi N$ frauds, of which $\pi N\cdot\mathrm{TPR}$ are flagged, and $(1-\pi)N$ honest payments, of which $(1-\pi)N\cdot\mathrm{FPR}$ are flagged. Divide the first by the sum of both, and $N$ cancels:

```math
\mathrm{precision}=\frac{\pi\thinspace\mathrm{TPR}}{\pi\thinspace\mathrm{TPR}+(1-\pi)\thinspace\mathrm{FPR}} .
```

This is Bayes' rule. Look at what it contains. TPR and FPR describe the model, and $\pi$ describes the world. The ROC curve shows only the first two. So it looks exactly the same in a world with much fraud and in one with little, while the precision is completely different:

| Prevalence | Precision with FPR 1 % | Precision with FPR 0.1 % |
|---|---|---|
| 5 % | 0.826 | 0.979 |
| 1 % | 0.476 | 0.901 |
| 0.2 % | 0.153 | 0.643 |
| 0.05 % | 0.043 | 0.310 |

This has three consequences. For rare events one works at false-positive rates of a tenth of a percent or less, a tiny corner at the left edge of the ROC curve. A precision measured in one country does not hold in another one with less fraud. And if the precision of your alerts falls from one week to the next, the model may be the same as before, and an attack may simply have ended.

**When the share of fraud changes, the probabilities become wrong too.** Write Bayes' rule with odds. The odds after seeing the features $x$ are the odds before, $\pi/(1-\pi)$, times a factor that says how much more frequent $x$ is among frauds than among honest payments. If only the *amount* of fraud changes and not its appearance, this factor stays the same. So the old answer can be repaired by exchanging the first part:

```math
\text{new odds}=\text{old odds}\cdot\frac{\pi_{\text{new}}/(1-\pi_{\text{new}})}{\pi_{\text{old}}/(1-\pi_{\text{old}})} .
```

Suppose that the model was trained with 0.24 percent of fraud, and that during an attack the share is 1 percent. The factor is $0.0101/0.00241=4.2$. A score of 5 percent has the odds 0.0526. They become 0.221, which is a probability of 18 percent. So during the attack, the model is much too calm. But an attack usually brings payments of a *new* kind, and then the assumption fails. Take the formula as a first correction, and check it with fresh labels.

**Recall is the harder number**, because it needs *all* frauds, also those that nobody has flagged. Somebody must investigate payments that look harmless, and among them frauds are extremely rare. So the recall usually rests on a few dozen cases, and one must say how uncertain it is.

Suppose that a check has found $n=30$ frauds and that the model had flagged $k=24$ of them. The estimate is $\hat r=24/30=0.8$. Each fraud is like a coin that shows “found” with the true probability $r$. The variance of one such coin is $r(1-r)$, so the average of $n$ of them has the variance $r(1-r)/n$. Its square root is the standard error. The usual interval, named after **Wald**, puts $\hat r$ into this formula and goes 1.96 standard errors to both sides:

```math
\hat r\pm1.96\sqrt{\frac{\hat r(1-\hat r)}{n}} .
```

Here the square root is 0.073, and the interval runs from 0.66 to 0.94. Now suppose the model had flagged all 30. Then $\hat r=1$, the square root is zero, and the interval says “exactly 100 percent, without any doubt”. That is nonsense: 30 successes in a row are easily possible with a recall of 95 percent.

The mistake is to put the *estimate* into the formula for the spread. The **Wilson** interval asks a better question: for which true values $r$ would our $\hat r$ not be surprising? It collects all $r$ with $|\hat r-r|\le z\sqrt{r(1-r)/n}$, where $z=1.96$. Square both sides, and it is a quadratic inequality in $r$:

```math
r^2\left(1+\frac{z^2}{n}\right)-r\left(2\hat r+\frac{z^2}{n}\right)+\hat r^2\le0 .
```

The two solutions of the equation are the ends of the interval:

```math
\frac{\hat r+\frac{z^2}{2n}}{1+\frac{z^2}{n}}\ \pm\ \frac{z}{1+\frac{z^2}{n}}\sqrt{\frac{\hat r(1-\hat r)}{n}+\frac{z^2}{4n^2}} .
```

For $\hat r=1$ and $n=30$, the lower end is $1/(1+3.84/30)=0.886$ and the upper one is 1. This is a sensible answer. For 24 of 30, it gives 0.63 to 0.90. The third method, by **Clopper and Pearson**, is exact in the sense that it covers the truth *at least* 95 percent of the time. Its lower end is the recall for which 24 or more successes have a probability of only 2.5 percent, and its upper end is the recall for which 24 or fewer have this probability. The answer is 0.614 to 0.923.

```python
import numpy as np
from scipy.stats import norm, beta
# (1) Precision at fixed TPR and FPR as prevalence falls (Bayes' rule).
for pi in [0.05, 0.01, 0.002, 0.0005]:
    for fpr in [0.01, 0.001]:
        prec = pi * 0.9 / (pi * 0.9 + (1 - pi) * fpr)
        print(f"prevalence {pi:.2%}, TPR 0.90, FPR {fpr:.1%}: precision {prec:.3f}")
# (2) Recall estimated from a small number of confirmed positives: coverage of the Wald and Wilson
# 95% intervals, and the Clopper-Pearson interval for 24 caught out of 30.
re_rng = np.random.default_rng(8101)
z = norm.ppf(0.975)
def re_wald(k, n):
    p = k / n; h = z * np.sqrt(p * (1 - p) / n); return p - h, p + h
def re_wilson(k, n):
    p = k / n; c = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n); return c - h, c + h
for n, r in [(30, 0.8), (30, 0.95), (300, 0.95)]:
    k = re_rng.binomial(n, r, 100_000)
    cov = [np.mean((lo <= r) & (r <= hi)) for lo, hi in (re_wald(k, n), re_wilson(k, n))]
    print(f"{n} positives, true recall {r}: coverage of nominal 95% interval, Wald {cov[0]:.3f}, Wilson {cov[1]:.3f}")
lo, hi = beta.ppf(0.025, 24, 7), beta.ppf(0.975, 25, 6)
print(f"24 of 30 caught: recall 0.800, Clopper-Pearson 95% interval [{lo:.3f}, {hi:.3f}]")
need = int(np.ceil(z**2 * 0.8 * 0.2 / 0.05**2))
print(f"positives needed for +/-0.05 at recall 0.8: {need}; random audit size at prevalence 0.2%: {need / 0.002:,.0f}")
```

| Frauds | True recall | Wald interval contains the truth | Wilson interval contains the truth |
|---|---|---|---|
| 30 | 0.80 | 94.6 % | 96.3 % |
| 30 | 0.95 | 78.2 % | 93.9 % |
| 300 | 0.95 | 92.5 % | 95.4 % |

Both intervals claim 95 percent. With 30 frauds and a good model, the first one is wrong more than one time in five.

**How many frauds do we need?** For an accuracy of $\pm0.05$ around a recall of 0.8, set $1.96\sqrt{0.8\cdot0.2/n}=0.05$ and solve: $n=1.96^2\cdot0.16/0.05^2=246$. And how many payments must be investigated at random to find 246 frauds, if one in 500 is fraud? $246/0.002=123{,}000$. Nobody can pay for this. That is why such checks are not purely random. They look more often where fraud is likely, and correct for it afterwards with weights. We build such a check in the section on review and derive the best design in the section on moderation. For now, remember the habit: a recall on a dashboard needs an interval, and a note that says on which payments it was measured.

### Practice choosing between approval and an imperfect challenge

A payment of 10,000 dollars has an estimated fraud probability of 8 percent. If a fraud passes, the full amount is lost. A challenge costs 5 dollars for every payment, and it prevents a share $r$ of the fraud. When is it worth it?

Approving costs $0.08\cdot10{,}000=800$ dollars on average. With the challenge, a part of $1-r$ of this loss remains, so it costs $5+800(1-r)$. This is smaller than 800 if $800r>5$, so if $r>0.00625$. Even a challenge that stops one fraud in a hundred is worth it here.

Now let us add something that was forgotten. Some honest customers give up when they are asked, and let this cost 30 dollars on average *per honest customer*. An honest customer has a probability of 0.92, so the expected cost rises by $0.92\cdot30=27.60$ dollars. The challenge must now save more than 32.60, and the limit is $r>32.60/800=4.08$ percent. This is still small, but the limit is now more than six times as high. The forgotten term was the largest cost.

Where do $r$ and the 30 dollars come from? Not from the probability of 8 percent, which says nothing about them. And not from comparing challenged customers with others, because the challenged ones were chosen for looking suspicious. One needs a comparison: ask a random part of similar customers and not the others (Chapter 96). If a payment was challenged and turned out well, one still does not know what would have happened without the question.

**Challenge Success as a Feature.** A challenge also tells us something. Suppose that before the question the probability was 8 percent. An honest customer passes with a probability of 95 percent, and a fraudster with 30 percent. After a success, Bayes' rule gives $0.08\cdot0.3/(0.08\cdot0.3+0.92\cdot0.95)=0.027$. After a failure or a silent departure, it is $0.08\cdot0.7/(0.08\cdot0.7+0.92\cdot0.05)=0.55$. So the system can calculate again after the answer, and decide again. This makes the prevention of fraud a chain of decisions. The **Sequential Decision Formulation** gives names to its parts: a state (what we know now), an action (ask), an observation (the answer), a new state, and so on. Full reinforcement learning is rarely needed for this. But the chain explains why asking first and deciding later beats a single decision at the beginning.

## Labels: delayed, weak, and selectively observed

A model learns from examples with the right answer. Here the right answer has three defects: it comes late, it is often missing, and it is missing for a *reason*. We take them one after the other.

### The truth comes late

**Labels Are Usually Delayed.** A payment of this morning has no complaint yet. This does not mean that it is honest. It means that the owner of the card has not looked at his bill. If we store it as “honest” in the training data, we teach the model that the newest frauds are harmless, and the newest frauds are the ones that we most want to learn.

Let us calculate the error. Suppose that 60 percent of the chargebacks arrive within 30 days and 95 percent within 90 days. The true share of fraud is 0.24 percent. Among payments that are 30 days old, we see only $0.6\cdot0.24=0.14$ percent. The rest is hidden among the “honest” ones. After 90 days we see 0.23. A payment is called **mature** when it is old enough that nearly all complaints have arrived. (Chapter 72 shows how to estimate the distribution of the delay and how to correct for it.)

If we wait for 90 days, the labels are good and the world has changed. Attackers may change their method in a week. So real systems use both kinds of information. The main model learns from mature payments. In addition there are **early weak labels**, which arrive within hours or days: a customer calls and complains, the bank that issued the card sends a fraud alert, a reviewer decides, a challenge fails, a user reports that his account was taken over. They are quicker, and they are also worse. They are incomplete, sometimes wrong, and they mostly concern patterns that somebody already looks for. A common solution is to let the model predict the early signals as a second task, or to use them for a small quick correction, and not to mix them with the confirmed cases as if they were the same. Dal Pozzolo and colleagues (2018) go this way in a study with an industrial partner: one classifier learns from the feedback of the investigators, another one from the delayed labels, and their answers are combined.

### Whose fault was it? Labels with several meanings

A chargeback says that a customer disputes the payment. It does not say why. Perhaps the card was stolen, which is called **third-party fraud**. Perhaps the customer bought the thing himself and denies it now, or his child bought it. This is **friendly fraud**, or first-party fraud. Perhaps the parcel never came, and the seller is the problem. For the accounts of the company, these three look the same. For a model they are different: a stolen card is used by a stranger on a new phone, while in the case of friendly fraud the true customer sits at his usual computer. If one trains with all chargebacks as one class, the model learns that well-known customers on well-known devices are sometimes “fraudsters”, and it becomes less certain everywhere.

So store the *reason* and the *source* of every label next to the label. **Manual Investigation as Oracle?** No. Investigators make mistakes too, some fraud is never found by anybody, and a decision in a dispute may follow the rules of a contract rather than the facts. If an evaluation says 91 percent and the labels themselves are right in 95 percent of the cases, one should say both.

### The truth that is never told

**Positive-unlabeled structure.** Even after a year, “no chargeback” does not prove that a payment was honest. The owner may not have noticed 9 euros on a long bill. So we do not have frauds and honest payments. We have *known frauds* and *all the rest*. Such data are called **positive-unlabeled**. One usually trains with the rest as negatives, and this works surprisingly well for ranking. The next section shows why, and what it does to the probabilities.

**Selective labels.** The other gap is larger. When we decline a payment, there will never be a chargeback, because there was no payment. Was it fraud? Nobody will ever know. This gap was made by our own policy. The article of Lakkaraju and colleagues (2017) that gave the **selective labels** problem its name discusses judges: whether somebody would have come back to court is known only for people who were released.

What shall we do with the declined payments in the training data? There are three obvious ideas.

The first is to count them as fraud. After all, we were rather sure. But then the label is no longer “was fraud” but “was declined by the old model”. The new model learns to imitate the old one, together with its mistakes. The second idea is to leave them out. Then the new model knows nothing about exactly the kind of payment that was dangerous enough to be declined. The third is to *look*: let a small random part of them pass, write down the probability with which this happened, and give the ones that passed a correspondingly larger weight.

The program plays this through for five months. An old rule declines two groups completely. One is a harmless region of the world with 2 percent of the payments, which was put on the list years ago for a forgotten reason. The other is a pattern with 1 percent of the payments that really is dangerous. Each month the model is trained with the previous month, and it always declines the worst 3 percent. Look at the line “region declined”: how long do honest people from the harmless region suffer?

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
# What happens to the payments that we decline? The model is trained again each month.
fl_rng = np.random.default_rng(8112)

def month(n=100_000):
    """Columns: a risk score, a harmless region (2%), a dangerous pattern (1%)."""
    x = np.c_[fl_rng.standard_normal(n), fl_rng.random((n, 2)) < [0.02, 0.01]]
    logit = -6.0 + 1.0 * x[:, 0] + 0.0 * x[:, 1] + 4.5 * x[:, 2]
    return x, fl_rng.random(n) < 1 / (1 + np.exp(-logit))

def run(treatment, months=5, explore=0.05):
    # The old rule declines both groups and nothing else.
    w = np.array([0.0, 5.0, 5.0])
    history = []
    for _ in range(months):
        x, y = month()
        s = x @ w + 1e-6 * fl_rng.standard_normal(len(y))
        declined = s > np.quantile(s, 0.97)
        history.append((declined[y].mean(), declined[x[:, 1] == 1].mean()))
        tried = declined & (fl_rng.random(len(y)) < explore)
        weight = np.where(tried, 1 / explore, 1.0)
        if treatment == "declines = fraud":
            use, label, weight = np.ones(len(y), bool), y | declined, np.ones(len(y))
        elif treatment == "declines left out":
            use, label, weight = ~declined, y, np.ones(len(y))
        else:
            use, label = ~declined | tried, y
        model = LogisticRegression(max_iter=1000)
        w = model.fit(x[use], label[use], sample_weight=weight[use]).coef_[0]
    return history

for treatment in ["declines = fraud", "declines left out", "exploration"]:
    history = run(treatment)
    print(f"{treatment:18s} fraud stopped   ", *(f"{a:5.0%}" for a, _ in history))
    print(f"{'':18s} region declined ", *(f"{b:5.0%}" for _, b in history))
```

| Treatment of declined payments | Fraud stopped, month 1 to 5 | Harmless region declined, month 1 to 5 |
|---|---|---|
| counted as fraud | 38, 36, 37, 35, 38 % | 100, 100, 99, 100, 100 % |
| left out | 37, 14, 46, 17, 48 % | 100, 3, 2, 2, 2 % |
| 5 percent let through, with weights | 36, 44, 48, 43, 44 % | 100, 4, 2, 2, 3 % |

In the first row, nothing ever changes. The model declines the region, calls these payments fraud because they were declined, and learns that the region is dangerous. This is a **feedback loop**: the system produces the data that confirm it. The numbers for this model would even look excellent, because on its own labels it is nearly always right.

The second row is interesting. Without the declined payments, the model has never seen the dangerous pattern. So it lets it through in month 2, and the share of stopped fraud falls to 14 percent. Now the pattern *is* seen, and in month 3 it is declined again. In month 4 it is forgotten again. The third row is quiet: a few of the declined payments give enough information to free the harmless region and to keep the dangerous pattern.

This small random part is called **exploration**. It costs real money, because we let through payments that we believe to be bad. In the example, it is 5 percent of 3 percent, or 0.15 percent of all payments. One limits the damage by exploring only small amounts and by leaving out cases in which a person could be hurt. How much one can pay for this knowledge is a business decision, and it should be written down as such. Chapter 72 derives the weight: a payment that was let through with a probability of 5 percent stands for $1/0.05=20$ payments.

Is there a cheaper source? The **challenge** is one. For a borderline payment, asking gives an answer (passed, failed, given up) without handing out money. It is not the same as the truth, but it is information, and the only price is some trouble for the customer.

### Positive-unlabeled learning: what can be corrected, and from what

Let us now make the first gap precise. Let $y=1$ if a payment *is* fraud, and let $s=1$ if somebody has *reported* it. A report exists only for frauds, so $s=1$ implies $y=1$. We observe $s$ and not $y$.

We need an assumption about who reports. The simplest is that every fraud has the same chance $c$ of being reported, whatever its features are: $P(s=1\mid y=1,x)=c$. It is called **selected completely at random**, or SCAR. What does a model learn that is trained to predict $s$? A payment has a report if it is fraud *and* the fraud was reported. So

```math
P(s=1\mid x)=P(s=1\mid y=1,x)\thinspace P(y=1\mid x)=c\thinspace P(y=1\mid x).
```

The model $g(x)$ that we train on the reports therefore gives the true probability times a constant (Elkan and Noto, 2008). If $c=0.3$ and the true probability of a payment is 0.2, the model says 0.06. Multiplying all numbers by the same constant does not change their order. So *for ranking, nothing needs to be repaired*. But for a decision by costs, everything does: 0.06 may lie below the limit and 0.2 above it. We must divide by $c$. From where do we get $c$?

Elkan and Noto propose to take a set of known frauds that was not used for the training and to average the model's answers $g(x)$ over it. Why should this give $c$? On these payments, $g(x)=c\cdot P(y=1\mid x)$, so the average is

```math
e_1=c\cdot\big(\text{average of }P(y=1\mid x)\text{ over the known frauds}\big).
```

This equals $c$ only if the average is 1. That means that every fraud must look like a *certain* fraud. In the derivation of the article, one can see this step: for a known fraud, $P(y=1\mid x)$ is set to 1. This holds if fraud and honest payments never look alike. For payments it is false. Most frauds look like ordinary purchases with a probability of a few percent, and then $e_1$ is much too small.

The reliable way is an **audit**: take a random sample of payments, investigate every one of them completely, and count which share of the frauds had a report. If the audit finds 50 frauds and 15 of them had been reported, $c$ is about 0.3.

The program compares both ways in two worlds. In the first, 30 percent of the frauds are reported. In the second, frauds with a large amount are reported more often than small ones, so SCAR is false.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
# Positive-unlabeled learning. True fraud y depends on two features; only some frauds are ever labelled
# (s = 1: a chargeback is filed). Under SCAR the labelling probability c is constant (0.3); in the second
# scenario it rises with the amount feature x0. A classifier g estimates P(s=1|x); the corrected score is
# g/c. c is estimated (a) by Elkan-Noto's e1, the mean of g over held-out labelled positives, which assumes
# labelled positives lie where P(y=1|x) = 1, and (b) from a random audit of 20,000 fully investigated cases.
pu_rng = np.random.default_rng(8102)
pu_n = 200_000
x = pu_rng.standard_normal((pu_n, 2))
p_true = 1 / (1 + np.exp(-(-4.0 + 1.2 * x[:, 0] + 1.0 * x[:, 1])))
y = pu_rng.random(pu_n) < p_true
tr = np.arange(pu_n) < pu_n // 2; te = ~tr
audit = te & (pu_rng.random(pu_n) < 20_000 / (pu_n // 2))
for name, c_x in [("SCAR, c = 0.3", np.full(pu_n, 0.3)),
                  ("labelling rises with amount", 1 / (1 + np.exp(-(-1.0 + 1.5 * x[:, 0]))))]:
    s = y & (pu_rng.random(pu_n) < c_x)
    g = LogisticRegression(C=1e6, max_iter=1000).fit(x[tr], s[tr])
    c_e1 = g.predict_proba(x[te & s])[:, 1].mean()
    c_audit = s[audit & y].mean()
    print(f"{name}: labelling rate among frauds {c_x[y].mean():.3f}; c by Elkan-Noto e1 {c_e1:.3f}, by audit {c_audit:.3f}")
    for lo, hi in [(-9, 0), (0, 1.5), (1.5, 9)]:
        m = te & (x[:, 0] >= lo) & (x[:, 0] < hi); gm = g.predict_proba(x[m])[:, 1]
        print(f"   amount feature in [{lo}, {hi}): naive {gm.mean():.4f}, /c_e1 {np.clip(gm / c_e1, 0, 1).mean():.4f}, "
              f"/c_audit {np.clip(gm / c_audit, 0, 1).mean():.4f}, true {p_true[m].mean():.4f}")
```

Here are the average predicted probabilities for three groups of amounts, next to the truth.

| Amount | Truth | First world: corrected with $e_1$ | First world: corrected with the audit | Second world: corrected with the audit |
|---|---|---|---|---|
| small | 0.0135 | 0.0749 | 0.0145 | 0.0057 |
| middle | 0.0602 | 0.2794 | 0.0590 | 0.0514 |
| large | 0.2010 | 0.6735 | 0.2048 | 0.3014 |

In the first world, $e_1$ is 0.056 where the truth is 0.3. Dividing by this small number makes all probabilities three to six times too large. We can even read off the reason: $0.056/0.3=0.19$ is the average probability of a fraud among the frauds, far from 1. The audit gives 0.288, and the corrected numbers are right.

In the second world, no constant can help. Write $c(x)$ for the chance of a report that depends on the features. The model learns $c(x)\cdot P(y=1\mid x)$, and after the division by the average $\bar c$, a factor $c(x)/\bar c$ remains. Where people report less than average, the model says too little: 0.0057 instead of 0.0135 for the small amounts. Where they report more, it says too much. So the model has learned “fraud means large amounts” partly because *reporting* means large amounts.

What can one do? Measure $c$ separately in groups, with an audit that contains enough cases of each group. Or build a model of the reporting itself. In any case, ask which features make a fraud likely to be *noticed*, because it is there that the model will be wrong.

### Few frauds among many payments

With one fraud in 400 payments, most of the training time is spent on honest payments that teach nothing. **Why Easy Negatives Are Wasteful.** A regular customer who pays 12 euros for a book, as every month, already has a score near zero, and a million more of such payments do not change the model. So one often keeps all frauds and only a part of the honest payments. What does this do to the probabilities?

Take a kind of payment of which there are 1,000 honest and 10 fraudulent ones. The probability is $10/1010$, about 1 percent, and the odds are $10/1000=0.01$. Now keep every fraud and one honest payment in ten. There remain 100 and 10. The odds in the training data are $0.1$, ten times as large. In general, keep a fraud with probability $s_1$ and an honest payment with probability $s_0$. The numbers of both kinds are multiplied by these factors, and so

```math
\text{odds in the sample}=\frac{s_1}{s_0}\cdot\text{odds in reality},\qquad\text{odds in reality}=\text{odds in the sample}\cdot\frac{s_0}{s_1}.
```

If the model says 0.5 after we have kept all frauds and 1 percent of the honest payments, the odds are 1, and the true odds are $1\cdot0.01$. The true probability is $0.01/1.01=1/101$, less than 1 percent. This is the kind of error that we saw in the last line of our first table. The formula holds if the chance of being kept depends only on the class. If we keep difficult honest payments with a larger probability than easy ones, each kept payment needs its own weight, one divided by this probability.

Instead of leaving out rows, one can give the frauds a larger weight in the training. A weight of $w$ acts like $w$ copies of each fraud, so it also multiplies the odds by $w$ and needs the same correction. A third method is the **focal loss**. It multiplies the usual loss of an example by $(1-q)^\gamma$, where $q$ is the probability that the model gives to the *right* answer. With $\gamma=2$, an easy example with $q=0.9$ counts only $0.1^2=0.01$, and a difficult one with $q=0.1$ counts $0.9^2=0.81$. This directs the training to the difficult cases. But the result is not a calibrated probability, and there is no simple formula to repair it. It must be calibrated afterwards on data with the natural mixture.

Whatever one does in training, *test data keep the natural share of frauds*. Otherwise precision and cost describe a world that does not exist.

Two kinds of rows deserve special attention. **False-Positive Mining** collects honest payments that the model was almost sure to be fraud and that were confirmed as honest later. They show its blind spots. One example would be the customers who move to another country and buy furniture for a whole flat in one evening. Add such cases to the next training. **False-Negative Mining** looks at confirmed frauds with a *low* score, and here one should look for groups. A single missed fraud may be bad luck. Forty missed frauds that all went to the same kind of shop from the same kind of device are a new attack.

### How far back should the training data go?

**Catastrophic Forgetting of Old Fraud.** Attackers change their methods, so recent payments matter more. But old methods come back when nobody expects them any more. A model that has seen only the last three months does not know the trick of last summer. A usual answer is a mixture. If $D_{\text{recent}}$ and $D_{\text{historical}}$ are the two data sets and $\alpha$ is the share of the recent one,

```math
D=\alpha D_{\text{recent}}+(1-\alpha)D_{\text{historical}},
```

with for example $\alpha=0.8$. In addition, keep a **Replay Buffer of Important Attacks**: a small collection of cases from every large attack of the past. It belongs above all into the tests. Before each release, the new model must still recognize every one of these attacks, just as a program must still pass its old tests. The overall quality can rise while the model has forgotten one of them, and this list is the only place where one sees it.

## Rules and models

### Why rules do not die

A **rule** is a condition written by a person: “refuse cards that are reported as stolen”, or “refuse more than five attempts per minute with the same card”. In a book about machine learning, one might expect that models replace rules. They do not, for four reasons. A rule does *exactly* what a law or a contract demands, and not only with a probability of 98 percent. It can be written and switched on within minutes, when a new attack is running and no model knows it. In this role it is called a **kill switch** for an attack. Everybody can read why it has acted. And some rules are simply prescribed.

Their weakness shows after some years. There are 400 of them. Nobody knows who wrote number 217 and why. Some rules hit the same payments as others, and some hit only honest customers by now. Each looks harmless, and together they refuse a remarkable number of good customers.

So a rule needs an owner, a date on which it ends unless somebody renews it, and a measurement. What should be measured? Suppose that a rule hits 100 payments per day, and 60 of them are fraud. Its precision is 60 percent, which looks fine. But 55 of the 100 are also flagged by the model, and these contain 55 of the 60 frauds. If we remove the rule, we lose only 5 frauds and win back 40 honest customers. The precision of what the rule *adds* is $5/45=11$ percent. So measure what a rule adds to everything else, and not what it does alone.

**Rules as Ensemble Inputs.** One can use **rule hits as features**. Each rule gives a column for the model: 1 if it was hit and 0 if not, written $r_1,\dots,r_k$. The model then learns how much each rule is worth today. But the rules that *must* hold do not go through the model. A card on the list of stolen cards may not become acceptable because eleven other columns look friendly. So there are two places for rules: hard ones before the model, and soft ones as inputs.

**Rule and model in time.** A rule stops an attack today. The model learns the attack from the labels of the next weeks and generalizes it to similar cases. Then the rule can end. We will come back to this circle.

### Which model?

**Why Logistic Regression Is Still Useful.** It adds up the evidence, $\beta_0+\beta_1x_1+\dots$, and turns the sum into a probability. Its probabilities are often fairly well calibrated, each coefficient can be read, and in some regulated areas this is required. It is also a test. If it is nearly as good as a large network, the good columns do the work, and the network is not worth its price.

**Gradient-boosted trees** are the strong standard for this kind of table. They handle columns with very different scales, a few huge values and missing entries without preparation, and they find combinations such as “large amount *and* new device”. They are trained quickly, which matters if one wants to train every day (Chapter 9).

**Neural models** become interesting where the input is not a table: the last hundred actions of a customer as a sequence, the text of a message, the network of accounts and devices, or several kinds of fraud that are learned together. **Ensemble Benefits.** Such models can work side by side. The trees read the table, a sequence model reads the history, a graph model reads the connections, and a detector of unusual cases looks for the unknown. A last small model combines their scores:

```math
p=f(s_{\text{GBDT}},s_{\text{seq}},s_{\text{graph}},s_{\text{anomaly}}).
```

This only helps if they make different mistakes, and each one costs time during the payment. So the expensive scores are calculated *before* the payment, after the previous event of the same customer, and stored as columns.

**One model or one per kind of fraud?** Stolen cards, stolen accounts and coupon collectors look different, and their labels come with different delays. Suppose we have one model for each and they give $p_1,p_2,p_3$. If at most one kind can be true for a payment, the probability of any fraud is the sum. The costs then belong to the kinds: a stolen account may cost 800 euros and a coupon 5, so one adds up $p_1L_1+p_2L_2+p_3L_3$. A single model for “fraud, whatever it is” hides these differences. A single network with a separate output for each kind is a good middle way, because rare kinds profit from what was learned on frequent ones (Chapter 74).

**The Most Important “Which Is Better?” Answers.** Interviewers like these pairs, so here they are in full sentences. *Trees or a neural network?* Trees first for tables, and a network where sequences, graphs or text bring a measured gain. *Rules or learning?* Both, for the reasons above. *Learning from labels or searching for unusual cases?* Labels for known fraud, the search for unusual cases as an additional signal for the unknown. *Counts or a sequence model?* Counts are cheap and robust, a sequence model knows the order, and often its output is one more column next to the counts. *One payment or the network of accounts?* The payment alone can be judged quickly, the network shows cooperation, so prepare the network in advance. *Learning continuously or training every day?* Continuous learning is faster, but the labels are late and an attacker can influence it. Fresh *features* with a controlled daily or weekly training are usually the safer choice. *Precision or recall?* Neither in general. The costs of the action decide.

## Features

### What does a suspicious payment look like?

A payment of 180 euros for a phone is nothing special. The same payment is special if the account is two hours old, if it was opened on a telephone from which twelve other accounts were opened this week, and if it is the fifth attempt with the fifth card. So one needs **relative features**: columns that describe the payment *in comparison with* something. There are three comparisons: with the past of the same customer, with what is happening right now, and with others.

**Compared with the customer's own past.** Suppose that a customer has paid 20, 25, 22 and 30 euros so far. Now comes a payment of 400. For amounts, one compares the logarithms, because from 20 to 40 is the same kind of step as from 200 to 400. The logarithms of the four old amounts have the mean 3.18 and the standard deviation 0.175, and $\ln400=5.99$. The new payment is $(5.99-3.18)/0.175=16$ standard deviations away. For another customer who usually pays between 100 and 900, the same payment would be ordinary. Other columns of this kind are the kind of product relative to earlier purchases, the usual hour of the day, and the **time since the last event**. For a new customer there is no past. Then the comparison is missing, and the column must say “missing” and not “zero”.

**Compared with what is physically possible.** A card is used in a shop in Rome and 30 minutes later in a shop in Milan, 480 kilometres away. That would need 960 kilometres per hour. Such a **geographic velocity**, or impossible travel, is a strong sign if both places are certain. For online payments they are not. The place is guessed from the network address, and a customer whose telephone connects through a company network or another country seems to jump around the world. So use it as one column among others.

**Compared with others.** **Device and network features** say how old the device is on this account, how many accounts have used it, whether it is a real telephone or a program that imitates one, and what reputation the network address has. **Merchant features** describe the shop: the kind of goods, the age of the shop, and the share of fraud among its payments so far.

This last one hides a trap. A new shop has had two payments, and one of them was fraud. Is its rate 50 percent? Surely not. Two payments say almost nothing. The usual repair is **smoothing**: pretend that every shop comes with $m$ earlier payments that have the average fraud rate $\pi$. If there were $k$ frauds in $n$ payments, use

```math
\frac{k+m\pi}{n+m}.
```

With $\pi=0.24$ percent and $m=500$, the new shop gets $(1+1.2)/(2+500)=0.44$ percent. That is above the average, but not dramatic. A shop with 100 frauds in 2,000 payments gets $(100+1.2)/2500=4.0$ percent, close to its own rate of 5. So the more data a shop has, the more it is judged by its own past. (This is the mean of a beta distribution after $n$ observations, see Chapter 4.)

### Counting in windows

The most useful family of features counts what the same card, account, device or address did *recently*. They are called **velocity features**: payments per card in the last minute, hour and day, different cards per device in the last hour, failed attempts per network address, different delivery addresses per account in a week.

Why recently? Because whoever has stolen something is in a hurry. A stolen card works until the owner notices. Somebody who has bought a list of stolen card numbers wants to know quickly which of them still work, and tries each one with a tiny payment. This is called **card testing**. Each payment of 1 euro looks harmless. Forty different cards on one device within ten minutes do not.

**Multiple windows** are needed, because one is not enough. Three payments in the last hour are normal for one customer and strange for another. So one uses several windows and the ratio between them. A customer with 6 payments in the last hour and 12 in the last 30 days, which is 0.017 per hour, is $6/0.017=360$ times as active as usual.

Here are five events on one device. The program registers each event and returns three numbers for the last hour: how many events, how much money, and how many *different* cards. The interview question behind it is often asked: do this without reading the whole history each time. The idea is a queue for each key. A new event is appended at the back. Then everything at the front that is too old is removed. Each event is appended once and removed at most once, so the average work per event is constant, whatever the length of the window is.

```python
from collections import defaultdict, deque
import random

class Velocity:
    """Count, sum and distinct partners per key over the last `window` seconds."""
    def __init__(self, window):
        self.window = window
        self.events = defaultdict(deque)
        self.total = defaultdict(float)
        self.partners = defaultdict(lambda: defaultdict(int))

    def add_and_read(self, key, now, amount, partner):
        """Register this event, forget the old ones, and return the counts."""
        queue = self.events[key]
        queue.append((now, amount, partner))
        self.total[key] += amount
        self.partners[key][partner] += 1
        while queue[0][0] <= now - self.window:
            _, old_amount, old_partner = queue.popleft()
            self.total[key] -= old_amount
            self.partners[key][old_partner] -= 1
            if self.partners[key][old_partner] == 0:
                del self.partners[key][old_partner]
        return len(queue), self.total[key], len(self.partners[key])

# The five events of the text: time in seconds, amount, card. The key is the device.
hour = Velocity(3600)
for now, amount, card in [(0, 40, "A"), (600, 1, "B"), (630, 1, "C"),
                          (660, 1, "D"), (3700, 80, "A")]:
    count, total, cards = hour.add_and_read("device 7", now, amount, card)
    print(f"t={now:4d}s  events {count}  euros {total:3.0f}  different cards {cards}")
# Compare with a slow, obviously correct calculation on 3,000 random events.
pick = random.Random(8113)
log, fast, now = [], Velocity(50), 0
for _ in range(3000):
    now += pick.randint(0, 9)
    event = (pick.randint(0, 3), now, pick.randint(1, 90), pick.randint(0, 5))
    log.append(event)
    seen = [e for e in log if e[0] == event[0] and e[1] > now - 50]
    slow = (len(seen), sum(e[2] for e in seen), len({e[3] for e in seen}))
    assert fast.add_and_read(*event) == slow
print("3,000 random events: the fast counter agrees with the slow one")
```

| Time | Event | Events in the hour | Euros | Different cards |
|---|---|---|---|---|
| 0 s | 40 € with card A | 1 | 40 | 1 |
| 600 s | 1 € with card B | 2 | 41 | 2 |
| 630 s | 1 € with card C | 3 | 42 | 3 |
| 660 s | 1 € with card D | 4 | 43 | 4 |
| 3,700 s | 80 € with card A | 4 | 83 | 4 |

The sum of the money tells nothing, and the number of different cards tells everything. In the last row, the first event has left the window. The number of different cards is still 4, because A has come back.

The tests at the end compare the fast counter with a slow one that searches the complete list. In an interview, mention also what this simple version does not do. It assumes that the events arrive in the order of their times. It keeps every event in memory, and for a key with millions of events one would store counts per minute instead, or an approximate count of different values (Chapter 70). And keys that stay silent must be deleted at some time.

**The counts must be the same in training and in reality.** For the training, one needs the value of each counter *at the moment of the old payment*, before the later events. If the training data contain the counts of the whole day, the model sees attempts that came after the payment it judges. Chapter 73 explains how to construct such a table. For fraud there is an additional trap: the share of fraud of a device may be calculated only with complaints that had *arrived* by then. A chargeback of today about a payment from March was not known in March.

### When two payments arrive at the same moment

**Streaming computation and its consistency.** The counters are updated by a system that processes events as they arrive, and are stored in a fast database. In most applications, an old value is not terrible. A recommendation that ignores the last click is still a recommendation. Here it is different, for two reasons.

The first reason is **race conditions**. Two payments with the same card arrive at nearly the same time. Payment 1 reads the counter and sees 0. Payment 2 reads it and also sees 0. Then both write 1. Both were judged as “the first payment of this minute”. The programs of card testers send many attempts at the same time, so this is not a rare accident. The repair is to make reading and increasing *one* step that nobody can interrupt. One says that the operation is **atomic**. The database increases the counter and returns the new value, so payment 1 gets the answer 1 and payment 2 the answer 2.

The second reason is copies. If the counter exists in Europe and in America and the two copies exchange their values every few seconds, one speaks of **eventual consistency** (Chapter 70). For counters against fraud, eventual consistency is dangerous. A card that is used in both regions is then counted twice from zero. So for each card there must be one place that owns the counter, and both regions ask there. Treat the freshness of these counters like a promise to a customer: measure how old they are, and raise an alarm if they are too old.

### How much a non-atomic counter lets through

How bad is the race? This can be calculated exactly. A rule refuses a card if at least $m$ earlier attempts were seen in the last minute. Each request reads the counter at its arrival and writes its own increase $L$ seconds later, after the model has run and the decision has been stored. Let the attempts arrive at random with a rate of $\lambda$ per second.

Take an attempt that arrives at time $t$. It sees only attempts that arrived before $t-L$. It is refused if at least $m$ attempts arrived before $t-L$, so if the $m$-th attempt is more than $L$ seconds old. So which attempts are approved? The first $m$, and in addition all that arrive during the $L$ seconds after the $m$-th one. In $L$ seconds, $\lambda L$ attempts arrive on average. The expected number of approved attempts is therefore

```math
m+\lambda L
```

instead of $m$, as long as the attack is long enough. With $m=3$, $L=0.02$ seconds and 200 attempts per second, it is $3+4=7$. The program sends 2,000 attacks of 20 attempts each and counts.

```python
import numpy as np
# Velocity rule: decline a card's transaction if 3 or more earlier ones were seen in the last minute.
# Non-atomic: each request reads the counter at arrival and writes its increment L ms later, so it misses
# predecessors that arrived less than L ms before it. Atomic: increment-and-read in one operation.
# An attacker fires a burst of 20 card-testing attempts as a Poisson stream at rate lam per second.
vr_rng = np.random.default_rng(8103)
vr_L, vr_limit, vr_burst = 0.020, 3, 20                        # 20 ms read-to-write latency
for lam in [5, 50, 200, 1000]:
    approved_na, approved_at = [], []
    for _ in range(2_000):
        t = np.cumsum(vr_rng.exponential(1 / lam, vr_burst))
        seen = np.array([np.sum(t[:i] <= t[i] - vr_L) for i in range(vr_burst)])   # writes landed before read
        approved_na.append(np.sum(seen < vr_limit))
        approved_at.append(min(vr_burst, vr_limit))
    invisible = lam * vr_L                                       # expected predecessors still in flight
    print(f"burst rate {lam:5d}/s: approved non-atomic {np.mean(approved_na):5.2f} of {vr_burst}, atomic "
          f"{np.mean(approved_at):.0f}; expected in-flight predecessors per read lam*L = {invisible:.1f}")
```

| Attempts per second | Formula $m+\lambda L$ | Approved in the simulation | Approved with an atomic counter |
|---|---|---|---|
| 5 | 3.1 | 3.11 | 3 |
| 50 | 4 | 4.02 | 3 |
| 200 | 7 | 7.04 | 3 |
| 1,000 | 23, but only 20 are sent | 19.36 | 3 |

At a high rate, the limit has practically disappeared. The table also says what matters. It is not the speed of the model but the whole time from reading to storing. A model that is twice as fast helps little if the writing takes 15 of the 20 milliseconds.

The same formula measures the damage by a *late copy*. Suppose that all increases go to one main database, but the rule reads a copy that is 2 seconds behind. With 10 attempts per second, about $10\cdot2=20$ additional attempts pass. If instead each of two regions has its own atomic counter and hears about the other one late, the damage is limited: each region stops at $m$ by itself, so at most $2m$ attempts pass. With ten regions it would be $10m$. So send all requests for one card to the same region, and read the counter where it is written. Test the rule with a *parallel* burst. If you test with one request after the other, the error never shows.

## Graphs and coordinated abuse

### The connections betray the group

**Example Coordinated Fraud Ring.** Twenty accounts have different names, different addresses and different cards. Each of them looks like a new customer. But all twenty have been used on the same telephone, and 15 already have chargebacks. Now a twenty-first account appears on this telephone. By itself it looks clean. With its connections, it does not.

Abuse is often organized like this. New names are cheap, but a telephone, a bank account or a real delivery address costs something, so it is used again. The accounts that belong together are called a **ring**. To see rings, we draw a network, called the **entity graph**. Every account, card, device, address and telephone number is a point, a **node**. A line, an **edge**, connects an account with everything it has used.

**Graph features without graph neural networks** give most of the value at little cost. What can one calculate without any learning? The number of accounts on the same device. The share of known frauds among the neighbours, with what was known *at that time*. The age of the shared thing: when was this telephone seen for the first time? And the size of the group to which an account belongs. For the last one, find everything that can be reached over any number of lines. Such a group is called a **connected component**.

Here are six accounts and what they use. Accounts a1 and a2 share phone P. Accounts a2 and a3 share card K. Account a4 has phone Q alone, and a5 and a6 share phone R. So a1 and a3 belong together, although they have nothing in common directly. The program finds the groups with the **union-find** method. Each node points to a “parent”, and the last node of this chain is the representative of the group. To connect two nodes, let the representative of one point to the representative of the other (Chapter 117).

```python
from collections import Counter, defaultdict

def components(pairs):
    """Groups of accounts that are connected through shared things (union-find)."""
    parent = {}
    def find(v):
        parent.setdefault(v, v)
        while parent[v] != v:
            # Shorten the path while walking up.
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v
    for account, thing in pairs:
        parent[find(account)] = find(thing)
    groups = defaultdict(set)
    for account, _ in pairs:
        groups[find(account)].add(account)
    return sorted((sorted(g) for g in groups.values()), key=lambda g: (-len(g), g))

links = [("a1", "phone P"), ("a2", "phone P"), ("a2", "card K"), ("a3", "card K"),
         ("a4", "phone Q"), ("a5", "phone R"), ("a6", "phone R")]
print("without the cafe:", components(links))
# Accounts that have nothing to do with each other visit the same cafe network.
cafe = [(a, "cafe wifi") for a in ["a1", "a4", "a5", "b1", "b2", "b3", "b4"]]
print("with the cafe:   ", components(links + cafe))
# Ignore things that very many accounts share.
def without_hubs(pairs, limit):
    users = Counter(thing for _, thing in set(pairs))
    return [(a, t) for a, t in pairs if users[t] <= limit]
print("hubs removed:    ", components(without_hubs(links + cafe, 5)))
assert components(without_hubs(links + cafe, 5)) == components(links)
```

Without anything else, there are the three groups that we expect. Then seven accounts visit the same café, and its wireless network connects them all: one group of ten. This happens in every real network. A university, a mobile operator or a shared office connects thousands of people who have nothing to do with each other, and at the end almost everybody is in one giant group. The program repairs it with the simplest method: it ignores things that more than five accounts share. A finer method keeps them with a small weight. If a thing is shared by $u$ accounts, a weight such as $1/\ln(1+u)$ says that a telephone shared by 2 accounts means more (0.91) than a network shared by 5,000 (0.12).

### Let the risk walk along the lines

Being connected is not yes or no. An account that shares a telephone with a known fraudster is more suspicious than one that is five steps away. A method for this is **personalized PageRank**. Imagine a walker who starts at the known fraudulent account. At each step he goes with probability 0.8 along a randomly chosen line, and with probability 0.2 he jumps back to the start. How much of his time does he spend at each node? This is the risk of the node.

Let us do two steps by hand, for the network above, where a1 is known to be fraudulent. Write $\alpha=0.2$ for the probability of the jump, $e$ for the list that has a 1 at a1 and 0 elsewhere, and $v$ for the list with the probability of each node. One step is

```math
v_{\text{new}}=\alpha e+(1-\alpha)\cdot(\text{each node gives its value in equal parts to its neighbours}).
```

At the beginning, a1 has 1. Its only neighbour is phone P. After one step, a1 has 0.2 and phone P has 0.8. Now phone P gives its $0.8\cdot0.8=0.64$ in equal parts to a1 and a2, and a1 gives $0.8\cdot0.2=0.16$ to phone P. After two steps, a1 has $0.2+0.32=0.52$, a2 has 0.32, and phone P has 0.16. The values change less and less from step to step, because an error is multiplied by at most 0.8 each time.

```python
import numpy as np
# Risk that starts at known fraudulent accounts and walks along the links.
names = ["a1", "a2", "a3", "a4", "a5", "a6", "phone P", "card K", "phone R"]
edges = [("a1", "phone P"), ("a2", "phone P"), ("a2", "card K"), ("a3", "card K"),
         ("a5", "phone R"), ("a6", "phone R")]
index = {v: i for i, v in enumerate(names)}
A = np.zeros((len(names), len(names)))
for u, v in edges:
    A[index[u], index[v]] = A[index[v], index[u]] = 1.0
degree = np.maximum(A.sum(1), 1)
# Row i of the matrix: where a walker at node i goes next.
step = A / degree[:, None]
start = np.zeros(len(names))
start[index["a1"]] = 1.0
risk, back = start.copy(), 0.2
for _ in range(200):
    risk = back * start + (1 - back) * risk @ step
for v in names:
    print(f"{v:8s} {risk[index[v]]:.3f}")
exact = back * np.linalg.solve(np.eye(len(names)) - (1 - back) * step.T, start)
assert np.allclose(risk, exact)
```

| Node | a1 | a2 | a3 | a4, a5, a6 |
|---|---|---|---|---|
| Risk | 0.336 | 0.178 | 0.042 | 0 |

The risk falls with the distance, and groups without a connection get nothing. A close relative, **label propagation**, gives each node the average of its neighbours, keeps the known nodes fixed, and repeats. In both cases, the result is one more column for the trees. It is evidence and not proof. Whoever lives with a fraudster also shares his address.

### Are these two the same person?

The network is only as good as its nodes. “Anna Rossi, Via Roma 5” and “A. Rossi, v. Roma 5/a” may be the same person. Finding this out is called **entity resolution**. It begins with cleaning: small letters, one way to write streets, telephone numbers with the country code. Then pairs are compared. Comparing all pairs is impossible, since a million addresses have 500 billion pairs. So one compares only pairs that agree in something rough, for example the postcode. This is called **blocking**.

How should one combine the comparisons? Each field gives a factor. Take the surname. If two records belong to the same person, the names agree in 90 percent of the cases (there are spelling mistakes and marriages). If they belong to different people, they agree in 1 percent. So an agreement speaks for “same person” with a factor of $0.9/0.01=90$. Let the factor of an equal postcode be $0.9/0.001=900$. For the date of birth, let the probabilities of agreement be 0.95 and 0.003. An agreement counts $0.95/0.003=317$, and a disagreement counts $0.05/0.997=0.05$.

Before looking, let the odds that a random pair is the same person be 1 to 100,000. If the fields err independently of each other, all factors are multiplied. With an equal name, postcode and date, the odds are $90\cdot900\cdot317/100{,}000=257$, so a probability of 99.6 percent. If the date of birth differs, they are $90\cdot900\cdot0.05/100{,}000=0.041$, or 3.9 percent. This is probably a relative. (The method goes back to Fellegi and Sunter, 1969.)

Such a line should keep its probability, as a weight between 0 and 1, and not be stored as certain. One wrong certain line merges two families, and the mistake then spreads to all their devices.

**Without anything in common.** Careful groups share no device and no card. They still act together. Two accounts each write 40 messages per day at random times, and we count in how many cases both write within the same minute. There are 1,440 minutes, so by chance we expect about $40\cdot40/1440=1.1$. If we observe 25, the two are probably controlled by the same program. Lines of this kind, “acted at the same time” or “sent the same text”, are often more important for spam and false reviews than shared devices.

### Graph networks, and why serving them is hard

**GNN Formulation.** The columns so far were invented by people. **Graph neural networks** (GNNs) learn from the neighbourhood directly (Chapter 83). Each node $v$ has a list of numbers $h_v^{(0)}$ at the beginning, its own features. In each layer, a node collects the lists of its neighbours $\mathcal N(v)$, combines them by an average or a sum, written $\mathrm{AGG}$, and mixes the result with its own list by a learned function $\phi$:

```math
h_v^{(l+1)}=\phi\left(h_v^{(l)},\mathrm{AGG}\lbrace h_u^{(l)}:u\in\mathcal N(v)\rbrace\right).
```

A tiny example with one number per node: account a1 has the value 1 (known fraud), all others have 0, and the function takes half of the own value plus half of the average of the neighbours. After the first layer, phone P, which is connected with a1 and a2, has $0.5\cdot0+0.5\cdot0.5=0.25$. Account a2 still has 0, because its neighbours, phone P and card K, had 0 before. After the second layer, a2 has $0.5\cdot0+0.5\cdot(0.25+0)/2=0.0625$. So information travels one line per layer, and from account to account it needs two layers. If accounts, cards and devices each get their own learned function, one speaks of a *heterogeneous* graph network.

**GNN Serving Challenge.** Suppose that the calculation needs three layers and each node has 20 neighbours. Then one payment needs the data of up to $20+400+8{,}000$ nodes. This cannot be fetched in 10 milliseconds. During training one takes a sample instead, for example 10, 5 and 5 neighbours per layer, which gives $10+50+250=310$ nodes. The method GraphSAGE (Hamilton et al., 2017) learns with such samples and can also calculate a vector for a node that did not exist during training, which matters when new accounts appear every second.

In the live service, one usually calculates the vectors in advance, for example every hour, and joins them with fresh counters:

```math
\text{slow graph representation}+\text{fast online transactional features}.
```

The price is age. A ring that was formed twenty minutes ago is not in the vector of the last hour. That is why simple fresh counts, such as “accounts on this device in the last ten minutes”, stay in the model even if it has a graph network.

**Graph evidence can be explained.** “Shares a telephone with eight accounts that have confirmed chargebacks” is a sentence that a reviewer can check. This is a real advantage over a score without reasons.

## Anomaly detection and novel attacks

### Unusual is not the same as fraudulent

A model that learns from labels knows the attacks of the past. For an attack that is new today there are no labels. **Anomaly detection** turns the question around. It learns how *normal* payments look and reports what does not fit.

**Why Anomaly Detection Has Low Precision.** People are unusual quite often. They travel, buy a wedding ring, get a new telephone, or shop at four in the morning because the baby does not sleep. Let us calculate. Our marketplace has 400,000 payments per day and about 960 frauds. We report the most unusual 1 percent, 4,000 payments, and among them are 20 percent of the frauds, 192. The precision is $192/4000=4.8$ percent. This is 20 times better than chance, so the detector knows something. But 95 of 100 reported customers are honest. For declining, this is useless. For a column in the model, for a look by a person, or for an alarm it is valuable.

The common methods differ in what they mean by “unusual”. **Density models** estimate how frequent each combination of values is and report rare ones. **Autoencoders** are networks that must squeeze a payment into a few numbers and restore it. They learn to do this for normal payments, and a large error means “I have never seen something like this”. **One-class classifiers** draw a border around the normal data. The next method uses an especially simple idea.

### Isolation forests

**Why isolation works, and how its score is normalized.** Play a game with points on a line: 1, 2 and 10. Choose a random place between the smallest and the largest point and cut there. Repeat in every part that still contains more than one point. How many cuts does it take until a point is alone?

The first cut falls between 1 and 10. With a probability of $8/9$ it falls between 2 and 10, and then the 10 is alone after one cut. Otherwise it falls between 1 and 2, and the 10 needs a second cut. On average this is $\frac89\cdot1+\frac19\cdot2=1.11$ cuts. The 1 is alone after one cut only with probability $1/9$, so it needs $\frac19\cdot1+\frac89\cdot2=1.89$. The 2 in the middle always needs 2. The outlier is isolated fastest, because the empty space around it catches most of the cuts.

This is the **isolation forest** (Liu, Ting and Zhou, 2008). For points with many columns, each cut first chooses a column at random and then a place between the smallest and the largest value. One builds many such trees and averages the number of cuts $h(x)$ over them.

Is an average of 7 cuts many or few? This depends on the number of points. So we need the number for an average point in a random tree. Call it $c(n)$ for $n$ points. Build the tree in reverse: start with one point, which needs 0 cuts, and add points one at a time. A new point lands in one of the $n$ end places of the tree, each with the same chance in this simple model. The end place, which has a depth of $c(n)$ on average, is split into two that lie one step deeper. The sum of all depths was $n\cdot c(n)$. It loses $c(n)$ and gains $2(c(n)+1)$. So

```math
(n+1)\thinspace c(n+1)=n\thinspace c(n)+c(n)+2,\qquad\text{so}\qquad c(n+1)=c(n)+\frac{2}{n+1}.
```

With $c(1)=0$ we get $c(2)=1$, $c(3)=1+\frac23=1.67$, and in general $c(n)=2\left(\frac12+\frac13+\dots+\frac1n\right)$. With the harmonic number $H(i)=1+\frac12+\dots+\frac1i\approx\ln i+0.5772$, this is the formula of the article, which knows it from search trees:

```math
c(n)=2H(n-1)-\frac{2(n-1)}{n}.
```

The three points confirm it: $(1.11+1.89+2)/3=1.67$. The **score** compares the two numbers as $2^{-\mathbb E[h(x)]/c(n)}$. If a point needs exactly the average number of cuts, the score is $2^{-1}=0.5$. For the 10 it is $2^{-1.11/1.67}=0.63$, and for the 2 it is 0.44. For $n=256$ the average is $c(256)=10.2$, and a point that is alone after 4 cuts has the score 0.76. Values close to 1 are anomalies.

Each tree sees only a small random part of the data, 256 points in the article. This is cheap, and it even helps. If an attack brings 5,000 nearly equal payments, they form a dense cloud and protect each other from being isolated. The article calls this *masking*. In a sample of 256 payments, only a few of them are left, and they stand alone.

What does the method not see? It cuts along one column at a time. Payments that are unusual only in a *combination*, such as a cheap country with an expensive currency, are found late, and an attack that is visible only in the network not at all. Then somebody must build the column that expresses the combination.

### Look at the crowd

**Population-level** detection is often better than judging single payments. One small payment with an unknown card is nothing. But look at a shop that normally has 4 refused cards per hour and now has 15.

Is this chance? If refusals arrive independently, their number follows a Poisson distribution with mean 4 (Chapter 3). The probability of 15 or more is about 0.00002, or 2 in 100,000. That looks convincing. But we look at 50,000 shops, every hour. By chance alone, we expect $50{,}000\cdot0.00002=1$ such alarm *per hour*. So the limit must be stricter, or an alarm needs a second sign, for example that the refused cards come from the same bank or that the amounts are all equal. The number of places one looks at always belongs into this calculation.

Slow changes are found by adding up small deviations over time. If the standardized excess of an hour is $z_t$, one follows $S_t=\max(0,S_{t-1}+z_t-0.5)$ and raises an alarm when the sum becomes large. With the values 1, 1.5, 1 and 2, it grows from 0.5 to 1.5, 2 and 3.5, although none of the hours is striking alone. Chapter 77 explains this method, called CUSUM, and how to choose its limit. Typical signals to watch are the share of refused cards per shop, new accounts per network range, the hits of each rule, and the average score.

An example from practice: Stripe describes three levels in its defence against card testing (blog of December 2024). One model estimates daily how much card testing there is overall, one estimates which businesses and card issuers are being attacked now, and one judges the single payment. The three outputs together move the limit above which payments are blocked. So a payment is judged more strictly while its shop is under attack, and the limit relaxes afterwards.

**What happens after an alarm?** Unusual groups are hypotheses. A person looks at some cases, finds out what connects them and gives the group a name and labels. From then on it is a known attack. One can say it in one sentence: *the detector of unusual cases proposes, and confirmed labels decide*. In the laboratory at the end of the chapter, a model with labels recognizes a new attack no better than a coin, and an isolation forest, which has never seen any attack, ranks it well.

## Adversarial dynamics

### The opponent calculates too

A photo of a cat does not change because we have built a better detector of cats. A fraudster does. He notices that his payments are refused and tries something else. To think about this, forget the picture of a mastermind and think of a small business that wants to make a profit.

Let one attempt succeed with probability $s$, bring a gain $G$, and cost $K$. The profit of an attempt is $sG-K$. Suppose that a new account costs 10 cents of work and that a welcome coupon can be sold for 5 euros. If 30 percent of the new accounts get through, one attempt brings $0.3\cdot5-0.1=1.40$ euros, and the attacker will open thousands. Now let the service ask for a telephone number that has not been used before, and let such a number cost 2 euros. The profit is $1.50-2=-0.50$. The attack ends, although 30 percent of the accounts would still get through.

So the aim is not to recognize everything. The aim is $sG< K$: attacks should not pay. There are three ways to it, and only the first one is a better model. One can lower $s$, lower $G$ (pay out the coupon only after the first real purchase), or raise $K$.

### How attackers act on data and models

Four kinds of behaviour have names, because each of them damages a different part of the system.

They **probe thresholds**: they try many variants and see what passes. If payments just below some amount become frequent, this is a hint that somebody has found the limit. They **manipulate features** that cost nothing to change, such as the text of a name or the type of the browser, and keep those that are expensive, such as the age of an account. They **poison** the training data. Some let accounts behave well for months and use them only then, so that “old account” no longer means “safe”. Others send false reports about honest people. And with many attempts they can **extract** a rough copy of the model from its answers.

For each there is an answer, and none of them is complete. **Robust features** are those that are expensive to imitate. **Opaque decisions** tell the customer that the payment could not be accepted and how to get help, but not which signal was responsible. Some randomness near the limit makes probing slow: if a payment slightly below the limit is sometimes questioned, one success says little about the next. This costs something as well, since honest customers near the limit are questioned at random. **Layered defences** make sure that whoever passes one check meets another one of a different kind. A **fast response** shortens the time in which a new method pays. And **retraining hygiene** protects the learning: labels from unknown reporters count less, and a sudden mass of equal reports is examined before it enters the training data. For the same reason, one does not let a model retrain itself automatically whenever its inputs change. If an attack is running and has no labels yet, the automatic system would learn that the attack is normal.

There is a conflict between secrecy and fairness. A person who is refused has a right to an understandable answer, and in some areas the law demands reasons. Reviewers and auditors must be able to see everything. The public message should name the *kind* of reason and the way to complain, and not the limit.

### Adversaries as a leader–follower game

One can model this adaptation as a game with two moves. First the defender chooses a model. Then the attacker sees its effect and changes his payments in the cheapest way. A game in which one side moves first and the other one reacts is called a **leader–follower** or **Stackelberg** game. Dalvi and colleagues (2004) described classification as a game between a classifier and an adversary, and Brückner and Scheffer (2011) studied the version with a leader and a follower, with the filtering of spam as the example.

Let us solve a tiny version. The model adds up two features, $w_1x_1+w_2x_2$, and refuses above a limit. An attack lies 3 points above the limit. Changing feature 1 by one unit costs the attacker $k_1$ euros, and feature 2 costs $k_2$. With feature $j$, he needs $3/w_j$ units, so he pays

```math
\frac{3}{w_j}\cdot k_j .
```

He chooses the feature for which $k_j/w_j$ is smallest, which means the most points per euro. Let $w_1=2$ with $k_1=1$ (something cheap, such as the domain of an email address) and $w_2=1$ with $k_2=20$ (something expensive, such as a year of normal purchases). The cheap way costs $3/2\cdot1=1.50$ euros, and the expensive one $3\cdot20=60$. If a success brings 50 euros, he changes the cheap feature and is through. If the model had the weight 0 for feature 1, he would have to pay 60 for a gain of 50, and the attack would not pay.

Now comes the unpleasant part. A model that learns from the past gives a *large* weight to the cheap feature. In the old data it separated fraud very well, because nobody had a reason to hide it yet. So learning from history puts the weight exactly where it will be worth least after the model goes live.

The program shows this with numbers. Three cheap features separate fraud strongly before the model exists, and two expensive ones separate it less. After the release, the attackers copy the cheap features of honest payments. We compare three models: A uses all features, B only the expensive ones, and C is trained with additional artificial frauds that already have copied cheap features, in anticipation of the reaction.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
# Attackers move cheap features. Three cheap features (user agent, email domain, shipping-name pattern)
# separate fraud strongly before deployment; two costly features (account age, payment history) separate it
# less. After deployment the attackers copy legitimate values for the cheap features.
# Models: (A) all features; (B) costly features only; (C) all features, trained with augmented fraud copies
# whose cheap features are resampled from legitimate traffic (an anticipated best response).
am_rng = np.random.default_rng(8104)
def am_data(n, fraud_rate, attacked):
    y = am_rng.random(n) < fraud_rate
    cheap = am_rng.standard_normal((n, 3)); costly = am_rng.standard_normal((n, 2))
    if not attacked: cheap[y] += 1.5
    costly[y] += 0.9
    return np.c_[cheap, costly], y
def am_recall_at(model, X, y, cols, fpr=0.01):
    s = model.predict_proba(X[:, cols])[:, 1]
    thr = np.quantile(s[~y], 1 - fpr); return np.mean(s[y] > thr)
Xtr, ytr = am_data(200_000, 0.02, attacked=False)
Xbefore, ybefore = am_data(200_000, 0.02, attacked=False)
Xafter, yafter = am_data(200_000, 0.02, attacked=True)
all_cols, costly_cols = [0, 1, 2, 3, 4], [3, 4]
A = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
B = LogisticRegression(max_iter=1000).fit(Xtr[:, costly_cols], ytr)
aug = Xtr[ytr].copy(); aug[:, :3] = Xtr[~ytr][am_rng.integers(0, (~ytr).sum(), len(aug)), :3]
C = LogisticRegression(max_iter=1000).fit(np.r_[Xtr, aug], np.r_[ytr, np.ones(len(aug), bool)])
for name, m, cols in [("A all features", A, all_cols), ("B costly only", B, costly_cols),
                      ("C augmented", C, all_cols)]:
    print(f"{name:15s}: recall at 1% FPR before attack {am_recall_at(m, Xbefore, ybefore, cols):.3f}, "
          f"after {am_recall_at(m, Xafter, yafter, cols):.3f}; cheap-feature weights {np.round(m.coef_[0][:3], 2) if len(cols) == 5 else '-'}")
```

| Model | Recall before the reaction | Recall after it |
|---|---|---|
| A, all features | 0.711 | 0.038 |
| B, only expensive features | 0.146 | 0.145 |
| C, trained for the reaction | 0.612 | 0.091 |

All values belong to a false-positive rate of 1 percent. The test on old data says that A is five times as good as B. After the reaction, B is almost four times as good as A. In C, the weights of the cheap features have fallen from about 1.5 to about 0.57, and it lies between the two in both columns.

Which one is right? It depends on who comes. Many attackers are careless and do not adapt, and against them the cheap features work. So one usually keeps them and does four things: know which features are cheap, test each model also against *simulated* reactions and not only against history, watch whether the separation by a cheap feature decays, and make sure that enough weight remains on what is expensive.

### From the first alarm to the next model

**Adversarial Retraining Loop.** Put together, the reaction to a new attack is a circle:

```math
\text{attack detected}\rightarrow\text{temporary rule}\rightarrow\text{investigate cluster}\rightarrow\text{label data}\rightarrow\text{retrain}\rightarrow\text{validate on attack + clean traffic}\rightarrow\text{deploy}\rightarrow\text{retire rule if redundant}.
```

Each step has its own speed. The rule needs minutes, the investigation hours, the new model days. Suppose that an attack costs 2,000 euros per hour. If the service waits for a new model that takes five days, it loses $5\cdot24\cdot2000=240{,}000$ euros. If a rule stops 90 percent after 40 minutes, it loses $1{,}333$ euros in these 40 minutes and about $200\cdot119.3=23{,}900$ in the remaining time. The rule is rough and hits some honest customers, which is why it must end as soon as the model has learned the pattern. “Validate on clean traffic” is the step that is forgotten under pressure: a rule that stops the attack and half of the normal business is no success.

## Human review

### Which cases should people see?

People are the most expensive part of the system and the one that sees the most. Our marketplace has 30 reviewers who handle 6 cases per hour and work 8 hours, so 1,440 cases per day, out of 400,000 payments. Which ones?

The obvious answer is “those with the highest probability of fraud”. It is wrong for two reasons. A sure fraud of 20 euros is less important than a possible one of 900. And if the system declines a payment anyway, whatever the reviewer says, the review changes nothing. So the value of a review is the *difference* it makes.

Suppose that a payment will be approved unless a reviewer stops it. With probability $p$ it is fraud, and the reviewer recognizes a fraud with probability $q$ and then saves $L$. With probability $1-p$ it is honest, and the delay costs $h$. The value is

```math
v=p\thinspace q\thinspace L-(1-p)\thinspace h .
```

If all cases need the same time, take those with the largest $v$. If the times differ, compare the value *per minute*, $v/t$. The reason is an exchange. Suppose that a case with 5 euros per minute is in the queue and one with 21 euros per minute is not. Replace a part of the first by the same number of minutes of the second, and each minute wins 16 euros. The queue is best when no such exchange is left. (Strictly speaking, this holds if the cases are small compared with the day, because one cannot do half a case.)

Three cases with $q=0.8$ and $h=1$:

| Case | $p$ | $L$ | Minutes | Value $v$ | Value per minute |
|---|---|---|---|---|---|
| A | 0.90 | 20 € | 3 | 14.30 € | 4.8 € |
| B | 0.15 | 900 € | 5 | 107.15 € | 21.4 € |
| C | 0.40 | 300 € | 10 | 95.40 € | 9.5 € |

By probability the order is A, C, B. By value per minute it is B, C, A, exactly reversed.

**Queue prioritization** also has to respect time. An order that waits for review cannot wait for two days, and a transfer that will be paid out tonight must be looked at before. So cases get a deadline, and old cases rise in the order, or else those in the middle are never seen. For the quality of the queue, one reports the **precision at capacity** (which share of the reviewed cases was fraud) and the **dollars saved per reviewer hour**. The laboratory compares the orders by probability and by expected loss on 200,000 payments.

### Practice with a fixed review budget

Two models are compared. The team can look at 100 cases per day. On ten days whose labels are complete, the 100 best cases of model A contained 155 frauds in total, and those of model B 170. So the precision at the capacity is $155/1000=0.155$ and $170/1000=0.170$. Both models got the same number of cases, so the comparison is fair in this respect. (With the formulas above, each number has a standard error of about 0.012, so the difference of 0.015 could still be chance. If both models were tested on the same days, compare the days in pairs.)

This still says nothing about money. For that, one must ask whether the frauds were found *in time* and how large they were. The time of the reviewers and the delay of honest customers belong to the same calculation.

Now a second situation. Today only seven cases have been confirmed, where 15 to 17 would be usual. Did fraud decrease? Perhaps. But perhaps the labels are late, or the reviewers have not reached the cases yet. To tell these apart, store three times for each case: when it entered the queue, when somebody looked at it, and when its result became final. Then compare only days that had the same time to mature. And if only flagged cases get a label, take a small random sample from the rest, under the same rules for privacy. Without it, the data cannot say how much each model misses.

### Compare review policies at the same staffing level

A team can take 100 cases per day. On the same past day, with complete labels, policy A would have sent 30 frauds and 70 honest purchases, and policy B 25 frauds and 75 honest ones. Suppose that the reviewers recognize every fraud. A fraud in A's list costs 8 dollars, and one in B's list 16. Checking an honest customer costs 1 dollar of trouble. The work is the same.

Policy A saves $30\cdot8-70=170$ dollars, and policy B saves $25\cdot16-75=325$. So A finds more frauds, and B prevents more loss. B also bothers five more honest customers. If the company has decided that at most 72 honest customers per day may be bothered, only A is allowed, whatever the money says. If the reviewers miss some frauds, or if a part of the money is already gone when they look, replace 8 and 16 by what is really saved.

In the live system, the labels of reviewed payments arrive earlier than the others, so the two lists would not be compared fairly. Use an old day with complete labels that somebody has checked independently, or say openly what cannot be known. Look also at *who* the bothered customers are, and at how long they waited. The number 100 is the same for both policies, but the waiting times and the affected groups may differ.

### How many people, and how long is the wait?

**Capacity Planning for Human Review.** Suppose that 50,000 cases per day must be looked at, and one takes 3 minutes. These are 150,000 minutes. A person has about 480 productive minutes per day, so one needs at least $150{,}000/480=312.5$, that is 313 people. If somebody lowers a limit so that twice as many cases are flagged, this one number in a configuration file costs another 313 people.

“At least” is important. If 30 reviewers can handle 180 cases per hour and 170 arrive, they are not idle for much more than 5 percent of their time, and everything seems fine. But the cases do not come evenly. When by chance twenty come at once, a queue forms, and with almost no free time it takes long to disappear. How long does one wait? For arrivals at random and random handling times, there is an exact formula by Erlang. We only use it here. The program calculates it with a recursion.

```python
import math
# Many reviewers, one queue. Arrivals at random, exponential handling times (Erlang C).
def waiting(arrivals, reviewers, per_hour):
    """Chance to wait, mean wait and 95% point of the wait, both in minutes."""
    load = arrivals / per_hour
    if load >= reviewers:
        return 1.0, math.inf, math.inf
    # Erlang B by its recursion, then Erlang C.
    block = 1.0
    for k in range(1, reviewers + 1):
        block = load * block / (k + load * block)
    busy = load / reviewers
    wait = block / (1 - busy * (1 - block))
    spare = reviewers * per_hour - arrivals
    late = max(0.0, math.log(wait / 0.05) / spare)
    return wait, 60 * wait / spare, 60 * late

for arrivals in [126, 150, 170, 176]:
    wait, mean, late = waiting(arrivals, 30, 6)
    print(f"{arrivals} cases/hour, load {arrivals / 180:.0%}: must wait {wait:.0%}, "
          f"mean wait {mean:5.1f} min, one in twenty waits over {late:5.1f} min")
# One reviewer: the textbook formula for the mean wait is load / (rate - arrivals).
assert math.isclose(waiting(4, 1, 6)[1], 60 * (4 / 6) / (6 - 4))
```

| Cases per hour | Load | Must wait at all | Mean wait | One in twenty waits longer than |
|---|---|---|---|---|
| 126 | 70 % | 4 % | 0.0 min | 0 min |
| 150 | 83 % | 25 % | 0.5 min | 3 min |
| 170 | 94 % | 68 % | 4.1 min | 16 min |
| 176 | 98 % | 86 % | 12.9 min | 43 min |

From 170 to 176 cases, the work grows by 4 percent and the waiting time triples. For one reviewer the formula is easy to remember: the mean wait is the load divided by the free capacity. With 4 cases per hour and a speed of 6, it is $\frac46/(6-4)=\frac13$ hour, or 20 minutes. The free capacity stands in the denominator, so the wait explodes when it goes to zero. That is why teams are planned for 70 to 80 percent. The real situation is worse than the formula, because people have breaks and attacks come in waves.

### Reviewers are influenced by what they see

If the screen shows “score 0.97”, most people will find a reason why this is fraud. The label is then partly a copy of the score. If the next model is trained on it, the model learns from itself again, with a person in between. **Investigator decisions are biased** by what they are shown.

Three measures help. Let a random part of the cases be judged *blind*, without the score. Let the reviewers change between the kinds of cases, so that nobody judges the same group for months. And let two people judge some cases independently. Suppose that they look at 100 cases. Both say “fraud” 20 times and both say “honest” 60 times, and they disagree on 20, ten in each direction. They agree in 80 percent of the cases. But each says “fraud” in 30 percent, so by pure chance they would agree in $0.3\cdot0.3+0.7\cdot0.7=0.58$. **Cohen's kappa** measures how much of the possible improvement over chance is reached: $(0.80-0.58)/(1-0.58)=0.52$. This is moderate. It usually means that the instructions are unclear and not that the people are careless.

### Three reasons to look at a case

A case may be reviewed to *prevent a loss*. This was the queue above. It may be reviewed to *teach the model*. **Active learning** chooses the cases about which the model is unsure or on which two models disagree, because their labels change the most. And it may be reviewed to *measure*. For this, cases must be chosen at random, with known probabilities. These three lists are different, and each needs its own part of the time, for example 80, 10 and 10 percent. If one estimates the quality of the model from the first two lists, one measures the choice and not the model.

How well can the third list measure the recall? In the next program, the system flags 5,000 of a million payments. It has a precision of 16 percent and finds, in truth, 51 percent of the frauds. If only flagged cases are reviewed, one finds *no* missed fraud and would report a recall of 100 percent. So we look at 4,000 of the payments that were not flagged. Once we choose them completely at random. The second time, 2,800 come from the tenth with the highest scores among the rest and 1,200 from all others, and each group is multiplied up to its size.

```python
import numpy as np
# Labels exist only for alerts. How well does an audit of the rest estimate recall?
au_rng = np.random.default_rng(8117)
au_n = 1_000_000
au_x = au_rng.standard_normal(au_n)
au_p = 1 / (1 + np.exp(-(-10.5 + 3.0 * au_x)))
au_y = au_rng.random(au_n) < au_p
alert = au_x >= np.quantile(au_x, 0.995)
print(f"alerts {alert.sum()}, precision {au_y[alert].mean():.3f}, "
      f"true recall {au_y[alert].sum() / au_y.sum():.3f}")
alerts, rest = np.flatnonzero(alert), np.flatnonzero(~alert)
middle = rest[au_x[rest] >= np.quantile(au_x, 0.90)]
low = rest[au_x[rest] < np.quantile(au_x, 0.90)]

def estimated_recall(plan):
    """plan: pairs (pool, number of cases that people look at)."""
    caught = au_y[au_rng.choice(alerts, 1000, replace=False)].mean() * len(alerts)
    missed = 0.0
    for pool, size in plan:
        missed += au_y[au_rng.choice(pool, size, replace=False)].mean() * len(pool)
    return caught / (caught + missed)

for name, plan in [("random audit of the rest", [(rest, 4000)]),
                   ("audit in two layers", [(middle, 2800), (low, 1200)])]:
    r = np.array([estimated_recall(plan) for _ in range(1000)])
    lo, hi = np.quantile(r, [0.05, 0.95])
    print(f"{name:26s} mean {r.mean():.3f}, nine of ten audits in [{lo:.3f}, {hi:.3f}]")
```

| 4,000 reviews of payments without a flag | Mean of the estimate | Nine of ten audits lie between |
|---|---|---|
| at random | 0.559 | 0.340 and 1.000 |
| in two layers | 0.530 | 0.345 and 0.655 |
| truth | 0.512 | |

With the simple sample, some audits find no missed fraud at all and report 100 percent. The layered one never does, and its range is half as wide. Even so, 4,000 reviews tell us only that the recall is somewhere between a third and two thirds. Recall for rare events is expensive, and a report should show this range. (Both means are a little too high. The estimate is a fraction with the number of missed frauds below the line, and when this number happens to be small, the fraction rises more than it falls in the opposite case.)

**Abstention.** Sending a case to a person is what a model does when it is unsure. This is the main use of uncertainty in such systems. The rule is the one from the beginning: hand over if the value $v$ is larger than the cost of the time.

## Appeals and fair treatment

### Every decision needs a way back

Behind each false positive is a person whose account is locked with money in it. So a system of this kind is not finished without a way to complain, which is called an **appeal**, and a way to repair the decision.

**Account Lockout Recovery.** Suppose that an account is locked because it seems to be taken over by a stranger. If this is right, the stranger has the password, so the password cannot be the way back. If it is wrong, the owner needs a way that is quick. Possible proofs are a device that was used for a long time, a check of an identity document, or a call with a trained person. The risk score helps to choose: at low risk an email may be enough, at high risk it is not, because the email account may be stolen too.

Appeals also give labels about false positives, but they must be read with care. An example: 10,000 accounts were locked in a month. 1,000 people complained, and 400 of them were right. The **overturn rate** is 40 percent. Does this mean that 40 percent of the locks were wrong? No, because those who complain are more often innocent than those who do not. Does it mean that at least 400 of 10,000, or 4 percent, were wrong? Yes, if the appeal decisions are right. And how many innocent people did not complain? Appeals cannot say it. So the service checks a random sample of 500 locks and finds that 40 were wrong, 8 percent. This means about 800 wrong locks, and half of these people never complained. Perhaps they did not find the button, or did not speak the language.

### The same limit, unequal burdens

**Fairness Versus Security Trade-Off.** Suppose that the flags have the same quality everywhere: in every group, half of the flagged customers are really fraudulent (precision 0.5), and 80 percent of the frauds are found. Is this fair? Look at how many *honest* people are bothered. Solve the formula for the precision for the false-positive rate. From $\mathrm{prec}=\pi\mathrm{TPR}/(\pi\mathrm{TPR}+(1-\pi)\mathrm{FPR})$ we get

```math
\mathrm{FPR}=\mathrm{TPR}\cdot\frac{\pi}{1-\pi}\cdot\frac{1-\mathrm{prec}}{\mathrm{prec}} .
```

In a group with 1 percent of fraud, this is $0.8\cdot0.0101\cdot1=0.81$ percent. In a group with 0.2 percent, it is 0.16 percent. So an honest person in the first group is bothered five times as often, only because of what others in this group do. If we demand equal false-positive rates instead, the precision becomes different. With different prevalences one cannot have both, and TPR equal as well, except in trivial cases (Chapter 97).

So there is no formula that decides what is fair. Somebody must decide which burden may differ, within the law, and the system must make it visible: rates of wrong declines, waiting times and successful appeals for new customers, small sellers, countries and languages, each with an interval. There may also be a technical cause that can be repaired. If the group has little data, the model may simply be worse there. Then better features help, and a different limit is only a plaster. Keep the policy separate from the model, so that a limit can be changed without training a new model.

## The real-time decision path

### Fifty milliseconds

When a customer clicks on “pay”, the check must be finished before he notices it, together with everything else that happens at that moment. Let the check have 50 milliseconds in which 99 of 100 requests must be finished. A possible division is: 15 ms to get the features and to increase the counters, 10 ms for the prepared values from the network of accounts, 5 ms for the model, 5 ms for rules and the decision, and 15 ms for network, packing and the unexpected.

**Decision versioning.** Each decision is written down with everything that led to it: the values of all features, the scores, the rules that were hit, the version of the model *and* of the policy, and the action. When a chargeback comes after 80 days, only this record can say what the system knew. It is also what one needs to answer a complaint and to build the next training table.

**Stateful Risk Serving.** The counters and the history of a customer must live somewhere. If each server keeps the customers it is responsible for in its own memory, reading is very fast. But all requests of a customer must then go to the same server, and if it dies, its memory is gone. If the values live in a separate database, any server can answer and a dead one is no problem, but each request pays for the way to the database. Usually the counters are in the database, and only things that change slowly are kept in the servers.

### What if something fails?

**Degraded modes** must be decided before the failure. If the model does not answer in time, a simple older model or a set of rules decides. If the counters are missing, the service becomes stricter for large amounts and stays friendly for small ones. If everything fails, there are two extremes. To **fail open** means to approve and to accept the risk. To **fail closed** means to refuse and to lose the business. With our numbers, one hour of fail open costs about $72{,}865/24=3{,}000$ euros of fraud on a normal day, and one hour of fail closed refuses 16,700 payments with 830,000 euros. So on a normal day, one stays open for small amounts. But an attacker who notices that the check is down changes the calculation, so there is also a limit for the amount and the number of payments per customer.

**Model Produces NaN/Invalid Score.** This is a failure that is easily overlooked. A division by zero makes the score “not a number”. In most programming languages, the comparison “score greater than limit” is then false, and the payment is approved. So a broken model silently opens the door. Check that the score is a number between 0 and 1, and treat everything else like a missing answer, with the prepared fallback. Do not decline everybody either, if the fault affects everybody.

**Streaming Pipeline Outage.** Here the model runs, and all counters have stopped. They say “no payment in the last hour” for everybody, which looks like the most innocent customer in the world. In a recommendation system, old values cost some relevance. Here they cost money. So the age of the counters is itself monitored, and if it exceeds some seconds, the model with counters is replaced by one that was trained without them, together with stricter limits for risky groups.

### When the attack is the load

**Attack Hotspot Example.** One device sends 5,000 requests per second. The whole system could handle 50,000. But all requests of one device go to the *same* part of the database, because the device is the key, and this part can handle 2,000. It falls, and with it all other customers who happen to live there. Such a **hot key** can arise by accident. In **hot-key attacks**, somebody produces it. The answer is a limit in front of the expensive part: after, say, 20 requests per second from one device, the first server answers itself.

**DDoS-Like Abuse.** Some abuse does not want money. Bots open accounts, copy the whole catalogue, send spam, or try long lists of stolen passwords. The last one is called **credential stuffing**: people use the same password in several places, so a list stolen from one service opens some accounts at another. The means are the ones that we know:

```math
\text{counts per time},\ \text{network of devices},\ \text{reputation of addresses},\ \text{unusual behaviour},\ \text{rules},\ \text{a score}.
```

But the check must take place at every request and not only at every payment, so it has a millisecond and must be very cheap. The first filter counts, and only what remains reaches a model.

## Evaluation without leakage

### Three ways to deceive oneself

**Time.** If one divides the payments of a year at random into training and test, the model learns from an attack in June and is tested on the same attack in June. In reality, it would have met the attack before it had any labels. So use **temporal splits**: train on the past and test on the future. Between the two, leave a gap as long as the labels need to arrive. If the test is in October and labels need 60 days, the training may use only payments until the end of July, since on 1 October nobody knew the labels of August and September.

**People and things.** If the same card appears in the training and in the test, the model can recognize the card instead of the behaviour. This is **entity leakage**. Whether it is a mistake depends on the question. In reality, the service will also see known cards again, and may use what it knows. But if the question is how well *new* cards are judged, they must be separated.

**Fraud-Ring Leakage.** The same problem exists for whole campaigns. An attack opens 10,000 accounts, all with the same style. With a random split, 8,000 of them are in the training. The model learns the style and recognizes the other 2,000 without effort. But the next campaign has another style. The program shows how much this matters. There are 60 campaigns with 40 accounts each, hidden among 40,000 honest accounts. Each campaign has its own style in six columns, and in two other columns all campaigns share a weak common trait.

```python
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
# 60 campaigns, each with its own style. Can the model find a new one?
cl_rng = np.random.default_rng(8114)
honest = cl_rng.standard_normal((40_000, 8))
campaign = np.repeat(np.arange(60), 40)
style = 2.0 * cl_rng.standard_normal((60, 6))
# Columns 0-5: the style of the campaign. Columns 6-7: common to all campaigns.
bad = cl_rng.standard_normal((len(campaign), 8))
bad[:, :6] = style[campaign] + 0.3 * bad[:, :6]
bad[:, 6:] += 1.0
X = np.r_[honest, bad]
y = np.r_[np.zeros(len(honest), bool), np.ones(len(bad), bool)]
group = np.r_[-1 - np.arange(len(honest)), campaign]

def test_quality(train):
    model = HistGradientBoostingClassifier(random_state=0).fit(X[train], y[train])
    return average_precision_score(y[~train], model.predict_proba(X[~train])[:, 1])

random_split = cl_rng.random(len(y)) < 0.5
half = cl_rng.permutation(60)[:30]
by_campaign = np.where(y, np.isin(group, half), random_split)
print(f"rows split at random:  average precision {test_quality(random_split):.3f}")
print(f"campaigns kept whole:  average precision {test_quality(by_campaign):.3f}")
```

| How the data are divided | Average precision |
|---|---|
| all rows at random | 0.964 |
| 30 campaigns for training, 30 others for the test | 0.644 |

It is the same model on the same data. The first number answers “do we find the rest of a campaign that we already know?”, the second “do we find the next one?”. Both are legitimate questions, and one must not give the first answer to the second question. When accounts are connected in a network, keep whole connected components together.

**Zero-day evaluation** goes one step further and keeps one *kind* of attack out of the training, for example all stolen accounts, to see what the system can do against something completely new. The name comes from computer security: the defenders have had zero days to prepare.

### From the test to reality

**Test decisions, not only scores.** Take old payments, let the complete new policy decide, with its rules, limits and the capacity of the reviewers, and add up the costs. Here the missing labels return. If the new policy declines a payment that was approved, its fate is known. If it approves a payment that was declined, nobody knows what would have happened, and only the exploration from the section on labels can say it.

**AUC Improved but Production Fraud Got Worse.** This is a favourite question, and we can now answer it completely. The AUC measures only the order. The decision also needs calibrated numbers, and if the new scores are systematically higher or lower, the old limits no longer fit. Other possible reasons are leakage in the test, columns that are calculated differently in the live service, labels that were still incomplete, an average that hides a worse result for large amounts, or a world that has changed since the test.

**The first weeks.** Let the new model calculate along without deciding, which is called a *shadow* run. Compare its decisions with those of the old one, and let people look at a sample of the cases where the two differ. Then let it decide for 1 percent of the customers and watch the declines, the challenges and the early signals.

**A/B Testing Fraud Models.** A controlled experiment is harder here than for a website. The group with the more generous policy loses real money, so one often tests only in a middle range of the score, or tests a challenge against an approval. The differences are small and rare. To see whether the share of fraud falls from 0.24 to 0.22 percent, the usual formula $n=16\cdot p(1-p)/\delta^2$ (Chapter 96) gives $16\cdot0.0024/0.0002^2\approx960{,}000$ payments *per group*, and then one must wait for the labels. And the groups influence each other. If one group is protected better, attackers move to the other. The difference then looks large, although for the whole service nothing was gained. A division by regions or by weeks avoids this in part.

**Success hides itself.** If a protection works, the attacks stop, and after some months the protected frauds no longer appear in the data. Then somebody asks why we pay for it. This is called the prevention paradox. A small group without the protection, if this is defensible, or the number of blocked attempts can answer.

### Taking a loss apart

**Fraud Loss Decomposition.** Suppose that the losses of this month are 40 percent higher. Before blaming the model, write the loss as a product:

```math
\mathrm{Loss}=\mathrm{Transactions}\times\mathrm{FraudRate}\times\mathrm{AverageFraudValue}\times(1-\mathrm{DetectionRate}).
```

Last month there were 12 million payments, 0.24 percent of fraud, an average fraud of 76 euros, and 60 percent of the fraud money was stopped: $12\cdot10^6\cdot0.0024\cdot76\cdot0.4=876{,}000$ euros. This month the numbers are 12.6 million, 0.24 percent, 76 euros and 47 percent, which gives 1.22 million. The factors have grown by 1.05, 1, 1 and $0.53/0.4=1.325$. So a little is growth of the business, and most of it is detection. If the average value had risen instead, one would look for a new kind of attack on expensive goods. (The formula is exact if “detection rate” means the share of the fraud *money*.)

**Customer Friction Decomposition.** The other side of the bill has its parts too:

```math
\mathrm{Friction}=\mathrm{ChallengeRate}\cdot f+\mathrm{DeclineRate}\cdot c+\mathrm{ReviewDelay}\cdot h+\mathrm{RecoveryCost}.
```

All rates concern honest customers, and each must be multiplied by its cost before one can add them. If the fraud falls and this sum rises, the two have to be compared in euros.

## Specific abuse types

The marketplace has more problems than stolen cards. A **fraud taxonomy** is a list of the kinds that are treated separately, because they have different signs, different delays of the labels and different answers. The table shows the most frequent ones.

| Kind | What happens | Typical signs | First answer |
|---|---|---|---|
| **card testing** | stolen numbers are tried with tiny payments | many cards per device, many refusals | limits on attempts |
| **account takeover** | a stranger uses the account of a customer | new device, then a changed address or password | confirm again, protect the money |
| **fake accounts** | one person or program opens many accounts | shared devices, same time, same pattern of names | ask for something expensive |
| **promotion abuse** | the welcome bonus is collected many times | the same delivery address or bank account | pay later, one per household |
| **synthetic identity** | an invented person made of real and false data | parts that do not fit together | check the documents |
| **friendly fraud** | the true customer denies his purchase | known device, known address, repeated disputes | evidence of the delivery |
| **scams** | an honest customer is tricked into paying | first payment to an unknown person, hurry, a long phone call | warn, delay, ask |
| **spam and false reviews** | unwanted messages, bought opinions | equal texts, many receivers, acting at the same time | slow down, hide |

**Account takeover** deserves a closer look, because one check at the login is not enough. Each event alone is harmless: a new telephone, a new password, a new delivery address. The *order* within twenty minutes tells the story: new device, then password reset, then new address, then an expensive purchase. So the risk is updated during the whole visit, and the confirmation is asked before the *harmful* step, such as changing the bank account, and not only at the door. The owner is informed through an old channel, because the new one may already belong to the thief.

**Synthetic identity fraud** needs patience. A person is invented from a real number and a false name, gets a small credit, pays it back for a year, and then takes everything at once and disappears. This last step is called the *bust-out*. For most of the time the account looks excellent. And there is no victim who complains, so the loss may be booked as an ordinary unpaid debt. The signs are in the network (one telephone number for five people) and in data that do not agree with each other (a birth year that does not fit the number).

**Scams** turn everything around. The customer himself pays, from his own telephone, with a correct confirmation. All features of the *payer* are normal. The signs are on the side of the receiver, such as a new account that receives money from many strangers and passes it on, and in the situation of the payer. A challenge does not help, since the customer *wants* to pay. A specific warning (“nobody from the bank will ever ask you to do this”) or a delay may help. Such manipulation is on the rise. According to the joint report of the European Banking Authority and the European Central Bank of December 2025, 4.2 billion euros were lost to payment fraud in the European Economic Area in 2024, about 0.002 percent of the value of all payments. For credit transfers, the users themselves bore about 85 percent of the losses, mainly because of such tricks. The report also finds that strong confirmation works well against the older kinds: card fraud was reported to be 17 times higher when the receiver was outside the area, where the confirmation is not required by law.

**Fake accounts by Bayes' rule.** An interview question that is reported in several forms: 2 percent of the accounts are fake, and a fake account sends ten times as many friend requests as a real one. You receive a request. What is the probability that it comes from a fake account? Not 2 percent, because we do not choose an *account* at random but a *request*. For 100 accounts, 2 fake ones send $2\cdot10=20$ requests and 98 real ones send 98. So it is $20/118=17$ percent. Whoever is more active is met more often, and a report from the view of the users must count requests or views, not accounts. The same thought returns in a moment for harmful content.

**Federated Fraud Detection.** An attack that fails at one bank moves to the next. So banks would profit from a common view, and the law and competition limit what they may exchange. In **federated learning** each bank trains on its own data and sends only changes of the model, which are added up in such a way that nobody can see a single contribution (Chapter 97). There are three difficulties. The data of the banks differ, so the common model may fit none of them well. The connection between two accounts at different banks is exactly what each bank cannot see. And one participant with bad data harms all. Propose this if the exchange of data is really impossible, and not because it sounds modern. A simpler step is to exchange protected fingerprints of confirmed stolen cards or devices.

## Content moderation

### Policy comes first

We leave the payments. The marketplace also shows what people write and upload: offers, photos, comments and messages. Deciding what may stay is called **content moderation**.

For a payment, there is a fact behind the label: the card was stolen or not. Here the label is a *judgement by a rule*. Whether a joke is an insult depends on what the platform calls an insult. So the work begins with a written policy. It needs a **taxonomy**, a list of the kinds of violations: violent extremism, child safety, hate speech, harassment, sexual content, self-harm, misinformation, spam, scams, violations of intellectual property. Each kind has a definition, examples, difficult border cases, and degrees of severity. If two trained people often disagree on a kind, the definition is not finished, and no model can repair that. In the study of Markov and colleagues (2023), who describe such a system in practice, the design of the categories and the instructions for labelling are the first steps, before any model.

The actions are graded as well, from mild to strong: **add a warning or label**, show it only to adults (**age-restrict**), show it to fewer people (**downrank or reduce distribution**), **send to human review**, **remove** it, close the account, or **escalate** to a team of specialists and, for some kinds, to the authorities as the law requires. A single limit “allowed or not” wastes this range. A comment that is probably rude can be shown less. A threat against a person must disappear.

The formula for a decision is the one from the beginning. Let $p$ be the calibrated probability of a violation, $S$ the harm per view, $V$ the number of views that are still to come, and $c$ the harm of a wrong removal, for the author and for free expression. Removing is right if $pSV>(1-p)c$. The estimate of $S$ and $c$ in the same unit is not a technical question, and it is honest to say so. In practice one fixes the *precision* that a removal without a person must have, for example 95 percent, and finds the limit for it on reviewed cases.

### Finding what is already known: hashes

Some content was already examined and judged, and is uploaded again and again. For this, no model is needed but a comparison. An ordinary **hash** turns a file into a short code, and equal files have equal codes. But if one point of the image changes, the code is completely different. That is good for passwords and useless here.

A **perceptual hash** gives *similar* codes to pictures that *look* similar. The idea fits into a few lines. Shrink the picture to a grid of 16 rows and 17 columns. For each field, write 1 if its right neighbour is brighter and 0 if not. This gives $16\cdot16=256$ bits. If somebody makes the picture brighter or smaller, the comparisons between neighbours remain nearly the same. Two codes are compared by the number of bits in which they differ, the **Hamming distance**.

```python
import hashlib
import math
import numpy as np
# A perceptual hash: shrink the picture, compare neighbours, keep 256 bits.
ph_rng = np.random.default_rng(8115)

def shrink(img, rows, cols):
    """Average the picture over a grid of rows x cols fields."""
    r = np.linspace(0, img.shape[0], rows + 1).astype(int)
    c = np.linspace(0, img.shape[1], cols + 1).astype(int)
    return np.array([[img[r[i]:r[i + 1], c[j]:c[j + 1]].mean() for j in range(cols)]
                     for i in range(rows)])

def fingerprint(img):
    small = shrink(img, 16, 17)
    return (small[:, 1:] > small[:, :-1]).ravel()

def picture():
    # A smooth random picture: a coarse pattern, enlarged to 272 x 272 points.
    grid = np.kron(ph_rng.uniform(0, 255, (17, 17)), np.ones((16, 16)))
    for axis in (0, 1):
        grid = sum(np.roll(grid, s, axis) for s in range(-8, 9)) / 17
    return grid

original = picture()
copies = {
    "brighter": np.clip(original * 1.1 + 10, 0, 255),
    "half the size": original[::2, ::2],
    "with noise": original + ph_rng.normal(0, 8, original.shape),
    "another picture": picture(),
}
code = fingerprint(original)
print("bits:", code.size)
for name, img in copies.items():
    same = hashlib.sha256(img.tobytes()).digest() == hashlib.sha256(
        original.tobytes()).digest()
    print(f"{name:16s} different bits {(fingerprint(img) != code).sum():3d}   "
          f"ordinary hash equal: {same}")
chance = sum(math.comb(256, k) for k in range(32)) / 2 ** 256
print(f"two random codes differ in at most 31 bits with probability {chance:.1e}")
```

| Compared with the original | Different bits of 256 | Equal by an ordinary hash |
|---|---|---|
| brighter | 0 | no |
| half the size | 10 | no |
| with noise | 0 | no |
| another picture | 119 | no |

Two unrelated pictures differ in about half of the bits, like two rows of coin tosses. Where should the limit be? The documentation of PDQ, an open method of this kind with 256 bits, recommends to begin with a distance of at most 31 and to test the limit on one's own data. If the bits were real coin tosses, two unrelated pictures would come so close with a probability of about $10^{-37}$, so chance would never cause a false alarm. Real pictures are not coin tosses. Two photos of a white wall have similar codes. That is why PDQ also gives a value for the quality and advises to ignore pictures with almost no structure.

**Hash matching** is precise and fast, companies share lists of codes for the worst kinds of content, and nobody has to look at the material again. Its limit is clear as well: it finds only what is already on the list. Our little program is for understanding. A real system uses a tested method.

### Classifiers, and models that read the policy

For everything new there are **classifiers**, one per kind of violation, for text, pictures, video and sound. Two things are special here. The meaning often lies in the combination: a harmless picture and a harmless sentence can together be an insult. So the model must see both at once and not only add two scores. And the behaviour helps: an account that is one hour old and sends the same link to 200 strangers is probably spam, whatever the text says.

**Language-model classifiers** work differently. An ordinary classifier has learned the rule from thousands of examples. If the rule changes, new examples must be labelled. A large language model gets the *text of the policy* together with the content and answers whether the policy is violated. If the policy changes, one changes the text. This is useful for new and subtle kinds. It is not automatically more accurate. OpenAI, which published such models under the name gpt-oss-safeguard in October 2025, writes itself that a classifier trained on tens of thousands of good examples can still be better.

They are also expensive, so they are placed behind a cheap model. Let there be 10 million posts per day. The cheap model costs almost nothing, and the large one 0.2 cents per post. For everything, this is 20,000 euros per day. If only the 3 percent with the highest scores of the cheap model are passed on, it is 600 euros. What does it cost in quality? A violation is found only if *both* find it. If the cheap model passes on 95 percent of the violations and the large one recognizes 90 percent of those, the whole finds $0.95\cdot0.9=0.855$. So the first model must be set for *recall* and not for precision. A violation that it does not pass on is lost for good.

**User reports** are the third source. They come late, after somebody has seen the content, but they find what no model knows. And they are misused: groups report a person whom they dislike. So each reporter gets a reliability, calculated with the smoothing that we know from the shops. If reports are right in 20 percent of the cases on average, and we pretend 10 earlier reports, a person with 8 right reports of 10 gets $(8+2)/(10+10)=0.5$, and one with a single right report gets $(1+2)/(1+10)=0.27$. A hundred reports from accounts that were opened on the same day count like one.

### Before, right after, or when it spreads?

**Timing and reach.** Content can be checked before it appears. This is necessary for the worst kinds and for things that cannot be taken back, such as a direct message or a live broadcast. It delays everything, so it must be fast. It can be checked in the minutes after. Or it can be checked again when many people begin to see it.

The harm grows with the views. Suppose that a post gets 1,000 views per hour. If it is removed after 6 hours, it had 6,000 views. If it is removed after 10 minutes, it had 170. So the *speed* is part of the quality, and a model with a slightly lower recall that acts at once may prevent more than a better one in the evening.

The order in the queue of the reviewers follows from this: probability times severity times expected future views. A post with a probability of 0.3, severity 5 and 100,000 expected views has the value 150,000. One with probability 0.9, the same severity and 50 views has 225. Alone, this rule would never look at the small things. A threat that only one person sees has one view. So severity needs a minimum guarantee: some kinds are always examined, whatever their reach is.

### Measuring what people really see

**Measurement.** How bad is it on our platform? A tempting answer is the number of removals. But removals rise when there is more bad content, *and* they rise when we search better. A rising number may mean both, so it answers no question.

The standard is the **prevalence**: of all views of content, which share showed something that violates the policy? One draws a random sample of *views*, and people judge them. Views and not posts, because a post that nobody sees harms nobody, and one that a million people see harms a million. Meta defines its published prevalence in this way, and for some kinds of violations it samples more often where a violation is more likely. According to the same description, private messages are not included. So a prevalence always needs a sentence on what was *not* measured.

Suppose that 0.275 percent of the views are violating, and that we judge 2,000 randomly chosen views. We expect 5.5 violating ones. The standard error of the share is $\sqrt{0.00275\cdot0.99725/2000}=0.00117$. That is 43 percent of the value itself. An improvement by a fifth would be invisible. So how can one do better with the same number of judgements?

### Designing the prevalence sample: Neyman allocation

We know something about each view before a person looks at it: the score of the classifier. So divide the views into layers by their score. Statisticians call them **strata**. Layer $h$ contains the share $W_h$ of all views, and we judge $n_h$ randomly chosen views from it. Let $\hat p_h$ be the share of violations among them. Then

```math
\hat\pi=\sum_hW_h\hat p_h
```

is the estimate for the whole. It is correct on average for *any* choice of the numbers $n_h$, because each layer is weighted with its true size. If we look more often at the layer with high scores, this does not make the platform look worse. The choice of the $n_h$ decides only how much the estimate scatters.

How much is that? In layer $h$, let $p_h$ be the true share and $S_h=\sqrt{p_h(1-p_h)}$ the standard deviation of a single judgement. The average of $n_h$ judgements has the variance $S_h^2/n_h$. Multiplied by $W_h$, the variance gets the factor $W_h^2$, and the layers are independent:

```math
\mathrm{Var}(\hat\pi)=\sum_h\frac{W_h^2S_h^2}{n_h} .
```

We want this to be small with $\sum_hn_h=n$. Think of moving one judgement from one layer to another. Adding a judgement to layer $h$ reduces the variance by about $W_h^2S_h^2/n_h^2$ (the derivative of $1/n_h$ is $-1/n_h^2$). As long as this gain differs between two layers, moving a judgement helps. So at the best point it is the same number $\lambda$ for all layers: $W_h^2S_h^2/n_h^2=\lambda$. Take the root, and $n_h$ is proportional to $W_hS_h$:

```math
n_h=n\thinspace\frac{W_hS_h}{\sum_kW_kS_k} .
```

This is the **Neyman allocation**. In words, look often where there is much content *and* where the answer is uncertain. Put it into the variance. Each term becomes $W_hS_h\sum_kW_kS_k/n$, and the sum gives the square:

```math
\mathrm{Var}_{\text{Neyman}}(\hat\pi)=\frac{\big(\sum_hW_hS_h\big)^2}{n},\qquad\text{against}\qquad\frac{\sum_hW_hS_h^2}{n}\ \text{(proportional)}\quad\text{and}\quad\frac{\pi(1-\pi)}{n}\ \text{(simple random)}.
```

“Proportional” means that each layer gets judgements according to its size, $n_h=nW_h$. The three are always in this order. The first is not larger than the second because the square of an average is never larger than the average of the squares (a case of the Cauchy–Schwarz inequality). The second is not larger than the third because the total spread $\pi(1-\pi)$ consists of the spread within the layers and the spread between their averages, and proportional sampling removes the second part.

**A small example.** Two layers: 99 percent of the views with $p=0.001$, and 1 percent with $p=0.3$. Then $S_1=0.0316$ and $S_2=0.458$. The products are $W_1S_1=0.0313$ and $W_2S_2=0.0046$, with the sum 0.0359. So 87 percent of the judgements go to the large layer and 13 percent to the small one, which contains only 1 percent of the views. The variance is $0.0359^2/n=0.00129/n$. For the simple sample, the prevalence is $0.99\cdot0.001+0.01\cdot0.3=0.00399$ and the variance $0.00397/n$, three times as much. So 1,000 judgements in layers are as good as 3,100 without.

The next program does the same for four layers, with the shares 0.9, 0.09, 0.009 and 0.001 and the violation rates 0.0005, 0.01, 0.1 and 0.5.

```python
import numpy as np
# Neyman allocation for the strata of Exercise 81.3: variance per review under three designs.
na_W = np.array([0.9, 0.09, 0.009, 0.001]); na_p = np.array([0.0005, 0.01, 0.1, 0.5])
na_S = np.sqrt(na_p * (1 - na_p)); na_pi = na_W @ na_p
print(f"prevalence {na_pi:.5f}; variance x n: simple random {na_pi * (1 - na_pi):.5f}, "
      f"proportional {na_W @ na_S**2:.5f}, Neyman {(na_W @ na_S)**2:.5f}; "
      f"Neyman shares of reviews {np.round(na_W * na_S / (na_W @ na_S), 3)}")
```

| Design | Variance times number of judgements | Judgements needed, compared with the best |
|---|---|---|
| simple random | 0.00274 | 2.6 |
| proportional | 0.00240 | 2.3 |
| Neyman | 0.00104 | 1 |

The four layers get 62, 28, 8 and 1.5 percent of the judgements. The top layer has 0.1 percent of the views and gets fifteen times its share. But the largest part still goes to the lowest layer. Its rate is tiny, but it is so large that its uncertainty matters.

One thing is missing. The best design needs the $p_h$, which we want to measure in the first place. So one uses the values of last month or of a small test. If these are wrong, the design is not the best one, and the estimate scatters more. It does *not* become wrong on average, because the weights $W_h$ are known. Two cautions apply. Give each layer a minimum number of judgements, also if its rate was zero last month. And fix the layers by the score *before* anybody judges. If one draws the borders after seeing the answers, the estimate is biased.

### When the people make mistakes

The formulas assume that the judgement of a person is true. Suppose that people recognize 90 percent of the violations and wrongly call 0.5 percent of the harmless views a violation. That is careful work. The measured share is then

```math
0.9\cdot0.00275+0.005\cdot0.99725=0.0075 .
```

It is almost three times the truth! The harmless views are so many that even 0.5 percent of them exceed all real violations. One can calculate backwards. If $a$ is the share of violations that people recognize and $b$ the share of harmless views that they judge correctly, the measured share is $m=a\pi+(1-b)(1-\pi)$. Solving for $\pi$ gives the correction of Rogan and Gladen:

```math
\pi=\frac{m-(1-b)}{a+b-1} .
```

Here it is $(0.0075-0.005)/0.895=0.0028$, which is right up to rounding. The program repeats an audit of 3,000 judgements 20,000 times. It also estimates the **recall** of the whole system, the share of violating views on which it had acted, by adding up the layers in the same way.

```python
import numpy as np
# How much is violating, how much did we act on, and what if people err?
pr_rng = np.random.default_rng(8116)
share = np.array([0.90, 0.09, 0.009, 0.001])
rate = np.array([0.0005, 0.01, 0.1, 0.5])
# Share of the violating views in each layer on which the system has already acted.
acted = np.array([0.0, 0.2, 0.6, 0.95])
reviews = np.array([1500, 900, 400, 200])
sees, spares = 0.90, 0.995

def one_audit():
    bad = pr_rng.binomial(reviews, rate)
    caught = pr_rng.binomial(bad, acted)
    # What people report: they miss some violations and invent a few.
    said = pr_rng.binomial(bad, sees) + pr_rng.binomial(reviews - bad, 1 - spares)
    prevalence = share @ (bad / reviews)
    recall = share @ (caught / reviews) / prevalence
    reported = share @ (said / reviews)
    repaired = (reported - (1 - spares)) / (sees + spares - 1)
    return prevalence, recall, reported, repaired

runs = np.array([one_audit() for _ in range(20_000)])
truth = share @ rate, share @ (rate * acted) / (share @ rate)
print(f"truth: prevalence {truth[0]:.3%}, recall {truth[1]:.1%}")
names = ["prevalence", "recall", "with human errors", "errors corrected"]
for name, column in zip(names, runs.T):
    print(f"{name:18s} mean {column.mean():8.3%}  spread {column.std():.3%}")
```

| Quantity | Truth | Mean of the audits | Spread (standard deviation) |
|---|---|---|---|
| prevalence, people never err | 0.275 % | 0.275 % | 0.061 % |
| recall, people never err | 43.5 % | 45.1 % | 9.8 % |
| prevalence, people err | 0.275 % | 0.748 % | 0.175 % |
| the same, corrected | 0.275 % | 0.277 % | 0.196 % |

The correction repairs the average, but the spread is now three times that of the first row. So calculating backwards is a poor replacement for good judgements. That is why samples for the prevalence are often judged twice, with a third person who decides if the two disagree. A harmless view is then marked only if at least two of the three err. If they err independently, this happens in about $3\cdot0.005^2=0.000075$ of the cases, or 0.0075 percent instead of 0.5, and the problem is almost gone. (If they err for the same reason, it is not.)

### Languages, evasion, and the people who look

**Constraints.** Hundreds of languages are spoken on a large platform, and for many of them there are hardly any labelled examples. A model may be excellent on average and useless in Amharic. So measure each language alone, and say where the numbers are too small for a statement.

People who want to spread forbidden content change its form. They write words differently, put text into pictures, or use code words that change every few weeks. The answer is known from the payments: normalize the text before it is judged, read text in pictures, train with such variants, and collect new expressions quickly from reports and reviewers. A code word is often an ordinary word, so a list of forbidden words hits many innocent people. The context decides.

**Reviewer wellbeing.** Somebody has to look at the worst material. This makes people ill. So such pictures are shown small, grey and blurred at first, the time per day is limited, people can change the task and get professional help. The clearest cases are decided by hashes and models. This limits also how many labels one can demand, and it is a reason to train with as few of them as possible.

### Appeals and the law

A user whose post was removed must learn which rule was broken and be able to object. For the platform, successful objections are labels about false positives, with the bias that we have calculated above: many who were wronged never complain.

In several places, these are not only good manners. The Digital Services Act of the European Union (Regulation 2022/2065) demands of services that store content an easy way to report illegal content (Article 16) and a clear statement of reasons to the person affected, also when a post is only shown less, including whether automatic means were used (Article 17; mass advertising that deceives is excepted). Online platforms must offer a free complaint system for at least six months after the decision, and the decisions about complaints may not be made by automatic means alone (Article 20; micro and small companies are excepted from this part). In the United States, the Take It Down Act demands a process for intimate pictures that were published without consent. The Federal Trade Commission has enforced it since 19 May 2026, and a valid request must be fulfilled within 48 hours, including known identical copies. For payments in Europe, the technical rules on strong customer authentication (Regulation 2018/389, Article 18 and annex) let a payment company skip the confirmation for payments of low risk only if its own fraud rate stays below fixed limits: for remote card payments, 0.13 percent up to 100 euros, 0.06 up to 250 and 0.01 up to 500.

For the design, this means: the reason for each decision, the rule, the use of automatic means and the times must be *stored fields* and not something that one reconstructs later. And the last example shows that a fraud rate can be a legal quantity with a prescribed definition (there, the value of the fraudulent payments divided by the value of all). This is a description for engineers and no legal advice.

### Research state, 2023–2026

**Language models as policy classifiers.** Llama Guard (Inan et al., 2023) is a language model that was trained to judge both the question to an assistant and its answer by a list of categories. The list stands in the input and can be changed. The models gpt-oss-safeguard (OpenAI, 2025) read a complete policy and think before they answer, so one can read how they came to the result. On the training side, Firooz and colleagues (2025) study reinforcement learning, where the model is rewarded for a right judgement. They report that the quality rises smoothly with more data and then flattens, that tasks which require complex reasoning about the policy profit substantially, and that far fewer labelled examples are needed than with ordinary training (up to a factor of 100). Ou and colleagues (2026) replace the question “violation or not” by an order of severity for videos. All of these statements come from the abstracts or announcements of the authors themselves. For your own system, the measurements of this chapter still decide: prevalence, precision of the actions, overturned decisions, each per language and under deliberate changes of the text.

**Large pretrained models for payments.** As with text, one can train a large network on billions of payments without labels and use its internal vectors for many tasks. Stripe reports such a model in addition to its smaller ones for card testing (2024), and Raman and colleagues (2026) describe one that was trained on up to 400 billion tokens of payment data and is in production. How much is gained? Relvas and di Giovanni Bernardo (2026) compare 27 methods on data from finance, with a careful table of counts plus boosted trees as the opponent. The vectors of a pretrained network, used as they are, rarely improve this opponent. The combination of trees with a fine-tuned sequence network does so in 19 of 21 cases (18 after a correction for many comparisons), with a median gain of 1.8 points of AUC, and the gain shrinks when there are many labels. So the good old table is a serious opponent, and the best result comes from both together. They also find a benchmark on which graph networks had been tested with a network that already contained *later* payments, which brings us back to the section on leakage.

**Simulated opponents.** Vinson and colleagues (2026) let programs that are built on language models play against each other in an artificial world with stolen accounts, some as attackers and some as defenders. The attacker found a gap in the controls that had not been described to it. The authors propose this as a stress test for controls, within the limits of an artificial environment. For a design interview, it is a modern form of the advice from above: test against a reaction and not only against history.

**Networks and histories.** **Graph and sequence models over entity histories** are widely used against rings and stolen accounts. Their weak points were described above: rings on both sides of the split, labels of neighbours that arrived only after the decision, and the fact that some lines cost nothing to create. A line through a shared bank account is worth more than one through a shared network.

## Worked design: a real-time payment fraud platform

**The task.** “Design a system that decides for every payment of a large marketplace: approve, challenge, review or decline.” There are up to 5,000 payments per second. 0.2 percent are fraud, and more than this in value. The decision has 50 milliseconds in 99 of 100 cases, the labels need 90 days, and there are 2,000 hours of review per day.

*Framing.* I minimize the sum of fraud losses, wrong declines, trouble by challenges and review time. The actions come from expected costs with limits that depend on the amount.

*Scale.* At the peak, 5,000 payments per second with five counters each (card, account, device, address, email) are 25,000 increases per second. That is no problem for a database that is divided by key. The difficulty is a single key under attack. How many reviews are possible? If one case takes 3 minutes, 2,000 hours are 40,000 cases per day. If the average rate is 1,000 payments per second, there are 86 million payments and about 173,000 frauds per day. So even perfect reviewers could see fewer than a quarter of the frauds. The automatic part must do the main work, and the queue must be chosen by value.

*Architecture.* A request arrives at the risk service. First the fixed rules act: legal prohibitions, stolen cards, active kill switches. Then the service increases and reads the counters in one step, in a database with one owner per key. It fetches the long-term values of the account, the reputation of the device, and the prepared values from the network. Boosted trees with one output per kind of fraud give the scores, and one of their inputs is the vector of a sequence model that was calculated after the last event of the account. The scores are calibrated, the costs are calculated, and the cheapest action is taken. A small random part of the would-be declines with small amounts is approved and marked with its probability. Everything is recorded.

*Learning.* Every week the main model is trained on mature payments, with more weight on recent ones and with the approved exploration payments weighted by one over their probability. Early signals (alerts, calls, results of reviews) are additional tasks. Tests are divided by time and by connected groups, and each kind of attack is once left out completely. The values from the network are calculated anew every hour, and rules are examined every month.

*Monitoring.* The distribution of the scores, the share of each action per region and shop, sudden hits of a rule, the age of the counters, the composition and waiting time of the queue, early signals, and, for mature days, calibration and cost.

*Failure modes.* No answer from the model: rules with limits on the amount. No counters: the model that was trained without them, and stricter limits. A new attack: first a rule, then investigation, labels, training, and then the end of the rule.

*What I would build first.* Rules, counters and a logistic regression with recorded decisions. Then the trees, then the exploration, then the network. The record of decisions comes before all models, because without it there will be no training data in three months.

## Worked design: harmful-content detection for a social platform

**The task.** “Reduce the violating content that users see. The most severe kinds need a fast path, automatic removals must be right, and users must be treated fairly.”

*Framing.* The goal is the prevalence in views, per kind of violation, with a floor for the precision of automatic removals and an upper limit for the time until action. The policy with its degrees of severity is given by people.

*Architecture.* At the upload, the picture is compared with the lists of known content. A fast model for text and pictures looks for the most severe kinds, and sure cases are held back before anybody sees them. A model for spam and the risk of the account runs beside it. After the publication, one classifier for each kind judges text, picture, some frames of a video and the written-out sound. Doubtful content is shown to fewer people until it has been judged. If a post gains many views, it is judged again, now by the expensive model that reads the policy. The queue of the reviewers is ordered by probability, severity and expected views, with a guarantee for the severe kinds and a random part for the measurement. Every decision produces a message with the reason and a way to object.

*Measurement.* The prevalence per kind from a layered sample of views, judged twice. The precision of removals from a random sample of removals. The share of successful appeals. The time from the upload to the action, or better the number of views before the action. All of this by language and region.

*Learning.* The classifiers are trained on judged content, on successful appeals (as honest examples that look bad), and on variants with changed spelling. They are tested on new weeks and on examples that a team has written on purpose to deceive them.

*A follow-up: “A new code word spreads over the weekend.”* *(Reported in similar form: Snapchat, PracHub, 2025, and Roblox, PracHub, 2026, in our wording.)* On Friday evening I would collect the reports and the contexts in which the word appears. A rule that sends posts with the word *and* a second sign to review comes first, not one that deletes, because the word also has an innocent meaning. The model that reads the policy gets a sentence about the new use and is tested on 200 judged examples from both meanings. On Monday the labels are used for the fast model, and the rule gets an end date. Meanwhile the prevalence sample says whether we missed other variants.

*A second one: “If the model is down, does the chat stay open?”* *(Reported: Roblox, PracHub, 2026, in our wording.)* It depends on the severity and on who is talking. The comparison with known content and the list of rules run on other machines and continue. For adults who know each other, messages pass and are checked later. For children or first contacts with strangers, messages wait or are limited to simple forms until the check is back. I would decide this before the failure, write it down, and test it.

## A complete design interview: payment risk with delayed labels

The following conversation is invented and lasts 55 minutes. Its numbers are assumptions for the calculation and not facts about a real company. Read the question, stop before each answer, and draw your own solution first. The interviewer changes the conditions several times, because a design that works only when nothing goes wrong is not finished.

### Minutes 0–7: define the action and its consequences

**Interviewer.** We have 12 million payment attempts per day. Design a system with machine learning that reduces fraud. The answer must come within 60 milliseconds in 99 percent of the cases, and chargebacks arrive late.

**Candidate.** First I would like to know what the system may do. Can it allow, decline, ask for a confirmation, or send a payment to a person? Can the payment wait for this person? What counts as a loss, and what does it cost to refuse an honest customer? I also separate two things: the prediction of fraud and the decision that follows. “Was charged back at some time” is a useful label only if we say within how many days, and if it is the thing that the decision wants to prevent.

I assume the following. The answer must be immediate, so nobody can look at the payment before it. The system may allow, decline or ask for a confirmation. Reviews happen afterwards and influence what follows, for example whether the goods are sent. The goal is the expected net loss *per attempt*: fraud, trouble for honest customers, and the cost of the confirmations. In addition, I watch limits that must not be broken: response time, availability, the share of approved payments, and the wrong declines in single groups. An AUC alone says nothing about the policy or the money.

For the simplest case with two actions, let $p$ be the probability of fraud, $L$ the loss if we allow a fraud, and $C$ the cost of declining an honest attempt. Allowing costs $pL$ on average, and declining $(1-p)C$. So decline if $p>C/(L+C)$. With $L=100$ and $C=5$, the limit is $5/105=0.048$. From $L$ we must subtract what we get back later, and $C$ must contain what an annoyed customer costs later. And if the amounts differ, a probability that is right on average per *payment* may be wrong per *euro*. Then I use a loss that depends on the amount.

**Interviewer.** Why not multiply the amount by the probability and block the largest values?

**Candidate.** This orders by the expected loss of *allowing*. It forgets what blocking costs. A payment of 5,000 dollars with a probability of 1 percent has an expected loss of 50. A payment of 60 with 80 percent has 48. By this rule we would rather block the first, although it is honest in 99 of 100 cases and perhaps belongs to our best customer. The decision must compare the costs of the *actions*. If a confirmation is possible, or if a blocked fraud still costs a fee, these terms go into the table, and the limits follow from it.

### Minutes 7–15: size the synchronous path

**Candidate.** On average there are $12\cdot10^6/86{,}400\approx139$ attempts per second. I assume a peak of eight times this, 1,111, and plan for 1,200. Suppose that one process of the scoring service can handle 100 requests per second, measured with real features. Then 12 processes would be busy all the time, and queues would grow at every small wave. I plan for a load of 60 percent: $1200/(100\cdot0.6)=20$ processes. If a whole region may fail, the others need this capacity as well, or we say in advance which simpler service we offer in that case.

I divide the time: 5 milliseconds to check the request, 15 for the features, 10 for the model, 5 for the policy, and 10 for network and packing. These are 45, so 15 remain in reserve. This is a plan and no proof. If each of the five steps takes longer than planned in at most 0.2 percent of the cases, then at least one of them does so in at most $5\cdot0.2=1$ percent, because the probability that one of several things happens is at most the sum. This is called the **union bound**. But queues and forgotten steps are not contained in it, so only a measurement of the whole path counts.

The urgent path must not ask a dozen other services one after the other. It gets a small set of prepared values from a nearby database, asks independent things at the same time, and all of them share one deadline. What cannot be finished in time is not started. A walk through the network of accounts or a large model on another machine happens before or after, not here. And one danger is silent. If the history of a customer cannot be read and the program puts 0 in its place, the oldest customer looks like a new one. So the value is marked as *missing*, and the model that is used then was trained with such gaps.

**Interviewer.** The feature store does not answer. Do you let payments pass or not?

**Candidate.** Neither for all. For small amounts, a simple model that uses only the request itself may be enough, if we have tested it. For large ones, I ask for a confirmation or decline. The fixed rules must run in any case. Each such decision gets the note “made without features”, and I evaluate these cases separately. Otherwise the curve of the model quality falls, and we search for a mistake in the model that is really a mistake in a database. The simple path must also be able to carry the *whole* traffic, since all requests may arrive there at the same moment.

### Minutes 15–25: reconstruct the information available at decision time

**Candidate.** Each attempt gets a number that never changes. Under it we store the time of the event and the time when we processed it, amount and currency, the identifiers that we may use, the features or enough to calculate them again, what was missing, the versions of model and policy, the score and the action. The results come later as separate events: confirmation passed or failed, refund, chargeback, decision of a reviewer. If the same request is sent twice because the network failed, it must be recognized as one. For this, the sender adds a key to each operation. Two real attempts with the same card are two attempts, and their number is important.

For the training I put together what was known *at the moment of the decision*. A chargeback that arrives today concerns a payment of last month. It may be the label of that payment. But it may not appear in the features of another payment of last month, although the date on it is old. The description of each training set contains the day of the extraction, the age of the labels, the calculations, which deleted customers are missing, and which row is in which part. The test lies later than the training. In addition, I test with cards and accounts that never appeared before. For the network, only lines that existed before the decision may be used, and not the ring as the police described it in the end.

Let the target be “confirmed as fraud within 60 days”, and let our own processing take up to 2 days. Then a payment has a finished label after 62 days. A younger payment without a complaint is *not* a negative example. It is unknown. There are methods that use such rows, with a model for the delay or for reported and unreported fraud. Each of them rests on an assumption about how reports arise. The name of a method does not replace the missing truth. So whatever I use for the training, I test on complete, old, representative payments.

**Interviewer.** We see chargebacks only for payments that we allowed. Can you learn from them when to decline?

**Candidate.** Only in part. The labels were chosen by the old policy. For a declined attempt, we do not see what would have happened. If the new policy is *stricter* than the old one, I can test it on old data, because for everything it declines additionally the result is known. If it is more generous somewhere, I cannot. Then I need a controlled exploration within a limited region, with a stored probability for each decision. The results of confirmations and reviews help, but they are labels of another kind, with their own delay and errors. And for the rest, I calculate how much the result changes under different assumptions about the declined ones.

### Minutes 25–35: models, calibration and a scarce review budget

**Candidate.** I begin with boosted trees over the payment, the account, the shop and the counts, with calibrated output, and compare them with the existing rules. A network or sequence model joins only if it brings a measured gain under a clean split and fits into the time. And I check the calibration near the limits. A model can order better on average and still decide worse, if its probabilities are wrong exactly around 5 percent, where the decision falls.

If I keep only a part of the honest payments for training, the odds change. With $s_1$ for the kept share of the frauds and $s_0$ for that of the honest ones,

```math
\frac{p_{\mathrm{sample}}(x)}{1-p_{\mathrm{sample}}(x)}
=\frac{s_1}{s_0}\frac{p_{\mathrm{population}}(x)}{1-p_{\mathrm{population}}(x)}.
```

So the true odds are the odds of the sample times $s_0/s_1$. This holds if rows are dropped only by their class. If I keep difficult examples more often, each row needs its own weight. And a training set with as many frauds as honest payments does not mean that half of the real payments are fraud.

Now the reviewers. We have 30 people, and each finishes six cases per hour on average, so 180 per hour. At a planned load of 70 percent, I admit 126. This is an average, and no promise about waiting times. The queue needs deadlines, a rule by which old cases move forward, a way to give a case to somebody else if a reviewer leaves, and a rule for cases that have become pointless. The answer to the payment never waits for this queue.

Which cases? Those where the review changes the most. If the system declines anyway and the reviewer cannot change it, the review brings nothing. I reserve a part for cases about which the model is unsure and a random part for the measurement, and store the probability of the choice. If we looked only at the highest scores, we would never discover the frauds with low ones.

### Minutes 35–45: deployment, feedback and attacks

**Candidate.** What I release is not only a model but a package: model, definition of the features, lists of categories, calibration, limits and rules. First it runs along without deciding. Then I see whether features, scores and times are right. But this does not show what more declines would do to our customers, because nothing was really declined. For this, I need a small part of the traffic and then a controlled experiment, with limits that were fixed before and with enough time for the labels. The share of confirmations, the alarms and the approvals are early hints and do not replace the final loss.

Attackers react. They can spread their attempts over many identities, so that no single counter becomes conspicuous. Then I need counts at other levels, for the device, the network range and the shop. But several honest people may share these as well: families, offices, whole mobile networks. So I watch the wrong declines in such groups. The public message does not give the exact limits. Inside the company, an authorized reviewer must be able to see why a payment was declined. These are two different audiences.

And I watch the training data themselves. After each new policy, they contain a different selection of payments. I keep a constant random sample, follow the shares of allowed, declined and confirmed attempts, and distinguish between “less fraud” and “less seen”. A model that is always trained with the most convenient labels can look better and better *because* it no longer sees the difficult cases.

### Minutes 45–55: incident diagnosis and an explicit rollback

**Interviewer.** A new model has reduced the measured fraud rate by 20 percent. But the revenue falls and complaints increase. What do you do first?

**Candidate.** I look at the denominators. A lower share of fraud among the *approved* payments can simply mean that many honest ones were declined. So I compare per attempt and not per approval. Then I look at which decisions have changed, for whom, and how the scores near the limits are distributed. I compare the versions of model, features, conversion of currencies and calibration. Before I train anything, I take ten concrete payments and calculate them again by hand. Often the reason is simple: an amount in cents instead of euros, or a feature that is missing in the live service, and not a new behaviour of fraudsters.

If I go back, I go back with the whole package. The old model needs the old features, and these must still be calculated. If somebody has deleted them, changing the model back is no way back. If a region fails, I use the tested simple path and take care that the additional load does not pull down the next region. And two regions that both depend on the same service for logins are not independent, whatever the drawing says.

At the end I summarize. There is an urgent path that decides, a record that is never changed, a place where late labels are joined, training and tests, a controlled release, a separate review, and a random check of everything. I have said what is measured, what is assumed, and what still works when a part fails. On the board there should be a drawing, a table with loads and times, the formula for the costs, and one payment that we have followed from the click to the chargeback.

### Numerical checks for the interview

The program repeats the calculations of the conversation. Look at the check of the odds in the middle: a balanced training set and a score of 0.5 correspond to a true probability of 1 to 101.

```python
import math

p81_average = 12_000_000/86400
assert math.isclose(p81_average, 138.88888888888889)
assert math.ceil(1200/(100*.6)) == 20
p81_threshold = 5/(100+5)
assert math.isclose(p81_threshold, 1/21)
# A balanced case-control sample is not a balanced deployment population.
p81_sample_probability = .5
p81_s0, p81_s1 = .01, 1.0
p81_population_odds = p81_sample_probability/(1-p81_sample_probability)*p81_s0/p81_s1
p81_population_probability = p81_population_odds/(1+p81_population_odds)
assert math.isclose(p81_population_probability, 1/101)
assert math.isclose(30*6*.7, 126)
# Compare the actual two-action costs on both sides of the threshold.
for p81_p in [.01, .1]:
    p81_allow = p81_p*100
    p81_decline = (1-p81_p)*5
    assert (p81_decline < p81_allow) == (p81_p > p81_threshold)
print('Fraud decision threshold, selected-class odds, capacity and review arithmetic: pass')
```

**Exercise 81.P1 (bad success metric).** Fraud losses per approved payment fall while the number of approved payments falls sharply. Is that sufficient evidence of product improvement?

*Solution.* No. The new policy has changed the denominator. A service that approves only its ten best customers has almost no fraud per approved payment, and no business. Compare everything per *attempt*: the fraud losses of mature payments, the approved and the challenged share, and the cost for honest customers. And say which comparison was made, before and after, or two random groups at the same time.

**Exercise 81.P2 (review labels).** A reviewer labels only high-score cases. Can accuracy on reviewed cases estimate population accuracy directly?

*Solution.* No. The cases were chosen by the model. Among them there is not a single fraud with a low score, so exactly the mistakes that we want to know are missing. One needs a random sample of all cases, or a choice with known probabilities that is corrected by weights, in which every kind of case has a chance to be chosen. In addition, the reviewers themselves must be checked. Their label is an observation with errors.

**Exercise 81.P3 (fractional capacity).** Review arrivals average 170/hour and 30 reviewers resolve six/hour each. Why can the queue still be operationally unacceptable?

*Solution.* They can handle 180, so the load is 94.4 percent, and the queue does not grow forever. But by the formula of Erlang, two of three cases must wait, and one in twenty waits longer than a quarter of an hour. With breaks, sick people and waves of cases it is worse. An average that is stable says nothing about a deadline. One needs a reserve, a limit for admission, and a measurement of the waiting times.

## Implementation laboratory

The laboratory consists of four small experiments. The first compares two orders of the review queue. The second asks how much the network adds to the features of a single account. The third measures a prevalence with layers, once with perfect knowledge and once with the values of an old sample. The fourth lets a trained model and an isolation forest meet a new attack.

**Experiment 1: the queue.** There are 200,000 payments with calibrated probabilities, and 2,000 can be reviewed. Compare the number of frauds and the sum of money in the two lines.

```python
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(13)

# 1. Review queue: order by probability vs by expected loss averted (p * amount), capacity 2,000.
n = 200_000
amount = rng.lognormal(3.5, 1.2, n)
p = np.clip(rng.beta(0.3, 40, n) * (1 + 0.3 * (amount > 300)), 0, 1)       # model's calibrated fraud probability
fraud = rng.random(n) < p
capacity = 2_000
for name, key in [("by probability", p), ("by expected loss", p * amount)]:
    queue = np.argsort(-key)[:capacity]
    caught = (fraud[queue] * amount[queue]).sum()
    print(f"{name:17s}: fraud cases caught {fraud[queue].sum():4d}, fraud dollars caught {caught:10.0f}")
```

| Order | Frauds caught | Money caught |
|---|---|---|
| by probability | 174 | 10,918 |
| by expected loss, $p$ times amount | 84 | 31,338 |

Ordering by expected loss finds half as many frauds and almost three times as much money. So “precision at capacity” alone would choose the wrong order.

**Experiment 2: rings.** 30,000 accounts use devices. Hidden among them are 150 rings of 8 accounts that share two devices. The accounts of the rings are newer than average, but many honest accounts are new as well. The model is trained once with age and spending alone and once with two additional columns: how many accounts use the same device, and the share of known frauds among the other accounts on it.

```python
# 2. Fraud rings: accounts sharing devices; per-account features alone vs adding graph features.
n_acc = 30_000
device = rng.integers(0, 25_000, n_acc)                         # legitimate accounts mostly have own devices
ring = np.zeros(n_acc, bool)
for r in range(150):                                            # 150 rings of 8 accounts sharing 2 devices
    members = rng.choice(n_acc, 8, replace=False); ring[members] = True
    device[members] = 25_000 + 2 * r + rng.integers(0, 2, 8)
fraud = ring & (rng.random(n_acc) < 0.9) | (~ring & (rng.random(n_acc) < 0.002))
age = np.where(ring, rng.exponential(20, n_acc), rng.exponential(200, n_acc))   # ring accounts are newer, but so are many legit ones
spend = rng.lognormal(4, 1, n_acc)
own = np.column_stack([np.log1p(age), np.log(spend)])
shared = np.bincount(device)[device]                            # accounts on the same device
train_mask = rng.random(n_acc) < 0.5
# neighbour fraud rate from training labels only (no label leakage from test accounts)
dev_fraud = np.bincount(device[train_mask], weights=fraud[train_mask], minlength=device.max() + 1)
dev_count = np.bincount(device[train_mask], minlength=device.max() + 1)
neigh = (dev_fraud[device] - fraud * train_mask) / np.maximum(dev_count[device] - train_mask, 1)
graph = np.column_stack([own, shared, neigh])
for name, X in [("account features", own), ("+ graph features", graph)]:
    m = HistGradientBoostingClassifier().fit(X[train_mask], fraud[train_mask])
    print(f"{name:17s}: test AUC {roc_auc_score(fraud[~train_mask], m.predict_proba(X[~train_mask])[:, 1]):.3f}")
```

| Columns | AUC on the test accounts |
|---|---|
| age and spending | 0.870 |
| with the two columns from the network | 0.958 |

How careful is this test? The program uses only labels of training accounts for the neighbours, which is right. But the accounts were divided at random. So the test accounts may share a device with labelled training accounts of the same ring, and we assume that these labels were already known. The result shows that the network helps when a ring is *partly known*. It says nothing about completely new rings. For that, one must keep whole rings together, as in the experiment with the campaigns, and must build each column from what was known before each decision.

**Experiment 3: measuring a prevalence.** There are a million views, and 2,000 may be judged. The best allocation needs the spread within each layer. The program therefore calculates two versions. The first one uses the true values, which nobody has. It shows what would be possible at best. The second one uses 400 old judgements per layer, which come from an earlier period and are independent of the present ones.

```python
# 3. Fixed current review budget; operational allocation uses independent past labels.
n = 1_000_000
score = rng.beta(0.5, 20, n)
probability = np.clip(3 * score ** 2, 0, 1)
violating = rng.random(n) < probability
budget, reps = 2_000, 300
edges = np.quantile(score, [0, .9, .99, .999, 1.])
strata = np.searchsorted(edges[1:-1], score)
members = [np.flatnonzero(strata == h) for h in range(4)]
W = np.array([len(x) / n for x in members])

def review_allocation(sd):
    # At least two per stratum; largest remainders make the integer budget exact.
    raw = (budget - 8) * W * sd / (W @ sd)
    allocation = 2 + np.floor(raw).astype(int)
    remainder = budget - allocation.sum()
    allocation[np.argsort(-(raw - np.floor(raw)))[:remainder]] += 1
    assert allocation.sum() == budget
    assert all(2 <= allocation[h] <= len(members[h]) for h in range(4))
    return allocation

oracle_sd = np.array([violating[ix].std(ddof=1) for ix in members])
oracle_allocation = review_allocation(oracle_sd)
# Separate historical pilot: 400 old outcomes per stratum, generated independently
# of every current violating flag. Stationarity across these periods is assumed.
pilot_per_stratum = 400
pilot_rates = []
for h in range(4):
    historic_ix = rng.choice(members[h], pilot_per_stratum, replace=False)
    historic_labels = rng.random(pilot_per_stratum) < probability[historic_ix]
    pilot_rates.append((historic_labels.sum() + .5) / (pilot_per_stratum + 1))
pilot_rates = np.array(pilot_rates)
operational_allocation = review_allocation(np.sqrt(pilot_rates * (1-pilot_rates)))

srs, oracle_estimates, operational_estimates = [], [], []
for _ in range(reps):
    srs.append(violating[rng.choice(n, budget, replace=False)].mean())
    for allocation, output in [(oracle_allocation, oracle_estimates),
                               (operational_allocation, operational_estimates)]:
        output.append(sum(W[h] * violating[rng.choice(members[h], allocation[h],
                                                    replace=False)].mean()
                          for h in range(4)))

# Exact finite-population variances are evaluation quantities, not allocation inputs.
srs_variance = (1-budget/n) * violating.var(ddof=1) / budget
def design_variance(allocation):
    return sum(W[h]**2 * (1-allocation[h]/len(members[h])) *
               oracle_sd[h]**2 / allocation[h] for h in range(4))

def mc_ratio_interval(values, baseline):
    # Uncertainty of this finite Monte Carlo variance-ratio measurement only.
    samples = rng.integers(0, reps, size=(500, reps))
    ratios = np.var(np.asarray(values)[samples], axis=1, ddof=1) / np.var(
        np.asarray(baseline)[samples], axis=1, ddof=1)
    return np.quantile(ratios, [.025, .975])

print(f"true prevalence {violating.mean():.4%}; historical labels {4*pilot_per_stratum}; "
      f"current labels per replicate {budget}")
for label, allocation, estimates in [
    ('oracle (evaluation ceiling)', oracle_allocation, oracle_estimates),
    ('independent historical pilot', operational_allocation, operational_estimates)]:
    print(label, allocation.tolist(), 'exact variance ratio',
          design_variance(allocation)/srs_variance, 'MC ratio',
          np.var(estimates, ddof=1)/np.var(srs, ddof=1),
          'MC bootstrap interval', mc_ratio_interval(estimates, srs))

```

| Design | Judgements per layer | Variance compared with a simple sample |
|---|---|---|
| with perfect knowledge | 1324, 555, 103, 18 | 0.567 |
| with the old sample | 1323, 541, 116, 20 | 0.568 |

The old sample is nearly as good as perfect knowledge. In this example the violations are less concentrated than in the four layers above, so the gain is smaller: the variance falls by 43 percent, which corresponds to 1.8 times as many judgements. The program also estimates the ratio from 300 repetitions and gives an interval for it, about 0.37 to 0.58 for the second design. This is a reminder that a simulation has an uncertainty of its own, while the first value is calculated exactly.

Be honest about the costs. The 1,600 old judgements were also paid for. If one had to make them now, they would have to be subtracted from the 2,000. And if the world has changed since then, the allocation is no longer the best one, although the estimate stays right on average.

**Experiment 4: a new attack.** The trained model has seen an attack that changes columns 0 and 1. The new attack changes columns 4 and 5. The isolation forest was given only honest payments.

```python
# 4. Supervised vs anomaly detection on a known attack and a novel one.
def make(n, attack=None):
    X = rng.normal(size=(n, 6)); y = np.zeros(n, bool)
    k = n // 100
    if attack == "known":
        X[:k, 0] += 3; X[:k, 1] += 2; y[:k] = True
    if attack == "novel":
        X[:k, 4] -= 3; X[:k, 5] += 3; y[:k] = True
    return X, y
Xtr, ytr = make(50_000, "known")
sup = HistGradientBoostingClassifier().fit(Xtr, ytr)
iso = IsolationForest(random_state=0).fit(Xtr[~ytr])
for attack in ["known", "novel"]:
    X, y = make(20_000, attack)
    print(f"{attack:5s} attack: supervised AUC {roc_auc_score(y, sup.predict_proba(X)[:, 1]):.3f}, "
          f"isolation forest AUC {roc_auc_score(y, -iso.score_samples(X)):.3f}")
```

| Attack | Trained model, AUC | Isolation forest, AUC |
|---|---|---|
| known | 0.99 | 0.94 |
| new | about 0.5 | 0.96 |

On the new attack, the trained model is no better than a coin. It has learned that columns 4 and 5 are unimportant, because in its training they were. (Its value changes a little from run to run, in ours between 0.48 and 0.53, because the program does not fix all random choices of the training.) The isolation forest recognizes both. That is why it belongs into the system, although its alarms are often false: an AUC of 0.96 with one attack in 100 payments still means many honest customers among the highest scores.

## Interview questions with model answers

The questions marked as reported were found on a page that collects them from candidates. We give them in our own words. The answers are ours.

**“Why not use a 0.5 threshold on the fraud score?”** Because the two errors do not cost the same. If a missed fraud costs 200 dollars and a wrong decline 10, declining is cheaper as soon as $200p>10(1-p)$, so above $10/210=0.048$. The limit also changes with the amount. And all of this needs calibrated probabilities. With an uncalibrated score, even the right formula gives wrong decisions.

**“Can declined transactions be used as fraud positives?”** No. We do not know whether they were fraud, because they never happened. If I call them fraud, the new model learns what the old one declined, together with its mistakes, and its own test looks excellent. I let a small random share of them pass, limited in the amount, store the probability, and give these payments the weight one over this probability.

**“How do you catch fraud rings?”** With a network of accounts, devices, cards, addresses and network numbers. I calculate the number of accounts on the same device, the size of the connected group and the share of known frauds among the neighbours, each with what was known at that time. Things that thousands share, such as the network of a university, get almost no weight. Then risk can spread from known cases, and later perhaps a graph network. In the test, whole groups stay on one side.

**“How do you prioritize a review queue?”** By the money that a review saves per minute: the probability of fraud, times the chance that the reviewer recognizes it, times the loss that can still be prevented, minus the trouble for honest customers, divided by the time. Cases with a deadline come in time, and a random part of the capacity is reserved for measuring what we miss.

**“How do you measure how much harmful content users see?”** By the prevalence: the share of *views* that show a violation. I draw a random sample of views, more from the ranges with high scores, let people judge them, and weight the results by the true size of each range. The number of removals does not answer the question, because it also rises when we search better.

**“How do you make the system robust to attackers who probe it?”** I put weight on features that are expensive to fake, show the public only the kind of reason, make attempts expensive with limits, add a little randomness near the borders, and use several different checks. I can switch on a rule within minutes and train a new model within days. And I test each model against a simulated reaction, because old data overestimate the cheap features.

**“Design a payment fraud system for an online payment company.”** *(Reported: Stripe, PracHub, 2026, in our wording.)* I begin with the actions approve, block, challenge and review, and their costs in euros. Then the data: decisions recorded with all inputs, chargebacks after weeks, no labels for blocked payments, therefore a small exploration. Then the features: the customer's past, counts per card, device, address and shop with atomic updates, and values from the network prepared in advance. Boosted trees with calibrated output come first. In service I have 50 milliseconds, with a prepared simple path for failures. I test on later weeks with complete labels, by total cost, and compare in the shadow, on a small share, then in an experiment. Against new attacks there are rules, alarms on groups of payments and weekly training.

**“How does account takeover differ from card fraud, and which signals do you use?”** *(Reported: PayPal, PracHub, 2026, in our wording.)* In card fraud, a stranger brings a stolen card, often with a new account. In a takeover, the account is old and trusted, and the *person* has changed. So the age of the account is no comfort. I look at breaks in the behaviour: a new device, another region, a failed series of logins before the successful one, a reset of the password, then a new address or bank account. The order within minutes is the strongest sign. The answer is a confirmation through an old channel before the dangerous step, a short delay for payments to new receivers, and a quick way back for the owner.

**“What is the difference between first-party and third-party fraud, and why does it matter for the training?”** *(Reported: PayPal, PracHub, 2026, in our wording.)* In third-party fraud, a stranger uses somebody's card. In first-party fraud, the customer himself denies a purchase that he made. Both end as a chargeback. If they are mixed, the model gets contradictory lessons, because first-party cases look like normal customers on their own devices. I store the reason of the dispute, train separate outputs, and use different answers: a challenge against strangers, and proof of the delivery against false disputes.

**“Your first sentences, please: a system against payment fraud in real time.”** “I separate the probability of fraud from the decision, because a wrong decline and a missed fraud cost different amounts for each payment. So the service has at least three actions: approve, challenge and decline. I start with boosted trees over the payment, the history of the account, the shop, the device and fresh counts, because I have only some tens of milliseconds. Shared devices and cards reveal groups, so I add values from the network, but calculated in advance. The hard part is the data. Labels come weeks later, and declined payments have none at all. So I do not train new payments as honest or declined ones as fraud.” In less than a minute, this names the decision, the model, the time and the main trap. Then wait for the question of the interviewer.

**“Fraud patterns changed overnight. What do you do?”** I contain first and explain later. Which shops, devices or amounts have changed? Before I believe in an attack, I check the inputs, because a broken counter looks the same. If it is an attack, a temporary rule or additional challenges for exactly the affected part limit the loss. Meanwhile people examine a sample and find the common sign, and other cases with this sign are searched. Their labels go into the next training, which does not wait for the weekly date. At the end the rule is removed. The mistake to avoid is to begin with a new training: without labels of the new attack, it learns nothing.

**“Design a system that detects *new* kinds of abuse in an online world that changes all the time.”** For the known kinds I use a model with labels. For the unknown ones, I combine several weak signs: activities that are unusual compared with the learned normal behaviour, groups that act together, and sudden changes in counts over the whole population. Each gives only a hypothesis. I group the unusual cases, so that a person judges forty groups and not 10,000 single events. Confirmed groups get a rule at once and labels for the next model. I measure the time from the first case to the first action, and I test by hiding one known kind of abuse from the system.

**“How do you handle labels that arrive after weeks?”** Only payments that are old enough count as honest. Younger ones are unknown, and I either leave them out or use a model for the delay. For quick adaptation I use early signals such as calls, bank alerts and decisions of reviewers, as separate tasks. Every decision is stored with its versions, so that a chargeback after 80 days finds the exact inputs again.

**“What is the most important idea in this field?”** That the score is not the system. The score leads to a decision, the decision to an action, and the action decides which labels we will see:

```math
P(\mathrm{fraud}\mid x)\rightarrow\text{economic/security decision}\rightarrow\text{intervention}\rightarrow\text{biased future labels}.
```

Whoever has this circle in mind can answer most of the difficult questions: why declines are no labels, why an AUC can rise while the losses rise, and why one needs random samples.

**“Rules or a model?”** Both. A rule is quick, exact and readable, and I need it for legal duties and for an attack that began an hour ago. A model weighs a hundred weak signs and generalizes. Rules get an owner, an end date and a measurement of what they add beyond the model.

**“GBDT or a transformer?”** Boosted trees on counts and history first. If the *order* of events over a long history contains more, I add a sequence model that calculates a vector after each event, and this vector becomes a column of the trees. What decides is the saved money within the 50 milliseconds and not the fame of the architecture.

**“Can anomaly detection replace labels?”** No. Travelling, a wedding ring and a new telephone are unusual and honest, so most alarms are false. I use the score as a column, as an alarm for groups of payments, or to choose cases for review. For known fraud, labels are far more effective. For the same reason I do not decline everything that is unusual.

**“Precision or recall for a system that detects weapons in posts?”** *(Reported in similar form: Meta, PracHub, 2026, in our wording.)* It depends on the action. For automatic removal, I fix a high precision and accept a lower recall. For sending a post to review, I want a high recall, as far as the reviewers can handle it. So I need two limits on one calibrated score. The policy must first say what is forbidden: selling a weapon probably is, and a photo from a museum probably is not.

## Hard interview questions with worked answers

**Q1 (diagnosis). “A new fraud model raised fraud recall by 10% and doubled customer declines. Was it an improvement?”** I calculate both sides in euros. Take our marketplace. Fraud of 73,000 euros per day is attempted, and 10 more percentage points of recall save at most 7,300, less if they are small frauds. Suppose that 0.1 percent of the honest customers were declined before, 400 per day, and now it is 800. At 10 euros each, this costs 4,000 more. So it could still be a gain. If a wrong decline costs 25 euros, it is a loss of 2,700. The answer depends on a number that nobody has mentioned yet. Then I ask why the declines doubled. Often the new model gives systematically higher scores and the old limits were kept. Then I calibrate and calculate the limits again. I look at who is affected, for example new customers, whose loss is expensive. And I turn declines of the middle range into challenges, which often keeps most of the gain and removes most of the damage.

**Q2 (diagnosis). “Precision of declines improved but total fraud losses increased.”** This is no contradiction. The precision looks only at what was declined, and the losses come from what was approved. Perhaps the model declines much less. If it declines only 100 absolutely certain cases, its precision is 99 percent, and most of the fraud passes. Perhaps it catches many small frauds and misses a few large ones. Then the recall by number is fine and the recall by money is bad. Perhaps there is a new attack that it does not see. So I look at the dollar recall by range of amounts and by kind of fraud, the number of declines, and the total number of attempts, because the business may simply have grown.

**Q3 (race condition). “Attackers test stolen cards by firing 50 small transactions in parallel; your velocity feature ‘transactions per card per minute’ reads 0 for most of them. Fix it.”** All 50 read the counter before the first one has written it. So reading and increasing must become one step: the database increases the counter and returns the new value, before the features are calculated. Then the attempts see 1, 2, 3 and so on, in some order. All counts for one card must live in one place, because two copies in two regions would count separately. I count *attempts*, and not only successful payments, since the unsuccessful ones are the sign. And in front of everything stands a limit for attempts per card and per device, so that the burst does not reach the model at all. The test for it sends 50 requests in parallel and expects that exactly the allowed number passes.

**Q4 (moderation). “Removal counts for hate speech doubled this quarter. Is the platform getting worse?”** The number cannot say it. Removals equal the violations times the share that we find. If the share has doubled, the same platform gives twice as many removals. The policy may also have become stricter, or a campaign may have reported many posts. I look at the prevalence in views, measured by the same instructions in both quarters, with its interval. If it has fallen, users are better protected, although the removals have doubled. Then I check whether the removals were right, with a random sample of them and with the successful appeals. A doubled number with falling precision means that we remove too much.

**Q5 (precision collapse). “The precision of our fraud alerts fell from 60% to 25% in a week, with no model or threshold change. What happened?”** The precision depends on the model *and* on how much fraud there is. With a TPR of 0.9 and an FPR of 0.1 percent, it is 0.64 if 0.2 percent of the payments are fraud, and 0.31 if it is 0.05 percent. So the end of an attack or a large sale with many honest customers is enough. To check it, I calculate two rates separately. If the share of flagged payments among the honest ones is unchanged, the model works as before, and there is simply less to find. Then the probabilities are too high now, because the model still believes in the old share. They must be corrected, by multiplying the odds with the ratio of the new to the old prior odds, and the limits recalculated. If the share of flagged honest payments has *risen*, some honest group looks suspicious to the model, for example customers from a new country. That is a mistake to repair. And one trivial cause must be excluded first: the labels of this week may simply not have arrived.

**Q6 (velocity race). “A rule declines a card after three attempts in a minute, yet card-testing bots get twenty attempts through. Why?”** Each attempt reads the counter at its arrival and writes its increase only after the decision, $L$ seconds later. So it does not see those that came in the last $L$ seconds. The first three pass, and all that arrive within $L$ seconds after the third. On average these are $3+\lambda L$. With 20 milliseconds and a thousand attempts per second, this would be 23, so practically all twenty. In our simulation, it was 19.4. The repair is the atomic counter with one owner per card. Two details are often forgotten. The time $L$ includes the writing and not only the model. And a rule that reads a late copy of the counter has the same problem, with the delay of the copy as $L$. So the counter must be read where it is written, and a card must always be directed to the same region.

**Q7 (Bayes). “Of all accounts, 2 percent are fake. A detector finds 90 percent of them and flags 1 percent of the real ones. How many of the flagged accounts are fake? And how many accounts are really fake, if 2.5 percent of the accounts of another country are flagged?”** *(The topic is reported: Meta, PracHub, 2025; the numbers are ours.)* Of 10,000 accounts, 200 are fake, and 180 of them are flagged. Of 9,800 real ones, 98 are flagged. So $180/278=65$ percent of the flagged ones are fake. For the other country, let the share be $\pi$. Then $0.9\pi+0.01(1-\pi)=0.025$, so $0.89\pi=0.015$ and $\pi=1.7$ percent. This is less than 2.5, because a part of the flags are errors. The calculation assumes that the detector works in the new country as well as in the old one, and this must be checked with a small sample.

**Q8 (constraints). “Our model catches 40 percent of the fraud. If we lower the limit until the precision is about 2 percent, complaints will explode. There are few reviewers and few engineers. What is your plan?”** *(Reported: PayPal, PracHub, 2026, in our wording.)* At a precision of 2 percent, 49 honest customers are touched for each fraud. For declining, this is absurd: with 25 euros per wrong decline, one fraud would have to be worth $49\cdot25=1{,}225$ euros. For a challenge with 0.50 euros and 70 percent effect, a fraud of $49\cdot0.5/0.7=35$ euros is enough. So the first step is not a new model but another action for the middle range. The second is to divide the missed 60 percent by kind, region and amount. Perhaps two groups contain half of the money. For these, I write rules with an end date and one or two good features, such as an atomic counter per device. The reviewers get only the cases with the largest value per minute. In parallel, I store decisions and begin a small exploration, so that in three months there are labels for a better model. I measure the fraud money per attempt, the complaints and the share of asked customers, by region.

**Q9 (experiment). “Compare a new model for harmful content with the old one in an A/B test. The model removes posts automatically. How do you measure it?”** *(Reported: Meta, PracHub, 2025, in our wording.)* First, who is divided? If I divide *authors*, viewers in both groups see posts of both kinds, and the effect gets diluted. If I divide *viewers*, a post would have to be hidden for some and visible for others, which is possible for downranking but strange for removal, and not acceptable for the worst kinds. So I choose according to the action, and for removals perhaps whole regions. The main measure is the prevalence in views per group, judged by people who do not know the group. The number of removals or reports is no measure of success. There is a trap: in the new group, removed posts are not seen and get no reports, so labels are missing exactly where the model acts. I therefore let the model record what it *would* do in the other group, and let a random sample of the removals be judged. In addition, I watch successful appeals, the activity of authors and the results by language. Because violations are rare, I need layered sampling or a long time. If the prevalence is 0.1 percent and shall fall by a tenth, a simple sample needs $16\cdot0.001/0.0001^2=1.6$ million judged views per group.

**Q10 (single shop). “Fraud at one shop has tripled since last week. What do you do?”** *(Reported: DoorDash, PracHub, 2024, in our wording.)* First: is it real? Three cases instead of one is not a tripling but chance. I look at the number, the amount and the number of attempts. Then: what counts as fraud here, and are the labels equally old in both weeks? Then I compare in several directions. Is it only this shop, or all shops of its kind? Did it begin on the day of a new version of the model or of a rule? Is it one kind of product, one device, one address, one hour? There are three different stories behind such a number. Stolen cards are used at this shop, because its goods can be resold. The shop's *own* account was taken over. Or the shop itself is the fraudster and invents sales. For the first, I tighten the limits for this shop for some days, with challenges instead of declines, because most of its customers are honest. For the second, I stop the payouts and call the owner. For the third, I hold the money back and examine it. In the end, I build an alarm that finds the next such case before the shop calls us.

**Q11 (fairness). “Honest customers from one region are declined three times as often as others. Is the model discriminating?”** The number is a reason to look and no proof of the cause. I first check that it really concerns honest customers, with complete labels, and calculate intervals. Then I ask where it comes from. There may be more fraud in this region. With equal precision everywhere, the false-positive rate is then higher, by the formula of this chapter. Or the model is worse there, because it has seen few examples: then the precision is lower too, and better data help. Or the labels are biased, because this region was declined more often in the past and its declines were counted as fraud. Exploration shows it. Whether a remaining difference is allowed is not a question for the model. It must be decided by the people who are responsible, with the law. I can offer the choices with their costs: another limit, a challenge instead of a decline, a quicker way to complain.

**Q12 (missed violations). “How do you find out what your moderation misses, if by definition you do not know it?”** By looking at random. I take a sample of everything that was *not* removed, more from the ranges with high scores, with known probabilities. Suppose that in 1,000 judged views from a range with 10 million views, 4 are violations. They stand for $4\cdot10{,}000=40{,}000$ views. If zero are found, the answer is not zero. With 0 of 1,000, the true share can still be up to about $3/1000$. The reason: with a share $p$, the probability to find nothing is $(1-p)^{1000}\approx e^{-1000p}$, and this falls below 5 percent only if $1000p>3$. This is called the **rule of three**. Harms that arise only over a whole conversation do not appear in a sample of single messages. For these, the unit of the sample must be the conversation.

**Q13 (calibration by money). “The model is perfectly calibrated, but the predicted loss is 30 percent below the real one.”** Calibrated per payment does not mean calibrated per euro. Take 100 payments with the score 2 percent: 90 of 10 euros and 10 of 1,000. If the two frauds that we expect are both among the expensive ones, the share of frauds is right, 2 of 100. But the predicted loss is $0.02\cdot(900+10{,}000)=218$ euros and the real one is 2,000. So within one score, the expensive payments are more dangerous. I check the calibration in ranges of the amount and weighted by the amount, add the amount as a feature if it is missing, and calibrate separately per range if there are enough frauds.

## Exercises

**Exercise 81.1.** Transaction A has fraud probability 0.9 and amount 20 USD; transaction B has probability 0.15 and amount 900 USD. With one review slot, which should be reviewed?

*Solution.* The expected loss that the review can prevent is $0.9\cdot20=18$ dollars for A and $0.15\cdot900=135$ for B. Review B. (This assumes equal time, and that both would otherwise be approved. If A is declined anyway, its review prevents nothing at all.)

**Exercise 81.2.** Under a two-action policy with false-decline cost 15 USD, what is the decline threshold for a 60 USD transaction and for a 1,500 USD one (assume the loss equals the amount)?

*Solution.* The limit is $c/(c+L)$. For 60 dollars it is $15/75=0.20$, and for 1,500 it is $15/1515=0.0099$. The larger payment is declined at a twentieth of the probability. If the cost of a wrong decline also grew with the amount, the difference would be smaller.

**Exercise 81.3.** A stratified prevalence sample has strata with population shares 0.9, 0.09, 0.009 and 0.001, and observed violation rates 0.0005, 0.01, 0.1 and 0.5. Estimate prevalence.

*Solution.* Weight each rate with the true size of its layer: $0.9\cdot0.0005+0.09\cdot0.01+0.009\cdot0.1+0.001\cdot0.5=0.00045+0.0009+0.0009+0.0005=0.00275$, or 0.275 percent. The simple average of the four rates, 15 percent, would be meaningless.

**Exercise 81.4.** Why should evaluation separate relevant connected components when the target is detection of previously unseen fraud rings?

*Solution.* The members of a ring share devices and cards, and their labels were found together. If some are in the training, the model recognizes the others by the shared things, and the test shows a success that will not repeat itself with a new ring. So whole groups stay on one side. But the split must fit the question. If the service will meet new accounts on devices that it already knows, this knowledge is allowed, and a split by groups would be too pessimistic. In both cases, only labels that existed at the time of the decision may be used. And things that thousands share must be removed first, because otherwise nearly everything is one group.

**Exercise 81.5.** A new attack appears in the afternoon. Order the responses by speed and explain their roles.

*Solution.* Within minutes, a rule against the visible sign of the attack. Within hours, stricter limits or challenges for the affected shops or devices, and the investigation of some dozen cases. Within days, a training with the new labels, tested on the attack and on honest traffic. Within weeks, a feature that describes the whole class of such attacks. The rule stops the loss, and the model makes it possible to remove the rule.

**Exercise 81.6.** A detector has TPR 0.8 and FPR 0.002. What is its precision at prevalences of 1% and 0.1%?

*Solution.* $0.008/(0.008+0.99\cdot0.002)=0.80$ and $0.0008/(0.0008+0.999\cdot0.002)=0.29$. With a tenth of the fraud, the same detector gives mostly false alarms.

**Exercise 81.7.** Under SCAR with labelling probability $c=0.25$, a PU classifier predicts $g(x)=0.05$ for a transaction. What is its fraud probability, and what assumption would make this wrong?

*Solution.* $0.05/0.25=0.20$. It is wrong if the chance of a report depends on the payment. If small frauds are reported in only 10 percent of the cases and this is a small payment, the right answer is $0.05/0.10=0.5$.

### More practice, from easy to hard

The following questions, numbers and solutions are ours, unless a source is named.

**Exercise 81.8 (easy).** A model flags 250 payments. 40 of them are fraud. In total there were 50 frauds among 100,000 payments. Calculate precision, recall, FPR and accuracy. How accurate is a model that flags nothing?

*Solution.* The precision is $40/250=0.16$, the recall $40/50=0.8$, and the FPR $210/99{,}950=0.0021$. Wrong are 210 honest and 10 fraudulent payments, so the accuracy is $1-220/100{,}000=0.9978$. The model that flags nothing makes only 50 mistakes and has an accuracy of 0.9995. It is “better” and useless.

**Exercise 81.9 (easy).** Which of these are actions, which are scores, and which are labels: “0.03”, “send a code”, “chargeback after 40 days”, “hold the order”, “the bank reports a stolen card”?

*Solution.* “0.03” is a score. “Send a code” and “hold the order” are actions. The chargeback is a label, late and quite reliable, but it also contains friendly fraud. The report of the bank is an early label. It can also serve as the input of a hard rule for all later payments.

**Exercise 81.10 (easy).** A payment is 80 euros, a wrong decline costs 12, a challenge costs 0.40 for honest customers and stops 80 percent of the fraud. Calculate the two limits.

*Solution.* $p_1=0.4/(0.8\cdot80+0.4)=0.4/64.4=0.0062$, and $p_2=(12-0.4)/(0.2\cdot80+11.6)=11.6/27.6=0.42$. Challenge between 0.6 and 42 percent.

**Exercise 81.11 (easy).** Why is a decline rate of 3 percent among *all* payments not the false-decline rate?

*Solution.* The false-decline rate divides wrongly declined honest payments by all honest payments. The 3 percent also contain correctly declined frauds. As fraud is rare, the two are often close, but only labels can show the difference, and declined payments have none.

**Exercise 81.12 (easy).** Three frauds had 15, 40 and 2,000 euros. A model caught the first two. Give the recall by number and by money.

*Solution.* $2/3$ and $55/2055=2.7$ percent.

**Exercise 81.13 (easy).** All 20 frauds of a small audit were flagged. Your colleague reports “recall 100 percent”. What do you add?

*Solution.* An interval. The lower end of the Wilson interval is $1/(1+3.84/20)=0.84$. With the rule of three: 0 missed of 20 is compatible with up to about $3/20=15$ percent missed.

**Exercise 81.14 (easy).** A device had 5 payments in the last hour and 30 in the last 30 days. How many times its usual activity is this?

*Solution.* Usual are $30/720=0.042$ per hour. So $5/0.042=120$ times. For a device with only 30 payments, the usual value is itself uncertain, so the ratio needs some smoothing.

**Exercise 81.15 (easy).** A new shop has 3 payments and 1 fraud. The average rate is 0.5 percent, and we smooth with $m=200$ earlier payments. What rate do we use? And after 3,000 payments with 60 frauds?

*Solution.* $(1+200\cdot0.005)/(3+200)=2/203=1.0$ percent. Later, $(60+1)/3200=1.9$ percent, almost its own rate of 2.

**Exercise 81.16 (easy).** Name one feature that costs an attacker nothing, one that costs money and one that costs time.

*Solution.* The text in the name field costs nothing. A real telephone number or a real delivery address costs money. The age and the regular history of an account cost time.

**Exercise 81.17 (medium).** After six weeks, 70 percent of the chargebacks have arrived. For payments that are six weeks old, 210 of 100,000 have one. Estimate the final share. When would this be wrong?

*Solution.* $0.0021/0.7=0.30$ percent. It is wrong if the delay has changed, for example because a new kind of fraud is noticed later, or because more payments now come from a country in which bills are sent every three months.

**Exercise 81.18 (medium).** You keep all frauds and 2 percent of the honest payments. The model says 0.4. What is the true probability? Is a challenge right at a limit of 1 percent?

*Solution.* The odds are $0.4/0.6=0.667$. Multiplied by 0.02, they are 0.0133, so $p=0.0132$. This is above 1 percent, so yes, but only just. Without the correction, 0.4 would have looked like a case for declining.

**Exercise 81.19 (medium).** Show that a challenge is never the cheapest action if $f\ge rc$.

*Solution.* For a given $p$, the challenge beats approving only if $(1-p)f< prL$, and it beats declining only if $p(1-r)L<(1-p)(c-f)$. Divide by $1-p$ and write $o=p/(1-p)$ for the odds: $f< orL$ and $o(1-r)L< c-f$. The first gives $oL>f/r$, the second $oL<(c-f)/(1-r)$. Both are possible only if $f/r<(c-f)/(1-r)$, so $f(1-r)< r(c-f)$, or $f< rc$. If $f\ge rc$, no $p$ satisfies both.

**Exercise 81.20 (medium).** A rule flags 400 payments per day, 100 of them fraud. The model flags 330 of these 400, and among them are 97 frauds. Should the rule stay?

*Solution.* Alone it has a precision of 25 percent. In addition to the model, it brings 70 payments with 3 frauds, 4 percent. If a wrong decline costs 25 euros, the 67 honest customers cost 1,675 euros per day, so the 3 frauds would have to be worth more than 558 euros each. Probably it should go or become a challenge. A rule that the law prescribes stays, whatever the calculation says.

**Exercise 81.21 (medium).** A rule allows 5 attempts per minute. Reading and writing are 50 ms apart, and an attack brings 300 attempts per second. How many pass on average? What if the counter is atomic, but there are two regions that exchange their values every 3 seconds, and the attack lasts 1 second in both?

*Solution.* $5+300\cdot0.05=20$. In the second case, each region counts correctly for itself and knows nothing about the other. Each lets 5 pass, so 10.

**Exercise 81.22 (medium).** Write a function that tells whether a card was used at least $k$ times within some window of $w$ seconds, given its sorted times.

*Solution.* If $k$ events lie in a window, the $k$-th event after some start comes less than $w$ seconds after it. So it is enough to compare each time with the one $k-1$ places later: `any(t[i + k - 1] - t[i] < w for i in range(len(t) - k + 1))`. This needs one pass. For times 0, 50, 55, 58 and 200 with $k=3$ and $w=10$, the difference $58-50=8$ gives “yes”. Mention the border: whether “exactly $w$ seconds” still counts is a decision.

**Exercise 81.23 (medium).** Account a1 is fraudulent and shares a phone with a2 and a3. Do two steps of the walk with a jump probability of 0.2, starting from a1.

*Solution.* After one step: a1 0.2, phone 0.8. The phone then gives $0.64/3=0.213$ to each of the three accounts, and a1 gives 0.16 to the phone. So a1 has 0.413, a2 and a3 have 0.213 each, and the phone has 0.16. The sum is 1.

**Exercise 81.24 (medium).** What is the average number of cuts $c(4)$ to isolate one of four points? What is the score of a point that is always isolated by the first cut?

*Solution.* $c(4)=2(\frac12+\frac13+\frac14)=2.17$. The score is $2^{-1/2.17}=0.73$. With only four points, even the clearest outlier does not reach 1.

**Exercise 81.25 (medium).** A shop normally has 1 refused payment per hour, and now it has 5. We watch 20,000 shops. Is this an alarm?

*Solution.* For a Poisson number with mean 1, the probability of 5 or more is $1-e^{-1}(1+1+\frac12+\frac16+\frac1{24})=0.0037$. With 20,000 shops, this gives 73 such cases per hour by chance. So no. One needs a higher limit or a second sign. Eight or more have the probability 0.00001, which gives 0.2 false alarms per hour.

**Exercise 81.26 (medium).** An attack account costs 0.30 euros and is accepted in 60 percent of the cases. It brings 4 euros. You can improve the detector so that only 30 percent are accepted, or demand a deposit that costs the attacker 2.50 more per account. What stops the attack?

*Solution.* Now the profit is $0.6\cdot4-0.3=2.10$. With the better detector, it is $1.2-0.3=0.90$, so the attack continues with half of the success. With the deposit, it is $2.4-2.8=-0.40$, and it stops. But the deposit also drives honest people away, and this must be compared.

**Exercise 81.27 (medium).** 8,000 posts were removed last month. 600 authors objected, and 150 were right. In a random sample of 400 removals, 20 were wrong. Estimate the number of wrong removals and the share of the wronged authors who did *not* succeed with an objection.

*Solution.* The sample gives $20/400=5$ percent, so about 400 wrong removals. Only 150 were repaired, so 250 of 400, or 63 percent, were not. The overturn rate of 25 percent says neither of the two.

**Exercise 81.28 (medium).** Two reviewers judge 200 posts. Both say “violation” for 30 and both “no violation” for 150. In 12 cases only the first says “violation”, in 8 only the second. Calculate kappa.

*Solution.* They agree in $180/200=0.9$. The first says “violation” in $42/200=0.21$, the second in $38/200=0.19$. By chance they agree in $0.21\cdot0.19+0.79\cdot0.81=0.68$. So $\kappa=(0.9-0.68)/(1-0.68)=0.69$. The agreement of 90 percent looks better than it is, because most posts are harmless.

**Exercise 81.29 (medium).** A cheap model passes on 5 percent of the posts and finds 92 percent of the violations. An expensive model then finds 88 percent of those. 0.5 percent of 20 million posts per day violate the policy. One expensive answer costs 0.1 cents. Calculate cost, recall and the number of missed violations. What would you change first?

*Solution.* One million expensive answers cost 1,000 euros per day. The recall is $0.92\cdot0.88=0.81$. Of 100,000 violations, 19,000 are missed, 8,000 by the first model and 11,000 by the second. To pass on 8 percent instead of 5 costs 600 euros more and helps only with the first part. Better instructions for the second model would help with the larger part. I would look at the missed cases of both before I decide.

**Exercise 81.30 (medium).** Propose metrics for how much inappropriate content is on a platform and how bad it is. *(Reported: Meta, PracHub, 2025, in our wording.)*

*Solution.* The basis is the prevalence in views: violating views divided by all views, from a random layered sample. For the severity, people give each violating view a degree, for example 1, 3 or 10, and the severity-weighted prevalence is the sum of the degrees divided by all views. If 2 of 1,000 views have degree 1 and 1 has degree 10, the prevalence is 0.3 percent and the weighted one is 12 per 1,000. If the two mild ones are removed, the prevalence falls by two thirds and the weighted one only by a sixth. Report both, and the most severe kinds separately, because no sum should hide them. Add the number of affected people, since the same prevalence may be spread over all or concentrated on some, for example children. Limits against abuse of the metric are the precision of removals and the successful appeals.

**Exercise 81.31 (medium).** Only friend requests are recorded: who asked whom, when, and whether it was accepted. How do you find fake accounts and measure how many there are? *(Reported: Meta, PracHub, 2025, in our wording.)*

*Solution.* I first define what counts as fake: an account that does not represent a real person or that is controlled in masses. An unusual but real person is not fake. Useful counts per account are requests per hour, the share that is accepted, the share of receivers who have no common friends, and how evenly the requests are spread over day and night. In the network, I look for accounts that ask the same people in the same minutes. The first score is a simple sum of such signs. For the number of fake accounts, I do not count flags. I draw a sample from all accounts, in layers by the score, and let people examine them with more information. The management gets the share with its interval, and the team gets a daily count of the flags, with the note that this is something else. I would also measure requests from fake accounts per user, because this is what people feel.

**Exercise 81.32 (hard).** Derive the exact expected number of approved attempts for an attack with a limited number $B$ of attempts, and calculate it for $m=3$, $\lambda L=20$ and $B=20$.

*Solution.* The first $m$ attempts pass. After the $m$-th, the number of arrivals within $L$ seconds has a Poisson distribution with mean $\lambda L$, but at most $B-m$ attempts are left. So the expectation is $m+\mathbb E[\min(N,B-m)]$ with $N\sim\mathrm{Poisson}(\lambda L)$. With mean 20 and a maximum of 17, the program below gives $\mathbb E[\min(N,17)]=16.4$, so 19.4 in total. The simulation had 19.36.

**Exercise 81.33 (hard).** Two layers have the shares 0.98 and 0.02 and the violation rates 0.0002 and 0.2. How many times as many judgements does a simple sample need? What happens if you wrongly believe that the first rate is 0 and give this layer nothing?

*Solution.* $S_1=0.01414$ and $S_2=0.4$, so $\sum W_hS_h=0.01386+0.008=0.02186$, and the square is 0.000478. The prevalence is $0.000196+0.004=0.004196$ and the variance of the simple sample 0.004178 (times $1/n$). The ratio is 8.7. If the first layer gets nothing, its share is missing in the estimate. We get 0.004 instead of 0.0042, too low by 5 percent, and the interval does not show it. A wrong *allocation* costs accuracy, but an allocation of zero creates an error that cannot be seen.

**Exercise 81.34 (hard).** People recognize 85 percent of the violations and wrongly mark 1 percent of the harmless views. They mark 1.4 percent of the views. What is the prevalence? They mark 0.9 percent in the following month. What now?

*Solution.* $(0.014-0.01)/(0.85+0.99-1)=0.004/0.84=0.48$ percent. For 0.9 percent, the formula gives $-0.12$ percent, which is impossible. It means that the wrong marks were fewer than assumed, or that chance has played its part. One should not simply write 0. The errors of the people must be measured anew, and the judgement must become more accurate, for example by judging twice.

**Exercise 81.35 (hard).** A model is trained each month, and the payments that it declines are counted as fraud. Explain in terms of probabilities what it learns, and why its test looks good.

*Solution.* Its label is $s=1$ if the payment was declined or was seen to be fraud. For a kind of payment $x$ that is always declined, $P(s=1\mid x)=1$, whatever the truth is. So the model gives it a score near 1, and it is declined again. For payments that are never declined, it learns the true probability. The declined region is therefore a fixed point: it reproduces itself. The test uses the same labels, and in the declined region the model agrees with them by construction. Only payments that were let through at random can show the difference.

**Exercise 81.36 (hard).** A policy costs $c_i$ minutes and brings $v_i$ euros for each case $i$. The team has $T$ minutes. Show with a Lagrange multiplier that the best queue takes all cases with $v_i/c_i$ above a limit, if parts of cases are allowed.

*Solution.* Let $x_i$ between 0 and 1 be the part of the case that is done. We maximize $\sum_iv_ix_i$ with $\sum_ic_ix_i\le T$. With a price $\lambda$ per minute, we maximize $\sum_ix_i(v_i-\lambda c_i)$. Each term stands alone now: $x_i=1$ if $v_i>\lambda c_i$, so if $v_i/c_i>\lambda$, and $x_i=0$ if it is smaller. The price $\lambda$ is chosen so that the time is just used up. It has a meaning: it is the value of one more minute. If one hour of a reviewer costs 30 euros and $\lambda$ is 5 euros per minute, one hour more would bring up to 300 euros, so the team is too small.

**Exercise 81.37 (hard).** A classifier has scores with two values. In group A (1,000 honest, 100 fraudulent people), the high score is given to 80 frauds and 80 honest ones. In group B (1,000 honest, 20 fraudulent), to 16 frauds and 16 honest ones. Compare precision, recall and FPR. Can you make the FPR equal, without touching the recall, by changing the limit in A?

*Solution.* The precision is 0.5 in both, and the recall is 0.8 in both. The FPR is 8 percent in A and 1.6 percent in B. With only two values of the score, a higher limit in A flags nobody, and the recall falls to 0. In general, a stricter limit lowers FPR and recall together. The difference can only be removed at the price of something else, or by a better model for A, for example with a further feature that separates the 80 honest people from the frauds.

**Exercise 81.38 (hard).** Design a moderation for the chat of a game that is played by many children. Messages must appear within 200 milliseconds. *(Reported in similar form: Roblox, PracHub, 2026, in our wording.)*

*Solution.* *Actions* by severity: hide the message, show it only to the sender, warn, block the chat for some time, and escalate. *Before the message appears* there are a normalization of the spelling, lists for clear cases and a small fast model that is trained for many languages. It has perhaps 30 of the 200 milliseconds. For children, the limits are stricter. *Afterwards* a larger model reads the last fifty messages together, because the dangerous patterns, such as an adult who slowly wins the confidence of a child and wants to change to another platform, are invisible in a single message. Its unit is the conversation, and serious cases go to specialists at once. *People:* the capacity is limited, so severe cases first, then value per minute. *Measurement:* a random sample of conversations that were not flagged, with as little personal data as possible, shows what is missed. *Failure:* if the model does not answer, the lists still work, and contacts between strangers are limited. *Fairness:* the names of peoples and religions must not be treated like insults, so the false hides are measured per language and dialect.

**Exercise 81.39 (hard).** The precision of removals should be 95 percent. On a random sample of judged posts, you find in the score ranges 0.8–0.9, 0.9–0.95 and 0.95–1 the numbers 60 of 100, 90 of 100 and 196 of 200 violations. In reality, the ranges contain 5,000, 2,000 and 4,000 posts per day. Where do you put the limit?

*Solution.* Estimate the violations per range: 3,000, 1,800 and 3,920. For the limit 0.95, the precision is 0.98. For 0.9, it is $(1800+3920)/6000=0.953$. For 0.8, it is $8720/11{,}000=0.793$. So 0.9 is just enough on average. But the group from 0.9 to 0.95 alone has only 0.9, so its authors are treated worse than the average promises. A stricter reading demands 95 percent in *each* range, and then the limit is 0.95 and the range below goes to review. Say which of the two is meant. With such samples, the interval of 0.953 also contains values below 0.95.

### Check the small calculations of this chapter

```python
# The small hand calculations of this chapter.
import math
import numpy as np
from math import comb, exp, log, sqrt

def near(x, y, tol=0.006):
    # relative comparison of a number or of a list
    return np.allclose(x, y, rtol=tol, atol=1e-12)

def limits(L, c, f=0.5, r=0.7):
    return f / (r * L + f), (c - f) / ((1 - r) * L + c - f), c / (c + L)

# Decisions: the three amounts, the condition f < rc, the challenge as evidence.
assert near(limits(20, 7), [0.034, 0.52, 0.26], 0.02)
assert near(limits(200, 25), [0.0036, 0.29, 0.11], 0.02)
assert near(limits(2000, 205), [0.00036, 0.25, 0.093], 0.02)
assert near([0.6 / (0.08 * 7.5), 5 / 800, 32.6 / 800], [1, 0.00625, 0.0408])
assert near([0.024 / (0.024 + 0.874), 0.056 / (0.056 + 0.046)], [0.027, 0.55], 0.02)
# Rare events: precision, intervals.
def precision(prior, tpr, fpr):
    return prior * tpr / (prior * tpr + (1 - prior) * fpr)
assert near([900 / 9900, 720 / 4712, precision(0.002, 0.9, 0.01)],
            [0.091, 0.153, 0.153])
def wilson(k, n, z=1.96):
    middle = (k / n + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(k / n * (1 - k / n) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return middle - half, middle + half
assert near(wilson(24, 30), [0.627, 0.905]) and near(wilson(30, 30), [0.886, 1.0])
assert near([sqrt(0.16 / 30), 0.8 - 1.96 * 0.073, 0.8 + 1.96 * 0.073],
            [0.073, 0.66, 0.94])
change = (0.01 / 0.99) / (0.0024 / 0.9976)
now = 0.05 / 0.95 * change
assert near([change, now, now / (1 + now)], [4.2, 0.221, 0.18], 0.01)
# Labels, sampling, focal loss, rules.
assert near([0.6 * 0.24, 0.95 * 0.24, 0.056 / 0.3], [0.144, 0.228, 0.187])
assert near([0.01 / 1.01, (1 - 0.9) ** 2, 0.9 ** 2, 5 / 45],
            [1 / 101, 0.01, 0.81, 0.11], 0.02)
# Features: logarithms, speed, smoothing, activity.
past = np.log([20, 25, 22, 30])
assert near([past.mean(), past.std(ddof=1), log(400)], [3.18, 0.175, 5.99])
assert 15.5 < (log(400) - past.mean()) / past.std(ddof=1) < 16.6
assert near([480 / 0.5, 2.2 / 502, 101.2 / 2500, 6 / (12 / 720)],
            [960, 0.0044, 0.040, 360], 0.02)
# Networks: hubs, walk, matching records, coincidence, two layers, neighbourhood.
assert near([1 / log(3), 1 / log(5001)], [0.91, 0.12], 0.03) and 1e6 * 1e6 / 2 == 5e11
assert near([0.2 + 0.64 / 2, 0.64 / 2, 0.8 * 0.2], [0.52, 0.32, 0.16])
odds = [90 * 900 * (0.95 / 0.003) / 1e5, 90 * 900 * 0.05 / 1e5]
assert near(odds, [257, 0.041], 0.02)
assert near([o / (1 + o) for o in odds], [0.996, 0.039], 0.01)
assert near([1600 / 1440, 0.5 * 0.25 / 2], [1.1, 0.0625], 0.02) and 10 + 50 + 250 == 310
# Unusual cases: base rate, cuts, Poisson, CUSUM.
def cuts(n):
    return 2 * sum(1 / i for i in range(2, n + 1))
def harmonic(n):
    return sum(1 / i for i in range(1, n + 1))
assert 0.2 * 960 / 4000 == 0.048 and near(0.048 / (960 / 400_000), 20)
assert all(near(cuts(n), 2 * harmonic(n - 1) - 2 * (n - 1) / n) for n in (3, 9, 256))
assert near([(10 / 9 + 17 / 9 + 2) / 3, cuts(3), cuts(256)], [5 / 3, 5 / 3, 10.25])
assert near([2 ** (-10 / 9 / cuts(3)), 2 ** (-2 / cuts(3)), 2 ** (-4 / cuts(256))],
            [0.63, 0.435, 0.763], 0.01)
def poisson_tail(mean, k):
    return 1 - sum(exp(-mean) * mean ** i / math.factorial(i) for i in range(k))
assert near([poisson_tail(4, 15), poisson_tail(1, 5), poisson_tail(1, 8)],
            [2.0e-5, 0.0037, 1.0e-5], 0.03)
total, path = 0.0, []
for z in [1, 1.5, 1, 2]:
    total = max(0.0, total + z - 0.5)
    path.append(total)
assert path == [0.5, 1.5, 2.0, 3.5]
# Opponents: profit, cheapest way, cost of waiting.
assert near([0.3 * 5 - 0.1, 0.3 * 5 - 2, 3 / 2 * 1, 3 * 20], [1.4, -0.5, 1.5, 60])
assert 5 * 24 * 2000 == 240_000 and near([2000 * 2 / 3, 200 * (120 - 2 / 3)],
            [1333, 23_867])
# Review: value per minute, staffing, kappa, one reviewer, standard error.
value = [p * 0.8 * L - (1 - p) for p, L in [(0.9, 20), (0.15, 900), (0.4, 300)]]
assert near(value, [14.3, 107.15, 95.4])
assert near([v / t for v, t in zip(value, (3, 5, 10))], [4.8, 21.4, 9.5], 0.01)
assert math.ceil(150_000 / 480) == 313 and 30 * 6 * 8 == 1440
assert near([0.22 / 0.42, 60 * (4 / 6) / 2, sqrt(0.155 * 0.845 / 1000)],
            [0.52, 20, 0.0114], 0.01)
# Fair treatment, failures, experiments, taking a loss apart, friend requests.
assert near([0.8 * 0.01 / 0.99, 0.8 * 0.002 / 0.998], [0.0081, 0.0016], 0.01)
assert near([72_865 / 24, 400_000 / 24, 16 * 0.0024 / 0.0002 ** 2],
            [3036, 16_667, 960_000])
old, new = 12e6 * 0.0024 * 76 * 0.4, 12.6e6 * 0.0024 * 76 * 0.53
assert near([old, new, new / old], [876e3, 1.22e6, 1.39]) and near(20 / 118, 0.17, 0.01)
# Content: cascade, reporters, sample error, layers, human errors.
assert near([1e7 * 0.002, 3e5 * 0.002, 0.95 * 0.9], [20_000, 600, 0.855])
assert near([10 / 20, 3 / 11, 0.3 * 5 * 1e5, 0.9 * 5 * 50],
            [0.5, 0.27, 150_000, 225], 0.02)
assert near([sqrt(0.00275 * 0.99725 / 2000)], [0.00117])
W, p = np.array([0.99, 0.01]), np.array([0.001, 0.3])
S = np.sqrt(p * (1 - p))
prior = W @ p
assert near([S[0], S[1], W @ S, (W @ S) ** 2, prior * (1 - prior)],
            [0.0316, 0.458, 0.0359, 0.00129, 0.00397], 0.01)
assert near(W * S / (W @ S), [0.87, 0.13], 0.03)
assert near(prior * (1 - prior) / (W @ S) ** 2, 3.1, 0.02)
marked = 0.9 * 0.00275 + 0.005 * 0.99725
assert near([marked, (marked - 0.005) / 0.895], [0.0075, 0.00275], 0.01)
# Worked designs and interview questions.
assert 2000 * 60 / 3 == 40_000 and near(1000 * 86_400 * 0.002, 172_800)
assert near([10 / 210, 180 / 278, 0.015 / 0.89, 49 * 0.5 / 0.7],
            [0.048, 0.65, 0.017, 35], 0.01)
assert near([0.02 * 10_900, 16 * 0.001 / 0.0001 ** 2, exp(-3)],
            [218, 1.6e6, 0.05], 0.01)
assert near([73_000 * 0.1 - 400 * 10, 73_000 * 0.1 - 400 * 25], [3300, -2700])
recall = 4000 / (4000 + 0.05 * 30_000 + 950_000 / 400)
assert near([recall, 1 / 0.567, 3 * 0.005 ** 2], [0.51, 1.76, 0.000075], 0.01)
assert near([0.13 / 0.22, 5000 * 0.01, 60 * 0.8], [0.59, 50, 48], 0.01)
# Exercises.
assert near([210 / 99_950, 1 - 220 / 1e5, 55 / 2055], [0.0021, 0.9978, 0.027], 0.01)
assert near([0.4 / 64.4, 11.6 / 27.6, wilson(20, 20)[0]], [0.0062, 0.42, 0.84], 0.01)
o = 0.4 / 0.6 * 0.02
assert near([2 / 203, 61 / 3200, o / (1 + o), 5 / (30 / 720)],
            [0.0099, 0.019, 0.0132, 120], 0.01)
assert near([3 / 70, 67 * 25 / 3, 0.2 + 0.64 / 3], [0.043, 558, 0.413], 0.01)
assert near([cuts(4), 2 ** (-1 / cuts(4)), 20_000 * poisson_tail(1, 5)],
            [2.17, 0.73, 73], 0.01)
kappa = (0.9 - (0.21 * 0.19 + 0.79 * 0.81)) / (1 - (0.21 * 0.19 + 0.79 * 0.81))
assert near([kappa, 0.92 * 0.88, 0.004 / 0.84], [0.69, 0.81, 0.0048], 0.01)
arrivals = [exp(-20) * 20 ** k / math.factorial(k) for k in range(150)]
assert near(sum(min(k, 17) * a for k, a in enumerate(arrivals)), 16.4)
W, p = np.array([0.98, 0.02]), np.array([0.0002, 0.2])
spread, prior = (W @ np.sqrt(p * (1 - p))) ** 2, W @ p
assert near([spread, prior, prior * (1 - prior) / spread],
            [0.000478, 0.004196, 8.7], 0.01)
assert near([5720 / 6000, 8720 / 11_000], [0.953, 0.793])
print("all small examples of this chapter: passed")
```

## Fundamentals and follow-up

### Classifier review capacity

**Fundamentals.** A moderation model sends 200 items to review. Reviewers confirm 40 policy violations. What is the precision of the review queue on those labels?

**Follow-up.** You can review 1,000 items but must estimate missed violations as well as queue precision. How do you sample?

### Worked solutions

**Fundamentals.** The precision is $40/200=0.2$: one alert in five was right, as far as the labels of the reviewers are right themselves. The number says nothing about the violations that were not sent to review.

**Follow-up.** One cannot learn from alerts alone what is missed. So divide the 1,000 reviews. For example, take 400 from the alerts and 600 at random from everything that was *not* flagged, more of them from the range just below the limit, and store the probability with which each item was chosen. Suppose that there are 20,000 alerts and that 80 of the 400 reviewed ones are violations. This makes about $0.2\cdot20{,}000=4{,}000$ violations among the alerts. The other items are 980,000. Say 200 reviews go to the 30,000 with the highest scores and find 10, and 400 go to the remaining 950,000 and find 1. They stand for $0.05\cdot30{,}000=1{,}500$ and $0.0025\cdot950{,}000=2{,}375$. The recall is then $4000/(4000+1500+2375)=0.51$. Almost a third of the estimated total comes from a *single* found item, so the interval is very wide, and the report must say so. The same instructions must hold for both groups, and the reviewers should not know from which group an item comes.

## Further reading

Andrea Dal Pozzolo et al., "Credit card fraud detection: a realistic modeling and a novel learning strategy" (IEEE TNNLS 2018), discusses delayed and verification-based labels. Himabindu Lakkaraju et al., "The selective labels problem" (KDD 2017). Leman Akoglu, Hanghang Tong and Danai Koutra, "Graph based anomaly detection and description: a survey" (2015). Fei Tony Liu, Kai Ming Ting and Zhi-Hua Zhou, "Isolation forest" (ICDM 2008). William Hamilton et al., "Inductive representation learning on large graphs" (GraphSAGE, NeurIPS 2017). Meta's and Google's transparency reports describe prevalence measurement and enforcement metrics; Tarleton Gillespie, *Custodians of the Internet* (2018), discusses moderation as a social system. Todor Markov et al., "A holistic approach to undesired content detection in the real world" (AAAI 2023), describes a production moderation classifier. Chapter 68 derives cost-based decisions, Chapter 72 selective labels, and Chapter 83 graph learning. Charles Elkan and Keith Noto, "Learning classifiers from only positive and unlabeled data" (KDD 2008). William Cochran, *Sampling Techniques* (3rd ed., 1977), for stratified sampling and Neyman allocation. Nilesh Dalvi et al., "Adversarial classification" (KDD 2004), and Michael Brückner and Tobias Scheffer, "Stackelberg games for adversarial prediction problems" (KDD 2011). Hakan Inan et al., "Llama Guard" (2023); Hamed Firooz et al., "Scaling reinforcement learning for content moderation with large language models" (2025).

**Primary course material (Appendix E).** [D01: Machine Learning Systems, Volume I: Introduction to Machine Learning Systems](source:D01).

*Added in December 2026.* What was read for this edition, and how far.

Read as abstracts, and compared with the sentences of this chapter: [GraphSAGE](https://arxiv.org/abs/1706.02216) (2017), [Graph-based anomaly detection and description](https://arxiv.org/abs/1404.4679) (survey, 2014), [A holistic approach to undesired content detection](https://arxiv.org/abs/2208.03274) (2022, published 2023), [Llama Guard](https://arxiv.org/abs/2312.06674) (2023), [Scaling reinforcement learning for content moderation](https://arxiv.org/abs/2512.20061) (2025), [Rethinking content moderation via severity-aware ranking](https://arxiv.org/abs/2612.17365) (Ou et al., 2026), [Large Payments Model](https://arxiv.org/abs/2611.15814) (Raman et al., 2026), [How much do foundation models add to gradient boosting on financial event sequences?](https://arxiv.org/abs/2611.18914) (Relvas and di Giovanni Bernardo, 2026) and [Agentic red-teaming for cyber fraud defense](https://arxiv.org/abs/2612.25475) (Vinson et al., 2026). A starting point for more is the survey [Foundation modeling for payment intelligence](https://arxiv.org/abs/2612.06555) (2026), also read as an abstract only. Several of these are preprints whose results nobody else has confirmed as far as we know.

Read as first pages, with the places that are used here: [Elkan and Noto](https://cseweb.ucsd.edu/~elkan/posonly.pdf) (the estimator and its assumption), [Isolation forest](https://cs.nju.edu.cn/zhouzh/zhouzh.files/publication/icdm08b.pdf) (score, sample size, masking), [Dalvi et al.](https://homes.cs.washington.edu/~pedrod/papers/kdd04.pdf), [Brückner and Scheffer](https://personal.utdallas.edu/~muratk/courses/dmsec_files/kdd2011.pdf), [Lakkaraju et al.](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5958915/) and [Dal Pozzolo et al.](https://boracchi.faculty.polimi.it/docs/2017_FraudsTNNLS.pdf). That the last one trains separate classifiers on feedback and on delayed labels was taken from a search extract of the article. Fellegi and Sunter, "A theory for record linkage" (1969), Rogan and Gladen, "Estimating prevalence from the results of a screening test" (1978), the books of Cochran and Gillespie, and the formula of Erlang are named as standard references and were not opened again.

Laws, institutions and companies: the [Digital Services Act](https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32022R2065) (text of Articles 16, 17, 19 and 20), the [European rules on strong customer authentication](https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32018R0389) (Articles 18 and 19 and the annex, in the original version of 2018), the [press release on the payment fraud report of the EBA and the ECB](https://www.eba.europa.eu/publications-and-media/press-releases/joint-eba-ecb-report-payment-fraud-strong-authentication-remains-effective-fraudsters-are-adapting) (December 2025; the report itself was not read), Stripe on [card testing](https://stripe.com/gb/blog/the-ml-flywheel-how-we-continually-improve-our-models-to-reduce-card-testing) (December 2024), OpenAI on [gpt-oss-safeguard](https://openai.com/index/introducing-gpt-oss-safeguard/) (October 2025), and the documentation of [PDQ](https://github.com/facebook/ThreatExchange/tree/main/pdq). Two pages could be seen only as search extracts: Meta's [description of its prevalence](https://transparency.meta.com/policies/improving/prevalence-metric/) and the [guidance of the FTC on the Take It Down Act](https://www.ftc.gov/business-guidance/resources/complying-take-it-down-act). Laws change, so check the present version before you rely on it.

The questions marked as reported come from PracHub: [payment fraud](https://prachub.com/interview-questions/design-payment-fraud-detection) (Stripe), [fraud types](https://prachub.com/interview-questions/explain-fraud-types-and-evaluate-a-fraud-model) and [a strategy under constraints](https://prachub.com/interview-questions/design-a-fraud-mitigation-strategy-under-constraints) (PayPal), [fraud at one merchant](https://prachub.com/interview-questions/root-causing-and-responding-to-a-fraud-rise-at-a-single-merchant) (DoorDash), [harmful content](https://prachub.com/interview-questions/design-a-harmful-content-detection-system) (Snapchat), [moderation of chats](https://prachub.com/interview-questions/design-an-ml-system-for-safety-moderation-of-chat-and-user-generated-content) (Roblox), and from Meta [weapons in posts](https://prachub.com/interview-questions/design-an-ml-system-to-detect-weapon-related-content-in-social-media-posts), [severity and prevalence](https://prachub.com/interview-questions/design-metrics-to-measure-inappropriate-content-severity-and-prevalence), [evaluation of a model for harmful content](https://prachub.com/interview-questions/evaluate-and-experiment-with-harmful-content-detection-model), [measuring fake accounts](https://prachub.com/interview-questions/design-measurement-to-detect-fake-accounts) and [fake accounts and Bayes](https://prachub.com/interview-questions/fake-accounts-ae). The wording and the solutions are ours. Whether these questions were really asked at these companies was not verified.
