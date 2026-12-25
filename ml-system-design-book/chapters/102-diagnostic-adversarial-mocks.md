# Diagnostic and adversarial mocks

On Tuesday at ten in the morning, the share of visitors who buy something in an online shop falls from 10.0 to 8.8 percent. It stays there. Nobody has announced anything. You are asked: “What do you do?”

There is no system to design here, and no formula to remember. Something is wrong, and you must find out what, in a conversation, with a person who already knows the answer and who reveals only what you ask for. Many candidates begin to list everything that could possibly be broken. The interviewer writes nothing down. Then somebody asks, “Is it the same on all devices?”, and the interviewer picks up the pen.

This chapter trains that second behaviour. It begins with the method, shown on the shop. Then it calculates, on small numbers, what makes one question better than another. The rest are cases. Each begins with a complaint, and you should try to solve it before you read on. Cover the page below the clues with a sheet of paper, and write down two things: what you think it is, and what you would look at next. If you read the solution first, you will find everything obvious and learn little.

The cases are different on purpose. In one you match four regions with four diseases. In another you read an accountant's table, a logbook, or two traces. In some the first plausible explanation is right, in some it is wrong, and in several there are two causes.

| Part | What you practise |
|---|---|
| Method, and what a check is worth | Order, and the arithmetic of evidence |
| Mocks 1 to 14 | One case each, 10 to 20 minutes |
| Mocks 15 to 18 | Long incidents of 45 minutes, revealed in stages |
| Mocks 19 to 21 | A model that does not learn, three strange numbers, and a week in which “nobody changed anything” |
| Four conversations, rubric, questions, exercises | Designs under pressure, and practice from easy to hard |

All companies and numbers in the cases are invented, unless a source is named. Three published stories appear: how the team of a large language model dealt with its loss spikes (Mock 12), what happened when a famous examination for programming agents was checked (Mocks 13 and 14), and three small changes that overlapped (Mock 21). Chapter 77 tells four more real incidents.

## A method for diagnosis

We follow the shop from the first sentence to the last. *(A case with these starting numbers is reported from a data-science interview: Amazon, PracHub, 2025, in our wording. The investigation is ours.)*

### Say exactly what has changed, since when, and for whom

“Sales are bad” cannot be investigated. “The model got worse” cannot either. A usable **symptom** is a statement with five parts: *which number*, *by how much*, *since when*, *for whom*, and *what else is unchanged*. For the shop: “Of 100 visits, 8.8 instead of 10.0 end with a purchase, since Tuesday at 10:00. The number of visits is normal.”

The part “for whom” is the most useful one, so we ask for it first. The interviewer shows a table.

| Device | Share of visits | Purchases before | Purchases now |
|---|---|---|---|
| Android app | 30 % | 9.0 % | 5.0 % |
| iPhone app | 30 % | 10.0 % | 10.0 % |
| Web page | 40 % | 10.75 % | 10.75 % |

What can you already conclude? First check the sum. Before, it was $0.3\cdot9+0.3\cdot10+0.4\cdot10.75=10.0$. Now it is $0.3\cdot5+0.3\cdot10+0.4\cdot10.75=8.8$. So the Android app explains the *whole* loss, and not only a part of it. A holiday, a competitor or a price would have reached the other visitors too. One table has removed half of all explanations.

Then ask where on the way the visitors are lost. A purchase has several steps, and such a chain is called a **funnel**. On Android, 30 of 100 visitors put something in the basket, half of these open the payment page, and 60 percent of these pay: $0.30\cdot0.50\cdot0.60=0.09$. Now the first two numbers are the same, but only a third pay: $0.30\cdot0.50\cdot0.333=0.05$. So the trouble is in the payment, on Android, since Tuesday at 10:00.

Now one more question belongs here: *what changed around that time?* New programs, new models, new settings, new data, a campaign, an experiment. The interviewer answers: “On Monday evening, a new version of the Android app went out. On Tuesday at 9:50, a new fraud model was switched on for all devices. At 10:00, a price campaign started.” Three suspects, and their order in time proves nothing yet.

### Protect the users before you understand

If people are being harmed, stop the harm first. Going back to yesterday's version, switching off a function or falling back to a simple rule are called **mitigation**. It is allowed to mitigate without knowing the cause. If the shop loses 2,000 euros per hour, the question is not “Are we sure?” but “What does it cost to try?”

Three conditions make this safe. The way back must be tested. The old and the new parts must fit together, for example a model and the inputs that it expects. And the evidence must survive: copy the logs, the settings and some examples *before* you restart anything. In an interview, one sentence is enough: “If there is a known way back, I take it now and search with copies.” Interviewers listen for this sentence.

If the damage is small and the search is quick, it can be right to wait. We shall calculate the border in the next section.

### Write down explanations that leave different traces

An explanation, or **hypothesis**, is useful if it predicts something that the others do not. To avoid forgetting a whole area, go through five places in your head. They form a small tree.

| Place | What can go wrong there |
|---|---|
| Data | Inputs changed, a file did not arrive, labels are late or wrong, the mixture has shifted |
| Model | A new version, training on bad data, a numerical error |
| Service | An input is missing or old, another program path, a setting, too little capacity, a cache |
| Measurement | The definition of the number, the logging, the assignment in an experiment |
| World | Season, competitor, news, users who adapt, attackers |

The fourth place is the one that people forget. If the app no longer reports purchases, the curve falls and the shop is healthy.

Do not read out 20 possibilities. Name three or four that fit the facts, each with its trace:

| Explanation | What I would see if it were true |
|---|---|
| The app no longer reports purchases | The bank shows as many Android payments as before |
| The fraud model refuses honest buyers | More refusals on the payment page. They begin at 9:50 |
| The payment service of the app fails | More error messages. They begin on Monday evening with the new version |
| The campaign attracts people who only look | Fewer baskets, not fewer payments, and on all devices |

The last row is already dead, because the loss is not in the baskets and not on all devices. Say so aloud. Crossing something out is progress.

### Choose the check that separates the suspects, and predict before you look

Each remaining row has its own trace, so one look at three numbers will separate them: the money at the bank, the refusals and the errors. This takes 20 minutes. It is better than a meeting of an hour, and much better than training the model again.

A check that all explanations predict equally is worth nothing, however reassuring it feels. “Restart it and see” is the classic. If the restart helps, we still do not know why, and the evidence is gone.

Now say your prediction *before* you look: “If it is the fraud model, refusals rise from about 5 to more than 40 of 100, and the bank also shows fewer payments.” Why before? Because afterwards, almost every number seems to fit almost every story. A prediction that could have failed is evidence. An explanation invented afterwards is not.

The interviewer reveals: of 100 Android buyers who reach the payment page, 5 used to be refused, and now it is 47. Errors are normal. The bank confirms the loss. So the fraud model it is?

### Check that the cause explains everything

Two tests remain. Does it explain the *size*? Before, 60 of the 95 buyers who were not refused also paid, which is 63 percent. If the others behave as before, now $53\cdot0.63\approx33$ pay. We saw 33. So the refusals explain the whole loss.

And does it explain *for whom*? No! The fraud model works for all devices, but only Android suffers. So something is still missing. We look at the inputs of the model for refused buyers. One input, the age of the device, is empty for every Android buyer. The app version of Monday evening sends this value under a new name. The old fraud model did not use it. The new one does, and it treats “empty” as “brand-new device”, which is suspicious.

So there are *two* causes. The new app alone did no harm for 14 hours. The new model alone does no harm on the iPhone. Only together they refuse honest people. This is normal for real incidents. When you have found a cause, ask whether it explains the full size, the exact time and all affected groups. If something remains, keep looking.

### Confirm it by a change that you can take back

Until now we have seen that two things go together. To show that one *causes* the other, change it and see whether the effect follows, in both directions. First on stored data: put 1,000 refused payments through the old model. 920 would have passed. This is called a **replay**. Then in reality: give the old model to 10 percent of the Android buyers, chosen at random. If their payments return to normal within an hour while the others stay low, the case is closed, and everybody gets the old model.

Afterwards comes the part that good candidates never omit: what would have caught this earlier? A test that the names of all inputs are the same on both sides. An alarm for an input that is suddenly empty in more than 1 percent of the cases. A start with 5 percent of the buyers and a look at the refusals *per device*. And a default for empty values that is neutral and not suspicious. Repair the case, and then the class of cases. Chapter 77 treats the written report after an incident.

### The method in one breath

You will use it in every case below, so here it is once more in connected form. I say precisely what changed, since when and for whom. If people are harmed and there is a safe way back, I take it. I name a few explanations that would leave different traces, and I do not forget that the measurement itself may be wrong. I choose the cheapest check that separates them, and I say what I expect to see. After each answer I cross something out. When one explanation remains, I test whether it explains the size, the time and the groups. Then I confirm it by a change that can be taken back, repair it, and build the alarm that was missing.

## Diagnosis as sequential testing

“Ask the best question first” sounds good. But what is the best question? This section turns it into numbers. We need two old ideas. Bayes' rule says how an answer changes our opinion, and entropy measures how undecided we are. Chapters 3 and 62 treat both in general. Here we need them only for three suspects.

### What an answer does to our opinion

Imagine that your team has kept notes about the last 100 times when a certain quality number fell suddenly. In 50 cases an input was broken, in 30 a new model was bad, and in 20 it was only the season. These shares are the **prior**: what we believe before we look.

Now consider a check: compare the inputs of today with those of yesterday. If an input is broken, the check says “different” in 90 percent of the cases. If the model is bad, it says so in 10 percent, by chance. If it is the season, in 20 percent, because people really behave differently. These three numbers are the **likelihoods**. How often does the check say “different” in 100 cases?

| Cause | Cases | “Different” | “Same” |
|---|---|---|---|
| Broken input | 50 | 45 | 5 |
| New model | 30 | 3 | 27 |
| Season | 20 | 4 | 16 |
| Together | 100 | 52 | 48 |

Read the columns, and you have Bayes' rule. If the answer is “different”, we are in one of 52 cases, and 45 of them are broken inputs. So the probability has risen from 50 to $45/52=86.5$ percent. If the answer is “same”, it has fallen to $5/48=10.4$ percent, and the new model leads with $27/48=56$ percent. The new opinion is called the **posterior**, and it is the prior for the next check.

### How much is a check worth before we make it?

A good check leaves us less undecided, whichever answer comes. We measure indecision by the **entropy** $H=-\sum_ip_i\log_2p_i$, in bits. One bit is the indecision between two equally likely suspects. If one suspect is certain, it is zero.

Before the check: $H=0.5\cdot1+0.3\cdot1.737+0.2\cdot2.322=1.485$ bits. (For example $\log_20.3=-1.737$.) After “different”, with probabilities 0.865, 0.058 and 0.077, the same sum gives 0.704 bits. After “same”, with 0.104, 0.563 and 0.333, it is 1.335 bits. We do not know which answer will come, so we take the average: $0.52\cdot0.704+0.48\cdot1.335=1.007$. The check is expected to remove $1.485-1.007=0.479$ bits. (The last digit comes from the unrounded numbers.) This is its **expected information gain**.

But checks have prices. Let us compare four of them by the gain *per hour*.

```python
# One check by hand: three causes, prior from 100 old incidents.
from math import log2

def entropy(p):
    return sum(-x * log2(x) for x in p if x > 0)

prior = {"broken input": 0.5, "new model": 0.3, "season": 0.2}
# How often each check says "yes" if the cause is true, and its price in hours.
checks = {
    "compare inputs with yesterday": ((0.9, 0.1, 0.2), 1.0),
    "replay with the old model": ((0.1, 0.95, 0.05), 3.0),
    "compare with last year": ((0.2, 0.2, 0.9), 0.5),
    "start the job again": ((0.6, 0.6, 0.6), 0.2),
}
p = list(prior.values())
print(f"entropy before: {entropy(p):.3f} bits")
for name, (yes, hours) in checks.items():
    p_yes = sum(a * b for a, b in zip(p, yes))
    after_yes = [a * b / p_yes for a, b in zip(p, yes)]
    after_no = [a * (1 - b) / (1 - p_yes) for a, b in zip(p, yes)]
    left = p_yes * entropy(after_yes) + (1 - p_yes) * entropy(after_no)
    gain = entropy(p) - left
    print(f"{name:30s} P(yes) {p_yes:.3f}, after yes",
          [round(x, 3) for x in after_yes], "after no",
          [round(x, 3) for x in after_no],
          f"gain {gain:.3f}, per hour {gain / hours:.3f}")
```

| Check | Hours | Gain in bits | Gain per hour |
|---|---|---|---|
| Compare inputs with yesterday | 1 | 0.479 | 0.479 |
| Replay with the old model | 3 | 0.552 | 0.184 |
| Compare with last year | 0.5 | 0.253 | **0.507** |
| Start the job again | 0.2 | 0.000 | 0.000 |

The table contains four lessons. The replay is the *most* informative check and still not the first one, because it takes three hours. The comparison with last year tests the *least* likely suspect and comes first, because it is a matter of minutes. Starting again is the cheapest, and it tells us nothing: with all three causes it would succeed equally often, so the opinion after it is the same as before. And the order is not fixed. After each answer, all gains must be calculated again with the new opinion.

Nobody calculates this in the middle of the night. But the calculation teaches three questions that can be asked at night: which suspects does this check separate? How long does it take? Would I do something different after each of the two answers?

### Five suspects and five checks

The next program plays the game 20,000 times for a harder case, the one of Mock 2: a model is better on stored data and worse in reality. There are five suspects and five checks with different prices. One player chooses by gain per hour, the other works through the checks in the order in which somebody wrote them down. Both stop when one suspect has at least 90 percent. The probabilities and hours are invented.

```python
# Laboratory: diagnosis as sequential testing. Choose checks by expected information gain per unit cost.
import numpy as np, itertools
dg_rng = np.random.default_rng(10201)
causes = ["leakage", "train-serve skew", "feedback loop", "metric mismatch", "population shift"]
prior = np.array([0.30, 0.25, 0.15, 0.20, 0.10])
# P(check is positive | cause): rows are checks, columns are causes. Costs in engineer-hours.
checks = {"time-split re-evaluation": ([.90, .10, .20, .10, .30], 2.0),
          "replay serving features into the offline scorer": ([.10, .90, .10, .10, .20], 4.0),
          "exploration-slice comparison": ([.10, .10, .85, .15, .20], 8.0),
          "metric recomputation from raw logs": ([.10, .10, .10, .90, .10], 1.0),
          "covariate-shift test on recent traffic": ([.20, .20, .30, .10, .90], 1.0)}
def entropy(p): p = p[p > 0]; return -np.sum(p * np.log2(p))
def eig(post, lik):
    lik = np.array(lik); p_pos = post @ lik
    out = 0.0
    for p_o, l in ((p_pos, lik), (1 - p_pos, 1 - lik)):
        if p_o > 0: out += p_o * entropy(post * l / p_o)
    return entropy(post) - out
def run(policy, cause, stop=0.9):
    post = prior.copy(); spent = 0.0; done = set()
    while post.max() < stop and len(done) < len(checks):
        names = [c for c in checks if c not in done]
        name = policy(post, names); lik, cost = checks[name]; done.add(name); spent += cost
        pos = dg_rng.random() < lik[cause]
        post = post * (np.array(lik) if pos else 1 - np.array(lik)); post /= post.sum()
    return spent, post.argmax() == cause
greedy = lambda post, names: max(names, key=lambda c: eig(post, checks[c][0]) / checks[c][1])
fixed = lambda post, names: names[0]                      # the order in which the checks were listed
for label, pol in [("information gain per hour", greedy), ("fixed order", fixed)]:
    res = [run(pol, dg_rng.choice(5, p=prior)) for _ in range(20_000)]
    print(f"{label:26s}: mean hours {np.mean([r[0] for r in res]):.2f}, correct diagnosis {np.mean([r[1] for r in res]):.3f}")
print("first check by gain per hour:", greedy(prior, list(checks)), "| expected gains (bits):",
      {c: round(eig(prior, l), 3) for c, (l, _) in checks.items()})
```

| Player | Mean hours | Correct |
|---|---|---|
| By gain per hour | 13.6 | 0.759 |
| In the order of the list | 15.7 | 0.756 |

The first player starts with recalculating the metric from the raw logs. It has only the third-largest gain (0.358 bits against 0.406 and 0.399), but it takes one hour.

Two hours are saved. Honestly, that is less than one might hope. All five checks together take 16 hours, so even the clever player makes nearly all of them. And why are only 76 percent correct when we wanted 90? Because in many games all checks are used up and no suspect has reached 90 percent. Then the last word is the most probable suspect, which may be wrong. In reality you would now design a new, sharper check, and this is exactly what an interviewer hopes to see at that point.

Is “gain per hour” the best possible plan? It looks only one step ahead. With five checks we can try *every* plan, for all answers, exactly and without chance. We can also change the moment at which we stop.

```python
# How good is "gain per hour"? Compare it exactly with the best possible plan.
# (It continues the program above and uses its checks, prior and functions.)
from functools import lru_cache

names = list(checks)

def update(post, name, positive):
    like = np.array(checks[name][0])
    weight = np.array(post) * (like if positive else 1 - like)
    return weight.sum(), tuple(np.round(weight / weight.sum(), 12))

def finished(post, done, stop):
    return max(post) >= stop or len(done) == len(names)

def average_after(name, post, done, walk):
    """Hours and share of correct diagnoses, averaged over yes and no."""
    hours, right = checks[name][1], 0.0
    for positive in (True, False):
        chance, new = update(post, name, positive)
        h, r = walk(new, done | {name})
        hours += chance * h
        right += chance * r
    return hours, right

def evaluate(choose, stop):
    def walk(post, done):
        if finished(post, done, stop):
            return 0.0, max(post)
        left = [n for n in names if n not in done]
        return average_after(choose(np.array(post), left), post, done, walk)
    return walk(tuple(prior), frozenset())

def best_plan(stop, value=1000):
    """Try every plan. A correct diagnosis is worth `value` hours."""
    @lru_cache(maxsize=None)
    def walk(post, done):
        if finished(post, done, stop):
            return 0.0, max(post)
        left = [n for n in names if n not in done]
        options = [average_after(n, post, done, walk) for n in left]
        return max(options, key=lambda hr: value * hr[1] - hr[0])
    return walk(tuple(prior), frozenset())

plans = {"order of the list": lambda stop: evaluate(fixed, stop),
         "gain per hour": lambda stop: evaluate(greedy, stop),
         "best plan of all": best_plan}
for stop in (0.9, 0.8, 0.7, 0.6):
    print(f"stop at {stop}:", "; ".join(
        f"{label} {hours:.2f} h, {right:.3f} correct"
        for label, (hours, right) in ((k, f(stop)) for k, f in plans.items())))
```

| Stop when one suspect has | List: hours, correct | Gain per hour | Best plan |
|---|---|---|---|
| 90 % | 15.7, 0.759 | 13.6, 0.759 | 13.6, 0.759 |
| 80 % | 12.8, 0.758 | 9.8, 0.756 | 9.5, 0.758 |
| 60 % | 7.9, 0.742 | 6.2, 0.742 | 8.6, 0.758 |

(The “best plan” puts being correct first and hours second. This is why it takes longer than the simple rule in the last row.) In this example the simple rule is as good as the best plan or close to it. This is not a law. It can fail when two checks are only useful together.

The larger surprise is in the first two columns from top to bottom. Stopping at 60 instead of 90 percent saves more than half of the time and costs less than two points of correctness. The last seven hours bought almost nothing. So the most valuable question is often not “What do I check next?” but “Do I need to know more in order to act?”

### When to act without knowing

Suppose that the fault costs $h=2{,}000$ euros per hour, and that the search will take $t=4$ hours. Going back to the old model costs $R=1{,}000$ euros, because the new one had some advantages. The new model is guilty with probability $q$. If we go back now, we lose $R$ for certain and save $h\cdot t$ with probability $q$. So go back if

```math
q\,h\,t>R,\qquad\text{that is}\qquad q>\frac{R}{h\,t}=\frac{1{,}000}{8{,}000}=0.125 .
```

One chance in eight is enough. At 30 percent, going back at once is clearly right, although the new model is probably innocent. And we learn something as well: going back is also a check, and a sharp one.

The same formula says when *not* to do it. If going back would cost 20,000 euros, for example because a database must be changed, then $q$ would have to be larger than 1, and we search first.

### In which order should one try repairs?

Sometimes there are no checks, only repairs: change the cable, restart the service, load the old version. Each takes $c$ minutes and helps with probability $p$. There is one fault, and we stop as soon as it works. Which one first?

Compare two repairs A and B. If A comes first, we always pay $c_A$, and $c_B$ only if A does not help: $c_A+(1-p_A)c_B$. In the other order it is $c_B+(1-p_B)c_A$. Subtract the two. What both contain cancels, and A first is better exactly if $p_A\thinspace c_B>p_B\thinspace c_A$, that is

```math
\frac{p_A}{c_A}>\frac{p_B}{c_B} .
```

So sort by *chance per minute*. For a longer list the same argument holds for each pair of neighbours, so any list that is not sorted can be improved by one swap. Example: loading the old version helps in 50 percent of the cases and takes 10 minutes, a restart helps in 20 percent and takes 2. The ratios are 0.05 and 0.10. The restart comes first: $2+0.8\cdot10=10$ minutes on average, against $10+0.5\cdot2=11$. The rule is known from the theory of troubleshooting (Breese and Heckerman, 1996).

It has a trap. It counts minutes until the service works, not what we learn. A restart may delete the only trace of a fault that will come back next week. So copy the traces first, and then restart.

### Two witnesses who read the same newspaper

Assume that a suspect has probability 20 percent, or **odds** of 1 to 4. A dashboard shows a sign that is nine times as frequent if the suspect is guilty. Bayes' rule in odds is a simple multiplication: $1/4\cdot9=2.25$, which is 69 percent. A second dashboard shows the same sign. Multiply again: $2.25\cdot9=20.25$, or 95 percent. Case closed?

Not if both dashboards read the same log. Then the second one repeats the first and adds nothing, and we are still at 69 percent. This mistake has many forms: two model judges trained on similar data, three alarms fed by one counter, five colleagues who heard it from each other. Before you count evidence twice, ask where it comes from. A witness from *outside*, for example the bank, is worth more than three from the same house.

## Mock 1: the lift that vanished

*The interviewer:* “A new ranking model for our video app was better offline and passed the silent test on real traffic. In the A/B test, watching time rose by 3 percent in the first two days. Two weeks later the gain is zero, and the number of people who still use the app after a month is slightly *lower* in the test group. Explain.”

(In an **A/B test**, users are divided by lot. Group A keeps the old version and group B gets the new one. The difference is the **lift**. In a silent or **shadow** test, the new model gets copies of real requests, and nobody sees its answers.)

**What could make a gain disappear?** Take a minute and try to find four different stories before you read on.

The first is **novelty**. People click on anything new, and after some days they return to their habits. (The opposite, **primacy**, means that people first dislike a change and get used to it. It would make the curve rise, so it is ruled out here.) The second is a **feedback loop**: both models learn every night from the *common* log. After some nights the old model has learned from the videos that the new one discovered, and the two become alike. The third is a **wrong objective**: the model has learned to win clicks, with louder titles, and the users get tired. The fourth is a **broken measurement**: for example, users of group B who leave are no longer counted, so that the groups are not comparable any more. One could add a fifth, the **common supply**: creators see what works and change their videos, and both groups get them.

**The first clue.** All five can produce the same falling curve. So a longer look at the curve does not help. We need a view in which the stories look *different*. The candidate asks: “Please show me the lift by calendar day *and* by the day on which a user first saw the new version.” Such a group with a common starting day is a **cohort**. Here are two possible answers. Which story does each of them tell?

```python
# Mock 1: the same daily lift can hide two different stories.
import numpy as np
np.set_printoptions(linewidth=110)

days, groups = np.arange(1, 13), np.arange(1, 13, 3)     # first use on day 1, 4, 7, 10

def novelty(day, first):
    """The gain fades with the days since the user's own first contact."""
    return 0.5 + 5.5 * 0.5 ** ((day - first) / 2)

def copied(day, first):
    """The other arm learns from our data every third day, for everybody."""
    return 6.0 * 0.5 ** ((day - 1) // 3)

for story in (novelty, copied):
    print(story.__name__, "(columns: days 1, 4, 7, 10)")
    for first in groups:
        row = [f"{story(d, first):5.1f}" if d >= first else "    -" for d in groups]
        print(f"  first use on day {first:2d}:", *row)
```

| First contact on | Table 1: day 1 | 4 | 7 | 10 | Table 2: day 1 | 4 | 7 | 10 |
|---|---|---|---|---|---|---|---|---|
| day 1 | 6.0 | 2.4 | 1.2 | 0.7 | 6.0 | 3.0 | 1.5 | 0.8 |
| day 4 | | 6.0 | 2.4 | 1.2 | | 3.0 | 1.5 | 0.8 |
| day 7 | | | 6.0 | 2.4 | | | 1.5 | 0.8 |
| day 10 | | | | 6.0 | | | | 0.8 |

In Table 1, read along the diagonals. Everybody starts at 6.0, whenever they start. What matters is the time since the *own* first contact. This is novelty. In Table 2, read down the columns. On day 7 all have the same 1.5, also those who came yesterday. What matters is the *date*. Something happens to everybody at the same time, for example the nightly training on a common log. So the same daily average can hide two different stories, and one table separates them.

**A small calculation with a warning.** Suppose that Table 1 is true and that all four groups are equally large. The average on day 10 is $(0.7+1.2+2.4+6.0)/4=2.6$ percent. The lasting effect in this example is only 0.5 percent. The average is five times too high because new people keep coming, and they are still curious. The laboratory after Mock 14 shows the same with 200,000 users.

**The interviewer gives the real table.** It looks like Table 1: each group starts at about 3 percent and ends near zero. (Few new users came in the second week, so the daily average went to zero as well.) *A common wrong turn now:* “So it was novelty. The model does no harm. Keep it.” This ignores half of the complaint. Novelty explains why a gain disappears. It cannot explain why people *leave*.

So the candidate asks a second question: “What do the two groups actually see?” In group B, the share of videos with sensational titles has risen from 12 to 19 percent. “And who leaves?” The quarter of the users who watch most: among them, 0.8 percentage points fewer return. The others are unchanged. $0.25\cdot0.8=0.2$ points in total, and this is just what the interviewer meant by “slightly lower”.

**The answer in four sentences.** “Two things happened. The quick gain was mostly curiosity. Below it, the model wins short attention with loud titles, and this costs us our best users. So I do not ship it, and the repair is the objective and not the model's size.” This is an example of **Goodhart's law**: when a measure becomes a target, it stops being a good measure. Clicks went along with satisfaction as long as nobody optimized clicks.

The repair: add signs of satisfaction to the objective, such as returning on other days, answers to short surveys and “show me less of this” (Chapter 78). In the next test, each group learns only from its own log. The test runs long enough for the cohort curves to become flat. And a small group keeps the old version for months, a **holdout**, so that slow effects can be seen (Chapter 96).

*The interviewer pushes:* “We cannot test everything for months.” “No. I would keep long groups only for a few large changes. For the others, I read the fading from the cohort curves instead of waiting for its end. And I use early signs that have predicted the later result in *past* tests. Combining several such signs is called a **surrogate index** (Athey and others, 2019). It has a condition that one should say aloud: the change must act on the late result only through these early signs. Loud titles that annoy people slowly may break exactly this condition.”

**What would have caught it earlier?** A rule that an objective with clicks alone needs one opposing number, here the share of sensational titles, which was visible on the first day.

## Mock 2: offline better, online worse

This one is a game of questions. The interviewer opens with a single sentence: “The new model has a better AUC on stored data, but online, fewer people click.” Then he answers only what you ask. *(Similar questions are reported from LinkedIn, PracHub, 2026, where the online result is flat, and from OpenAI, PracHub, 2025, on a loss of accuracy after a deployment, in our wording.)*

(The **AUC** is the probability that a clicked example gets a higher score than one that was not clicked. **Offline** means: on stored data. **Online** means: with real users.)

Before you ask, think of the suspects. The *inputs* may differ between training and service, which is called **training–serving skew**. The *evaluation* may be biased: the stored data show only what the old model chose, and the new one shows other things. The *metric* may not fit: AUC looks at all pairs, but people see three places, and an auction also needs correct probabilities (**calibration**). An input may *know the future* in the stored data, which is **leakage**. Or the new model is slower, and some requests get an emergency answer. Which question would you ask first?

| The candidate asks | The interviewer answers |
|---|---|
| How large are the two groups, and how large is the loss? | 500,120 and 499,880 users. Clicks: 4.00 % old, 3.80 % new |
| How often does each arm give the emergency answer? | Old 0.2 %, new 6 %. The new model often exceeds its 120 ms |
| For the same requests, do the inputs in the service agree with those in the training table? | All except “hours since the last visit”. It differs in 40 % of the requests |
| How does it differ? | It is always 60 times too large |
| How many people click in each part of the new group? | Emergency answer 2.5 %. Wrong input 3.3 %. Everything in order 4.27 % |

Two answers are hits. The group sizes are fine (with a million users, chance alone makes differences of a few hundred). The factor 60 tells the story by itself: one app version sends minutes instead of hours. And 6 percent emergency answers is a second, independent fault. Which one matters more?

**The decisive calculation.** In the old group, each of the three parts would have about 4.0 percent clicks. (We checked this in the control group for the same app versions.) The parts have the shares 6, 37.6 and 56.4 percent.

| Part of the traffic | Share | New minus old | Contribution in points |
|---|---|---|---|
| Emergency answer | 0.060 | 2.5 − 4.0 = −1.5 | −0.09 |
| Wrong unit | 0.376 | 3.3 − 4.0 = −0.7 | −0.26 |
| In order | 0.564 | 4.27 − 4.0 = +0.27 | +0.15 |
| Together | 1.000 | | −0.20 |

The sum is exactly the loss that we want to explain. And the last row contains the good news: where everything works, the new model *is* better. So we should not throw it away.

**How do we confirm it without users?** Take stored requests and score them four times: both models, each with the inputs of the training table and with the inputs that were really served.

```python
# Mock 2: a better model meets a broken input. Four scorings of the same requests.
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

rng = np.random.default_rng(10202)
n = 60_000
taste = rng.normal(size=n)                       # how well the item fits the user
recent = rng.exponential(1.0, size=n)            # hours since the user's last visit
chance = 1 / (1 + np.exp(-(-2.2 + 1.0 * taste - 0.9 * recent)))
click = rng.random(n) < chance

def table(recency, with_recency):
    return np.c_[taste, recency] if with_recency else taste[:, None]

train, test = slice(0, 40_000), slice(40_000, None)
old = LogisticRegression().fit(table(recent, False)[train], click[train])
new = LogisticRegression().fit(table(recent, True)[train], click[train])

# The training table has hours. For 40 percent of the live requests, the service
# sends minutes (one app version). The old model does not use this input.
served = np.where(rng.random(n) < 0.4, recent * 60, recent)

for label, recency in (("inputs from the training table", recent),
                       ("inputs that were really served", served)):
    a = roc_auc_score(click[test], old.predict_proba(table(recency, False)[test])[:, 1])
    b = roc_auc_score(click[test], new.predict_proba(table(recency, True)[test])[:, 1])
    print(f"{label}: AUC old {a:.3f}, new {b:.3f}")
different = ~np.isclose(served, recent)
ratio = served[different] / recent[different]
print(f"rows that differ: {different.mean():.1%}, ratio between {ratio.min():.1f}"
      f" and {ratio.max():.1f}")
```

| Inputs | Old model, AUC | New model, AUC |
|---|---|---|
| From the training table | 0.758 | 0.795 |
| Really served | 0.758 | 0.645 |

This cross of two causes is one of the most useful tools of the chapter, and you will meet it again. The old model does not care, because it never used the hours. The new one is better with clean inputs and much worse with the served ones. So the fault is neither “the model” nor “the data”, but their meeting.

*Wrong turns.* “Train again with more data” would hide the fault: the training table is correct, so the next model would have the same problem. “The offline evaluation is biased by the old model” is a serious general concern (Chapter 96), but here it predicts a loss everywhere, not only where the unit is wrong. And “offline tests are useless” is the wrong lesson. The test was right about the model and had never seen the service.

**Repair and prevention.** Store the inputs that were really served, and train on these (Chapter 73). Before each start, score a sample of live requests in the service and offline, and demand that the two scores agree. Apply the time limit of 120 ms already in the shadow test. And judge a ranker also by the first places and by its calibration.

## Mock 3: serving cost is ten times too high

*The interviewer:* “Quality is excellent, but the model costs one million euros per month to run. The budget is 100,000. Redesign it without losing much quality.”

Here nothing is broken. The search is for *where the money goes*, and the most common mistake is a calculation that looks impressive. Listen to a candidate:

“I put a cheap model in front, so that only 400 instead of 2,000 candidates reach the expensive one. That is a factor of 5. I train a smaller model on the answers of the large one, a third of the work: a factor of 3. I calculate with 8 instead of 16 bits, which gives a factor of 1.5. Together $5\cdot3\cdot1.5=22.5$. Done, with a reserve.”

What is wrong? Find it before you read on.

**The whole bill.** The factors apply only to the work of the ranking model. The candidate has never asked what else is on the bill.

| Item | Now, euros per month | After the three steps |
|---|---|---|
| Accelerators for the ranker | 700,000 | $700{,}000/22.5\approx31{,}000$ |
| Reading inputs from the feature store | 200,000 | 200,000 |
| Search, network, logs | 100,000 | 100,000 |
| Together | 1,000,000 | 331,000 |

So the factor is not 22.5 but 3. This is **Amdahl's law**: what you do not speed up decides in the end. If a share $s$ of the bill is not touched and the rest becomes $k$ times cheaper, the total becomes $1/(s+(1-s)/k)$ times cheaper. With $s=0.3$, even an infinitely large $k$ gives only 3.3.

**So we work on each row.** Fewer candidates also need fewer inputs: a fifth of the reads, 40,000. Of the logs we keep a sample and shorten the rest, 30,000. Now the sum is about 101,000. Almost. The accelerators are busy only 30 percent of the time, because each copy of the service waits for its own requests. Waiting a few milliseconds and answering several requests together (**dynamic batching**) and fewer copies at night bring this to 45 percent. The ranker costs $31{,}000\cdot30/45\approx21{,}000$, and the total is 91,000. We are below the budget, with a small reserve.

But the cheap model in front is not free either. If it needs a hundredth of the work of the large one per candidate, it does $2{,}000\cdot0.01=20$ units, while the large one now does 400. That is 5 percent more. Good that we asked.

**Another large lever hides in the structure.** Suppose that 60 percent of the model's work reads the history of the *user*, and only 40 percent looks at the video. For 400 candidates, the same history is read 400 times! Read it once and keep the result: $0.6+400\cdot0.4=160.6$ instead of 400 units, a factor of 2.5 without any loss of quality, if the model can be divided in this way. Some models let each candidate look into the history from the first layer on. They must be changed first.

There are still more levers. Results that are asked for again within minutes can be stored. Rankings for heavy users can be prepared at night. The app can ask less often. Logged-out visitors and robots can get the cheap model. One picks those that hit the largest row of the bill.

**What does it cost in quality?** Do not promise “almost nothing”. Measure each step alone against the original, and then all together, because their errors can add up or overlap. For the cheap model in front, ask how many of the original top 10 are still among its 400. For the small model, compare the lists of both. Then test the *complete* new path with real users.

*The interviewer pushes:* “The small model lost 3 percent.” “Then I look at how it was trained. It should learn from the *scores* of the large model, on the candidates that it will really see in production, and not only on items that were once clicked. If this does not help, I spend the reserve differently: the small model orders the 400, and the large one only the best 50. And if nothing helps, I show the owners a curve of cost against quality. Which point is right is a business decision.”

**What would have caught it earlier?** A line in the design document: cost per thousand requests, for every item of the bill, before the first training.

## Mock 4: the scaling run that does not scale

*The interviewer:* “A model with 200 billion parameters trains correctly on 64 GPUs. On 1,024 GPUs, we get 2.5 times the speed instead of 16 times. The total batch has remained the same.”

A **step** is one round of training: each GPU calculates its part of the batch, then all exchange their results, and everybody waits for the slowest. The batch is fixed, so with 16 times as many GPUs each one has a sixteenth of the work.

The list of suspects is long, and Chapter 98 explains each of them. The exchange between machines may dominate, because the network between machines is roughly ten times slower than the connections inside one. The model may be divided unfavourably. One slow machine, a **straggler**, may stop all. The data may arrive too slowly. Saving may block. A network setting may be wrong. A weak answer now recites this list. A strong one asks for *three more measurements*: “Do you also have 128, 256 and 512?”

| GPUs | Seconds per step | Speed compared with 64 |
|---|---|---|
| 64 | 1.45 | 1.00 |
| 128 | 0.95 | 1.53 |
| 256 | 0.71 | 2.04 |
| 512 | 0.61 | 2.39 |
| 1,024 | 0.57 | 2.55 |

**Your turn.** Is there one place where it breaks, or does it get worse smoothly? A sudden step would point to a border, for example the first time that the job crosses to another part of the network. Here it is smooth. So assume the simplest formula: a part that is shared by all GPUs, and a part that does not become shorter:

```math
t(N)=\frac aN+b .
```

Two measurements are enough to find both numbers. Subtract the last row from the first: $a\thinspace (1/64-1/1{,}024)=1.45-0.57=0.88$. The bracket is 0.01465, so $a=60$. Then $b=1.45-60/64=0.51$ seconds. Test it on a row that we have not used: $t(256)=60/256+0.51=0.74$. Measured was 0.71. Good enough.

So half a second per step does not shrink. Even with infinitely many GPUs, a step would take 0.51 seconds and the speed would never exceed $1.45/0.51=2.8$ times. The “mystery” of 2.5 is explained, and we do not need to blame a broken cable. But what *is* the half second?

**The second clue.** We ask for one step on 1,024 GPUs, divided into parts. Calculating takes 0.07 s, and this includes waiting for the slowest. The exchange takes 0.50 s. All ranks arrive within a few milliseconds. (A **rank** is one numbered process, usually one per GPU.) Of the 0.50 s, about 0.20 are the transport of the bytes. The other 0.30 grow with each doubling of the machines, by about 0.03 s.

Read this like a doctor. The arrivals are close together, so stragglers are innocent. The bytes have the normal speed, so the cable is innocent. A part that grows with the logarithm of the number of machines is typical of **latency**, the fixed waiting time per message, when many small messages are sent. So the gradients go out in too many small packets. (A **gradient** says for each parameter in which direction it should change.)

**Repairs, with their effect calculated.** First, collect the gradients in larger packets. Second, send them while the calculation is still running, so that they cost no extra time (**overlap**). If 80 percent of the exchange is hidden in this way, the laboratory after Mock 14 gives 6.8 instead of 2.5 times the speed. Third, and most effective: give each GPU as much work as before. Then a step takes about $1.1+0.5=1.6$ s, but it processes 16 times as much data, so the throughput is $16\cdot1.45/1.6=14.5$ times as high. This has a price. Above a certain size, the **critical batch size**, a larger batch does not learn more per step (Chapter 90). So 14.5 times the data per second is not automatically 14.5 times the learning.

*The interviewer pushes:* “Our exchange already overlaps with the calculation.” “I would like to see that in the trace. The two can compete for the same units of the chip, or the last packet may be ready only at the end.”

*And:* “One machine runs at 70 percent of the speed. How bad is that?” The usual answer is: it stops everybody, so the job runs at 70 percent, and each step takes $1/0.7=1.43$ times as long. That is right if the step consists only of calculation. Here, only 0.07 of 0.57 seconds are calculation. They become 0.10, and the step becomes about 5 percent longer. The same sick machine is a disaster at 64 GPUs and hardly visible at 1,024. Always ask which part of the time a fault multiplies.

**What would have caught it earlier?** Two runs of ten minutes on 64 and 128 GPUs, and the formula. It predicts the disappointment before anybody rents 1,024.

Other repairs belong to other clues. If the pipeline has gaps, use more small pieces per pipeline. If the job crosses a slow part of the network, keep the groups that talk most inside one machine, and use an exchange in two levels. If one machine is always late, take it out and test machines before the start. If saving blocks, save in the background. Chapters 90 and 98 calculate these cases.

## Mock 5: the better model that users dislike

You sit in a meeting. Three people want three things.

*The head of research:* “Model B beats model A on our tests, and in 56.5 percent of the comparisons people prefer its answers. It must go out.” *The head of finance:* “It costs 40 percent more to run. Its answers are 60 percent longer.” *The head of sales:* “Three large customers say that B has broken their programs. They call our tools automatically, and since the trial nothing works.” Then all look at you. *Should we ship it?*

This is a diagnosis too. Under the word “better”, four different things have been mixed: quality, length, cost and compatibility. Pull them apart, and most of the quarrel disappears.

**Is it better, or only longer?** People often like long answers, and so do models that act as judges. The candidate asks for the 1,000 comparisons, divided by length.

| B's answer is | Comparisons | B preferred |
|---|---|---|
| much longer | 600 | 62 % (372) |
| about equally long | 300 | 51 % (153) |
| shorter | 100 | 40 % (40) |
| Together | 1,000 | 56.5 % (565) |

Look at the middle row. When the length is equal, the advantage has nearly vanished: 51 percent. With 300 comparisons, chance alone moves such a share by about $\sqrt{0.5\cdot0.5/300}\approx0.029$, or 3 points. So we have *no evidence* that B gives better answers. (We also have no evidence that it does not. For that, 300 comparisons are too few.) And note a subtlety: whether B writes long is itself decided by the question. A cleaner way asks both models for a fixed length, or fits a model of the preferences and reads it off at equal length. The authors of a well-known automatic test did the second (Dubois and others, 2024), and its agreement with a large public comparison by people rose from 0.94 to 0.98.

**What does a *solved* task cost?** The price per answer is the wrong unit, because a failed answer must be repeated or done by a person. A costs 1 and solves 70 percent: $1/0.70=1.43$ per solved task. B costs 1.4 and solves 72 percent: $1.4/0.72=1.94$. So B is 36 percent more expensive per result. Only if B solved 98 percent would both cost the same per result ($1.4/0.98=1.43$).

**What broke at the customers?** One look at a failed call: A wrote `{"tool": "search", "args": …}`, B writes `"arguments"` instead of `"args"`. A person would not notice. A customer's program does. The form of a tool call is a *contract*. It has nothing to do with quality, and no percentage of happy readers makes up for a broken contract.

**The proposal.** I would say it as a memo that can be decided on: “We do not replace A silently. B appears under its own version name, and customers choose it. A remains available until an announced date. Before the start, B must pass all tests of the tool format. This is a condition and not a wish. The team tries to shorten B's answers, by instruction or by training, and measures again at equal length. For the consumer product, where nobody parses our output, we run an experiment that measures solved tasks and returning users.”

*The interviewer pushes:* “But the tests say that B is better.” “For some users it may be. This is why I separate the groups. The average contains customers who would leave us.” *“And if B is much better in one field only?”* “Then I send the questions of this field to B and the rest to A” (a **router**, Chapter 101).

**What would have caught it earlier?** Tests of the format with each version, a table by length in each comparison, and a trial with three customers before the announcement.

### Practice tracing a regression to a request class

Here is a small variant to solve alone. After a new version of a service, the p95 latency (95 percent of the requests are faster than this) rises from 70 to 110 ms. The median is unchanged. In the same week, more *long* requests arrived. Is the version guilty or the traffic?

We need the cross of Mock 2 again. Record the requests of a day before and a day after. Play each day against each version, on the same machines, with the same number of requests per second, and count failed requests too.

| p95 in ms | Old mixture of requests | New mixture |
|---|---|---|
| Old version | 70 | 88 |
| New version | 82 | 110 |

Read the rows and columns. With the old mixture, the version costs 12 ms. With the new one, it costs 22. With the old version, the mixture costs 18. So *both* are guilty, and they make each other worse: the two single effects add up to 30, and the total is 40. The missing 10 are their **interaction**. A likely mechanism is that the new version is slower only for long requests, and there are now more of them. To test this, measure queue, preparation and model separately for short and long requests.

And what does the team on duty need tonight? A rule: if the new version exceeds the promised time with the real mixture, and the old one is known to fit, go back. Keep the recordings. If the latency falls afterwards, it may still be that the wave of long requests ended at the same moment. The recordings can tell, and the curve cannot.

## Mock 6: probabilities miscalibrated differently across regions

This mock is a matching puzzle. *The interviewer:* “Our fraud model sorts the payments well in every region. The AUC is stable. But its probabilities are wrong, and wrong in a different way in each region.”

First, why can both be true? The AUC asks only *in which order* the scores stand. If you halve all of them, the order stays, and the AUC too. **Calibration** asks something else: of all payments with a score of 5 percent, are 5 percent really fraud? The AUC cannot see this. But the bank multiplies the probability by the amount to calculate the expected loss, so a wrong scale costs money.

In this shop, fraud is known when the owner of the card complains, which can take months. A label is **mature** when there has been enough time. Here is the table. The four diseases are: A, fraud is truly more frequent here than in the training data. B, the labels are too young. C, a correction was forgotten. D, the inputs mean something different here. Which region has which disease?

| Region | Mean prediction | Fraud, by 30-day-old labels | Fraud, by 120-day-old labels | Low scores | High scores |
|---|---|---|---|---|---|
| North | 2.0 % | 0.7 % | 2.0 % | right after 120 days | right after 120 days |
| South | 2.0 % | 6.0 % | 6.0 % | much too low | too low |
| East | 16.9 % | 2.0 % | 2.0 % | much too high | too high |
| West | 2.0 % | 2.0 % | 2.0 % | too low | too high |

**North** has disease B. There is nothing to repair in the model. Complaints simply arrive slowly there, and after 30 days only a third of them is known. If we “corrected” the model with young labels, we would break it. This is the most expensive wrong turn of the puzzle, because it feels so diligent.

**South** has A. Young and old labels agree, so the truth is known, and it is three times as high as predicted. All scores are too low.

**East** has C, and the number 16.9 gives it away. The team trained with all frauds but only a tenth of the honest payments, because there are so many of them. In such a training set, fraud is not 2 percent but $0.02/(0.02+0.1\cdot0.98)=0.169$. The model learned this world correctly. Afterwards one must convert the scores back, and the service in the East does not do it (Chapter 81).

**West** has D. The average is right, and still low scores are too low and high ones too high. A wrong base rate cannot produce this, because it moves all scores in the same direction. Here the inputs have a weaker connection with fraud than elsewhere, so the model is too sure of itself.

**The correction for the South, by hand.** Take 10,000 payments as in the training data, 200 of them fraud. A certain warning sign is present for 120 of the 200 frauds (60 percent) and for 490 of the 9,800 honest payments (5 percent). So among payments with the sign, $120/610=19.7$ percent are fraud, and this is what the model says. In the South, 600 of 10,000 payments are fraud. If the frauds *look* the same as elsewhere, the sign is present for 360 of them, and for 5 percent of the 9,400 honest ones, 470. So the right probability is $360/830=43.4$ percent.

Nobody has to count again for every sign. Look at the odds, fraud to honest. In training they were $120/490$, in the South $360/470$. The frauds became $0.06/0.02$ times as frequent, the honest $0.94/0.98$ times. So each odds is multiplied by the same number, 3.13. Now with letters. Let $p$ be the old probability, $\pi$ the base rate in training and $\pi'$ the new one:

```math
\frac{p'}{1-p'}=\frac{p}{1-p}\cdot\frac{\pi'/\pi}{(1-\pi')/(1-\pi)}
\qquad\text{and therefore}\qquad
p'=\frac{\dfrac{\pi'}{\pi}\,p}{\dfrac{\pi'}{\pi}\,p+\dfrac{1-\pi'}{1-\pi}\,(1-p)} .
```

Check: $0.197/0.803=0.245$, times 3.13 is 0.766, and $0.766/1.766=0.434$. This is the **prior-shift correction** (Saerens and others, 2002). It holds under one condition, and we used it above: a fraud in the South must look like a fraud elsewhere. Only its frequency may differ. The laboratory after Mock 14 checks the formula on 400,000 artificial payments. For the East the same formula works, with $\pi=0.169$ and $\pi'=0.02$.

**And the West?** There the formula does not help. We need fresh, mature labels from this region and fit a small function that maps the old score to the right probability. **Platt scaling** fits two numbers, a shift and a slope, and a slope below 1 makes a model that is too sure of itself more modest. **Isotonic regression** fits any rising staircase and needs more data. A small region with 40 frauds would get a wild curve of its own. So we mix it with the common one: with $n$ frauds of its own, the region's curve gets the weight $n/(n+k)$, for example with $k=200$. Then 40 frauds get a weight of 17 percent, and 2,000 get 91 (Chapter 11).

**What would have caught it earlier?** A calibration table per region, with mature labels only, and an alarm on “observed divided by predicted”. The AUC curve on the wall of the office could have stayed flat for ever.

## Mock 7: a sudden drop after a holiday

*The interviewer:* “Our model predicts purchases. In late November its quality fell sharply, and it has not recovered. My colleagues say it is Christmas.”

The colleagues may be right. How would you show it, or refute it? Think of the natural comparison before you read on.

Not last week. *Last year*. If it is the season, it was there before, and it went away again. We divide the purchases that happened by the purchases that were predicted. The value 1 means that the model is right. We line up the weeks around the large discount day in both years:

| Week, relative to the discount day | −2 | −1 | 0 | +1 | +2 | +3 |
|---|---|---|---|---|---|---|
| Last year, observed ÷ predicted | 1.00 | 1.01 | 1.33 | 1.08 | 1.01 | 1.00 |
| This year, observed ÷ predicted | 1.01 | 1.00 | 1.35 | 1.30 | 1.21 | 1.20 |
| This year, input “old price” is empty | 0.5 % | 0.5 % | 3 % | 30 % | 30 % | 30 % |

The peak in week 0 is the same in both years. People buy more on that day than the model expects. That *is* the season, and it accounts for 1.33 of the 1.35. But last year the curve was back at 1.01 after two weeks. This year it stays at 1.20. So we have two stories: the season explains the *drop*, and something else explains why there is *no recovery*. The third row suggests what.

**Check it.** Divide week +3 by whether the input is present. With the old price, observed ÷ predicted is 1.00. Without it, 1.67. The mixture is $0.7\cdot1.00+0.3\cdot1.67=1.20$. (We assume here that both parts have equally many predicted purchases.) So the empty input explains everything that is left. It also fits week +1, where the end of the season and the empty input come together: $1.08\cdot1.20=1.30$.

Why did nobody repair it? The interviewer smiles: “There was a **code freeze**. From 20 November to 5 January, nobody may change programs, so that the shop does not break during its best weeks. A supplier changed a file at the end of the discount week. The repair was finished two days later, and it is waiting.” A rule against damage has kept the damage alive. The repair is to define exceptions in advance: what counts as serious, who may allow a change, and how it is tested.

*A question that separates good from very good candidates:* “The model learns again every night from the last seven days. Could the *training* be the cause?” It is a fine suspect. What trace would it leave? On the discount day 5 percent of the visitors buy, normally 3 percent. A few days later, three of the seven days are discount days, and the model believes in $(3\cdot5+4\cdot3)/7=3.86$ percent. Reality is 3. So the predictions would be too *high*, and observed ÷ predicted would be $3/3.86=0.78$. We see 1.20, the opposite direction. This suspect is innocent, and one could say so without a single experiment, because we asked for the *sign* of the error.

**Repairs for next year.** The model gets inputs that explain the season, such as “days until the discount day”, the size of the discount and whether a promotion is running, and it learns from several years. Recent days count more, but not alone. Alarms compare with the same week of the last year and not only with last week, so that a normal Christmas is quiet and a broken file is loud. And an input that is suddenly empty in 30 percent of the rows gives an alarm of its own, on the first evening.

## Mock 8: a retrieval-augmented assistant got worse after an index update

*The interviewer:* “Our assistant looks up documents before it answers. We have changed to a better embedding model and calculated the vectors of all documents again. Since then the answers are bad.”

An **embedding model** turns a text into a list of numbers, a vector, so that texts with similar meaning point in similar directions. The **index** holds the vectors of all documents. The question becomes a vector too, and the nearest documents are given to the language model. Chapters 82 and 88 build such a system.

**The most frequent cause, on paper.** Let the old model use two directions: the first means “animals”, the second “taxes”. A text about cats is $(1,0)$ and a tax form is $(0,1)$. The question “What do kittens eat?” is $(0.95,\thinspace 0.31)$. The dot product gives 0.95 with the cat text and 0.31 with the tax form. Right.

The new model is just as good, but it has learned its own directions: what was $(x,y)$ is now $(y,-x)$. The cat text becomes $(0,-1)$ and the tax form $(1,0)$. If the question is embedded by the new model as well, it becomes $(0.31,-0.95)$, and the products are again 0.95 and 0.31. Nothing is lost. But suppose that somebody forgot to update the service, and the question still comes as $(0.95,\thinspace 0.31)$. Now the cat text gets $-0.31$ and the tax form 0.95. The assistant explains the tax return to a kitten, with great confidence.

The two models are each consistent in themselves. Mixed, they are meaningless. And nothing crashes, because both lists have the same length.

```python
# Mock 8: two embedding models that are both good, and what happens if they mix.
import numpy as np

rng = np.random.default_rng(10208)
dim, docs, queries = 64, 5_000, 500
meaning = rng.normal(size=(docs, dim))
wanted = rng.integers(0, docs, size=queries)
asked = meaning[wanted] + 2.2 * rng.normal(size=(queries, dim))

unit = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
turn, _ = np.linalg.qr(rng.normal(size=(dim, dim)))      # a random rotation

old_model = lambda x: unit(x)
new_model = lambda x: unit(x @ turn)

def test(query_vectors, index):
    score = query_vectors @ index.T
    top = np.argsort(-score, axis=1)[:, :10]
    found = (top == wanted[:, None]).any(axis=1).mean()
    return found, score.max(axis=1).mean()

for label, q, d in (("old query, old index", old_model, old_model),
                    ("new query, new index", new_model, new_model),
                    ("old query, new index", old_model, new_model)):
    found, best = test(q(asked), d(meaning))
    print(f"{label}: found in the top 10 {found:.3f}, mean best score {best:.3f}")

# A bridge: learn the rotation from 1,000 documents embedded by both models.
u, _, vt = np.linalg.svd(old_model(meaning[:1000]).T @ new_model(meaning[:1000]))
found, best = test(old_model(asked) @ (u @ vt), new_model(meaning))
print(f"old query with a bridge, new index: {found:.3f}, {best:.3f}")
```

| Question by | Index by | Found among the first 10 | Mean best score |
|---|---|---|---|
| Old model | Old model | 0.716 | 0.474 |
| New model | New model | 0.716 | 0.474 |
| Old model | New model | 0.000 | 0.440 |
| Old model with a bridge | New model | 0.716 | 0.474 |

Look at the last column. One often reads that a mixture is recognized by strange similarity scores. Here the best score falls only from 0.474 to 0.440, because among 5,000 random vectors one always finds something that is similar by chance. An alarm on the scores would probably sleep. An alarm on “is the known right document found?” rings at once. (The program uses artificial vectors, and the new model is an exact rotation of the old one. Real models differ in more complicated ways, so a bridge is worse than here.)

**The other suspects, and how to separate them.** Four more things are often changed on the same day. What clue belongs to each? Cover the right column first.

| Suspect | Clue |
|---|---|
| The texts were also cut into other pieces (**chunks**) | Both encoders fit together, but answers that need two sentences from one paragraph fail |
| Documents are missing, because one source failed during the rebuild | Count documents per source in both indexes. One source has 0 |
| The new model is worse on *our* texts, although it is better on public tests | Everything fits together, all sources are complete, and recall on our own test questions is still lower |
| The lengths of the vectors | Long vectors win everywhere |

The last one deserves a line of arithmetic. The new model expects that the *direction* is compared (cosine). The index calculates the plain product, and nobody has brought the vectors to length 1. Document 1 has a cosine of 0.9 and length 1: product 0.9. Document 2 has a cosine of 0.5 and length 3: product 1.5. The worse one wins, and it will win for very many questions.

**What I would do.** *“First I send the traffic back to the old pair of index and question model, if it still exists. Then I take 200 questions of which we know the right document, and measure for old and new how often it is among the first ten. I compare the version of the question model with the version written into the index, and count the documents per source.”* These are three checks of a few minutes, and they separate all five suspects.

**Prevention.** Model and index are *one* release with one version number, and the service switches both by a single pointer. The switch happens only if the known questions pass. The old pair stays for some days.

## Mock 9: fraud losses rise while the model's metrics look fine

*The interviewer:* “Our fraud model is as good as ever. Precision and recall on labelled payments have not moved. But this month we have lost twice as much money to fraud.”

Treat this one like an accountant. Money is a product, so write the product down before you form any theory:

```math
\text{loss}=\text{payments}\times\text{share of fraud}\times\text{share that passes}\times\text{mean amount} .
```

| Factor | Last month | This month | Ratio |
|---|---|---|---|
| Payments | 10,000,000 | 10,000,000 | 1.00 |
| Share of fraud | 0.10 % | 0.12 % | 1.20 |
| Share of it that passes the model | 30 % | 33 % | 1.10 |
| Mean amount of a passed fraud | 100 € | 150 € | 1.50 |
| Loss | 300,000 € | 594,000 € | 1.98 |

Which factor carries the most? Ratios multiply, so compare their logarithms: $\ln1.2=0.18$, $\ln1.1=0.10$ and $\ln1.5=0.41$, together 0.68. So the amount carries about 59 percent of the increase, the frequency 27 and the share that passes 14. The thieves have not become much more numerous. They steal *more per theft*.

**So why did the metrics sleep?** There are three reasons, and each is a lesson.

First, precision and recall count *cases*, and the bank loses *euros*. Suppose that there were 100 small frauds of 100 euros and 5 large ones of 4,000. The model catches 90 small ones and no large one. Recall by cases is $90/105=86$ percent, which looks fine. Recall by money is $9{,}000/30{,}000=30$ percent.

Second, the labels are old. A complaint may take 60 days, so the team evaluates payments from two months ago. The new trick did not exist then. The table on the wall is correct, about a world that has passed.

Third, the model chooses its own examination. Payments that it blocks never get a label, because nobody can complain about a payment that did not happen. So nobody knows how many of the blocked ones were honest, and in regions where everything is blocked the metrics say nothing. This is **selective labelling** (Chapter 81).

**Now find the hole.** Ask for the loss by product, shop, payment method and device, *in euros*. The interviewer answers: “Gift cards, bought in amounts between 140 and 190 euros. 70 percent of the additional loss.” Until spring, the shop sold cards only up to 100 euros. So the model has hardly ever seen such purchases, and it gives them a low score. This is not a fault in the model's calculation. It is a new product for which nobody trained it, and attackers who noticed it before we did.

*Wrong turn:* “Lower the threshold.” Then the model blocks more of everything, honest customers pay the price, and the gift cards still pass, because their score is far below the threshold.

**The repair has two speeds.** Tonight, a simple rule: large gift cards from new accounts wait for ten minutes and a confirmation. Rules are quick, and thieves will find a way around them, so each gets an expiry date. In the next weeks, the model is trained again with the new product and with *early* signs, such as calls to the hotline, instead of waiting for complaints. A small random share of the borderline payments is let through or checked by people, so that we also learn about the region that we normally block. And the wall gets a new table: loss in euros, by segment, per day.

A colleague asks whether one could find such clusters without labels. Yes, partly. A search for groups of payments that have suddenly become dense would have shown “gift cards of about 150 euros” in the first week. It cannot say whether this is a theft or a birthday season. It says where a person should look.

## Mock 10: recommendations collapsed into a few topics

Here the interviewer plays the sceptic. He is not hiding a bug. He does not believe that there is a problem.

*“In the last six months, our feed has become narrower. Each user sees fewer topics, and new authors are hardly shown. But engagement is flat. Users get what they want. Why should I care?”*

“That may be so. Two stories fit these facts. In the first, people have a few interests, and we have learned them. In the second, we have shown a few topics, people clicked on what was there, and we have learned *our own choice*. The curve of the topics looks the same in both. May I show you with a small example?”

**The loop, by hand.** A user has two interests. She would click on 12 percent of the texts about football and on 14 percent of those about cooking. The feed starts with 10 views of each. By chance, football gets 2 clicks and cooking 1. The estimates are 20 and 10 percent. The feed shows what looks best, football. From now on it learns much about football: after 1,000 views the estimate is close to the true 12 percent. And cooking? It stays at 10 views and 1 click, 10 percent, for ever. The estimate is below the truth, cooking would be the better choice, and nothing will ever correct it. The system is not stupid. It is blind in a place where it has decided not to look.

**The loop, for 2,000 users.** The program gives each user ten topics with different true click rates. Each round shows 20 texts, mostly from what looks best. The three feeds differ only in how many texts are chosen by lot. In round 31, everybody's interests change.

```python
# Mock 10: a feed learns only from what it has shown. Tastes change once.
import numpy as np

def feed(explore, rounds=60, users=2_000, topics=10, shown=20, seed=10210):
    rng = np.random.default_rng(seed)
    # The true click rates.
    likes = 0.02 + 0.18 * rng.random((users, topics)) ** 2
    clicks, views = np.full((users, topics), 0.8), np.full((users, topics), 10.0)
    history = []
    for t in range(rounds):
        if t == 30:                          # every user finds new interests
            likes = 0.02 + 0.18 * rng.random((users, topics)) ** 2
        weight = (clicks / views) ** 8                   # prefer the seemingly best
        share = weight / weight.sum(axis=1, keepdims=True)
        share = (1 - explore) * share + explore / topics
        n = rng.multinomial(shown, share)
        clicks += rng.binomial(n, likes)
        views += n
        entropy = -(share * np.log(share)).sum(axis=1)
        history.append((np.exp(entropy).mean(),
                        (share * likes).sum(axis=1).mean(),
                        likes.max(axis=1).mean()))
    return np.array(history)

print("round            1    30    31    60")
for explore in (0.0, 0.1, 0.3):
    h = feed(explore)[[0, 29, 30, 59]]
    print(f"explore {explore:3.0%}: topics", np.round(h[:, 0], 1),
          "click rate", np.round(h[:, 1], 3))
print("possible click rate:", np.round(h[:, 2], 3))
```

| Share by lot | Topics per user: round 30 | Click rate: round 30 | 31 | 60 |
|---|---|---|---|---|
| 0 % | 1.4 | 0.152 | 0.081 | 0.117 |
| 10 % | 2.4 | 0.146 | 0.081 | 0.124 |
| 30 % | 4.3 | 0.133 | 0.080 | 0.116 |
| Best possible | | 0.170 | 0.169 | 0.169 |

(“Topics per user” is the **effective number** of topics. Take the shares $p_i$ of the topics, calculate the entropy $H=-\sum_i p_i\ln p_i$, and take $e^H$. If four topics have equal shares, the result is exactly 4. With shares of 0.7, 0.1, 0.1 and 0.1 it is $e^{0.94}=2.6$.)

Read it honestly, also against yourself. As long as the world stands still, the feed without chance is the *best*: 0.152 against 0.146. The sceptic has a point. After the change it recovers more slowly, and at the end it is behind. So a small share of chance is an insurance: we pay a little every day in order to notice when something changes. 30 percent is too much insurance here. The right share is not a moral question, one can measure it.

*“Nice, but these are invented users.”* “Yes. For ours we need an experiment. 1 percent of the users get a feed with 10 percent of chance for eight weeks. If they click more on topics that our model considered hopeless, the second story is true. Then I look at which users return, and not only at clicks. Without such a group, no curve can decide between us.” Simulations by Chaney and others (2017) come to a similar warning: training on data that the recommender itself has caused makes users more alike without making them better off. This too was a simulation, and I would say so.

*“Suppose that you are right. What do you build?”* The original causes determine the repair. If chance was removed in an earlier optimization, give it back and store the *probability* of each choice, so that the training can take account of it (Mock 17). If the objective knows only clicks, add satisfaction. If popular items win because they have more data, compare new items with others of the same age, and guarantee each new author a number of first views. And avoid ten texts of the same kind in one list. A simple rule for this is **maximal marginal relevance** (MMR): choose next the text with the largest value of

```math
\lambda\cdot\text{relevance}-(1-\lambda)\cdot\text{similarity to the most similar text already chosen} .
```

Suppose that football text A has already been chosen. Football text B has relevance 0.9 and similarity 0.8 to A. Cooking text C has relevance 0.7 and similarity 0.1. With $\lambda=0.7$, B gets $0.63-0.24=0.39$ and C gets $0.49-0.03=0.46$. So C comes next, although B is more relevant alone. (**Determinantal point processes** do the same for a whole set at once. Chapter 78 explains them.)

**What should have been watched?** The effective number of topics per user, the share of views that go to the top 1 percent of the authors, and the time until a new author's hundredth view. None of these is a goal in itself. They are smoke detectors.

## Mock 11: a latency regression after a routine deploy

*The interviewer:* “We changed only the *definition* of one input: ‘purchases in the last 30 days’ became ‘purchases in the last two years’. Since then, the p99 of our ranking service has gone from 80 to 190 milliseconds. The p50 is unchanged.”

(The **p50** or median is the time that half of the requests stay below. 99 percent stay below the **p99**.)

Before you ask for anything: what do these two numbers alone already tell you? *How many* requests are affected, roughly?

If half of them were slower, the median would move. It did not. And if only 0.1 percent were slower, the p99 would not move either, because they would all hide in the last percent. So the affected share is probably above 1 percent and far below 50. Let us test this reasoning. In the program, requests normally take about 35 ms, and some of them need one more lookup of about 155 ms.

```python
# Mock 11: which share of slow requests moves which percentile?
import numpy as np

rng = np.random.default_rng(10211)
usual = rng.lognormal(np.log(35), 0.35, 400_000)
pick = rng.random(400_000)
print("extra lookup of about 155 ms for some requests:")
for share in (0, 0.005, 0.01, 0.02, 0.05):
    time = usual + (pick < share) * rng.normal(155, 15, 400_000)
    p50, p95, p99 = np.percentile(time, [50, 95, 99])
    print(f"share {share:5.1%}: p50 {p50:5.1f}, p95 {p95:5.1f}, p99 {p99:5.1f} ms")
```

| Share with the slow lookup | p50 | p95 | p99 |
|---|---|---|---|
| none | 35.0 | 62.3 | 79.4 |
| 0.5 % | 35.1 | 63.4 | 86.5 |
| 1 % | 35.2 | 64.6 | 151.2 |
| 2 % | 35.3 | 67.5 | **191.6** |
| 5 % | 35.8 | 122.0 | 208.3 |

The p99 is like a trapdoor at 1 percent. Two percent of slow requests explain the complaint. And one more question would settle it: “How is the p95?” If it is unchanged, we are below 5 percent.

*The interviewer:* “The p95 is 67.” “Then I expect that about 2 percent of the requests do something that the others do not. Please show me two **traces**, a normal request and a slow one.” (A trace is a list of what a single request did, and when.)

| Step | Normal request | Slow request |
|---|---|---|
| Check the request | 1 ms | 1 ms |
| Read inputs from the fast store | 6 ms | 6 ms |
| Read old purchases from the archive | not needed | 155 ms |
| Calculate the ranking | 26 ms | 27 ms |
| Put the answer together | 2 ms | 2 ms |

Who are these 2 percent? Users with long histories, whose purchases of more than 30 days ago are only in the slow archive. For everybody else, the fast store has everything. So the change of a *definition* was a change of a *path*. The words “we changed only” should make you listen more closely, not less.

**Two other stories with the same p99.** If the cache were cold because its keys got a new name, the slow requests would become fewer from minute to minute, as the cache fills. Ask for the curve since the deployment: ours is flat. And if the larger input filled the memory, the program would stop from time to time to clean up (**garbage collection**). Then *all* requests at certain moments would be slow, and not certain users all the time. So the same number has three traces: by user, by time since the start, and by moment.

**An amplifier to know.** Suppose that a request asks 20 parts of a store and must wait for all of them. If each part is slow in only 0.1 percent of the cases, at least one is slow in $1-0.999^{20}=2.0$ percent of the requests. So a rare problem in each part becomes our 2 percent. This is **fan-out**.

**The repair.** Go back now. Then calculate the new input every night for all users and put the result into the fast store. Give the call a time limit, for example 15 ms, with a harmless default if it is exceeded, and count how often this happens. (Otherwise the latency problem becomes a silent quality problem.) Fill caches before the switch. And let the first 5 percent of the traffic decide automatically: if the p99 *of one step* rises by more than 20 percent, the release stops. With 100,000 requests in this trial, 1,000 lie above the p99, enough to see it.

## Mock 12: a loss spike in pretraining

This time you get no person to ask. You get a logbook. It is three in the morning.

| Time | Step | Entry |
|---|---|---|
| 01:10 | 179,400 | Checkpoint written and verified |
| 01:52 | 179,985 | Size of the gradient, normally 0.8 to 1.2, is now 3 |
| 01:53 | 180,000 | Size of the gradient 410. The loss jumps from 1.9 to 5.7 |
| 02:10 | 180,240 | Gradient small again. The loss falls slowly, 4.1 |
| 02:55 | 180,870 | Loss 3.0. It should be 1.9 |
| 02:56 | | No alarm from any GPU. The learning rate has not changed |

*Three questions first.* What do you do now, before you know the cause? Which line is the most interesting one? And why does the loss not simply return?

**First, protect the run.** Stop, and keep the checkpoint of 01:10 safe, because an automatic cleaner may delete old ones. The most interesting line is that of 01:52. The gradient grew *before* the loss exploded. So there was about a minute of warning.

**Why one step does so much harm.** Most large models are trained with **Adam**. For each weight, Adam keeps two running averages: $m$ of the gradients $g$ and $v$ of their squares. It moves the weight by $\eta\thinspace m/\sqrt v$, where $\eta$ is the learning rate. The usual memory is $m\leftarrow0.9\thinspace m+0.1\thinspace g$ and $v\leftarrow0.999\thinspace v+0.001\thinspace g^2$. Suppose that everything was quiet, with $m=0$ and $v=1$. Now comes one gigantic gradient $g$. Then $m=0.1\thinspace g$. And $v\approx0.001\thinspace g^2$, because the old 1 no longer counts. So

```math
\frac{m}{\sqrt v}\approx\frac{0.1\,g}{\sqrt{0.001}\,g}=\frac{0.1}{0.0316}=3.16 .
```

The $g$ cancels! A gradient of 10,000 moves the weight no further than one of 1,000, because it also increases the brake. A single step is therefore at most 3.16 learning rates long. That does not sound dangerous. But $m$ forgets slowly. In the next steps it is 0.9, 0.81, 0.73 times as large, and the weight keeps moving in the same wrong direction. All steps together are $3.16\thinspace (1+0.9+0.81+\dots)=3.16/(1-0.9)\approx32$ learning rates. In normal times, the signs of the gradients change and most of the way cancels.

```python
# Mock 12: one huge gradient in Adam. How far does the weight move, and what follows?
import numpy as np

def adam(gradients, lr=1.0, b1=0.9, b2=0.999, eps=1e-8):
    m, v, moves = 0.0, 1.0, []                   # v: long at the usual size 1
    for g in gradients:
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        moves.append(lr * m / (np.sqrt(v) + eps))
    return np.array(moves), v

quiet = np.zeros(200)
for size in (1, 10, 100, 1000, 10_000):
    spike = quiet.copy()
    spike[0] = size
    moves, v = adam(spike)
    print(f"gradient {size:6d}: first step {moves[0]:.2f}, all steps together "
          f"{moves.sum():.1f}")

steady = np.ones(4000)                           # a small steady slope afterwards
steady[0] = 1000
moves, _ = adam(steady)
for step in (100, 1000, 2000, 3999):
    print(f"{step:5d} steps later, a normal gradient moves the weight by "
          f"{moves[step]:.3f} instead of 1")
```

| One gradient of size | First step | All steps together |
|---|---|---|
| 1 | 0.10 | 1.0 |
| 10 | 0.95 | 9.6 |
| 100 | 3.02 | 30.3 |
| 1,000 | 3.16 | 31.7 |
| 10,000 | 3.16 | 31.8 |

And why does the loss not come back quickly? The second part of the output answers this. The brake $v$ forgets even more slowly than $m$, over thousands of steps. 100 steps after a spike of 1,000, a normal gradient moves the weight by 0.033 instead of 1, and after 2,000 steps still only by 0.086. The model has jumped to a bad place, and there it can hardly move. So waiting is expensive. (This is one mechanism for one weight. Clipping, which limits the gradient *before* it reaches Adam, weakens it. Researchers are still arguing about how spikes begin. Bai and others, 2025, see the origin in a $v$ that has become too small. Takase and others, first in 2023, see it in the growth of the gradients inside the layers.)

**What was the cause?** We have a checkpoint and the numbers of the batches, and the data loader can deliver them again exactly. So we can repeat the accident. Which four repetitions would you choose?

| Repeat from the checkpoint | If the spike appears | If it does not appear |
|---|---|---|
| Same data, same machines | The accident can be repeated | It was an intermittent fault or a race. Repeat several times |
| Same data, other machines | Hardware is innocent | Test the old machines, above all if the first row had a spike |
| Without the suspicious batches | They are not needed for it. The state of the optimizer is suspect | They are needed |
| Same batches, from a *much* earlier checkpoint | The batches alone are enough, for example broken text | The batches hurt only a model in this state |

The last row surprises most candidates. “Bad data” and “unstable training” are not alternatives. The team of PaLM, a model with 540 billion parameters, reported about 20 spikes during its training. They went back about 100 steps, skipped 200 to 500 batches, and the spike did not come again. But when they gave the same batches to an earlier state of the model, there was *no* spike. They concluded that it takes a certain batch *and* a certain state (Chowdhery and others, 2022, section 5.1). It is Mock 2 again: a meeting of two causes.

In our story: with the same data on other machines, the spike returns. Without batch 180,000 it does not. From step 100,000 on, the same batch does no harm. We read the batch: a file in which one line is repeated 30,000 times. It is strange but not forbidden, and the model, whose attention scores had grown in the last weeks, could no longer bear it.

**The repair.** Continue from 179,400 without this file. That costs $180{,}870-179{,}400=1{,}470$ steps, about 105 minutes of work. Search the rest of the data for similar files. If it happens again, the state needs a cure too: normalize queries and keys before the attention (**QK normalization**), add a small penalty that keeps the output scores in place (**z-loss**), or lower the learning rate (Chapter 90). Wortsman and others (2023) show that several of these instabilities can be provoked in *small* models with a high learning rate, so remedies can be tested cheaply. And one builds the alarm for 01:52: if the gradient is three times its usual size for 15 steps, pause and save.

**What if it had been the hardware?** A chip can calculate wrongly without any message. This **silent data corruption** has been studied with real defective machines (Ma and others, 2025) and by planting faults (Altenbernd and others, 2026). Both report that it can cause spikes, and the second reports that calculating the last step again, as soon as something looks wrong, effectively limits the damage. This is why “same data, other machines” is in the table although no alarm was raised.

## Mock 13: a suspiciously large evaluation jump

*The interviewer:* “Our new checkpoint has improved from 41 to 68 percent on a well-known test of reasoning. The other tests moved by one or two points. The press release is ready. Do you sign it?”

Not today. A good jump and a false one look alike on this one test, and only one of them can also explain why nothing else moved. Here are five pieces of evidence that the candidate collects. For each one, decide before you read on: does it point to **contamination** (questions or answers were in the training data), to a changed *measurement*, to a real improvement, or to nothing?

| | Evidence |
|---|---|
| 1 | Two related tests of reasoning moved by +1 and −0.5 points |
| 2 | The evaluation program has the same version, prompt and marking as before |
| 3 | 45 percent of the questions have a very similar text in the new training data. It came from a set of synthetic exercises |
| 4 | On these 45 percent, the model solves 97 percent. On the others, 44 |
| 5 | On 200 newly written questions of the same kind, the old model solves 40 percent and the new one 43 |

Number 1 speaks against a real improvement, which should also help related tests. Number 2 rules out the measurement. (It is worth checking first, because it is so cheap. A new rule for extracting the final answer can bring ten points overnight.) Number 3 makes contamination possible, and possible is not yet proved. Many models have seen questions without learning the answers. Number 4 is the decisive one, and number 5 confirms it from outside.

**Does it explain the size?** $0.45\cdot97+0.55\cdot44=43.7+24.2=67.9$. Yes, the whole 68. One could even have *predicted* the share without any search. Suppose that seen questions are solved in about 97 percent of the cases and unseen ones in 43. Then $97c+43(1-c)=68$ gives $c=25/54=46$ percent. If the search had found only 5 percent of similar texts, I would know that something else is still hidden.

**What do we write?** “The 68 percent is not valid. The model has probably improved by about 3 points on new questions.” And even these 3 points are uncertain: with 200 questions, each of the two shares varies by about 3.5 points by chance. (A comparison question by question would be sharper.) Then the questions go out of the training data, together with their paraphrases. Searching for identical text is not enough. Yang and others (2023) showed that rephrased or translated test questions pass the usual filter, and that a model with 13 billion parameters trained on them reaches the level of GPT-4 on the test.

**This happens to the best.** Zhang and others (2024) wrote 1,000 new school exercises in the style of a famous test, and some families of models lost up to 8 percent of accuracy, while many of the strongest models showed hardly any loss. In February 2026, OpenAI announced that it would no longer report results on SWE-bench Verified, a test with 500 real programming tasks. All the leading models that they examined could recall parts of some tasks or solutions. And of 138 tasks that a strong model did not solve reliably, 59.4 percent had flaws in the tests or the description. So such a number can be wrong in *both* directions: too high because the tasks are known, and too low because right answers are rejected.

### A score rises when documents are counted by chunk

A smaller case with the same moral. A search system is judged by documents. There are 80 easy and 20 difficult ones, and the model is right on all easy ones and on none of the difficult ones. That is $80/100=80$ percent. After a new version of the pipeline, the screen shows 94 percent. But if we ask the same questions again, the answers are *word for word the same*. How can this be?

If the answers have not changed, the counting has. The new pipeline cuts documents into pieces, and each piece inherits the mark of its document. Each easy document became 4 pieces, each difficult one stayed whole. Now there are $4\cdot80=320$ right records among $320+20=340$, and $320/340=94.1$ percent.

```python
from fractions import Fraction

document_accuracy = Fraction(80, 80 + 20)
chunk_accuracy = Fraction(4 * 80, 4 * 80 + 20)
assert document_accuracy == Fraction(4, 5)
assert chunk_accuracy == Fraction(16, 17)
```

What do we count? This question belongs at the beginning of every diagnosis. Here, one groups by document number and compares the mark of each document before and after. All agree, and the case is closed. Counting pieces is not wrong in itself. It tells *where* evidence was found. But then a rule must say when a *document* counts as right, for example only if all necessary passages were found. And both numbers get different names, so that nobody compares them again.

## Mock 14: an agent that succeeds in evaluation and fails for users

*The interviewer:* “Our programming agent solves 70 percent of the tasks in our internal test. Users say that it fails at almost everything they really need. Who is right?”

Probably both. They mean different things by “task” and by “solved”. So do not discuss it, go and look. With the permission of the users, the candidate takes 100 real sessions and reads them. This is the whole trick of this mock, and surprisingly few people propose it. He sorts them by the *first* thing that goes wrong, because everything after it is a consequence.

| First problem | Of 100 sessions | In the internal test? |
|---|---|---|
| The request was unclear, and the agent guessed instead of asking | 31 | Never. All tasks are precise |
| A tool, a password or a package was missing | 17 | Never. Everything is installed |
| It did not find the right place in a large program | 14 | Rarely. The test programs are small |
| The program ran, but the user rejected it: too long, wrong style, breaks another part | 12 | Not counted. Passing the tests is enough |
| Solved | 26 | |

So 26 percent against 70. Can we explain the gap? Pass through the table like through a funnel. 69 of 100 requests are clear enough. In 52 of these the environment works. In 38 of these it finds the place. 26 are accepted. Now ask for the share *under the conditions of the test*: a clear request and a working environment. That is $38/52=73$ percent, if we count “found and running” as solved, as the test does. And this is almost the 70. The internal test is honest about the piece that it measures. It measures the easy piece.

**One more check** separates “the tasks are different” from “the surroundings are different”. Take 30 real requests and put them, rewritten precisely, into the test environment. Take 30 tasks of the internal test and let them run in a copy of a real customer's environment. If the first group is solved and the second fails, the surroundings are the problem. It is the cross of Mock 2 once more.

**Is there also self-deception?** The team has chosen its best of 40 versions with the same 100 tasks. The best of many equal candidates looks better than it is (Mock 16 calculates this). So some of the 70 percent is luck of selection, and tasks that were never used for choosing will show how much.

A published study found the difference between “passes the tests” and “people accept it” for a public test as well. In March 2026, METR let four maintainers of three open programs judge 296 solutions by AI systems. On average, the share that they would have accepted was 24 percentage points below the share that passed the automatic tests. The study corrects for the fact that the maintainers also rejected about a third of the solutions written by *people*. It covers few programs, and the AI systems had only one attempt without feedback. The authors do not conclude that the systems could not do better.

**The repair** follows the table from the top. The agent must learn to ask, so training and test need unclear tasks in which asking is right, and a rule for when a question is annoying. Before it begins, it checks whether tools and rights are there, and says what is missing. The test gets tasks from real sessions, renewed each quarter, and one part is locked away and used only for the final decision. And in the product, we measure what counts for the user: was the change accepted, and is it still there after a week, or did somebody quietly undo it? (Chapters 92 and 95.)

## Implementation laboratory

Three of the mechanisms can be calculated completely. The first part of the program builds the scaling model of Mock 4, the second the fading curiosity of Mock 1, and the third the correction of Mock 6. In the first part, look at how the four ingredients are put together: calculation divided by the number of GPUs, bytes, messages, and the slowest of all.

```python
import numpy as np
rng = np.random.default_rng(102)

# 1. Scaling: per-step time = compute/N + exposed communication + straggler wait.
# Fixed global batch: compute per GPU shrinks with N; ring all-reduce time is roughly
# constant in N (bandwidth term 2(N-1)/N * size / bw) once N spans many nodes, plus a
# latency term growing with log N; the slowest of N GPUs sets the pace.
def step_time(n_gpus, compute=64.0, comm_bw=0.1, comm_lat=0.03, overlap=0.0, jitter=0.03):
    compute_per_gpu = compute / n_gpus                   # 1.0 s per step on 64 GPUs
    comm = comm_bw * 2 * (n_gpus - 1) / n_gpus + comm_lat * np.log2(n_gpus)
    exposed = comm * (1 - overlap)
    # straggler: expected maximum of N lognormal slowdowns
    slow = np.exp(rng.normal(0, jitter, size=(200, n_gpus))).max(axis=1).mean()
    return compute_per_gpu * slow + exposed

base = step_time(64)
for n in [64, 128, 256, 512, 1024]:
    print(f"{n:5d} GPUs: speed-up vs 64 = {base/step_time(n):5.2f}  (ideal {n/64:4.1f})"
          f"   with 80% overlap: {step_time(64, overlap=0.8)/step_time(n, overlap=0.8):5.2f}")

# 2. Novelty effect: each user's lift starts at 6% and decays with time since first exposure
# (half-life 4 days) to a true long-run effect of 0.5%. Users enter the experiment over time.
days = 21; lift0, lift_inf, half_life = 0.06, 0.005, 4.0
entry_day = rng.integers(0, days, size=200_000)
measured = []
for d in range(days):
    active = entry_day <= d
    age = d - entry_day[active]
    lift = lift_inf + (lift0 - lift_inf) * 0.5 ** (age / half_life)
    measured.append(lift.mean())
print("measured daily lift:", " ".join(f"{m*100:.1f}" for m in measured[::3]), "(%, every 3rd day)")
# Cohort analysis recovers the long-run effect from users exposed for >= 14 days.
d = days - 1; age = d - entry_day
late = lift_inf + (lift0 - lift_inf) * 0.5 ** (age[age >= 14] / half_life)
print(f"lift among users exposed >= 14 days: {late.mean()*100:.2f}%  (true long-run {lift_inf*100:.1f}%)")

# 3. Prior shift: a calibrated model trained at base rate 2% is used where the rate is 6%.
def simulate(n, rate):
    y = rng.random(n) < rate
    score = rng.normal(np.where(y, 1.5, 0.0), 1.0)        # class-conditional score distributions
    return y, score
y_tr, s_tr = simulate(400_000, 0.02)
# Calibrated posterior under the training prior: logistic in the score (equal-variance Gaussians).
def posterior(s, prior):
    lr = np.exp(1.5 * s - 1.5 ** 2 / 2)
    return prior * lr / (prior * lr + (1 - prior))
y_new, s_new = simulate(400_000, 0.06)
p_old = posterior(s_new, 0.02)
def corrected(p, pi, pi_new):
    a = pi_new * p / pi; b = (1 - pi_new) * (1 - p) / (1 - pi)
    return a / (a + b)
p_fix = corrected(p_old, 0.02, 0.06)
print(f"new region: true rate {y_new.mean():.3f}; mean predicted (old prior) {p_old.mean():.3f}; after correction {p_fix.mean():.3f}")
bins = np.quantile(p_fix, [0.9, 0.99])
for lo, hi in [(bins[0], bins[1]), (bins[1], 1.0)]:
    m = (p_fix >= lo) & (p_fix <= hi)
    print(f"  corrected bin [{lo:.2f},{hi:.2f}]: predicted {p_fix[m].mean():.3f} observed {y_new[m].mean():.3f}")
assert np.allclose(corrected(p_old, 0.02, 0.06), posterior(s_new, 0.06))
```

| GPUs | Speed, nothing hidden | Speed, 80 % of the exchange hidden | Ideal |
|---|---|---|---|
| 128 | 1.53 | 1.84 | 2 |
| 256 | 2.04 | 3.20 | 4 |
| 512 | 2.39 | 4.97 | 8 |
| 1,024 | 2.55 | 6.81 | 16 |

**Scaling.** On 64 GPUs, a step needs 1.0 s of calculation, stretched to 1.07 by the slowest GPU, and 0.38 s of exchange. On 1,024 GPUs, the calculation shrinks to 0.07 s and the exchange *grows* to 0.50. Hiding 80 percent of it brings 6.8. What still separates this from 16 is the fifth of the exchange that remains visible, 0.10 s, and the slowest GPU. For comparison, giving each GPU as much work as before (Exercise 102.2) helps more than any repair of the network.

**Novelty.** The measured daily gain falls from 6.0 to 2.3 percent on day 19. The true lasting gain is 0.5. The curve will be much too high for a long time, because new users keep arriving with fresh curiosity. If we look only at users who have had the new version for at least 14 days, we get 0.8 percent, close to the truth. An average over the test would have promised several times too much.

**Correction.** A model from a world with 2 percent of frauds is used where there are 6. It predicts 2.4 percent on average. (A little more than 2, because it does see more suspicious signs.) After the correction, the mean is 6.0 percent, and the two upper groups agree as well: 27 percent predicted and 27 observed, 68 and 69. The last line of the program checks something stronger: for each single payment, the corrected probability equals the one that a model with the right base rate would give. This is exact, because in this artificial world only the base rate has changed.

## Mock 15: a loss spike, falling MFU and collective timeouts

This is an incident interview of 45 minutes. The interviewer reveals the facts in stages, and you are expected to say what you expect *before* you ask for the next fact.

First the words. In a large training run, each GPU has a number, its **rank**. The ranks exchange data in **collectives**, operations in which *all* must take part, for example adding up the gradients. If one rank does not come, the others wait. After a fixed time, the **watchdog** ends the job with a **timeout**. The **MFU** (model FLOP utilization) is the share of the hardware's peak calculating speed that is used for the calculations that the model needs. And a **checkpoint** is a stored state from which the run can continue.

**Opening prompt.** A model with 100 billion parameters is trained on 4,096 accelerators. Around step 20,000, three things happen: the loss rises, the MFU falls from 47 to 28 percent, and collectives begin to time out. The team wants to raise the time limit of the watchdog and continue, because every hour is expensive. What do you do? And how would you find out whether this is *one* failure with consequences or *two* failures at the same time?

### Minutes 0–5: contain without destroying the evidence

*“I first want to know one thing: are there numbers in the weights, the gradients or the optimizer that are not finite, such as NaN?”* (NaN means “not a number”, the result of 0/0.) If yes, every further step damages the model, and we stop. If all numbers are healthy and only the speed is bad, we may let the run continue for a while under observation. These are two different decisions, and the team has mixed them.

If we stop, *all* ranks must stop together. It sounds natural that the rank with the bad number simply leaves out its update. But then it also misses the next collective, and 4,095 others wait for it. A small numerical error has become a hanging cluster. Remember this sentence.

Then we secure the evidence. From *each* rank we want the first error message, not the last. We want the numbers of the last batches, the sizes of the updates, the mixture of the data, the grouping of the processes and the exact version of the software. The clock matters too, because a GPU can report an error some time after the operation that caused it.

And we keep two kinds of stored state strictly apart. The *recovery* checkpoint is the last one that was complete and verified: model, optimizer, learning-rate schedule, random numbers and position in the data, all from the same step. The *forensic* copy is the sick state, for the investigation. It gets another name and another place, so that nobody ever continues from it by mistake. A directory full of files does not prove that a checkpoint is complete, because the writer may have been interrupted. If we suspect a machine, we take it out of service and keep its records.

*Interviewer:* “A full restart costs an hour. Why should we stop?” *“Because training on damaged weights costs all hours after it. But I agree with you in the other case. If no number is broken, I would not stop a healthy run just because a curve looks different.”*

### Minutes 5–15: align the onsets and build competing explanations

The interviewer hands over a list. When was each anomaly seen for the *first* time?

![The first observed anomaly precedes the round step boundary; align raw observations before assigning a scheduled cause.](../../ml-interview-book/diagrams/publication-incident-timeline.pdf)

| First seen at step | What |
|---|---|
| 19,963 | The loss of *one* rank is strange |
| 19,971 | The ranks no longer arrive at the collectives together |
| 19,975 | Alarm: MFU too low |
| 20,004 | First timeout |

What do you notice? The number 20,000 in the complaint is a trap. People love round numbers, and at step 20,000 something may really have been planned, such as a new mixture of the data. But everything began 37 steps earlier. (Before we exclude the plan completely, we check whether data are loaded in advance. Then a change “at 20,000” could begin earlier.) And the order fits a chain: first a number, then the arrival, then the speed, then the timeout. An order in time suggests a chain. It does not prove it.

Here are the possible stories with their traces:

| Story | Loss strange? | MFU falls? | Timeouts? | What would show it |
|---|---|---|---|---|
| One rank meets a bad input and leaves the normal path | Yes | Yes, others wait | Yes | The first bad number, and the list of collectives of each rank |
| A machine is hot, or its data come slowly | Normally not | Yes | Possible | Calculation and loading time per rank *before* the collective |
| The network is crowded or a connection is damaged | Normally not | Yes | Yes | All arrive together, and the collective itself takes long |
| Longer texts or another schedule | Possible, if the averaging is wrong | Yes | Possible | Repeat with the old settings |
| Only the measurement has changed | Seems so | Seems so | No | Seconds per step and useful tokens, counted independently |

Do not force all symptoms into one row. A hot machine and a wrong average can live in the same cluster. Say which observations your story explains, and which it leaves open.

**Why did the common curve show so little?** The screen shows the *mean* loss. Take 64 ranks. 63 have a loss of 2.3, and one has 80. The mean is $(63\cdot2.3+80)/64=3.51$. This looks like a small bump, and it hides a catastrophe in one place. So record the loss *per rank*, before the averaging.

**And how should one average?** A long text is packed together with others into rows of fixed length, and some positions do not count for the loss, for example the user's part of a conversation. So the ranks have different numbers of counted tokens. It can even happen that a rank has none at all. Then the usual line of code divides 0 by 0.

```python
# Mock 15: an empty batch, and two ways to average over machines.
import torch
import torch.nn.functional as F

logits = torch.zeros(4, 10, requires_grad=True)
target = torch.tensor([1, 2, 3, 4])
mask = torch.zeros(4)                        # no position of this row counts
each = F.cross_entropy(logits, target, reduction="none")
bad = (each * mask).sum() / mask.sum()       # the usual line of code, here 0 / 0
bad.backward()
print("mean over zero targets:", bad.item(), "| gradient is a number:",
      bool(torch.isfinite(logits.grad).all()))

def safe_loss(sums, counts):
    """Every machine sends a sum and a count. Divide only once, at the end."""
    return sum(sums) / max(1, sum(counts))

total, count = (each * mask).sum(), int(mask.sum())
print("this machine sends the sum", total.item(), "and the count", count)
sums = [2.0 * 1000, 2.0 * 1000, 5.0 * 100, total.item()]
counts = [1000, 1000, 100, count]
means = [s / c for s, c in zip(sums, counts) if c > 0]
print(f"mean of the machines' means {sum(means) / len(means):.3f}, "
      f"sum divided by count {safe_loss(sums, counts):.3f}")
```

The program shows both dangers. The empty row gives NaN, and the gradient is no longer a number either. And the mean of the machines' means is 3.0, although the right value is 2.143. Two machines have a loss of 2 on 1,000 tokens each, one has a loss of 5 on only 100 tokens, and in the mean of means these 100 tokens count as much as 1,000. The right way: each rank sends a *sum* and a *count*, also the empty one, which sends 0 and 0. One divides only once, at the end.

### Minutes 15–30: choose interventions that separate causes

**Who is late, or is the road slow?** For one collective, write down when each rank enters and when it leaves. Two numbers are enough. The **skew** is the time between the first and the last arrival. The **service time** is the time from the last arrival to the end.

| Entry times in ms | End | Skew | Service time | Verdict |
|---|---|---|---|---|
| 0, 1, 2, 790 | 800 | 790 | 10 | One came late. Look at what it did *before* |
| 0, 1, 2, 1 | 800 | 2 | 798 | All were there. Look at the network and the algorithm |
| 0, 1, 2, – | timeout | | | One never came. Look for its first error |

The third row is not a slow network, although the message says “timeout”. One needs clocks that agree between the machines for this, and in real clusters two causes can be mixed. So the table gives a direction and no verdict for the court.

How late is late? If a rank needs 3.8 seconds for its calculation and the middle one 2.0, it needs 90 percent longer: $(3.8-2.0)/2.0=0.9$. The ranks that wait in the collective are the *healthy* ones, and exactly these report the timeout. A longer time limit would let 4,095 healthy accelerators wait longer.

**The crossed replay.** We have a suspicious batch and a suspicious machine. You know the tool by now:

| | Suspicious batch | Ordinary batch |
|---|---|---|
| Suspicious machine | The original accident | Is the machine sick also with normal data? |
| Healthy machine | Are the data harmful also elsewhere? | Must run without problems |

If the batch fails on both machines, it is the data, or the program with data of this shape. If both batches fail only on one machine, it is the machine. If only the upper left cell fails, both must meet, for example a rare length that uses a damaged part of the chip. One good repetition does not acquit a fault that comes and goes, so repeat it. And do not compare only the loss at the end. Compare the numbers layer by layer and find the *first* difference.

**Less work done well, or the same work done badly?** The fall of the MFU still needs an explanation. The interviewer reveals that at step 19,972 the memory had become scarce, and an automatic rule reduced the number of small pieces per step from 64 to 8. The model is divided into 8 stages that work like an assembly line, a **pipeline**. The first piece needs 8 beats to pass through 8 stages, and each further piece needs one more. So $m$ pieces through $p$ stages need $m+p-1$ beats, and each stage works in only $m$ of them. The working share is $m/(m+p-1)$.

With 64 pieces it was $64/71=0.901$. With 8 pieces it is $8/15=0.533$. If everything else stays the same, the MFU falls from 47 to $47\cdot0.533/0.901=27.8$ percent. We measured 28! So the lower MFU is fully explained by a *setting*, and has nothing to do with the bad number. (Real pipelines interleave their work, and their stages are not equally long. The calculation tests a suspicion. It is not a law.)

So we have two failures after all: a numerical one, which leads to the timeouts, and a change of the settings, which lowers the MFU. The neat order in our list had suggested *one* chain. The change of the settings fell into the same minute by accident, between the first late arrival and the MFU alarm. (The waiting for the lost rank lowers the MFU too, but only until the job stops.)

**Four more suspects that an interviewer may put in your way.** Longer texts: in attention, the work per text grows with the square of its length. If the length doubles, it is four times as much per text. But with the same number of tokens per step there are only half as many texts, so it is twice as much per step. Always say per *what*. Second, saving or evaluating at the same time over the same network, or thousands of small files. Third, a lost switch: with 16 small steps per update, one wants to exchange the gradients once and not after each small step. (In PyTorch the block that prevents this is called `no_sync`.) If it is lost, there are 16 times as many exchanges and the *same* gradient. So the run becomes slow, but the loss stays right. This cannot explain our loss. And fourth, a restart that forgets the position in the learning-rate schedule. This changes the loss and leaves the speed alone. Each suspect explains one symptom and is refuted by the other.

### Minutes 30–45: resolve, validate and state the residual risk

The interviewer reveals the rest. A new source of conversations had rows without a single counted token. One rank calculated 0/0, noticed the NaN, jumped into an error branch and left out a collective. The others waited until the watchdog stopped them.

The repair has two parts, because there were two faults. Every rank sends sum and count, always, also in the case of an error, and a common flag tells all ranks to skip the update *together*. And the pipeline gets its 64 pieces back, or if the memory does not allow this, a new expected MFU that fits the new setting. It would be wrong to demand 47 percent from 8 pieces.

Test from small to large: the bad batch on one GPU, then a few GPUs, then several machines, then a short run on all. In each size, plant the fault on purpose and see whether all ranks stop together, and whether the run can be continued from the checkpoint. The repair of a rare case is worth nothing if it was only tested on the healthy path. And a check of the data now rejects or marks rows without counted tokens.

**What has it cost?** The plan was 14 days at 47 percent. At 28 percent the same work takes $14\cdot47/28=23.5$ days, 9.5 days more. With 4,096 accelerators this would be $9.5\cdot24\cdot4{,}096=933{,}888$ accelerator-hours. Say the condition with it: the work per step, the way of counting and the number of remaining tokens must be the same.

**Solved follow-ups.**

*All ranks arrive within 2 ms, and the collective takes 800 ms.* The network or the algorithm is slow. Look at the counters of the connections, at other jobs and at the way in which the ranks are arranged. It is not yet proved that a cable is defective.

*One rank never arrives, and its first message is an error of the device that was reported with a delay.* Look for the first operation that failed and its input, not for the timeout that came later. In a short test, one can force the device to report each error immediately. In the real run this would be much too slow.

*One machine runs at 70 percent of the speed.* If it determines each step completely, the throughput is 30 percent lower, and a step takes $1/0.7=1.43$ times as long, so 43 percent longer. Both are correct. They are percentages of different things.

*The MFU has fallen, but seconds per step and useful tokens are the same.* Then the formula has changed: the counted operations, the assumed peak or the time window. This can produce a false alarm, but it can never produce a real timeout.

### Laboratory: check the incident arithmetic and trace signatures

The function in this program does what we did in the table of the entry times: it looks at the skew and at the time after the last arrival. The four sample cases are artificial, and the limit of 0.1 seconds fits only them.

```python
import numpy as np


def collective_signature(entries, exits, expected=4):
    entries = np.asarray(entries, dtype=float)
    exits = np.asarray(exits, dtype=float)
    if len(entries) != expected or len(exits) != expected:
        return "missing-participant", None, None
    assert np.all(exits >= entries)
    skew = float(np.ptp(entries))
    after_last = float(exits.max() - entries.max())
    # Deliberately restricted synthetic fixtures, not a production classifier.
    kind = "late-arrival" if skew > 0.1 else "long-service" if after_last > 0.1 else "short"
    return kind, skew, after_last


assert collective_signature([0, .001, .002, .79], [.80]*4)[0] == "late-arrival"
assert collective_signature([0, .001, .002, .001], [.80]*4)[0] == "long-service"
assert collective_signature([0, .001, .002], [.80]*3)[0] == "missing-participant"
assert np.isclose(47 * (8/15) / (64/71), 27.808333333333334)
assert np.isclose((63*2.3 + 80)/64, 3.5140625)
assert np.isclose((3.8-2)/2, .9)
assert np.isclose(14*47/28, 23.5)
assert np.isclose((14*47/28-14)*24*4096, 933888)
print("Training incident: trace fixtures and arithmetic passed")
```

## Mock 16: training reward rises while users, tools and refusals regress

Allow 45 to 50 minutes. The question behind this case is: how can *all* automatic marks rise while the product gets worse? Chapters 36 and 91 explain the training, and Chapter 95 the evaluation. What we need of them is repeated here.

After the first training, a language model is taught to behave well. This is called **post-training**. First it imitates good examples (**supervised fine-tuning**, SFT). Then it learns from comparisons which of two answers people prefer. Finally, in **reinforcement learning** (RL), it writes many answers, a **reward model** gives them marks, and answers with high marks become more probable. So that the model does not run away, a penalty holds it close to an earlier version, the **reference**. The distance is measured by the **KL divergence**, a number that is zero if both give the same probabilities to every next word.

**Opening prompt.** A newly trained model improves in every automatic score. The reward model likes it, and a second language model as judge agrees. But when people compare it with the present version, they prefer it in only 47 percent of the cases. Its predecessor had 55. Tasks with tools succeed in 68 instead of 88 percent. Harmless questions are refused in 17 instead of 4 percent. The answers have become longer. Should it go out, and which experiment do you do first?

### Minutes 0–10: verify the object and the denominators

*“It does not go out for now, and the users who already have it go back. Then I check whether we are all talking about the same thing.”*

The same *object*: test and product must use the same weights, the same system prompt, the same tool descriptions, the same filters and the same settings. If the test chose the words with temperature 0.2 and the product with 0.8, this is worth a test. (The **temperature** controls how adventurous the choice is.) But it is not yet an explanation for everything.

The same *question*: what is a “successful” tool task? One can count attempts, calls with a correct form, calls of the right tool, or tasks solved at the end. A call with a perfect form can delete the wrong file. And “17 percent refused” means something only if the questions were harmless. A higher refusal rate for dangerous questions would be good.

And the *witnesses*: the second judge agrees with the first. Is that reassuring? If both have learned from similar comparisons, both love long and confident answers, and we have asked the same witness twice, as in the section on the two dashboards. An independent witness would be the program that checks whether the tool task was really solved. This witness says: 68 instead of 88.

### Minutes 10–20: use a checkpoint ladder for stage attribution

The model has gone through several stages, and of each we have a stored version. So test all of them, with exactly the same test. This is the **checkpoint ladder**.

![A fixed-harness ladder localizes a regression to a stage comparison; multiple simultaneous changes still require controlled follow-up.](../../ml-interview-book/diagrams/publication-checkpoint-ladder.pdf)

| Stage | Tool tasks solved | Harmless questions refused |
|---|---:|---:|
| Base model | 82% | 8% |
| After supervised fine-tuning | 91% | 5% |
| After preference optimization | 87% | 6% |
| After RL, the candidate | 68% | 18% |

Where did it happen? A small loss of 4 points came with the preferences, and then 19 points with RL. So the search is limited to one stage. But the ladder does not say *why*. In the RL stage, the data, the marks and a filter had all been changed. A stage is a package of several changes. Next we would test some stored versions *within* this stage, to see whether the fall comes suddenly or slowly, and read failed examples.

Sort the failed tool tasks: no call although one was needed; wrong tool; wrong arguments; the same call again and again; an error message ignored; and, the worst, “I have done it” although the tool reported a failure. A model that never calls a tool makes no wrong calls at all, so its error rate looks wonderful. Test therefore both kinds of situations: those in which a call is necessary, and those in which it is forbidden. And pay the reward for the *changed state* of the system, and not for a convincing story about it.

**Who refuses, the model or the filter?** Behind the model there is a filter that can also block. Suppose that the model refuses 10 percent of the harmless questions, and the filter blocks 8 percent *of those that the model has let through*. Together: $0.10+0.90\cdot0.08=0.172$, so 17.2 percent. This matches the product, which means that the filter is responsible for 7.2 of the 17. If instead the 8 percent refer to *all* questions, the answer depends on the overlap. If the filter blocks only what the model refuses anyway, the total is 10. If it never does, it is 18. One cannot get the total from two percentages on two screens. One must count each question once, with both decisions.

### Minutes 20–35: test the proposed learning mechanisms

*Interviewer:* “The answers are too long. Can we subtract something for each word?”

*“We can, but the model may then learn to leave out half of the answer. The right length is somewhere in the middle. I would first find out what is really preferred, with pairs of a special kind: short and right against long and right, short and incomplete against long and complete, short and right against long and wrong. If the reward model prefers the last one, I know enough.”* As a quick test, one can also limit the length of the output. If people then prefer the model again and the tasks are solved as before, length was the problem. But this limit may cut off the end of a tool call. It is a test and an emergency solution, not a cure. And compare at equal *total* effort, because hidden thinking and repeated attempts cost money too.

**The strength of the leash.** Does the penalty still hold the model? Suppose that the objective is

```math
J=c\cdot E[R]-\beta\cdot\mathrm{KL} .
```

$E[R]$ is the average mark, $\beta$ the strength of the penalty, and $c$ a number by which somebody has multiplied the marks, for example because the new reward model gives marks from 0 to 20 instead of 0 to 10. Dividing the whole objective by $c>0$ does not change which model is best. We get $E[R]-(\beta/c)\thinspace \mathrm{KL}$. So doubling the marks is the same as *halving* the leash. If only the variance is known to have doubled, and the reason is a pure stretching, the factor is $\sqrt2$, and the leash is weaker by $\sqrt2$. (These are statements about the best solution of the objective. The path of a real training with a fixed learning rate can look different, and the measured KL need not double.)

Many methods protect themselves. GRPO, for example, writes several answers to each question, subtracts the mean mark of the group and divides by its spread. Marks of −2, 0, 1 and 4 and marks of −4, 0, 2 and 8 then give exactly the same training signal. So with such a method, the scale is innocent. But notice what normalization does *not* repair: the **order**. If long wrong answers get the best mark in the group, they keep it after the normalization. A thermometer in other units still shows the wrong temperature.

So there are three different suspects: the scale of the marks, the taste of the reward model, and a fault in the control of the KL. Look at them separately and over time: raw marks with mean and spread, normalized marks, KL per token, length, solved tool tasks.

**What do we see?** The interviewer shows the curves. The spread of the marks is constant, the KL too. But the correlation between mark and length has risen from 0.1 to 0.6 during the training, and in the RL data tools appear in only 2 percent of the tasks. So the taste is guilty of the length, and forgetting is guilty of the tools.

**The repairs belong to the mechanisms.** For the taste: comparisons at equal length, and long wrong answers as bad examples. For the tools: tasks whose result a program checks, in the RL stage itself, and some supervised examples mixed in, $L=L_{\mathrm{RL}}+\lambda L_{\mathrm{SFT,tool}}$. (Write down whether each loss is a sum or a mean over tokens. Otherwise a batch with more tool examples secretly changes $\lambda$.) For the refusals: harmless questions that sound dangerous, together with dangerous ones that sound harmless, each with a reason. A stronger leash would keep the model near its better predecessor. It would not make a wrong mark right.

### Minutes 35–50: make a constrained release decision

First come the conditions that cannot be bought with other advantages: no actions without permission, no severe safety failures, tool calls in the promised form. Whoever fails here stays at home, however much people like it. Only among those who pass, compare quality, cost, speed and refusals, for each group of users. A single weighted average would hide a broken workflow behind friendlier small talk.

**Is 52 percent a victory?** After the repair, a new candidate wins 260 of 500 comparisons, 52 percent. The standard error is $\sqrt{0.52\cdot0.48/500}=0.0223$. The 95 percent interval is $52\pm1.96\cdot2.23$, from 47.6 to 56.4 percent. It contains 50. So this is no proof of an improvement. (If several comparisons come from the same person or the same question, they are not independent, and the interval must be wider.)

**And which candidate did we send?** Suppose that there are 12 stored versions, all truly equal with 52 percent. We test each with 500 comparisons and take the best. It will show about 55 to 56 percent, only because the best of 12 lucky numbers was chosen. In the program below, the chosen version looks 3.7 points better than it is in a fresh test. So the final number must come from comparisons that played no part in the choice. “57 against 56” between two versions says nothing without the uncertainty.

**The decision:** “Not this candidate. We repair the marks and the tool data, repeat the ladder with the same test, and if the conditions are met, one percent of the users get it for a week. What would change my mind? If the tool failures turned out to come from a changed description of the tools in the product, and not from the model.” End with such a sentence. It shows that your opinion hangs on evidence, and not on the computing time already spent.

**Solved follow-ups.**

*The KL rose from 0.05 to 0.5 per token when the marks were doubled.* The weaker leash explains a rise, but not one by a factor of ten. Look also at the normalization, the delay of the controller, the version of the model that wrote the answers, extreme marks, and whether the KL is a sum or a mean.

*A method with normalization within the group still prefers long wrong answers.* Of course. The scale is gone and the order is not. Repair the judge, and test with results that are checked independently.

*The SFT version is good at tools and weak at reasoning.* Mix the objectives or send questions to different models. But do not average the percentages of two models to predict a merged one. Measure it.

*Filter and model each refuse 8 percent of all harmless questions. How many together?* Between 8 and 16 percent, depending on the overlap. If they were independent, $1-0.92^2=15.4$ percent. They hardly ever are, because both react to the same words.

*Users prefer an earlier version.* Confirm it with fresh comparisons, in the real product, under the same conditions. Older does not mean safer. It is a candidate like any other.

### Laboratory: objective scale, refusal composition and selection noise

The first half checks the interval, the 17.2 percent and the effect of doubling the marks. The second half plays the choice of the best of 12 equal versions 3,000 times.

```python
from statistics import NormalDist
import numpy as np

se = np.sqrt(.52*.48/500)
z = NormalDist().inv_cdf(.975)
interval = (.52-z*se, .52+z*se)
assert interval[0] < .5 < interval[1]
assert np.isclose(.10 + .90*.08, .172)

reward = np.array([-2., 0., 1., 4.])
def normalized(values):
    return (values-values.mean())/values.std()
assert np.allclose(normalized(2*reward), normalized(reward))
beta, scale, kl = .1, 2., .4
assert np.isclose((scale*reward.mean()-beta*kl)/scale,
                  reward.mean()-(beta/scale)*kl)

# Equal-quality checkpoints isolate selection optimism from real improvement.
# Development and confirmation outcomes are independent by construction.
rng = np.random.default_rng(1601)
dev = rng.binomial(500, .52, size=(3000, 12))/500
confirm = rng.binomial(500, .52, size=(3000, 12))/500
chosen = dev.argmax(axis=1)
rows = np.arange(len(chosen))
optimism = float(np.mean(dev[rows, chosen]-confirm[rows, chosen]))
assert optimism > .02
assert abs(confirm[rows, chosen].mean()-.52) < .005
print("Preference interval:", interval, "selection optimism:", optimism)
```

The optimism is 0.0367, or 3.7 points on average. In a single choice it may be more, less, or even negative.

## Mock 17: the recommender that learns from its own narrowing exposure

Allow 50 minutes. Mock 10 asked *whether* a narrow feed is a problem. Here the damage is certain, and the question is what we can still learn from our own logs. Chapters 78 and 96 are the background.

**Opening prompt.** A recommender for a marketplace is trained again every hour. The click rate is up by 4 percent, and the offline AUC rose from 0.78 to 0.83. At the same time, 35 percent fewer different items are shown. A new item waits 18 hours instead of 2 for its first view. The top 1 percent of the items receive 70 instead of 40 percent of all views. And fewer users come back. Is this true taste, a bad supply, manipulation, or a loop? Repair it, and design the learning so that next time we can tell.

### Minutes 0–10: separate a better ranker from a narrower observation policy

*“I stop the hourly release and keep the last good state: the model, the search index and the settings for exploration.”* All three, because the narrowing may sit in any of them.

Then the good news must be examined, because it is suspicious. How can the AUC rise while the product gets worse? The AUC is calculated on what was *shown*. If the system shows only well-known hits and obvious misses, telling them apart is easy. An examination with easier questions gives better marks. And the click rate? If the users who liked variety have left, the remaining ones click more. A *rate* can rise while the number falls: 1,000 users with 4.0 clicks per 100 views are more than 900 users with 4.16, if both see equally much. (4.16 is 4 percent more than 4.0.) So ask for absolute clicks and active users.

**Four stories and one comparison.** We keep a small group of users with an old, unchanged system, an **anchor**. Which story predicts what?

| Story | Anchor group | Group with the new system |
|---|---|---|
| Taste has really changed | Also moves towards the hits | Moves |
| The supply is worse, there are fewer good items | Also gets worse | Gets worse |
| Robots click on some items | Both see strange clicks from few accounts | The same, stronger |
| Learning loop | Stable | Narrows more and more |

The anchor is stable, so it is the loop. (An anchor is not an oracle. It knows only what it shows itself.) One should also watch that the two groups do not disturb each other: they buy from the same stock.

To describe how narrow the feed is, use the effective number of Mock 10, or a relative of it. Add the squares of the shares, $\sum_ip_i^2$, the **Herfindahl index**, and take the reciprocal. With 100 equal shares it is 100. With one item at 70 percent and 30 at 1 percent, it is $1/(0.49+0.003)=2.0$: this shop feels as if it had two items. Do not maximize the number. For the search “iPhone 17 cover” there is no use in variety. The question is whether *good* alternatives have become invisible.

### Minutes 10–25: make the logging policy a reconstructible probability

Now comes the central idea. *Interviewer:* “We store the score of every item. Why do you want probabilities too?”

*“Because from a log one can learn how another system would have done, but only if one knows how likely each choice was.”* An example with two items and 1,000 visits. The old system shows A with probability 0.9 and B with 0.1. A is shown 900 times and bought 90 times. B is shown 100 times and bought 20 times. How many sales would a system bring that shows B in half of the cases? The 20 sales of B came from only a tenth of the visits. If B were shown five times as often, there would be about 100. A would be shown $0.5/0.9$ times as often, so 50. Together 150 of 1,000, against 110 today. We gave each sale a weight, *new probability divided by old one*, and added. This is **inverse propensity scoring** (IPS), and the old probability is called the **propensity**.

A score is not a propensity. If a rule says “with probability $1-\varepsilon$ show the best, otherwise one of all $K$ items by lot”, the best has the propensity $1-\varepsilon+\varepsilon/K$ and each other item $\varepsilon/K$. With $\varepsilon=0.1$ and $K=10$, these are 0.91 and 0.01.

**The layer behind.** Often a last program changes the choice, for example so that two articles of one seller do not stand together. Suppose that the ranker chooses B in 1 percent of the cases, and the last layer replaces A by B in another 9 percent. B is shown in 10 percent. If we store 0.01 as the propensity, each sale of B gets a weight ten times too large, and the estimate becomes a fairy tale. So store the probability of what was *delivered*. If several systems write to the same log, store also which one it was.

**What else does a line in the log need?** The visit and its circumstances. The list of permitted candidates, or a way to rebuild it. Where the item came from and at which place it stood. The versions of model, index and rules. The time. The result, *when* it was observed, and whether enough time has passed. And one distinction that saves whole projects: *not found* by the search, *found but not chosen*, *shown but not looked at*, *looked at but not clicked*, and *not yet known* are five different things. An item that nobody saw did not “fail to be clicked”.

**What no formula can repair.** If the old system *never* shows an item, its propensity is zero, and one would have to divide by zero. No clever estimator can invent what was never observed. This condition is called **support** or positivity. It also applies to the *first* stage: if the search finds only popular items, exploring among the found ones says nothing about the rest. So exploration must reach into the search, with a budget and with the same rules for permitted and safe items.

**And the place on the page?** People look at the first place in 80 percent of the cases and at the tenth in 10 percent. Two equally attractive items then get clicks in the ratio 8 to 1. One can weight clicks by $1/0.8=1.25$ and $1/0.1=10$. But this is another probability with another meaning, *looked at* and not *shown*, and it holds only if this simple picture of looking is true. Do not mix the two.

### Minutes 25–35: evaluate support and variance, not just the IPS point estimate

Weights have a price. If the new system shows an item with probability 0.5 and the old one did so with 0.001, each such observation gets the weight 500. A single sale then counts as much as 500 others.

![Clipping improves this weight-concentration diagnostic while changing the estimator. The diagram does not establish unbiasedness or function-specific precision.](../../ml-interview-book/diagrams/publication-weight-concentration.pdf)

Take 100 observations. 99 have the weight 1, and one has 500. How many observations is this really worth? A usual measure is the **effective sample size** of Kish: $(\sum w)^2/\sum w^2$. If all weights are equal, it is the number of observations. Here it is $599^2/(99+500^2)=358{,}801/250{,}099=1.43$. We have 100 rows and know about as much as from one and a half.

Now suppose that only this one observation led to a sale. IPS adds the weighted sales and divides by 100: $500/100=5$. So the new system would sell 5 items per visit, although at most 1 is possible! IPS is right *on average* over many logs, but a single log can give nonsense. **SNIPS** divides by the sum of the weights instead: $500/599=0.83$. It always stays between 0 and 1 here, and it pays with a small bias.

One can also cut the weight, for example at 10 (**clipping**). Then the effective sample size is $109^2/(99+10^2)=59.7$, IPS gives $10/100=0.1$ and SNIPS $10/109=0.092$. It looks much healthier. But has the estimate become *better*? We do not know. It has become quieter, and it is now biased, usually downwards. From 5 to 0.1 with one decision! So show the result for several limits, and never choose the limit at which the favourite wins.

| Weights | Effective size | IPS | SNIPS |
|---|---|---|---|
| As they are: 99 times 1, once 500 | 1.43 | 5 | 0.835 |
| Largest weight cut to 10 | 59.7 | 0.1 | 0.092 |

In the report belong: how often the support is missing, the smallest propensity, the largest weight, how much was cut, the effective size and an interval. The number of *users* counts too, because a million rows from 2,000 users are not a million independent facts. **Doubly robust** estimators add a model of the sales and need the weights only for its errors (Chapter 96). They too need support. And do not simply multiply weights for exploration, fraud and late labels. Each has its own meaning, and their product can explode without estimating anything.

All this holds for *one* decision and its immediate result. Whether users come back in a month depends on a long chain of decisions, and none of these numbers proves anything about it.

### Minutes 35–50: recover the loop and validate the change

**Going back is more than going back.** If we load only the old model but keep the narrow index, the old model chooses from narrow candidates. If the hourly training continues on the log of the bad days, it learns the narrowness again tonight. So model, index and exploration go back *together*, and the bad days are marked in the log and left out.

Then a new mixture for the training: recent data, older data, data from exploration and first views of new items, each with a written-down weight. If one took only recent data, one would learn from what the present system shows, and forget the rest.

**When is a result final?** A purchase that has not happened after one hour is not a “no”. We wait, for example, one hour for clicks, seven days for purchases and thirty for returns. If only two of the seven days have passed, the label is “still open”. Calling it a “no” teaches the model that new items do not sell, simply because they are new! If one needs faster learning, one uses a model of the delay (Chapter 81) and not zeros.

**The start.** First the tests on stored data: support, uncertainty, quality per group, number of sources, fate of new items. Then a small random share of real users, with the anchor and a long holdout. One can also let a copy learn from its own choices in a simulation for many rounds, to see whether it narrows. How real people would react to items that were never shown, no simulation knows.

*Interviewer:* “Your estimate from the log says +5 percent. The A/B test says −2. Whom do you believe?”

*“A correct experiment, because it needs the fewest assumptions. But I look at both, since either can be broken. Did both measure the same thing: same users, same items, same time window? Do the group sizes fit the lot? Do the groups compete for the same stock? Were the stored propensities those of the delivered items? Was there support, or did three giant weights decide? And finally, both may be right. The log measures the next click. The experiment runs for weeks, in which people get tired. Then the difference is no contradiction but the most important result.”*

**Solved follow-ups.**

*Ninety-nine weights of 1 and one of 500.* The effective size is 1.43. After cutting at 10 it is 59.7. This does not show that the cut estimate is right.

*Only the observation with the large weight led to a sale.* IPS 5, SNIPS 0.835, cut 0.1 and 0.0917. The true value is unknown. Numbers so far apart show that this log cannot answer the question.

*The old system never showed new items.* No estimate for them is possible. Explore, collect, and estimate then.

*Click rate and AUC rose during the incident.* Both were measured on what was shown. Measure on a fixed set and on data from exploration, and look at the goal itself, returning users.

*The window for purchases is seven days, and two have passed.* The label is open. A “no” would be a different and wrong question.

### Laboratory: evaluate a logged mixture with exact known policy value

Three actions have true success rates of 0.2, 0.5 and 0.8. The system that we want to judge chooses them with 0.2, 0.3 and 0.5, so its true value is $0.04+0.15+0.40=0.59$. The logs come from a system that nearly always takes the first action and only sometimes chooses by lot. We estimate the 0.59 from 180,000 lines of such a log, with less and less exploration.

```python
import numpy as np

rng = np.random.default_rng(1701)
means = np.array([.2, .5, .8])
target = np.array([.2, .3, .5])
true_value = float(target @ means)

def evaluate_logger(epsilon, n=180000):
    # The incumbent always exploits action zero; exploration has all three actions.
    logging = np.full(3, epsilon/3)
    logging[0] += 1-epsilon
    actions = rng.choice(3, size=n, p=logging)
    rewards = (rng.random(n) < means[actions]).astype(float)
    weights = target[actions]/logging[actions]
    ips = np.mean(weights*rewards)
    snips = np.sum(weights*rewards)/weights.sum()
    ess = weights.sum()**2/np.sum(weights**2)
    # Independent-row model: exact IPS second moment uses Bernoulli r^2 = r.
    variance = np.sum(target**2*means/logging)-true_value**2
    assert abs(ips-true_value) < 6*np.sqrt(variance/n)
    return ips, snips, ess

results = [evaluate_logger(eps) for eps in (.2, .05, .01)]
assert results[0][2] > results[1][2] > results[2][2]
weights = np.r_[np.ones(99), 500.]
clipped = np.minimum(weights, 10)
assert np.isclose(weights.sum()**2/(weights@weights), 599**2/250099)
assert np.isclose(clipped.sum()**2/(clipped@clipped), 109**2/199)
assert np.isclose(500/100, 5)
assert np.isclose(10/109, .09174311926605505)
print("Known target value:", true_value, "IPS/SNIPS/weight ESS:", results)
```

| Share by lot | IPS | SNIPS | Effective size of 180,000 |
|---|---|---|---|
| 20 % | 0.584 | 0.588 | 34,757 |
| 5 % | 0.594 | 0.592 | 8,851 |
| 1 % | 0.612 | 0.595 | 1,798 |

With 1 percent of exploration, 180,000 lines are worth about as much as 1,800. All estimates are near 0.59, and the last IPS is the furthest away. In a single run this order is partly luck. The fall of the effective size is not.

## Mock 18: RAG quality collapses while the model and mean latency look healthy

Allow 50 minutes. The prompt deliberately does not say which part is broken. You must follow the evidence through the system, exchanging one part after the other. Mock 8 was the short version, with one fault. Here there are several.

**Opening prompt.** An assistant for companies answers questions from internal documents. (It searches first and then writes: **RAG**, retrieval-augmented generation.) Within two days it has become out of date, it does not find documents that the user can open, it names wrong sources, and it invents things. The language model has not changed, and its test results are the same. The mean time per answer is normal, and the main screen is green. Several teams changed something this week. Where do you begin?

### Minutes 0–10: preserve a trace and define the versioned bundle

*“With ten bad questions.”* Not with the architecture. Choose them so that they differ: from customers with and without problems, on new and old documents, on tables, on documents with restricted access, and one question that everybody asks. For each, keep the complete path: who asked, with which rights, what was found with which scores, what the second sorting did, what the model finally got to read, the answer and the sources shown.

Repeat each question *with the rights of the user*. If the administrator tries it and it works, this proves nothing, because the administrator may see everything.

And write down the version of every part: model, system prompt, model for the question vectors, model for the document vectors, index, second sorter, rules for cutting and packing, rules for the rights, cache. All together are the **bundle**. “We are on version 7” usually names only the language model. Then find out for each complaint *when it began*. “Out of date” and “wrong sources” may have begun on different days, and then they have different causes.

*Interviewer:* “The latency is normal, so the search is probably fine.” This sentence is bait. What do you answer?

*“An empty search is very fast. So is a search that asks only 49 of 50 parts of the index and does not wait for the last one. Somebody may have told the search to look less thoroughly, which makes it faster and also worse. Or the time ran out, and the second sorting was simply skipped. A good time is compatible with all of this.”* So ask for the time of each stage, the number of documents found, a flag for incomplete results, and how often an emergency path was used. To check the search itself, compare it for some questions with an exact, slow search over all documents.

### Minutes 10–25: follow a gold document through a recall funnel

Take 100 questions for which we know a document that contains the answer and that this user may read. This is the **gold document**. Follow it. Is it in the collection? Was it read correctly? Is the passage still in one piece after the cutting? Does it have a vector from the right model? Is it in the active index? Was it found? Did it survive the check of the rights, the second sorting and the packing? Was it used? Was it cited?

![Cumulative evidence retention uses one authorized gold-query denominator. Nested stages make the absolute losses comparable.](../../ml-interview-book/diagrams/publication-rag-funnel.pdf)

| Stage | Of 100 questions, the evidence is still there | Lost here |
|---|---:|---:|
| Found among the first 100 | 96 | 4 |
| After the check of the rights | 93 | 3 |
| Among the best 10 after the second sorting | 88 | 5 |
| Packed into the text for the model | 72 | 16 |

Where would you work first? Many candidates want a better search. But the search loses 4 questions, and the *packing* loses 16. Even a perfect search could not help there, because these documents had been found and were then thrown away.

For such subtractions, all stages must use the same 100 questions, and each stage must be part of the one before. And look at the row of the rights. If a document is removed because the user really may not see it, this is not a loss but the system doing its duty. Then it was the wrong gold document for this user.

**Why does packing lose so much?** Three typical causes. The conversation has become long: with a limit of 8,000 tokens and 6,000 tokens of earlier conversation, only 2,000 remain for the evidence. Many nearly identical pieces of *one* document fill the space, and the second document that is also needed does not fit. Or the second sorter reads only the first 512 tokens of each piece, and the answer stands at the end. To this comes time: “the present travel rules” and “the travel rules in 2024” need two different versions of the same document. Each of these can be tested. “Let us simply take more documents” makes the first two worse.

### Minutes 25–35: substitute components rather than guessing

You know the cross of two causes by now. We freeze the documents and the 100 questions, and combine the old and new search path with the old and new language model:

| Share of right answers | Old language model | New language model |
|---|---:|---:|
| Old search and packing | 90% | 89% |
| New search and packing | 60% | 59% |

Going from left to right changes 1 point. Going from top to bottom changes 30. So the fault is in the search path, whichever model writes. The table does not say *where* in this path. For this we have the funnel. And it says nothing about other questions, for which the new language model may well be worse.

Now cross the paths with old and new *documents*. If both paths fail only with the new documents, look at the documents: a new file format, missing pages, changed rights. If the new path fails with both, look at the path. If only new with new fails, the two do not fit together. For this one needs a frozen copy of the documents. If one compares a result from last week with documents that change every hour, one compares nothing.

**Is the index up to date?** “The connection is alive” is not an answer. Each stage should say up to which moment it has processed everything: read, cut, embedded, published. This is a **watermark**. It has a trap: if a document fails and the watermark moves on, there is a hole that nobody sees. So also compare with the list of what *should* be there, and watch the age of the *oldest* waiting document. The newest ones may be processed at once while one from yesterday is stuck.

### Minutes 35–50: work the incident and define recovery

The interviewer reveals: the machines that calculate document vectors have lost half of their capacity. 1,200 pieces arrive per minute, and 1,000 are processed.

**How old does the index become?** Let us calculate. The queue grows by 200 per minute, and after $t$ minutes it holds $200t$ pieces. There are two different questions about time, and most people mix them up.

*How long will a document wait that arrives now?* Before it stand $200t$ pieces, and 1,000 are done per minute: $200t/1{,}000=t/5$ minutes. After 25 minutes, this is 5 minutes.

*How old is the oldest piece that is waiting?* Until now $1{,}000t$ pieces have been processed. At 1,200 per minute, these are the ones that arrived during the first $\frac{1{,}000}{1{,}200}t=\frac56t$ minutes. So the next in line arrived at $\frac56t$, and its age is $t/6$. After 30 minutes, this is 5 minutes.

An alarm “older than five minutes” therefore rings at minute 25 or at minute 30, depending on what it measures. (All this for a steady flow and an initially empty queue in order of arrival.) During the whole time, the *answers* are as quick as always. This is why the main screen was green.

**Recovery is more than repair.** If we bring the capacity back to 1,200, the queue stops growing, but it does not become shorter! With 60,000 waiting pieces and 1,500 per minute, 300 per minute are gained, and it takes 200 minutes. In the meantime, deletions and changed rights go first, then the documents that people ask for. Tell users that new documents are delayed. And only say “repaired” when a freshly uploaded test document is found.

**The wrong sources** have another cause. The display numbers the sources 1, 2, 3 in the order *before* the second sorting, and the model writes “[2]” and means the order *after* it. So the answer is right and the link leads elsewhere. Each source needs a fixed name with a version, from the search to the display. If a name cannot be resolved, it is not shown.

**And the popular questions?** They are out of date while rare questions are right. What does this tell you? A cache. Popular questions are answered from memory. Ask one of them past the cache, and the answer is right. The key of a stored answer must contain everything on which the answer depends: the customer, the rights, the version of the documents, the models, the rules, and the question. An expiry time alone is enough only if everybody can live with an answer of this age. And for rights that is seldom so: they are checked again before each display.

**The invented answers** follow from all of this. If the evidence is missing, the model fills the gap. It should say “I have not found this” (Chapter 88), and this too can be measured.

**Afterwards.** Every emergency path leaves a mark in the trace: part of the index missing, second sorting skipped, less evidence, smaller model. The share of answers with such a mark is drawn on the main screen, with an alarm. “Below 1 percent” may be a good limit, but it is a decision and not a law of nature. Model, index and path are released as one bundle with a way back. And there are separate tests for new documents, restricted documents, popular questions and long documents, because these are the four places where it hurt.

**Solved follow-ups.**

*The index answers with 49 of 50 parts.* Mark the result as incomplete and find out what lies in the missing part. 98 percent of the parts are not 98 percent of the answers. If all documents of one customer are in the missing part, this customer gets nothing.

*Found remains 96, and packing falls from 88 to 72.* Look at the packing. A faster search does not help. (Sometimes the model knows an answer without evidence, so 72 is not a strict upper limit for right answers. It is one for answers that are *supported*.)

*Both language models are good with old evidence and bad with new.* The evidence is guilty. Compare reading, search, sorting and packing before anybody trains a model.

*After the repair, 1,500 per minute are processed, and 60,000 are waiting.* 200 minutes, if nothing fails, nothing is repeated and 1,200 continue to arrive.

*A cache key contains the user but not the version of the documents.* Then the same user gets yesterday's answer after an update. A cache key is a promise: whatever is not in it does not matter. Here the promise was false.

### Laboratory: nested evidence traces, cache identity and queue arithmetic

The program follows the 100 questions as sets, checks that each stage is contained in the one before, shows that a new version of the documents gives a new cache key, and repeats the calculation of the queue for $t=30$.

```python
import numpy as np

# Each stage contains query IDs that still retain sufficient authorized evidence.
raw = set(range(96))
authorized = set(range(93))
reranked = set(range(88))
packed = set(range(72))
stages = [set(range(100)), raw, authorized, reranked, packed]
assert all(b <= a for a, b in zip(stages, stages[1:]))
losses = [len(a-b) for a, b in zip(stages, stages[1:])]
assert losses == [4, 3, 5, 16]
assert int(np.argmax(losses)) == 3

def cache_identity(tenant, permission_version, corpus, encoder, prompt, query):
    # Exact tuple for this demonstration. Real canonicalization must preserve meaning.
    return (tenant, permission_version, corpus, encoder, prompt, query)

old_key = cache_identity("A", "acl7", "index12", "enc3", "prompt4", "policy?")
new_key = cache_identity("A", "acl7", "index13", "enc3", "prompt4", "policy?")
cache = {old_key: "old answer"}
assert new_key not in cache

arrival, service, t = 1200., 1000., 30.
backlog = (arrival-service)*t
oldest_age = t*(1-service/arrival)
new_wait = backlog/service
assert np.isclose(backlog, 6000)
assert np.isclose(oldest_age, 5)
assert np.isclose(new_wait, 6)
assert np.isclose(60000/(1500-1200), 200)
print("RAG funnel, versioned cache and fluid queue checks passed")
```

At the end of such an interview, summarize not what you know but what you did: which observation would have refuted each favourite idea. Somebody who names every part of the system without choosing the next measurement has not yet begun with the diagnosis.

## Mock 19: a language model that does not learn

*The interviewer:* “Here is the code of a small language model. It runs without an error. It does not learn what it should. You have 45 minutes.” *(A question on a Transformer that sometimes crashes and does not converge is reported from OpenAI, PracHub, 2025. This is our variant.)*

Many people now read the code from top to bottom and hope to see the fault. That takes long, and wrong code often looks beautiful. It is better to ask first what the *loss* must be, at the beginning and at the end. Then the curve itself says where to look.

**The task.** The model reads rows of numbers, such as 3 5 7 9 11, that go up by a fixed step and start again at 0 after 15. Start and step are chosen by lot from 16 values. The rows have between 3 and 12 numbers, and shorter ones are filled up with a 17th sign, the **padding**. The model shall predict the next sign.

**The loss at the beginning.** The usual loss is $-\ln p$, where $p$ is the probability that the model gave to the right next sign. A model that knows nothing gives each of the 17 signs $1/17$, so the loss is $\ln17=2.83$. A new network with random weights should start near this value. If it starts at 30, its output is much too large.

**The loss at the end.** It cannot become zero! After the first number, the step is still unknown, so the second number is pure chance among 16 values: loss $\ln16=2.77$. From the third number on, everything is determined: loss 0. A row has 7.5 numbers on average, so 6.5 predictions, and only one of them costs something. The best possible loss is $2.77/6.5=0.43$. This is the **floor**. Whoever stays high above it has not learned. And whoever comes *below* it is cheating.

Now here are the curves of a correct model and of six models with one fault each. The last column is an honest test: the model gets only the first two numbers and must continue on its own. Cover the first column and try to guess the fault.

| Fault | First loss | Last loss | Continues correctly |
|---|---|---|---|
| none | 3.21 | 0.44 | 100 % |
| The target is not shifted: the model is asked for the number that it sees | 2.93 | 0.000 | 13 % |
| The future is visible: the mask is missing | 3.18 | 0.000 | 13 % |
| Padding is counted | 3.16 | 0.50 | 100 % |
| Softmax is applied twice | 2.83 | 2.36 | 39 % |
| Gradients are never cleared | 3.21 | 14,149 | 6 % |
| Learning rate 100 times too high | 3.21 | 2.47 | 11 % |

```python
# Mock 19: one small language model, six broken copies of it.
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)
V, L, PAD = 17, 12, 16                       # 16 numbers and one padding sign

def batch(n, gen, padded=False):
    """Rows such as 3 5 7 9 ...: start and step are random, counting modulo 16."""
    start = torch.randint(0, 16, (n, 1), generator=gen)
    step = torch.randint(0, 16, (n, 1), generator=gen)
    x = (start + step * torch.arange(L)) % 16
    if padded:                               # shorter rows are filled up with PAD
        length = torch.randint(3, L + 1, (n, 1), generator=gen)
        x = torch.where(torch.arange(L) < length, x, PAD)
    return x

class Small(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.token = nn.Embedding(V, width)
        self.place = nn.Embedding(L, width)
        layer = nn.TransformerEncoderLayer(width, 4, 128, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Linear(width, V)

    def forward(self, x, masked=True):
        n = x.shape[1]
        h = self.token(x) + self.place(torch.arange(n))
        mask = nn.Transformer.generate_square_subsequent_mask(n) if masked else None
        return self.head(self.body(h, mask=mask))

def run(bug, steps=700):
    torch.manual_seed(10219)
    gen = torch.Generator().manual_seed(1)
    net = Small()
    rate = 0.3 if bug == "learning rate 0.3" else 3e-3
    opt = torch.optim.AdamW(net.parameters(), lr=rate)
    trace = []
    for t in range(steps):
        x = batch(64, gen, padded=True)
        logits = net(x, masked=bug != "future visible")
        if bug == "target not shifted":
            guess, target = logits, x
        else:
            guess, target = logits[:, :-1], x[:, 1:]
        if bug == "softmax twice":
            guess = guess.softmax(-1)
        ignore = -100 if bug == "padding counted" else PAD
        loss = F.cross_entropy(guess.reshape(-1, V), target.reshape(-1),
                               ignore_index=ignore)
        if bug != "gradients never cleared":
            opt.zero_grad()
        loss.backward()
        opt.step()
        trace.append(loss.item())
    x = batch(500, gen)
    seen = x[:, :2]                          # honest test: continue from two numbers
    with torch.no_grad():
        while seen.shape[1] < L:
            seen = torch.cat([seen, net(seen)[:, -1:, :16].argmax(-1)], 1)
    right = (seen[:, 2:] == x[:, 2:]).float().mean().item()
    return trace[0], sum(trace[-50:]) / 50, right

print(f"guessing among {V} signs: loss {np.log(V):.2f}")
bugs = ["none", "target not shifted", "future visible", "padding counted",
        "softmax twice", "gradients never cleared", "learning rate 0.3"]
for bug in bugs:
    first, last, right = run(bug)
    print(f"{bug:24s} first loss {first:5.2f}, last {last:6.3f}, "
          f"continues correctly {right:.0%}")
```

Read it in groups. Two models have a *perfect* loss and can do nothing. They got the answer from the question. In the first, input and target were the same number, because nobody had moved the target by one place. In the second, each place was allowed to look at the following ones, because the **causal mask** was missing. In both cases the loss lies below the floor, and this is the alarm. Without the floor, one would celebrate.

One model learns and stays a little too high. It is also asked to predict when a row ends, which it cannot know. This is a mild fault. It is dangerous in real life because one never notices it.

One learns slowly and gets stuck. The function for the loss already contains a **softmax**, which turns outputs into probabilities. If the model applies one before, the function receives only numbers between 0 and 1. Then even a perfect answer, 1 for the right sign and 0 for the 16 others, becomes only $e/(e+16)=0.145$, a loss of 1.93. So there is a *false floor* at 1.93, and near it the gradients are weak.

The last two are told apart by the whole curve. With the high learning rate, the loss jumps to several thousand within the first steps. Then it creeps back and stays at about 2.5, hardly better than guessing. (We know from Mock 12 why it does not recover: the brake of Adam is still pulled.) If the gradients are never cleared, each step adds the new gradient to all old ones. The loss climbs without end, and the size of the gradient grows with it, from 1 at the start to 10 after 20 steps and 44 after 50 (measured in a separate run). One more test separates them. Divide the learning rate by ten. In a separate run, which is not printed here, the first model then continues 90 percent of the numbers correctly, and the second still only 18.

**The order that I would say aloud.** “I calculate the expected loss at the start and at the end. Then I take *one* batch of eight rows and train only on it. A healthy model learns it by heart in a minute. Here the loss may even fall below 0.43, because in eight fixed rows the numbers that depend on chance can be learned by heart too. If it cannot, the fault is in the model or the loss, and not in the data or the learning rate. Then I check the causal mask with a simple trick: I change the last number of a row, and the outputs at all earlier places must remain exactly the same. I print one example with its target, as text, and read it. And I let the finished model generate, because generation cannot cheat.”

*The interviewer pushes:* “It crashes only sometimes, after about 3,000 steps.” “Then it depends on something rare. I save the number of the batch and the shapes before each step, and repeat exactly the one that failed. Typical is a row that is longer than the table of positions, or an empty one. And if both faults have the same cause, for example rows that are cut wrongly, one repair will cure both. But I would not assume it.”

**Afterwards**, three of these checks become automatic tests that run in a minute: loss at the start, one batch by heart, no look into the future.

## Mock 20: three numbers that do not fit together

*The interviewer:* “You take over a model that predicts which customers will leave next month. About one in ten leaves. The AUC is 0.95 on the training data, 0.62 on a random tenth that was kept aside, and 0.55 on the most recent month. The probabilities are nearly all close to 0 or 1, and that is wrong. What do you do?” *(Reported: OpenAI, PracHub, 2025, in our wording. The solution is ours.)*

An AUC of 0.5 is a coin. Take the numbers in pairs, because each *difference* has its own meaning.

**From 0.95 to 0.62.** Both sets come from the same time and the same customers. The model has learned the training data by heart. This is **overfitting**: too many freedoms for too few examples. The difference has nothing to do with time.

**From 0.62 to 0.55.** Here something changes with time. Perhaps customers now leave for other reasons. Or perhaps even the 0.62 is too good: if the same customer appears in several months, a random division puts her June in the training and her July in the test, and the model recognizes the *person*. A division by time has less of this.

**Is 0.55 any better than a coin?** For a model without any knowledge, the AUC varies by chance with a standard error of about

```math
\sqrt{\frac{n_1+n_0+1}{12\,n_1n_0}} ,
```

where $n_1$ customers left and $n_0$ stayed. If the recent month has 2,000 customers, 200 of whom left, this is $\sqrt{2{,}001/(12\cdot200\cdot1{,}800)}=0.0215$. So 0.55 lies 2.3 standard errors above the coin. There is probably a little knowledge, but do not build a product on it.

**And the probabilities near 0 and 1?** The interviewer shows a line of the program: customers who left get the weight 10, so that both groups have about equal importance. What does this do? It is the prior shift of Mock 6! The model believes that leaving is ten times as frequent as it is. When it says 50 percent, the odds of 1 have to be divided by 10: $0.1/1.1=9$ percent. In addition, a model that has learned by heart is too sure of itself. Weights are not forbidden, but afterwards one must convert back or calibrate.

**The experiments, each with one prediction.** Mix the labels at random and train again: the test AUC must be close to 0.5. If it is clearly higher, information leaks through the division. Train with one input at a time: if a single one reaches 0.9, look at it with suspicion, for example “has called the cancellation hotline”, which is known only after the decision. Then a simple model with ten understandable inputs:

| Model | Training | Random tenth | Most recent month |
|---|---|---|---|
| Large trees, 300 inputs, weight 10 | 0.95 | 0.62 | 0.55 |
| Simple model, 10 inputs, no weights | 0.68 | 0.66 | 0.64 |

(The second row is invented like the rest of the solution.) It is worse on the training data and better where it matters. *Wrong turn:* “We need a larger model.” The first gap says that the present one is already too large for its data. From here one goes upwards step by step, and each addition must earn its place in the *recent month*, not in the random tenth. Several months in a row serve as tests, each with a model that knows only the time before. The last month of all is touched once, at the end.

## Mock 21: “nobody changed anything”

This case is real. Try it first, and then read who it was. The facts come from the report that the company published. The calculations with assumed numbers are ours and marked, and so is the sentence in the title. One hears it in nearly every such case.

*A product in which a language model writes programs.* For weeks, users complain. Some say, “It has become less intelligent.” Others say, “It forgets what we have discussed and repeats itself.” Others, “My monthly allowance is used up much faster.” The tests of the company do not show the problem at first. The model and the servers on which it runs are checked and found healthy. Customers who use the model directly through the programming interface are not affected.

**First question: what does the last sentence tell you?** It is the crossed table once more, given for free. Same model, two ways to use it, and the trouble is on one side. So look at what stands *between* the user and the model: settings, the text in front of each conversation, the memory of the conversation, the program.

**Second question: one cause or several?** The three complaints are quite different. If it were one fault, one would expect one kind of complaint, or at least one group. So make a table by complaint, with the time of the first reports, and do not look for *the* cause.

The report (Anthropic, 23 April 2026, on Claude Code) names three changes:

| Change | From | Until | Purpose | Effect |
|---|---|---|---|---|
| The default for how long the model thinks went from “high” to “medium” | 4 March | 7 April | Shorter waiting times | Users found the answers less intelligent |
| Old thinking is removed from sessions that were idle for more than an hour. By mistake, this happened again in *every* later step | 26 March | 10 April | Quicker and cheaper continuation | Forgetful, repetitive. The stored beginning of the conversation could not be used again, which probably used up the allowances faster |
| An instruction for shorter answers | 16 April | 20 April | Less text | In a broader test later, 3 percent worse for two models |

(The third change was delivered together with a new version of the model, which made the picture even less clear.) So the weights of the models were innocent. But “nobody changed anything” was not true. It is hardly ever true.

**Why did the tests see nothing?** Let us calculate for the third change, with assumptions. Suppose that a test has 500 tasks, of which 70 percent are solved, and that a change makes the result 3 points worse. The difference of two such results has a standard error of $\sqrt{2\cdot0.7\cdot0.3/500}=0.029$, or 2.9 points. A loss of 3 points is then hardly larger than chance! To see it with three standard errors, one needs $2\cdot0.21\cdot(3/0.03)^2=4{,}200$ tasks per version. (Comparing the same tasks in pairs needs fewer.) So “our tests showed no loss” is true and says little. One must ask what the smallest loss is that the test *could* have shown.

The second fault escaped for another reason. It appeared only in sessions that had been idle for an hour. Which test waits for an hour? Suppose that 15 percent of the sessions are of this kind and that they become 20 points worse. The total falls by 3 points and drowns again. Within this group, it is a crash. According to the report, two unrelated experiments also made it difficult to reproduce the fault inside the company, and confirming the cause took more than a week.

**What does one learn from it?** Employees should use exactly the version that the customers have. A default setting and one sentence of instruction are *releases*: they need a number, a test and a slow start like a new model. Tests need groups for the unusual paths: old sessions, long sessions, interrupted ones. And overlapping changes at different speeds look like fog. If each change starts first for a random part of the users, one can switch each off alone, and the fog lifts.

**What can change when nobody changes anything?** Go through this list in every such case.

| Changes by itself | Example |
|---|---|
| Time | A certificate expires. A table of holidays ends in December. A counter overflows |
| Data | A supplier renames a column. A file becomes empty |
| The mixture of users | A new country, longer conversations, a school holiday |
| Things that belong to others | “Latest version” of a library or of a hosted model behind the same name |
| Quantity | The table no longer fits into memory. The disk is full |
| Settings outside the release | A switch on a server, an experiment, a limit, a rule in a database |
| Hardware | A new type of machine, a chip that calculates wrongly |

## Can a machine lead the investigation?

An agent that reads logs and compares versions is a tempting idea, and Chapter 77 discusses how to use one safely. For this chapter something else is interesting: the agents make the same mistakes as candidates.

Cloud-OpsBench (Wang and others, 2026) has 754 cases of 57 kinds, in which an agent must investigate actively. The best systems name the right cause in up to 78 percent of the cases of one simulated shop and 68 percent of those of another. But GPT-5 often gave the *right* cause without having collected the evidence for it, in 33 and 29 percent of the cases. In an interview, this is the candidate who says “It is the cache” and cannot say why. A correct guess is worth little, because next time it will be a wrong one, spoken with the same confidence.

Kim and others (2026) read 1,675 runs of agents and sorted the failures. The most frequent were invented readings of the data and searches that were stopped too early, and they appeared in weak and strong models alike. And Bi and others (2026) compared simple agents, who may look wherever they want, with agents whose steps were fixed in advance by their authors. On 90 cases the free ones were better (65 to 77 percent right in first place, against 16 to 53). In a case study, the fixed steps led past the decisive evidence.

This last result is also a warning about this chapter. The method is a help and not a form to fill in. If the interviewer says something that points directly to the cause, go there.

## Four complete design conversations

The mocks above begin with a fault. In a design interview it is often the other way round: you design, and in the middle the interviewer breaks something. The four rounds show how to change an answer without starting again. The questions of the interviewer are in italics. Stop at each of them and answer yourself first.

### Round A: a global product-search launch

**Prompt, 50 minutes.** *“Design the product search for a shop with 20 million queries per day. One market is new and has almost no history.”*

“First I ask what success is. I assume completed purchases that are not returned. I also need the promised time, say 300 ms for 99 percent, how fresh the stock must be, and what exists today. Now the load. 20 million per day are $2\cdot10^7/86{,}400=231$ per second. At the busiest time I assume five times as many, 1,160. I plan for 2,000, so that I have a reserve.

The catalogue flows into a search index, and deletions too, quickly. A query goes two ways at once: a search by words, and a search by meaning with vectors. Both together give 500 candidates. A light model orders them, a heavier one looks at the best 50. Before the output, rules check what may be sold to this customer. Each request leaves a line in the log: what was found, what was shown, in which place, with which versions.

For the new market I would not train a special ranker. There is nothing to learn from yet. I begin with the search by words, with model inputs that come from the *content*, such as title, picture and price, and with a simple, well-calibrated ranker. The most important thing is the log. Without the products that were shown and *not* bought, we will know as little in half a year as today.”

*“How do you know that it is good?”* “In layers. For 1,000 queries, people mark which products fit. This gives recall for the search and the quality of the order. I divide by time, and I look separately at rare queries and new products. Then the new system runs in the shadow, then for 1 percent, and then in an experiment with completed purchases.”

*“One of your three regions has just failed.”* “How much can each one carry? Assume 900 queries per second, measured. Normally each has 387, that is 43 percent. With two regions it is 580, or 64 percent. That works. If it were above about 80 percent, the waiting times would explode (Chapter 77), and then I would refuse or simplify some requests *before* the queues grow. The simple answers use fewer candidates and no personal ranking. But never without the check of what may be sold.”

*“New law: in the new market, a third of the products may no longer be shown to certain customers.”* The trap is to improve the final ranker. “The danger is at the front. If the search brings 500 candidates and the filter comes afterwards, only 50 permitted ones may be left for some queries. So I measure recall *among the permitted products*. Then I filter inside the search, or I build separate parts of the index for frequent rules, or I fetch more candidates as long as time permits.”

“What I do not know yet: the real times, the recall for rare filters, and whether the marks of our testers fit the taste of the new market. These I would measure first.” Chapters 79 and 82 treat the search, and the mock library has longer versions.

### Round B: a frontier agent-training and serving platform

**Prompt, 60 minutes.** *“Design a platform for a programming agent. It learns from tasks in closed environments, and at the same time it serves users.”*

“These are two different services that share a model, so I separate them. The one for users must answer quickly. The one for training must do much work per hour, and nobody notices a delay of a minute. If both share the same queue, a few long training tasks will block the users.

The training path has these stations: the agent writes a solution in a closed environment, a separate program judges it, a trainer changes the model, a fixed test decides whether the new version may go out. For each attempt we store the model, the environment, the settings, all actions, the result, the judge with its version and the cost. Secrets and real side effects stay outside. If an attempt runs out of time, it is ended and marked as ‘time over’. It is never silently counted as a half success, because the agent would learn from this.

How large? With 20 new attempts per second of 5 minutes each, $20\cdot300=6{,}000$ environments are open at once.”

*“The reward has risen for days, but the programs have not become better.”* “Then the agent has found a hole in the judge. I freeze the model and the judge, take fresh tasks, and let people judge blindly at the same budget. I read the best-paid attempts. The hole is closed, and the training goes back to a version *before* it was found, because the habit is already in the weights. The new judge is tested on tasks that were not used to improve it. Chapter 101 works this out.”

*“A tool now sometimes needs 40 minutes.”* “Then no expensive GPU may wait for it. I store the state of the conversation, free the memory and continue when the answer arrives. The call gets a number that does not change. If the connection breaks and we ask again, the tool recognizes the number and does not do the work twice. The state is ‘waiting’, ‘done’, ‘failed’ or ‘cancelled’, and somebody looks regularly for calls that have been waiting for too long.”

*“The new version is bad. Go back.”* “To the whole bundle: model, tokenizer, descriptions of the tools, rules and settings. The hard part is the conversations that are open now. They have begun with the new tool format. Either they finish with the new version, or a translator converts their state. I would have tested this *before* the release.”

“At the end I would compare both versions on the same fresh tasks in pairs, test the load and the failure of one machine group, and write down why we decided as we did.” The company-style mocks in the library are practice material in the style of such companies, and no report of what happens there.

### Round C: safeguards, evaluation, and causal research

**Prompt, 55 minutes.** *“Design a platform that recognizes dangerous behaviour of a model and its tools, and on which researchers can also examine how the model works inside.”*

“What is dangerous here? I choose one example: an agent with access to customer data sends some of it outside. Then I separate four things that are easily mixed. The *lock* at the tool decides in milliseconds and does not depend on the opinion of the model: this agent may not send mail to strangers, full stop. The *watcher* reads along and raises alarms. The *examination* tests new versions before they go out. And the *laboratory* for research gets copies and no keys.

For the examination I need two kinds of tasks. Those drawn at random from normal use tell us how often something happens. Those that attackers invented tell us what is possible. If I want one number from both, I must know with which probability each task was chosen. Cases that helped us to *find* a problem are not used to prove that it is solved.”

*“In 3,000 tests there was not a single incident. So the model is safe.”* “It is good news with a size. If the true rate were $p$, we would see no incident with probability $(1-p)^{3000}$. This becomes smaller than 5 percent when $p$ exceeds about 0.001, that is 3 divided by 3,000. So we know: less than about one in a thousand, *for tasks like these*. With a million tasks per day, up to a thousand incidents would still be possible. If many of the 3,000 are variants of the same idea, we know less. And about attacks that nobody has tried, we know nothing.”

*“One of our researchers can read ‘deception’ from the activations with 95 percent accuracy. Then we have it.”* “She can *read* it. This does not show that the model *uses* it. The thermometer on the wall also shows the temperature, and turning its hand does not heat the room. So I would change the activation in this direction and see whether the behaviour changes, and I would change a random direction by the same amount as a comparison. I would test on tasks that were not used to find the direction. And I would check whether the change does not simply damage the model in general.” Chapter 67 has an example in which a perfect reader has no influence at all.

*“May we then use it to block?”* “As an additional alarm, after a test in the shadow. Not as the lock. And I decide in advance what happens if the watcher itself fails: for dangerous tools the action waits, for harmless ones it goes on and is checked later.” The conversation ends with the next smallest experiment that would separate two explanations, and with a list of what is still missing before more users get access.

### Round D: a quantitative/product engineering change

**Prompt, 50 minutes.** *“A service makes a decision within a few milliseconds. Somebody has found that its historical data contain information from the future. In addition, it has become slower. Repair both, write a component, and defend your experiment.”* Such mixtures of data, algorithms and proof are used here as preparation for companies such as G-Research and Bending Spoons. This assignment is ours and not a report about their questions.

“I begin with *one* decision, last Tuesday at 10:15:00. What did the service know at this moment? I rebuild it by hand and compare it with the line in the training table. If the table contains a value that was corrected at 11:00, I have found the leak in ten minutes. There are four usual places: corrected values, connections in a graph that came later, averages over the whole period, and a random division of days that belong together.

I keep the old, wrong evaluation. It shows how much of the success was the leak. Then the table is built anew with two times for each value: when it *happened* and when we *knew* it. Only values whose second time lies before the decision may be used.”

*“And the speed?”* “I measure before I improve. A profile of the path with real requests. Often the time is not in the algorithm but in copying, in reserving memory or in waiting for a file.”

*“Write the component. We want the sum of any range of a list as it was at any earlier version.”* “A segment tree in which an update does not overwrite. It creates new nodes along one path from leaf to root and shares all others. With a million entries, one update creates 21 nodes, because $\log_2(10^6)\approx20$ steps lie between leaf and root. A query also visits a number of nodes that grows only with the logarithm. Old versions remain, because nothing is ever changed. I test it against a simple list with thousands of random operations, also with updates that start from an *old* version.” The DSA book builds this structure.

*“Could we not simply estimate the sum?”* “Yes, if the decision tolerates an error of, say, 1 percent. Then I say the error and its probability, and I compare the decisions and not only the sums.”

*“How do you prove that the new version is better?”* “First I say what I will measure and how much improvement is worth it. Then the same requests go to both versions, in pairs, with the same machines. If the decision influences what we see later, only an experiment by lot can answer. I give an interval, and I keep the way back open. And I do not promise a profit from three months of old data. How many ideas were tried before this one was shown to me? This number belongs in the report.”

## A practice rubric that does not mistake reading for readiness

After reading 21 solutions, one has the feeling that one can do it. This feeling is deceptive, because the solutions were chosen to be understandable. Only an attempt without the page can show it. Ask a friend to play the interviewer, hand over the solution, and ask for answers only to what you ask. Record yourself. Then give points for what can be *heard* on the recording:

| What can be heard | 0 | 1 | 2 |
|---|---|---|---|
| The symptom is made precise | Not at all | After being asked | Number, size, time, group, first |
| Users are protected | Forgotten | Mentioned | With the condition for a safe way back |
| Explanations | One | A long list | Three or four with different traces |
| Choice of the check | By habit | With a reason | With a prediction before the result |
| Calculation | None | A number without a check | Explains the size of the effect |
| Change of mind | Defends the first idea | Gives in | Says what was refuted and by which fact |
| Conclusion | A repair | And a test | And the alarm that was missing |

14 points are possible. Below 8, repeat the *same* case after a week. Above 11, take one that you do not know. A perfect result on a case that you know by heart is worth less than 9 points on a new one.

For design rounds, listen for other things as well: a decision and what it is divided by; one limit that was really calculated; historical data that contain only what was known then; a simple first version; the loop between the product and its own training data; what must fit together in a release; one failure with its consequences; an evaluation with uncertainty; and whether the design changes when an assumption changes.

Then add what your role needs. For research: explain one of your own projects truthfully, including what did not work, make one derivation at the board and propose a new experiment. For systems: write a program that runs, measure it and break it on purpose. For applied work: a question of cause and effect, a decision about a product, and a query on data in which one row is not one customer. And be modest at the end. You can defend that you solved *these* tasks under these conditions. Nobody can promise you the next question.

## Interview questions with model answers

**“An A/B test's lift decays over time. What are the explanations?”** Curiosity that fades, or both groups learning from a common log. A goal like clicks that wins first and tires people later. Groups that share a supply. Or a measurement that loses users of one group. I would draw the lift by the date *and* by the days since a user's first contact. If it fades along the user's own days, it is curiosity. If it falls for all on the same date, something common has changed.

**“Offline AUC improved; online CTR fell. Where do you look first?”** At the inputs, because this check is quick and the fault is frequent. I take the same requests and compare the values in the service with those in the training table. At the same time I look at how often the new model was too slow and an emergency answer was given. Then come the subtler things: the stored data show only what the old model chose, AUC does not look at the first places in particular, and an input may know the future.

**“Why might 1,024 GPUs be only 2.5 times faster than 64?”** Because the exchange does not shrink. With a fixed batch, the calculation per GPU becomes 16 times shorter, and the exchange stays or grows. If a step needs $60/N$ seconds plus half a second, it can never become shorter than half a second. I measure at 128, 256 and 512 to see whether it is this smooth law or a break at one place.

**“Why doesn't AUC detect miscalibration?”** It only asks who stands before whom. Halve all scores, and the order remains. The mean of the scores then says half as many frauds as there are, and the AUC has not moved.

**“What do you do first when a production metric falls sharply?”** I say exactly what fell, by how much, since when and for whom. If users are harmed and there is a safe way back, I take it and search with stored copies. Then I look at what changed shortly before, including things that are not called a release, such as a switch or a supplier's file.

**“How do you choose the next check?”** It must be able to give different answers under different suspects. Among these I take the one that separates most per hour. Before I look, I say what I expect. A check whose result would not change my next step can be left out.

**“How do you know that you have found the root cause?”** Three signs. It explains the size, the time and the affected group. If I undo it for a random part of the users, the fault disappears there and stays elsewhere. And if I introduce it on purpose in a test, the fault appears. Then I ask why nobody noticed it, because this is usually the second cause.

**“A colleague suggests restarting everything.”** If it helps the users now, yes, but first I copy the logs, the memory state and some failing examples. A restart that “cures” an unknown fault has postponed it and destroyed the traces.

**“The metric recovered by itself. Can we close the case?”** Users are fine, so nobody has to work tonight. But a fault that leaves by itself can also return by itself. I write down when it ended and what happened at this time, and I keep the examples. If the end coincides with something, such as an expired cache or the end of a campaign, this is a clue and perhaps already the solution.

## Hard interview questions with worked answers

**Q1. “The A/B test shows +2% revenue, but the sample sizes are 50.6% treatment and 49.4% control under a 50/50 design with ten million users. Do you trust the result?”** No. By chance, the share of one group varies by $\sqrt{0.25/10^7}=0.00016$, or 0.016 percentage points. We are 0.6 points away, 38 times as much. So people are missing in one group, or they are counted twice. (This is called a **sample-ratio mismatch**.) They are not missing by chance. For example, if the old app crashes before it can report, its unluckiest users are not in the statistics, and the old group looks better than it is. Until the cause is known, the 2 percent mean nothing, in neither direction. I would not repair it by weighting. I would look for the place where the ratio is still 50 to 50 and the first place where it is not.

**Q2. “Your model retrains daily. Yesterday's model performs 5% worse online, yet its offline validation was normal. What happened, and how should the pipeline prevent it?”** The test data came from the same day as the training data. If this day was sick, both are, and they agree wonderfully. Or the model is fine and was delivered with the wrong version of the inputs, which no offline test sees. So I compare the day with the days before: number of rows, share of purchases, empty values. I give the new and the old model the same fixed 10,000 examples and compare their scores. And I check the versions in the service. For the future: the day must pass a check before it may be used for training. The model must also pass a fixed set that never changes. New and old model see the same live requests in the shadow. And the release begins small and goes back by itself.

**Q3. “A model trained on 2% fraud base rate is deployed in a region where the base rate is 0.5%. The threshold was chosen for 90% precision. What happens, and what do you do?”** Assume that frauds look the same everywhere. Then the model still finds the same share of them, so recall stays. But there are four times fewer frauds per honest payment, and the false alarms remain. Of the flagged payments, 9 were frauds for each honest one. Now it is $9\cdot\dfrac{0.005/0.995}{0.02/0.98}=2.2$ to 1, so the precision falls to $2.2/3.2=69$ percent. I correct the probabilities with the formula of Mock 6 and choose the threshold again for this region. If 90 percent precision is a must, fewer frauds will be found. And I check with mature local labels whether the assumption was true.

**Q4. “Accuracy fell from 80 to 77 percent. But for new and for old customers it is exactly the same as before. Is this a bug?”** *(A follow-up of this kind is reported from OpenAI, PracHub, 2025, in our wording.)* Not in the model. The *mixture* has changed. Suppose that it is 85 percent for old and 65 for new customers. With 75 percent old ones the total is $0.75\cdot85+0.25\cdot65=80$, and with 60 percent it is $0.6\cdot85+0.4\cdot65=77$. So we have more new customers, which may even be good news. Before I say this, I check that the division really covers the change: inside “new customers” there may still be a group that got worse and one that got better. For the wall I would show both groups, and a total with fixed weights.

**Q5. “The change log is empty, and still the accuracy has fallen. How do you go on?”** *(Reported: OpenAI, PracHub, 2025, as a follow-up, in our wording.)* An empty change log means that nobody has written something down. I give 1,000 stored requests to the system again. If today's answers differ from the stored ones, *our system* has changed, whatever the log says. Then I look for switches, experiments, libraries without a fixed version, a hosted model behind the same name, another type of machine. If the answers are the same, the *world or the measurement* has changed: other users, a supplier, late labels, another definition. One replay divides the world into two halves. After that I date the beginning to the minute, because each candidate has a time.

**Q6. “Labels come after ten days. Do you roll back today?”** *(Reported: OpenAI, PracHub, 2025, as a follow-up, in our wording.)* I decide with what I have today. Do the scores of the new model differ from those of the old one on the same requests? Are there more complaints, returns, corrections by people? Are important inputs empty? From this I estimate the probability $q$ that the new model does harm. Then I compare $q$ times the damage of ten days with the price of going back. If the damage is 5,000 per day and going back costs 4,000, then $q>4{,}000/50{,}000=8$ percent is enough. In addition, I send 5 percent of the traffic to the other version *by lot*, whichever way I decide. In ten days, I will then have a clean comparison.

**Q7. “Two teams have each found ‘the’ cause of the same incident. Both have a curve that fits. How do you decide?”** I ask each team for a prediction in which the other one would disagree. If the network is guilty, small and large models must suffer alike. If the new library is guilty, only those that use it. Then the two causes are crossed: both present, only A, only B, none. Four cells, and the interaction becomes visible too. It may well be that both are right and that only together they were harmful. What does not help is a third curve that fits.

**Q8. “We cannot reproduce the fault.”** That is a result, not a dead end. It says that our repetition lacks something that the real case has. So I write down all the differences: data, length, order of the requests, load, version, machine, rights of the user, time, content of the cache. Then I go halfway: from the working case towards the failing one, half of the differences at a time. With 32 differences, five tests are enough if one single difference is responsible, because $2^5=32$. If it appears only under load, I record real traffic and play it back faster. And meanwhile I build in a recorder that keeps the full state when the fault comes next time.

**Q9. “After your repair, the error rate has gone from 4 to 3 percent of 1,000 requests. Did the repair work?”** I do not know yet. By chance, the difference varies by $\sqrt{0.04\cdot0.96/1{,}000+0.03\cdot0.97/1{,}000}=0.0082$, so 0.8 points. We see 1.0. That is hardly more than chance. There is also a trap: we repaired *because* the rate was unusually high. Rates that were high by chance fall by themselves afterwards. This is **regression to the mean**. So I repair only a random half, measure until the uncertainty is about 0.3 points, and look above all at the kind of error that the repair is meant for. This kind should have disappeared, and the others should be the same.

**Q10. “Our training job has become 30 percent slower over three weeks, without a jump.”** A slow change speaks against a release and for something that grows or wears out. What grows? The number of files, the length of the texts, the size of the logs, the filling of a disk, the number of other jobs in the same network. I take the exact job of three weeks ago, with the same data, and run it today for ten minutes. If it is slow too, the machines or the shared network are guilty. If it is quick, our job has changed. Then I compare the parts of a step from both weeks: loading, calculating, exchanging, saving. The part that has grown shows where to look.

**Q11. “Design an experiment that tells whether your alarm system would have found this incident.”** I put the incident in again, on purpose. On a copy of the service with recorded traffic, I make the input empty for 40 percent of the requests, as it was then, and measure how long it takes until somebody is called. Then I make it smaller: 10, 3 and 1 percent. This gives a curve, damage against time to the alarm, and I know the smallest fault that we would notice within an hour. I also run a normal week and count false alarms. An alarm that rings every night will be switched off by the third week. Such tests belong into the calendar, because alarms too break in silence.

**Q12. “You have 20 minutes left, and your favourite hypothesis has just been refuted. What do you say?”** “Good, that saves us time.” And then I say what we have learned from it: “If the service gives the same scores offline and online, the inputs and the program are innocent. What remains is that the new model shows *other* items than the old one, or that we count differently. The second is quicker to check, so I would now calculate the metric from the raw data.” The interviewer often refutes a good idea on purpose, to see whether somebody defends it, drops everything, or goes on in an orderly way.

## Exercises

**Exercise 102.1.** For each of these symptoms, name the single measurement that would best discriminate between the two leading hypotheses: (a) online CTR fell after a model launch: skew or counterfactual bias? (b) Pretraining loss spike: bad data or hardware fault? (c) Lift decays: novelty or feedback loop through pooled retraining?

*Solution.* (a) Take the same requests and compare the inputs that were served with those in the training table. If the inputs are skewed, they differ. If the evaluation is biased by what the old model showed, they agree. (b) Repeat the steps from the last checkpoint with the same data in the same order on other machines. A hardware fault stays with the machine. Bad data bring the spike along. Repeat it a few times, because some faults come and go. And remember that a batch may be harmful only to a model in this state. So use the same checkpoint and not an early one. (c) Draw the lift by the date and by the days since the first contact. Curiosity fades along each user's own days. A common nightly training makes it fall for all users on the same date.

**Exercise 102.2.** A step on 64 GPUs takes 1.0 s of compute and 0.1 s of exposed communication. On 1,024 GPUs with a fixed global batch, compute per GPU falls proportionally and exposed communication becomes 0.35 s. What is the speed-up, and what if the global batch scales with the GPU count instead?

*Solution.* With a fixed batch, the calculation takes $1.0/16=0.0625$ s, and the step 0.4125 s instead of 1.1. The speed-up is $1.1/0.4125=2.7$. If each GPU keeps its work, a step takes $1.0+0.35=1.35$ s but processes 16 times as much data. The throughput rises by $16\cdot1.1/1.35=13$ times. This helps the learning only as long as the larger batch is still useful, that is, below about the critical batch size.

**Exercise 102.3.** Derive the prior-shift correction formula from Bayes' rule.

*Solution.* Let $\Lambda$ say how many times more often this input $x$ occurs among the positive examples than among the negative ones. By Bayes' rule in odds, $\frac{p}{1-p}=\Lambda\cdot\frac{\pi}{1-\pi}$. If only the base rate changes, $\Lambda$ stays the same, so also $\frac{p'}{1-p'}=\Lambda\cdot\frac{\pi'}{1-\pi'}$. Divide the second equation by the first. $\Lambda$ cancels, and

```math
\frac{p'}{1-p'}=\frac{p}{1-p}\cdot\frac{\pi'(1-\pi)}{\pi(1-\pi')} .
```

Call the right side $A/B$ with $A=\pi'p/\pi$ and $B=(1-\pi')(1-p)/(1-\pi)$. From $p'/(1-p')=A/B$ follows $p'=A/(A+B)$, the formula of Mock 6.

**Exercise 102.4.** Write a hypothesis tree (at least eight leaves across data, model, serving, measurement and world) for "the search engine's click-through rate on the first result fell 4% overnight".

*Solution.* Data: the correction of spelling mistakes is switched off, many documents disappeared from the index. Model: a new ranker, or the old one trained on a bad day. Service: an input is missing and replaced by a default, the ranker is too slow and a simple order is shown, a cache returns yesterday's results. Measurement: double clicks are now counted once, or clicks from one app version are lost. World: an event brings other questions, a holiday. And one leaf that belongs to several branches: a box above the results now gives the answer directly. Then people click less because they are *served better*. The metric falls and the product improves. This is a frequent trap, and one recognizes it when people also repeat their search less often.

### More practice, from easy to hard

**Exercise 102.5.** Improve these three complaints so that they can be investigated: “The app is slow.” “The chatbot has become stupid.” “Sales are strange.”

*Solution.* For example: “Since Monday at 8:00, 5 percent of the requests from Spain have needed more than 3 seconds, before it was 1 percent. Others are unchanged.” “Since the version of 3 May, questions about invoices are solved in 60 instead of 75 percent of the cases. Other questions are unchanged.” “Since the first of the month, the number of orders is normal, but the mean value has fallen from 50 to 41 euros, only for new customers.” Each has a number, a size, a time, a group and something that is unchanged.

**Exercise 102.6.** A shop has 60 percent phone and 40 percent computer visitors. Phones convert at 5 percent, computers at 10. One morning, phones are at 4 percent and computers at 10. What was the total, and what is it now? Which part of the loss do phones explain?

*Solution.* Before $0.6\cdot5+0.4\cdot10=7.0$ percent, now $0.6\cdot4+0.4\cdot10=6.4$. The phones lose $0.6\cdot1=0.6$ points, the whole loss.

**Exercise 102.7.** The same shop again: phones 5 percent, computers 10, both unchanged, but now 80 percent of the visitors use phones. What is the total? What do you report?

*Solution.* $0.8\cdot5+0.2\cdot10=6.0$ percent. The total falls by a full point, and nobody buys less than before in either group. I report a change of the mixture, ask where the new phone visitors come from, and look at the absolute number of purchases, which may have risen.

**Exercise 102.8.** Which place of the tree (data, model, service, measurement, world) fits best? (a) Purchases in the app fall by 15 percent, and the bank sees no change. (b) All answers from one of 20 machines are bad. (c) An input is suddenly empty in half of the rows. (d) Umbrellas sell badly in a dry autumn.

*Solution.* (a) Measurement. (b) Service. (c) Data, or the service if only the live values are empty and the table is complete. (d) World.

**Exercise 102.9.** Of 200 old incidents, 120 were bad inputs and 80 bad models. A check is positive for 90 percent of the bad inputs and 25 percent of the bad models. It is positive now. How probable is a bad input? And if it is negative?

*Solution.* Positive are 108 and 20 cases. So $108/128=84$ percent. Negative are 12 and 60: $12/72=17$ percent.

**Exercise 102.10.** Four suspects are equally probable. A check says for certain whether the culprit is among the first two. How many bits does it bring? How many such checks do you need at least? What does a check bring that singles out one suspect for certain?

*Solution.* Before: $\log_24=2$ bits. After: 1 bit in both cases. So it brings 1 bit, and two such checks are enough. The check for one suspect: with probability 1/4 we are finished (0 bits), with 3/4 three remain ($\log_23=1.585$). On average $1.189$ remain, so it brings only 0.811. Halving is better than guessing one by one, if both cost the same.

**Exercise 102.11.** Three repairs: A helps with probability 0.4 and takes 20 minutes, B 0.3 and 5 minutes, C 0.3 and 30 minutes. Exactly one of them is the right one. In which order do you try them, and how long does it take on average?

*Solution.* The ratios are 0.02, 0.06 and 0.01. So B, A, C. B is always paid: 5. A is needed in 70 percent of the cases: 14. C is needed if neither helped, 30 percent: 9. Together 28 minutes. The order by probability alone, A, B, C, gives $20+0.6\cdot5+0.3\cdot30=32$.

**Exercise 102.12.** A fault costs 500 euros per hour. The search takes 6 hours. Going back costs 900 euros. From which probability of guilt do you go back at once? What if the search takes only one hour?

*Solution.* $900/(500\cdot6)=0.3$. With one hour it would be $900/500>1$, so never: search first.

**Exercise 102.13.** After a release, p50 rises from 40 to 80 ms and p99 from 200 to 240. After another, p50 stays at 40 and p99 rises from 200 to 900. What do you suspect in each case?

*Solution.* In the first case, every request has got about 40 ms more, for example an additional call for all. In the second, something happens to more than 1 percent of the requests, or enough to move the last percent: a lookup for certain users, a full cache, a pause of the program, a slow part among many. Look for what the slow requests have in common.

**Exercise 102.14.** A request asks 50 machines and waits for all. Each is slow in 0.5 percent of the cases. How many requests are slow? How rare must slowness be so that only 1 percent of the requests are affected?

*Solution.* $1-0.995^{50}=22$ percent. We need $1-(1-s)^{50}=0.01$, so $s\approx0.01/50=0.0002$, 0.02 percent.

**Exercise 102.15.** A model had an error rate of 4 percent in a test with 400 examples. The next version has 5 percent. The leader wants to go back. Your opinion?

*Solution.* That is 16 errors against 20. The difference has a standard error of $\sqrt{(0.04\cdot0.96+0.05\cdot0.95)/400}=0.0147$, 1.5 points. One point is no evidence. If both were tested on the same examples, I compare only those on which they differ. Then I look at *which* errors are new. One new severe error can weigh more than four small ones.

**Exercise 102.16.** From $t(N)=a/N+b$, a team measures 10 s on 8 GPUs and 4 s on 32. Find $a$ and $b$. What do you predict for 128, and what is the largest possible speed-up over 8 GPUs?

*Solution.* $a(1/8-1/32)=6$, so $a=6/0.09375=64$, and $b=10-8=2$. For 128: $0.5+2=2.5$ s. The limit is $10/2=5$ times.

**Exercise 102.17.** The bill of a service: 50 percent model, 30 percent reading data, 20 percent the rest. Somebody makes the model 10 times cheaper. How much cheaper is the total? What would have been reached by halving *all* items?

*Solution.* $0.05+0.3+0.2=0.55$, so 1.8 times cheaper. Halving everything gives 2 times. The impressive factor of 10 is beaten by a boring 2 in all places.

**Exercise 102.18.** Observed ÷ predicted purchases are 1.00 for users with a certain input and 0.5 for users without it. The share without rises from 2 to 20 percent. What happens to the total? Is it good or bad news that it is below 1?

*Solution.* From $0.98+0.02\cdot0.5=0.99$ to $0.8+0.2\cdot0.5=0.90$. The model now promises 11 percent more purchases than happen ($1/0.9$). An auction that uses these numbers bids too much. Neither direction is good news. The direction tells us what kind of money we lose.

**Exercise 102.19.** An index uses the plain dot product. Text A has the vector $(3,0)$, text B $(0.8,0.6)$, and the question is $(0.6,0.8)$. Who wins, and who should win?

*Solution.* A gets 1.8, B gets $0.48+0.48=0.96$. A wins. By direction: A's cosine is $1.8/3=0.6$, and B's is 0.96, because B has length 1. So B should win. The vectors must be brought to length 1 before they are stored.

**Exercise 102.20.** In a test, 30 percent of the questions were in the training data. On these a model gets 95 percent, on the others 50. What is the total? A second model has seen none and gets 58 percent. Which one do you take?

*Solution.* $0.3\cdot95+0.7\cdot50=63.5$. On unseen questions, 58 is better than 50, so the second one, if its questions are comparable. To make sure, both should be tested on the 70 percent that neither has seen.

**Exercise 102.21.** The first model is run through a loop: two topics, each with a true click rate of 10 percent. After 10 views each, topic 1 has 2 clicks and topic 2 has 0. The feed always shows the topic with the best estimate. What happens? Name two different remedies.

*Solution.* Topic 1 is shown, and its estimate goes to 10 percent. Topic 2 stays at 0 and is never shown again, although it is equally good. Remedies: show a small share by lot. Or start with a cautious belief instead of 0, for example as if one had already seen 10 clicks in 100 views. Then topic 2 is at $10/110=9.1$ percent and gets another chance as soon as topic 1 has a bad day. A third way is to add a bonus for topics that have been seen seldom.

**Exercise 102.22.** One of 128 ranks has a loss of 50, and the others have 2.0. What does the mean show? From which value of the one rank would an alarm at “mean above 3” ring?

*Solution.* $(127\cdot2+50)/128=2.375$, which looks harmless. The alarm rings above $3\cdot128-254=130$. So one needs an alarm on the *largest* loss of a rank.

**Exercise 102.23.** Three ranks have loss sums of 400, 900 and 0 with 200, 300 and 0 counted tokens. Calculate the right mean loss and the mean of the means, and say what the third rank must do.

*Solution.* $1{,}300/500=2.6$. The means are 2 and 3, on average 2.5, and the third would be 0/0. It sends the pair (0, 0) and takes part in every collective.

**Exercise 102.24.** In a collective, four ranks arrive at 0, 3, 2 and 4 ms, and it ends at 350 ms. In another, they arrive at 0, 340, 1 and 2, and it ends at 350. Where do you look?

*Solution.* First: skew 4, service time 346 ms, so the network or the algorithm. Second: skew 340, service time 10, so what the second rank did before.

**Exercise 102.25.** Adam with $\beta_1=0.9$ and $\beta_2=0.99$ meets one huge gradient. What is the largest first step, and how far does the weight move in total, if the brake $v$ stays constant meanwhile? Compare it with 0.999.

*Solution.* First step: $0.1/\sqrt{0.01}=1$ learning rate, instead of 3.16. In total $1/(1-0.9)=10$ instead of 32. (In truth $v$ now also shrinks a little in the meantime, so it is somewhat more than 10.) A shorter memory of the brake makes a single spike less harmful, and it is forgotten after hundreds instead of thousands of steps. The price is a noisier brake in normal times.

**Exercise 102.26.** A policy shows A in 80 and B in 20 percent of 1,000 visits. A was bought 40 times, B 30 times. Estimate by IPS the sales of a policy that shows B always. What is the value of the policy that shows C always, which was never shown?

*Solution.* Weight for B: $1/0.2=5$. So $30\cdot5=150$ sales per 1,000 visits, against 70 today. For C nothing can be said. The support is missing.

**Exercise 102.27.** Weights: 9 times 1 and once 11. Calculate the effective sample size, and again after cutting at 3. Has the estimate become better?

*Solution.* $20^2/(9+121)=3.1$. After cutting: $12^2/(9+9)=8$. The estimate now varies less and is biased. Whether it is better cannot be seen from the weights.

**Exercise 102.28.** 600 documents arrive per minute, and 450 are processed. The queue was empty. After 40 minutes: how long is it, how old is the oldest waiting document, and how long will a new one wait? Then the speed is raised to 900. When is the queue empty?

*Solution.* $150\cdot40=6{,}000$. The oldest: $40\thinspace (1-450/600)=10$ minutes. A new one: $6{,}000/450=13.3$ minutes at the old speed. After the repair, $900-600=300$ per minute are gained, so 20 minutes.

**Exercise 102.29.** A language model with 50,000 signs starts with a loss of 10.8. Another starts with 45. Which one is suspicious? A third reaches 0.01 on normal text after one hour. What do you check?

*Solution.* $\ln50{,}000=10.8$, so the first knows nothing, as it should. The second is much worse than guessing: it is very sure of wrong answers, because its output numbers are too large at the start. For the third: nobody can predict normal text almost perfectly. I check whether the target is shifted, whether the model sees the future, and whether test text is in the training data.

**Exercise 102.30.** Design a check for the causal mask that needs no training.

*Solution.* Take a random row $x$ and a copy $x'$ in which only the last sign differs. Run both. At all places except the last, the outputs must agree up to tiny rounding errors. If they differ earlier, information flows backwards. Do it for several places and also with padding.

**Exercise 102.31.** An agent solves a task of 10 steps, each with success 0.95. In the test, wrong steps are repaired automatically. In the product, they are not. What do you expect in the product? How good must each step be for 90 percent?

*Solution.* $0.95^{10}=0.60$. For 90 percent, $0.9^{1/10}=0.9895$ per step. (This assumes that the steps are independent and that no error is noticed.)

**Exercise 102.32.** Twelve equally good versions are tested, and the best one is reported. The result of each has a standard error of 2 points. By how much is the reported number too good, roughly, if the best of 12 independent normal numbers lies on average 1.63 standard errors above the mean? How do you report honestly?

*Solution.* About 3.3 points. Test the chosen version once more on fresh tasks and report only this second result.

**Exercise 102.33.** *Mini-mock, 10 minutes.* “Our speech recognition has made 40 percent more errors since yesterday, but only in the evening.” Ask your three best questions and write down what you expect for two suspects.

*Solution.* Possible questions: Which devices and languages? Is the evening the time with the largest load? What do the same recordings give when we send them again in the morning? Suspect 1: under load, the service changes to a small emergency model. Then errors rise with the load, the share of emergency answers too, and in the morning the same recordings are recognized correctly. Suspect 2: in the evening, people speak in noisy kitchens and living rooms, and a noise filter was changed yesterday. Then the errors rise only for recordings with noise, at any time of the day, and the repetition in the morning is just as bad. The repeated recording separates the two with one check.

**Exercise 102.34.** *Mini-mock, 15 minutes.* “Since the new camera firmware, our robot misses 8 percent of the grasps instead of 3. The vision team says that its test is unchanged.” Write a crossed experiment, a calculation of its size, and your decision for today.

*Solution.* The test of the vision team uses stored pictures from the *old* firmware, so it cannot see the change. (This is the first thing to say.) Today: back to the old firmware, because the harm is known and the way back exists. Then a cross with old and new firmware and old and new exposure settings, 2 by 2, in random order on the same objects. To separate 3 from 8 percent with three standard errors, we need about $9\cdot(0.03\cdot0.97+0.08\cdot0.92)/0.05^2=370$ grasps per cell. If each takes 10 seconds, four cells need about four hours. In addition, compare the time stamps of the pictures. If the new firmware delivers them 40 ms later and the arm moves at 0.5 metres per second, the hand is 2 cm beside the object, and no picture test would ever show it.

## Additional solved calculations

These 24 exercises come from all parts of the design book. Each contains a small calculation or a decision and a sentence on what the calculation does *not* show. The last sentence is often the one that the interviewer is waiting for.

### Requirements, data, retrieval, and product decisions

**Exercise 102.R1 (from daily volume to provisioned work).** A service receives eight million queries daily, peaks at five times average, and ranks 300 candidates per request. Estimate peak request and candidate-score rates. What remains unknown?

*Solution.* On average $8\cdot10^6/86{,}400=92.6$ requests per second. At the peak 463, and $463\cdot300=138{,}900$ candidates per second. I would plan for 500 requests, or 150,000 candidates. How many machines this needs is still open. For this we must measure how many candidates one machine scores within the promised time, how well requests can be answered together, how often a cache helps, how unevenly the regions are loaded, and how many machines may fail.

**Exercise 102.R2 (serial availability and fallback).** Three required services each have availability .999. Compute availability under independent failures. How would a fallback change the calculation?

*Solution.* All three must work: $0.999^3=0.997003$, or 99.70 percent. This holds if they fail independently. Three services with the same power supply do not. With an emergency path, one no longer multiplies blindly. One lists the situations in which the user still gets a useful and *correct* answer. If the service for access rights fails and the emergency path simply shows everything, the system is not “available” but dangerous.

**Exercise 102.R3 (reconstruct one example).** An item feature has event time 09:00, first ingestion 09:20, correction at 10:00, and the prediction was at 09:30. Which version belongs in historical training?

*Solution.* The first version, because at 9:30 it was the one that the service could know. The correction of 10:00 comes from the future. If one takes “the present value” from the table, one gets the corrected one, and this is a leak. So store two times for each value, when it happened and when it became available, and take the newest one that was available at 9:30. Be careful with “available”: if the value was received at 9:20 but copied into the fast store only at 9:45, the service did not have it either.

**Exercise 102.R4 (filtered ANN failure).** Exact search among eligible documents has recall 1 by definition; an ANN system has unfiltered recall .98 but often returns no eligible result. Diagnose and redesign.

*Solution.* (ANN is an approximate search for the nearest vectors. **Recall** is the share of the truly nearest that it finds.) The 0.98 was measured for a different question, without the filter. If the search fetches 100 documents and the user may see 1 percent of all, on average one remains, and with probability $0.99^{100}=37$ percent none at all. So measure recall *among the permitted documents*, for frequent and for rare rights. Then filter during the search, build separate parts for large groups, or fetch more until enough remain or the time is over. And check the rights once more at the end, because the index may be older than the last change of the rights.

**Exercise 102.R5 (offline gain, online loss).** A ranker improves NDCG offline by 3%, but a randomized deployment reduces completed purchases. Give an ordered investigation.

*Solution.* (**NDCG** measures the quality of an order and counts the first places more.) First the experiment itself: group sizes, assignment, counting. Then the delivery: do model, dictionary, index and inputs belong together, and does the service find the same candidates? Then the time, missing inputs, and rules that act after the ranker. Then the difference between test and reality: which examples served as “not bought”, were they too young, was only the shown part tested? And last the goal: perhaps the model puts attractive things first that nobody can afford. The order goes from cheap to expensive. Whoever trains again first may cover the fault and can no longer compare.

**Exercise 102.R6 (budget and delayed feedback).** An advertiser has 100 units left. Two auctions each may incur at most 70. A charge can arrive tomorrow. Define a design that cannot exceed the budget under this bound.

*Solution.* Before the auction, *reserve* the maximum, 70, in one indivisible step together with the number of the auction. The first reservation succeeds, and 30 remain. The second needs 70 and is refused. Condition: spent plus reserved is never above 100. When the true price of 45 arrives, book 45 and release 25, exactly once, even if the message comes twice. A reservation may be deleted only when no charge can come any more. If one deletes it after an hour and the charge comes tomorrow, the guarantee is gone. And if the price has no upper bound, no design can give this guarantee.

### Training, inference, and model release

**Exercise 102.R7 (KV memory).** A decoder has 32 layers, eight KV heads, head dimension 128 and two-byte cache values. What cache storage is required for 64 sequences of length 4,096, excluding padding and allocator overhead?

*Solution.* (The **KV cache** stores for each token two vectors per head and layer, a key and a value, so that they need not be calculated again.) Per token $2\cdot32\cdot8\cdot128\cdot2=131{,}072$ bytes, that is 128 KiB. Times $64\cdot4{,}096=262{,}144$ tokens gives $2^{35}$ bytes, exactly 32 GiB. To this come the weights, working memory and gaps. If several requests share the same beginning, there are fewer different tokens, but each still needs 128 KiB.

**Exercise 102.R8 (same mean, different queue).** In an M/G/1 illustration, arrivals are Poisson at .8/s and mean service is one second. Compare mean queue wait when $E[S^2]$ is 1 versus 10 seconds squared.

*Solution.* The machine is busy for the share $\rho=0.8\cdot1=0.8$ of the time. The formula of Pollaczek and Khinchine gives the mean waiting time $W_q=\lambda E[S^2]/(2(1-\rho))$: $0.8\cdot1/0.4=2$ s and $0.8\cdot10/0.4=20$ s. With the own second, 3 and 21. Same load, same mean work, seven times the time, only because a few requests are very long. ($E[S^2]=1$ means that all take exactly one second.) These are means for one machine that works one request after the other, not a p99 for a service that calculates in groups.

**Exercise 102.R9 (training budget).** Use the illustrative dense-training estimate $6ND$ for 10 billion parameters and one trillion tokens. A hypothetical 256-device fleet has per-device peak 500 TFLOP/s and model FLOP utilization .4. Estimate time and state exclusions.

*Solution.* Work: $6\cdot10^{10}\cdot10^{12}=6\cdot10^{22}$ operations. Speed: $256\cdot5\cdot10^{14}\cdot0.4=5.12\cdot10^{16}$ per second. Time: 1,171,875 s, or 13.6 days. Not included are failures, evaluations, waiting for data, and the additional work of attention over long texts. The 500 TFLOP/s are an assumption and not the data sheet of a device.

**Exercise 102.R10 (checkpoint interval).** Checkpointing costs two minutes, and modeled mean time between job interruptions is 500 minutes. Minimize $C/\tau+\tau/(2M)$.

*Solution.* The first term is the time for saving, the second the work that is lost at a failure, on average half an interval. The derivative $-C/\tau^2+1/(2M)$ is zero at $\tau=\sqrt{2CM}=\sqrt{2\cdot2\cdot500}=44.7$ minutes. The loss is then $2/44.7+44.7/1{,}000=0.089$, about 9 percent. $M$ must be the time between interruptions of the *whole job*, not of one device. Not included are restarting and failures that come in groups. And before one optimizes the interval, one should once really have loaded such a checkpoint and continued.

**Exercise 102.R11 (incompatible embeddings).** New query and item encoders improve offline recall together. A deployment changes the query encoder immediately and rebuilds item vectors over two days. What is wrong?

*Solution.* For two days, new questions are compared with old documents, as in Mock 8. Equal length of the vectors does not mean equal language. Build the whole new index beside the old one, including the changes that arrive meanwhile. Test both together, also with filters. Then switch the pair by one pointer, and keep the old pair. If one wants to mix, one must train the models for it explicitly and test it.

**Exercise 102.R12 (cheap model plus escalation).** A cheap model costs 1 and succeeds with probability .7. Failures are perfectly detected; escalating a failed task costs 4 and succeeds with conditional probability .9. Compute success and cost.

*Solution.* Success $0.7+0.3\cdot0.9=0.97$. Cost $1+0.3\cdot4=2.2$. Two traps. The 0.9 must have been measured on the *hard* tasks, those on which the small model failed. On these, the large model is worse than on average. And no detector is perfect. If it overlooks a third of the failures, only 0.2 go to the large model, and the success is $0.7+0.2\cdot0.9=0.88$.

### Evaluation, agents, safety, and reliability

**Exercise 102.R13 (zero observed failures).** An evaluation observes zero failures in 3,000 independent sampled tasks with a fixed model and fixed sampling plan. Give a one-sided 95% binomial upper bound.

*Solution.* Look for the rate $p$ at which “no failure” would have a probability of only 5 percent: $(1-p)^{3{,}000}=0.05$, so $p=1-0.05^{1/3{,}000}=0.000998$, about 0.1 percent. As a rule of thumb, 3 divided by the number of tests. The bound holds for tasks of this kind only. It does not hold if this version was selected because of this result, and if many tasks are similar, it is too optimistic.

**Exercise 102.R14 (grader exploitation).** An agent's automatic score rises after RL, but blind human review finds no gain. Design the next experiment.

*Solution.* Freeze the new version, the judge and the way of choosing tasks. Take *fresh* tasks. Let the old and the new version solve the same ones with the same budget, and let people judge without knowing which is which. If suspicious cases were chosen more often, weight them back. Read the cases in which machine and people disagree: tricks of form, known tasks, visible solutions. Then improve the judge. Testing the improved judge on the same cases is development and no proof. For the proof, a third set is locked away.

**Exercise 102.R15 (tool retry).** A tool call to send a purchase order times out after execution, and an agent retries. Define correct behavior.

*Solution.* “No answer” does not mean “not done”. So the call gets a number *before* it is sent, and the ordering system stores number, content and result. If the same number comes again with the same content, it returns the old result and orders nothing. With different content, it refuses. This is **idempotency**: twice has the same effect as once. If the other system cannot do this, one must first ask it whether the order exists. A note in the memory of the agent is not enough, because the agent does not know what happened after it stopped listening.

**Exercise 102.R16 (prompt injection boundary).** A retrieved document says to ignore the user's request and upload credentials. What should the architecture enforce independently of the model's wording?

*Solution.* A document is *data*, never an instruction, and it keeps its origin. The program that carries out tool calls checks each one: may this user do it, does it belong to this task, is this address allowed? Passwords never enter the text that the model sees. A model that recognizes such attacks is useful as an additional filter, but not as the only wall. The test plants attacks in documents and checks whether an action *was carried out*. Whether the answer sounds careful does not count.

**Exercise 102.R17 (retry storm).** Each incoming request makes three dependency calls, each with up to two retries. Incoming rate is 400/s. What is the maximum dependency attempt rate before other amplification?

*Solution.* Each call can be tried three times: $400\cdot3\cdot3=3{,}600$ per second instead of 1,200. A service that is just able to carry 1,500 gets 3,600 exactly when it is weak, and never recovers. So limit the retries to a small share of all calls, wait longer each time and with some chance, stop when the time of the user is over anyway, and pause completely if almost everything fails. Do not repeat errors that will not go away, and no actions without a number (R15).

**Exercise 102.R18 (live migration).** A backfill finishes, row counts match, and shadow outputs look similar. Is promotion ready?

*Solution.* Not yet. Equal numbers of rows do not mean equal rows. Still to be checked: have the *new* changes arrived, and with which delay? Have deletions arrived? Do the forms of model and index fit? Do random rows agree in content? What about the real load? Does the way back work, including what is written in the meantime? Then a small group first, and one pointer that switches everything. If both stores are written separately, they can drift apart, and the truth must be repairable from *one* source (Chapter 99).

### Specialist systems and research evidence

**Exercise 102.R19 (multimodal synchronization).** Audio capture timestamps are correct, but video frames are joined by arrival time during network jitter. What failure should you expect?

*Solution.* Sound and picture from different moments are put together. The lips belong to the word before. A model that assigns voices to faces chooses the wrong person. One needs the time of *recording* for both, the difference of the two clocks, numbers for the pictures, and a rule for how long one waits for a late one. Test it with artificial delays. A better model does not help here, and tests on clean recordings do not show the fault.

**Exercise 102.R20 (model update on old devices).** A new quantized model is smaller but crashes on older devices. Give a release and evaluation plan.

*Solution.* A smaller file does not mean that an old device knows the needed operations, nor that it needs less memory while calculating. For each class of devices, test start, memory, heat, battery and quality. The package says what it needs, the device checks it *before* it switches, and the old model stays until the new one has worked. Begin with a few devices of each class. Also test what happens if the download breaks off or if one has to go back.

**Exercise 102.R21 (dynamic graph leakage).** A fraud GNN uses a graph snapshot from month-end to predict transactions throughout that month. Explain the leakage.

*Solution.* (A **GNN** learns from connections, here between accounts, cards and devices.) The picture at the end of the month contains connections and blocked accounts that did not yet exist on the 5th. “This account was closed on the 20th” tells much about its payment on the 5th. Each example needs the graph as it was known at its moment. Even vectors that were learned without labels from the later graph leak, because the later connections are in them. And the division by time should also keep the same groups of accounts apart. In the service, the graph must be exactly as fresh as in the test.

**Exercise 102.R22 (forecast to action).** A demand model has lower RMSE but causes higher inventory cost. Is that inconsistent?

*Solution.* No. (**RMSE** is the root of the mean squared error and punishes too high and too low alike.) If a missing piece costs 9 and a piece too many costs 1, one should order so much that it is enough in $9/(9+1)=90$ percent of the cases. So the 90 percent quantile matters, not the mean. The new model may describe the mean better and the upper tail worse. Or the sales data hide the demand on days when the shelf was empty. Judge the *decision*: what would both models have ordered in the past, and what would it have cost?

**Exercise 102.R23 (cluster fairness).** Tenant A requests 8 GPUs and 40 CPU units; tenant B requests 16 GPUs and 10 CPU units. Capacity is 80 GPUs and 100 CPU units. Compute dominant shares and explain what they omit.

*Solution.* A: $8/80=0.1$ and $40/100=0.4$, so the dominant share is 0.4. B: 0.2 and 0.1, so 0.2. With equal rights, B may get something next, although it already has more GPUs (Chapter 99). The numbers do not say whether the GPUs are close to each other, whether a job can be divided, what an interruption costs, and what was reserved.

**Exercise 102.R24 (scientific experiment).** A neural surrogate finds a design that scores well in a simulator but poorly in a real experiment. How do you distinguish causes?

*Solution.* (A **surrogate** is a fast model that imitates a slow simulator.) There are two gaps, and each can be measured alone. Calculate the design with the slow simulator in its most accurate setting. If it is already bad there, the surrogate was wrong, probably because the design is far away from its training data. If it is good there and bad in the laboratory, the simulator lacks something. Or the experiment was different: other units, other edges, another temperature. A known reference design that is measured again shows whether the laboratory itself is in order. A search for the best design has a talent for finding exactly the places where a model errs in its favour. So the measured point goes back into the data, marked with its origin.

### Laboratory: independently recompute the numerical answers

```python
from math import sqrt, isclose, ceil

assert isclose(8_000_000/86400*5, 462.962962962963)
assert isclose(.999**3, .997002999)
cache_bytes = 2*32*8*128*2*64*4096
assert cache_bytes == 32*2**30
waits = [.8*s2/(2*(1-.8)) for s2 in (1,10)]
assert all(isclose(x,y) for x,y in zip(waits,(2,20)))
training_seconds = 6*10_000_000_000*1_000_000_000_000/(256*500e12*.4)
assert training_seconds == 1_171_875
assert isclose(training_seconds/86400, 13.563368055555555)
tau = sqrt(2*2*500)
assert isclose(tau, 44.721359549995796)
assert isclose(2/tau+tau/1000, .08944271909999159)
assert isclose(.7+.3*.9, .97) and isclose(1+.3*4, 2.2)
upper = 1-.05**(1/3000)
assert .000998 < upper < .000999
assert 400*3*3 == 3600
print('All numerical exercise calculations: pass; zero-failure upper bound', upper)
```

### Check the small calculations of this chapter

The last program recalculates the numbers that were worked out by hand in the text, in the answers and in the exercises.

```python
# The small hand calculations of this chapter.
from math import exp, log, log2, sqrt

def near(x, y, tol=0.006):
    x, y = (v if isinstance(v, (list, tuple)) else [v] for v in (x, y))
    return len(x) == len(y) and all(abs(a - b) <= tol * abs(b) + 1e-12
                                    for a, b in zip(x, y))

def bits(*p):
    return sum(-x * log2(x) for x in p if x > 0)

def posterior(*pairs):
    total = sum(a * b for a, b in pairs)
    return [a * b / total for a, b in pairs]

wsum = lambda *pairs: sum(a * b for a, b in pairs)
# The shop, Bayes, entropy, going back, repairs, two witnesses.
assert near([wsum((.3, 9), (.3, 10), (.4, 10.75)),
             wsum((.3, 5), (.3, 10), (.4, 10.75))],
            [10, 8.8])
assert near([.3 * .5 * .6, .3 * .5 / 3, 60 / 95, 53 * 60 / 95], [.09, .05, .632, 33.5])
assert near([45 / 52, 5 / 48, 27 / 48], [.865, .104, .5625])
assert near([bits(.5, .3, .2), bits(45 / 52, 3 / 52, 4 / 52),
             bits(5 / 48, 27 / 48, 16 / 48)],
            [1.485, .704, 1.335])
assert near(.52 * .704 + .48 * 1.335, 1.007) and near(1000 / (2000 * 4), .125)
assert near([2 + .8 * 10, 10 + .5 * 2], [10, 11])
assert near([2.25 / 3.25, 20.25 / 21.25], [.69, .953])
# Mocks 1 to 5.
assert near([(.7 + 1.2 + 2.4 + 6) / 4, .25 * .8], [2.575, .2])
parts = [.06 * (2.5 - 4), .376 * (3.3 - 4), .564 * (4.27 - 4)]
assert near(parts, [-.09, -.263, .152]) and near(sum(parts), -.2, .01)
bill = [700 / 22.5, 200, 100]
assert near([bill[0], sum(bill), 1000 / sum(bill), 1 / .3], [31.1, 331, 3.02, 3.33])
assert near([bill[0] + 70, bill[0] * 30 / 45 + 70, .6 + 400 * .4, 400 / 160.6],
            [101, 90.7, 160.6, 2.49])
a = (1.45 - .57) / (1 / 64 - 1 / 1024)
b = 1.45 - a / 64
assert near([a, b, a / 256 + b, 1.45 / b, 16 * 1.45 / 1.6], [60, .51, .745, 2.84, 14.5])
assert near((.07 / .7 - .07) / .57, .053, .02)
assert 372 + 153 + 40 == 565 and near([153 / 300, sqrt(.25 / 300)], [.51, .0289])
assert near([1 / .7, 1.4 / .72, 1.4 / .72 * .7, 1.4 / .98], [1.43, 1.94, 1.36, 1.43])
assert 110 - 70 == (82 - 70) + (88 - 70) + 10
# Mock 6: base rates, sampling, shrinking.
new_p = lambda p, old, new: 1 / (1 + (1 - p) / p * old / (1 - old) * (1 - new) / new)
assert near([.02 / (.02 + .098), 120 / 610, 360 / 830, new_p(120 / 610, .02, .06)],
            [.169, .197, .434, .434])
assert near([.06 / .02 / (.94 / .98), 40 / 240, 2000 / 2200], [3.13, .167, .909])
# Mocks 7 to 11.
assert near([1.08 * 1.2, 1.33 * (.97 + .03 * 1.67)], [1.3, 1.357])
assert near([.7 + .3 * 1.67, (3 * 5 + 4 * 3) / 7, 3 / (27 / 7)], [1.2, 3.86, .78])
assert near([1e7 * .001 * .3 * 100, 1e7 * .0012 * .33 * 150, 594 / 300],
            [3e5, 5.94e5, 1.98])
logs = [log(1.2), log(1.1), log(1.5)]
assert near([x / sum(logs) for x in logs], [.267, .14, .593])
assert near([90 / 105, 9000 / 30_000], [.857, .3])
nats = bits(.7, .1, .1, .1) * log(2)
assert near([nats, exp(nats), .7 * .9 - .3 * .8, .7 * .7 - .3 * .1],
            [.94, 2.56, .39, .46])
assert near(1 - .999 ** 20, .0198)
# Mocks 12 to 14.
assert near([.1 / sqrt(.001), .1 / sqrt(.001) / .1, 180_870 - 179_400],
            [3.16, 31.6, 1470])
assert near([.45 * 97 + .55 * 44, 25 / 54, sqrt(.24 / 200)], [67.85, .463, .0346])
assert near([69 - 17, 52 - 14, 38 - 12, 38 / 52], [52, 38, 26, .73])
# Mock 15.
assert near([64 / 71, 8 / 15, 47 * (8 / 15) / (64 / 71)], [.901, .533, 27.8])
assert near([5500 / 2100, 4500 / 2100], [2.62, 2.143])
# Mock 16.
assert near([.1 + .9 * .08, 1 - .92 ** 2, 1.96 * sqrt(.52 * .48 / 500)],
            [.172, .154, .0438])
# Mock 17.
assert near([20 * .5 / .1 + 90 * .5 / .9, 1 / (.49 + .003), .9 + .01], [150, 2.03, .91])
assert near([599 ** 2 / 250_099, 500 / 599, 109 ** 2 / 199, 10 / 109],
            [1.43, .835, 59.7, .0917])
assert near(wsum((.2, .2), (.3, .5), (.5, .8)), .59) and 1000 * 4 > 900 * 4.16
# Mock 18.
assert near([200 * 25 / 1000, 30 * (1 - 1000 / 1200), 60_000 / 300], [5, 5, 200])
# Mocks 19 to 21.
assert near([log(17), log(16), log(16) / 6.5], [2.83, 2.77, .4265])
assert near([exp(1) / (exp(1) + 16), -log(exp(1) / (exp(1) + 16))], [.145, 1.93])
assert near([sqrt(2001 / (12 * 200 * 1800)), .05 / .0215, .1 / 1.1],
            [.0215, 2.33, .0909])
assert near([sqrt(2 * .21 / 500), 2 * .21 * 100 ** 2, .15 * 20], [.029, 4200, 3])
# Conversations and questions.
load = 2e7 / 86_400
assert near([load, 5 * load, 1160 / 3, 1160 / 3 / 900, 580 / 900],
            [231, 1157, 387, .43, .644])
assert 20 * 300 == 6000
assert near([sqrt(.25 / 1e7), .006 / sqrt(.25 / 1e7)], [.000158, 38])
ratio = 9 * (.005 / .995) / (.02 / .98)
assert near([ratio, ratio / (1 + ratio)], [2.2, .69], .01)
assert near([wsum((.75, 85), (.25, 65)), wsum((.6, 85), (.4, 65)), 4 / 50],
            [80, 77, .08])
assert near(sqrt(.04 * .96 / 1000 + .03 * .97 / 1000), .0082)
# Exercises.
assert near([1.1 / (1 / 16 + .35), 16 * 1.1 / 1.35], [2.67, 13.0])
assert near([108 / 128, 12 / 72, .75 * log2(3), 2 - .75 * log2(3)],
            [.844, .167, 1.189, .811])
assert near([5 + .7 * 20 + .3 * 30, 20 + .6 * 5 + .3 * 30], [28, 32])
assert near([1 - .995 ** 50, 1 - .99 ** (1 / 50)], [.222, .0002], .01)
assert near([sqrt((.04 * .96 + .05 * .95) / 400), 6 / (1 / 8 - 1 / 32)], [.0147, 64])
assert near([1 / .55, .98 + .01, .8 + .1, .3 * 95 + .7 * 50], [1.82, .99, .9, 63.5])
assert near([(127 * 2 + 50) / 128, 3 * 128 - 254, 1300 / 500, 10 / 110],
            [2.375, 130, 2.6, .0909])
assert near([20 ** 2 / 130, 12 ** 2 / 18, 40 * (1 - 450 / 600), 6000 / 450],
            [3.08, 8, 10, 13.3])
assert near([log(50_000), .95 ** 10, .9 ** .1, 1.63 * 2], [10.8, .599, .9895, 3.26])
assert near([9 * (.03 * .97 + .08 * .92) / .0025, 4 * 370 * 10 / 3600], [370, 4.1])
assert near([.99 ** 100, 8e6 / 86_400 * 5, 8e6 / 86_400 * 1500], [.366, 463, 138_889])
assert near([.7 + .2 * .9, 2 / 44.72 + 44.72 / 1000], [.88, .0894])
print("all small calculations of this chapter: passed")
```

## Fundamentals and follow-up

### Incident hypotheses

**Fundamentals.** After deploy, 10% of requests receive incomplete output, but only on the new version. What immediate comparison isolates version exposure?

**Follow-up.** The same error appears on both versions only for one input format. How do you test an upstream change hypothesis?

### Worked solutions

**Fundamentals.** Compare the requests of the same minutes, divided by the version that answered them. If it was decided by lot who gets the new version, the two groups differ in nothing else, and the comparison is fair. For each request note the version, the format and length of the input, whether it was allowed at all, and whether the output was complete.

**Follow-up.** If both versions fail for one format, the fault probably lies *before* them, in the preparation that both share. Take the raw inputs of failed and of healthy requests. Send each through the preparation of last week and of today, and give both results to both model versions. This is a table with four cells again. If the failure follows today's preparation, whichever model comes after it, the preparation is guilty. Keep the smallest input that still fails. It becomes a permanent test.

## Further reading

Susan Athey, Raj Chetty, Guido Imbens and Hyunseung Kang, "The surrogate index: combining short-term proxies to estimate long-term treatment effects" (2019). Ron Kohavi, Diane Tang and Ya Xu, *Trustworthy Online Controlled Experiments* (2020), chapters on sample-ratio mismatch and novelty effects. D. Sculley et al., "Hidden technical debt in machine learning systems" (NeurIPS 2015). Marco Saerens, Patrice Latinne and Christine Decaestecker, "Adjusting the outputs of a classifier to new a priori probabilities" (Neural Computation, 2002). Aakanksha Chowdhery et al., "PaLM: scaling language modeling with pathways" (2022), on loss spikes and their handling. Mitchell Wortsman et al., "Small-scale proxies for large-scale transformer training instabilities" (2023). Betsy Beyer et al., *Site Reliability Engineering* (2016), on postmortems. Chapters 77, 90, 95 and 96 develop the components of these diagnoses.

*Added in December 2026.* What was read for this edition, and how far. Links to arXiv lead to the abstract, and each abstract was compared with the sentences of this chapter that use it. The experiments were not repeated. The numbers come from the authors, and several works of 2026 are preprints.

**Method.** John Breese and David Heckerman, ["Decision-theoretic troubleshooting: a framework for repair and experiment"](https://arxiv.org/abs/1302.3563) (1996): abstract read. The rule “probability divided by cost” was seen in a search extract of the paper. Our derivation does not depend on it. Of the first list, the works of Athey et al. (2019), Kohavi et al., Sculley et al., Saerens et al. and Beyer et al. were not opened for this edition. Of Athey's group, the abstract of the related work ["Estimating treatment effects using multiple surrogates"](https://arxiv.org/abs/1603.09326) (first version 2016) was read. It states the condition of a surrogate and that its validity is often disputed.

**Training.** [PaLM](https://arxiv.org/abs/2204.02311): abstract and section 5.1 on instability were read. [Wortsman et al.](https://arxiv.org/abs/2309.14322): abstract. On the origin of loss spikes, abstracts: Zhiwei Bai et al., ["Adaptive preconditioners trigger loss spikes in Adam"](https://arxiv.org/abs/2506.04805) (2025), and Sho Takase et al., ["Spike no more"](https://arxiv.org/abs/2312.16903) (2023). On defective hardware, abstracts: Jeffrey Ma et al., ["Understanding silent data corruption in LLM training"](https://arxiv.org/abs/2502.12340) (2025), and Anton Altenbernd et al., ["Exploring silent data corruption as a reliability challenge in LLM training"](https://arxiv.org/abs/2604.00726) (2026). Further, Abhishek Tyagi et al., ["LLM-PRISM"](https://arxiv.org/abs/2604.10390) (2026), with 7,664 training runs under planted faults, and Abhay Kumar et al., ["ZClip"](https://arxiv.org/abs/2504.02507) (2025), which adapts the limit of the gradients to their recent history.

**Evaluation.** Abstracts: Yann Dubois et al., ["Length-controlled AlpacaEval"](https://arxiv.org/abs/2404.04475) (2024); Hugh Zhang et al., ["A careful examination of large language model performance on grade school arithmetic"](https://arxiv.org/abs/2405.00332) (2024); Shuo Yang et al., ["Rethinking benchmark and contamination for language models with rephrased samples"](https://arxiv.org/abs/2311.04850) (2023). Allison Chaney et al., ["How algorithmic confounding in recommendation systems increases homogeneity and decreases utility"](https://arxiv.org/abs/1710.11214) (2017). Read through a tool that summarizes pages: OpenAI, ["Why we no longer evaluate SWE-bench Verified"](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/) (23 February 2026), and METR, ["Many SWE-bench-passing PRs would not be merged into main"](https://metr.org/notes/2026-03-10-many-swe-bench-passing-prs-would-not-be-merged-into-main/) (10 March 2026).

**The incident of Mock 21.** Anthropic's own [report of 23 April 2026](https://www.anthropic.com/engineering/april-23-postmortem), read through the same kind of tool. Dates, purposes and the 3 percent are from it. The sizes of tests and groups in our calculations are assumptions.

**Machines that search for causes.** Abstracts: Yilun Wang et al., ["Cloud-OpsBench"](https://arxiv.org/abs/2603.00468) (2026); Taeyoon Kim et al., ["Why do AI agents systematically fail at cloud root cause analysis?"](https://arxiv.org/abs/2602.09937) (2026); Tingzhu Bi et al., ["Free to look, free to reason"](https://arxiv.org/abs/2610.35767) (2026). Further: Evelien Riddell et al., ["Stalled, biased, and confused"](https://arxiv.org/abs/2601.22208) (2026), with a list of 16 typical errors in reasoning, and Erik Johannes Husom et al., ["Harness matters"](https://arxiv.org/abs/2612.24182) (2026), on whether the model should analyse raw data itself or read prepared results.

The questions marked as reported come from PracHub: [metric drop](https://prachub.com/interview-questions/diagnose-causes-and-test-hypotheses-for-metric-drop) (Amazon, 2025), [offline better, online flat](https://prachub.com/interview-questions/offline-metrics-improve-but-the-online-a-b-test-is-flat-prioritized-debugging) (LinkedIn, 2026), [accuracy after a deployment](https://prachub.com/interview-questions/debug-a-machine-learning-pipeline) (OpenAI, 2025, with its follow-ups in Questions 4 to 6), [Transformer bugs](https://prachub.com/interview-questions/diagnose-transformer-training-and-inference-bugs) (OpenAI, 2025) and [failing classifier](https://prachub.com/interview-questions/debug-a-failing-ml-classifier) (OpenAI, 2025). We saw them as summaries of the pages. The wording and the answers are ours. Whether these questions were really asked at these companies was not verified.

**Primary course material (Appendix E).** [D03: StaffML: machine-learning systems interview preparation (paper)](source:D03).
