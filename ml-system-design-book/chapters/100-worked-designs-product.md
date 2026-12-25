# Worked designs: product machine-learning systems

“Design the notifications of a social app. You have 45 minutes.” That is the whole question. The interviewer leans back, and now it is quiet.

Mina has such an interview in three weeks. She knows the models. She has read about retrieval, ranking and experiments. But when she tries to answer aloud, she speaks for ten minutes about databases and then notices that she never said what a good notification is. So she asks her friend Paul for help. Every evening he plays the interviewer and gives her one product. She answers, he interrupts, and afterwards they repair the answer together.

This chapter contains ten of these evenings. You see how such an answer is spoken, which questions come first, which small calculation decides, and what the interviewer asks next. The ten products look similar from far away: in most of them some model gives scores, and the best ones win. But each has *one* difficulty of its own, and a good answer finds it early. Here they are in advance:

| Design | The one difficulty in the centre |
|---|---|
| 1. Autocomplete | The system puts words into people's mouths, within milliseconds |
| 2. Notifications | Today's gain is paid for with tomorrow's silence |
| 3. Job matching | Two sides must say yes, and a job is gone after one hire |
| 4. A page of rows | The value of a title depends on all others on the page |
| 5. Organic and sponsored results | Money and usefulness need a common scale |
| 6. A whole online store | A click on a recommendation is not a sale that it caused |
| 7. Feature platform | Freshness and caching pull in opposite directions |
| 8. Billions of candidates | The best things disappear first |
| 9. Ride dispatch and pricing | Three systems feed each other, and choosing makes predictions too rosy |
| 10. Lodging search | One success in many weeks, and only one guest per home |

The last part of the chapter looks at what they have in common: decisions whose results come late, incompletely, or only for the people whom the system itself has selected.

The companies in the examples and all their numbers are invented, unless a source is linked. The methods come from other chapters, above all Chapters 68, 69, 73, 78 to 80, 84 and 96. Everything needed here is explained again in short.

## How a complete answer is organized

Mina's first problem was the order. A good design told in the wrong order sounds like a weak one. The following order works for almost every product.

**Framing.** Say what the system decides, for whom, how often, and what the person then sees. Say what the product is really for. Usually this goal is slow or hard to measure, for example “people are still happy customers next year”. So name also a quick measure that stands in for it, a **proxy**, and some measures that must not get worse, the **guardrails**. Then ask two or three questions. Ask only those whose answer would change your design, for example the size, the time limit, or whether the truth ever becomes known. For everything else state an assumption aloud and go on.

**Estimation.** Calculate how many requests arrive per second on average and at the peak, how many candidates each request has, how often a model runs, and how much must be stored. Round generously. The purpose is not a precise number. You want to know *which part is the expensive one*, because the design is about this part.

**Architecture.** Draw two paths. On the **online path** a request comes in, candidates are collected, features are fetched, a model scores, rules are applied, and an answer goes out within milliseconds. On the **offline path** logs become labels, labels become training data, and a new model is trained, tested and released. Begin with the simplest version that would work, and say what it lacks.

**Modelling.** Say what a training example is, where its label comes from, which model you take at each stage and why, and which features it sees. If scores of different kinds are added or compared with a threshold, they must be **calibrated**: among cases with a predicted 10 percent, about 10 percent must really happen.

**Deep dives.** Choose two or three difficult points yourself. This is the most important choice of the hour. The table above shows what we choose.

**Evaluation and launch.** Say which test on old data comes first, which experiment with real people decides, who or what is assigned at random in it, and how the change reaches everybody in steps.

**Failures and operations.** Say what can break, how you would notice, and what people see meanwhile. A system that becomes a little worse is better than one that disappears.

### How the 45 minutes are spent

| Minutes | What Mina does | A sentence that helps |
|---|---|---|
| 0–5 | goal, two or three questions, assumptions | “Before I design, I would like to agree on what success means.” |
| 5–10 | the calculation | “So the expensive part is …, and I will come back to it.” |
| 10–18 | the simple version, both paths | “This would work on the first day. Its weakness is …” |
| 18–35 | the difficult points | “I see two hard parts. I would begin with … Is that fine for you?” |
| 35–42 | test, launch, failures | “I would believe it only if …” |
| 42–45 | summary | “If I had one more month, I would …” |

Nobody gets through this undisturbed, and this is intended. An interruption is not a sign that something went wrong. The interviewer wants to see how you think. Answer the question completely, and then go back to the table: “We were at the labels.” So nothing is forgotten.

Paul noticed three habits that made Mina's answers better. She said numbers together with their origin: “I assume 500 million users, this gives …”. She named the disadvantage of each choice before he could ask for it. And when she did not know something, she said how she would find out.

Now to the first evening.

## Design 1: query autocomplete for a search engine

*“Design the autocomplete of a large search engine or shop. While somebody types, we show up to ten complete searches.”*

### The first five minutes

**Mina:** “The system decides which ten texts stand under the search box after each letter, and in which order. The goal is that people reach a good result faster. So I would measure how much typing we save, how often a suggestion is taken, and above all whether the search after it was a success. Three guardrails: speed, no offensive texts, no private information. Three questions would change my design. Do we adapt to the single person? Only searches that somebody has typed before, or also invented ones? And how quickly must news appear?”

**Paul:** “Personal if you can justify it. Begin with known searches. News within minutes.”

**Mina:** “And I assume several languages. For Japanese or Chinese this matters, because there are no spaces between words and people type in Latin letters what they want to see in other characters. I would come back to this.”

One word in her answer deserves attention: “above all”. A suggestion that is taken often can still be bad, if the results behind it are poor. People do not know which wording works best in our search engine. [Block et al. (2022)](https://arxiv.org/abs/2204.10936) make exactly this point and rank suggestions by the quality of the results to which they lead.

### How much work is it?

Mina assumes 100,000 searches per second at the peak. A person types about eight letters before choosing. The app does not send a request for each letter. It waits for a tiny pause (this is called **debouncing**), which gives about one request per two letters. So a search causes four requests, and the service receives $100{,}000\cdot4=400{,}000$ requests per second.

A small number of beginnings makes up most of the traffic. So a cache near the user, keyed by the letters, language and country, can answer most requests. If it answers 85 percent, $0.15\cdot400{,}000=60{,}000$ requests per second reach our servers. With 2 milliseconds of computing each, this is $60{,}000\cdot0.002=120$ busy processor cores. That is little. Computing is not the difficulty here.

The time is tighter. The next letter comes after 100 to 200 milliseconds, and the network needs most of it. For the servers she plans 10 to 20 milliseconds, and this must hold for 99 of 100 requests. This value is called the **99th percentile** or p99.

And the memory? She assumes 300 million different searches of 25 letters on average. The texts alone are $300\cdot10^6\cdot25=7.5$ GB. The structure in the next section adds some tens of gigabytes at most. One machine can hold everything. So she copies the whole index to many machines instead of cutting it into pieces. Then each request needs only one machine.

### A tree of letters

The simplest version sorts all searches by popularity, and for each request it looks for those that begin with the typed letters. This works for a small shop. With 300 million texts it is too slow.

The usual structure is a **trie**, a tree in which every step down is one more letter. From the root one goes to “r”, from there to “ro”, then to “rom”. All searches that begin with “rom” hang below this point. Walking there takes as many steps as letters were typed. But then one would have to look through everything below, which can be millions of texts for a single letter.

The trick is to do this work in advance. Each node stores a finished list of the best $m$ searches below it, for example $m=50$. The list of a node can be built from the lists of its children: put them together and keep the best 50. Going from the leaves to the root, each list is built once. A request then costs one short walk and one reading, no matter how many searches share the beginning. The program in “Implementation laboratory” later in this chapter builds such a tree and compares it with looking through everything.

What does it cost? The same search now stands in several lists, at most once for each of its letters. Lists for nodes with only three searches below them are useless, since one can just collect the three. So lists are stored only where more than 50 searches hang below. On one level of the tree, such nodes have no searches in common, so there are at most $300\cdot10^6/50=6$ million of them. With 25 levels, 50 entries per list and 4 bytes per entry, this is at most $6\cdot10^6\cdot25\cdot50\cdot4=30$ GB, and in reality far less, because deep nodes rarely have 50 searches below them. Chains of nodes with a single child are joined, and common endings can be shared too. The second kind of compression has the name **finite-state transducer**. Chapter 122 treats tries and other structures for texts in detail.

### How quickly does news arrive?

**Paul:** “A strike in Rome is announced. When does ‘rome strike’ appear?”

The score of a search should count how often it was typed, with less weight for the past. Let $c_t(q)$ be the number of times the search $q$ was typed in minute $t$, and $T$ the present minute. The **decayed count** is

```math
C(q)=\sum_{t\le T}c_t(q)\thinspace e^{-(T-t)/\tau}.
```

Here $\tau$ is the length of the memory. An event one $\tau$ ago counts $e^{-1}\approx0.37$, and one from three $\tau$ ago only 0.05. One need not store the past for this. When time passes, multiply the old value by $e^{-\Delta t/\tau}$, and add 1 for each new event.

Take “rome hotels”, typed 36 times per hour all year round. And take “rome strike”, usually twice per hour, but since the announcement 300 times per hour.

First, a constant stream. With $r$ events per hour, the sum becomes $r\tau$, because we add $r$ per hour and lose the fraction $1/\tau$ of the stock per hour, and these two are in balance at $r=C/\tau$. This means that the raw number depends on the memory. With $\tau=240$ hours, “rome hotels” has the count $36\cdot240=8{,}640$. With $\tau=1$ hour it has 36. Whoever keeps two indexes, a slow one and a fast one, must not compare their raw counts. *Divide by $`\tau`$*, and both are typed searches per hour.

Now the news. After $t$ hours, the old balance has faded by $e^{-t/\tau}$ and the new one has been built up to the rest:

```math
\frac{C}{\tau}=2\thinspace e^{-t/\tau}+300\thinspace(1-e^{-t/\tau}).
```

When does it reach 36? We need $300-298\thinspace e^{-t/\tau}=36$, so $e^{-t/\tau}=264/298=0.886$, and $t=0.121\thinspace\tau$. With $\tau=1$ hour this is 7 minutes. With $\tau=240$ hours it is 29 hours. The strike would be over.

So Mina keeps two trees. The slow one, with a memory of ten days, is built anew every night. The fast one, with a memory of one hour, contains only what is rising now, and a stream of events feeds it. At a request, both lists are merged by their scores per hour. Take the larger one and use the logarithm if other features are added.

Why not only the fast one? Because of chance. A quiet search that is typed twice per hour is sometimes typed nine times. If the events are independent, the number in an hour follows the **Poisson distribution**, and nine or more happen with a probability of only 0.00024. That sounds safe. But there are millions of quiet searches.

```python
import numpy as np
from scipy.stats import poisson

# One query is asked 2 times per hour. At minute 0 the news breaks: 300 per hour.
# Its competitor "rome hotels" has a steady 36 per hour.
ac_rng = np.random.default_rng(1001)
usual, burst, rival = 2.0, 300.0, 36.0
counts = ac_rng.poisson(burst / 60, size=(2_000, 600))

for tau_h in (1, 6, 240):
    tau = 60.0 * tau_h
    decay = np.exp(-1 / tau)
    # Start at the steady value: rate per minute times tau.
    state = np.full(2_000, usual / 60 * tau)
    passed = np.full(2_000, np.nan)
    for minute in range(600):
        state = state * decay + counts[:, minute]
        # Divide by tau, so that indexes with different memory can be compared.
        rate = state / tau * 60
        passed[(rate > rival) & np.isnan(passed)] = minute + 1
    if np.isnan(passed).any():
        print(f"memory {tau_h:3d} h: not in the first ten hours")
    else:
        print(f"memory {tau_h:3d} h: passes the rival after {passed.mean():.0f} min")

# How many quiet queries look like a burst by pure chance?
for limit in (9, 15):
    p = poisson.sf(limit - 1, usual)
    print(f"at least {limit} instead of 2 in an hour: probability {p:.1e}, "
          f"{p * 10_000_000:,.1f} false alarms among ten million queries")
```

| Memory $\tau$ | “rome strike” passes “rome hotels” after |
|---|---|
| 1 hour | 8 minutes |
| 6 hours | 44 minutes |
| 240 hours | not within ten hours |

The simulation confirms the hand calculation (it counts in whole minutes and contains chance). Look also at the second part. With the limit “nine instead of two”, ten million quiet searches produce about 2,400 false alarms *every hour*. With the limit 15 there are practically none. So a burst needs a minimum number, not only a high ratio. The usual level must also know the hour and the weekday, otherwise “pizza” is news every evening.

### Who decides about the order?

The two trees give perhaps 50 candidates. A small model then sorts them. Mina takes boosted decision trees or a tiny network, because there is about one millisecond for it. The features are the slow and the fast score, the length of the text that is still missing, language, place and device, and the previous search. After “hotels in rome”, a person who types “re” more likely means “restaurants in rome” than “red shoes”. With permission also the person's own older searches can be used.

How do we know whether a new order is better, without showing it to anybody? We take old searches and *type them again*. Someone searched “rome hotels”. After “r” the search is not in the list, after “ro” it is at place 4. So two letters and one tap would have been enough instead of eleven letters: 8 of 11 are saved, 73 percent. The program does this for invented searches in 40 topics, where six of ten searches stay in the topic of the previous one.

```python
import numpy as np

# Replay typed searches: does the wanted query stand among the first ten suggestions?
qa_rng = np.random.default_rng(1002)
letters = np.array(list("aeirs"))
topics, per_topic = 40, 100
names = set()
while len(names) < topics * per_topic:
    names.add("".join(qa_rng.choice(letters, qa_rng.integers(5, 11))))
names = np.array(sorted(names))
qa_rng.shuffle(names)
topic = np.repeat(np.arange(topics), per_topic)
popular = 1 / (1 + qa_rng.permutation(len(names))) ** 0.9
popular /= popular.sum()

def ranks(target, last_topic, use_session):
    """Position of the target in the list, for every number of typed letters."""
    score = popular.copy()
    if use_session:
        # Six of ten searches stay in the topic of the search before.
        share = np.bincount(topic, popular)
        score = popular * (0.4 + 0.6 * (topic == last_topic) / share[topic])
    result = []
    for length in range(1, len(names[target]) + 1):
        fits = np.char.startswith(names, names[target][:length])
        result.append(1 + int((score[fits] > score[target]).sum()))
    return result

tests = 1_000
hits = np.zeros((2, 5))
saved = np.zeros(2)
for _ in range(tests):
    last = topic[qa_rng.choice(len(names), p=popular)]
    if qa_rng.random() < 0.6:
        inside = np.flatnonzero(topic == last)
        target = qa_rng.choice(inside, p=popular[inside] / popular[inside].sum())
    else:
        target = qa_rng.choice(len(names), p=popular)
    for method in (0, 1):
        r = np.array(ranks(target, last, bool(method)))
        hits[method, :4] += r[:4] <= 10
        length = len(r)
        found = np.flatnonzero(r <= 10)
        # The first letter that shows the query, plus one tap to select it.
        typed = found[0] + 2 if len(found) else length
        saved[method] += max(0, length - typed) / length
for method, name in enumerate(("popularity", "with session")):
    row = "  ".join(f"{x / tests:.2f}" for x in hits[method, :4])
    print(f"{name:13s} found after 1, 2, 3, 4 letters: {row}   "
          f"typing saved {saved[method] / tests:.0%}")
```

| Among the first ten after … letters | 1 | 2 | 3 | 4 | Typing saved |
|---|---|---|---|---|---|
| Only popularity | 0.38 | 0.57 | 0.81 | 1.00 | 55% |
| Popularity and the last topic | 0.63 | 0.81 | 0.92 | 1.00 | 64% |

The help is largest after one letter, where the letters say least. This is why one should report such numbers *per number of letters* and never only as an average.

This replay has a gap. The old searches were typed with the old suggestions on the screen, and some were typed only because they were suggested. So the old system looks better than it is. The labels for the model have the same illness. The first place is chosen more often because it is first (Chapter 79 estimates this effect, for example by swapping neighbours for a few users). And there is something special here: whoever types on quickly never looked at the list at all. That a suggestion was not chosen in 80 milliseconds means nothing. Mina counts a list as seen only if it stood still for a while. A team that reported on a large shop had another idea ([Rajan et al., 2025](https://arxiv.org/abs/2510.01574)): they took searches from sessions in which autocomplete was not active, and cut them into artificial beginnings.

For rare beginnings the tree has too few answers. There a small language model can write completions. [Amazon published 395 million real examples](https://arxiv.org/abs/2411.04129) of typed beginnings with the final search. In their tests, adapted language models with the context were the best method, and even they reached only half of what the authors consider possible. But an invented text needs stricter checks than one that a thousand people have typed.

### Words that we put into people's mouths

**Paul:** “What is the worst that can happen?”

**Mina:** “That we suggest something about a person that is false or private. With normal search results, somebody else wrote the page. Here the words are *ours*.”

This sentence is the centre of the design. Three dangers are different and need different defences.

The first is private information. Somebody once typed a full name, an address and “divorce lawyer”. If this becomes a suggestion, everybody can read it. The minimum defence is a threshold: a search enters the common index only if at least $k$ different people typed it, for example $k=50$. This has the name **k-anonymity**. It is not a full guarantee. 50 neighbours may type the same rumour. Chapter 97 explains why groups are not enough, and how noise on the counts gives a real promise. For sensitive subjects such as illness, the search is not suggested at all. What a person typed before may be suggested to this person only, with permission, and never flows into the common counts.

The second is manipulation. Whoever wants to spread a lie or a brand lets robots type it. The threshold of 50 people does not help against 50 accounts that cost a few euros. So Mina counts trustworthy people and not events. Each account and device counts once, new accounts count little, and a sudden rise that comes mostly from new accounts waits for a check (Chapter 81).

The third is harm without any bad intention. “Is this person a …” is typed by many honest, curious people, and the completion is still an insult. Here popularity is no argument. For beginnings that contain names of people, only harmless patterns are allowed. Google's [published rules](https://support.google.com/websearch/answer/7368877) are a good example: predictions that connect named persons with disparaging or sensitive terms are not allowed, and neither are those that read like a statement for or against a politician or party.

So the filter comes *after* all sources and before the answer, and it checks the whole text, not single words. If something slips through, it must be possible to block it within minutes, with all its variants, in the caches too.

### Test, launch, failure

The experiment assigns people, not requests, since a person who gets another list after every letter would be confused. It counts saved typing, taken suggestions, and success of the search afterwards. A daily sample is read by people, in every language.

Failures are quiet here. If the service is slow, an answer for “ro” may arrive when “rome” is already typed. Each request therefore carries a number, and the app throws away late answers. If the stream for news stops, the slow tree continues alone. And if the nightly build loses a language, nobody in the office notices. So the build compares the number of searches per language with yesterday's and refuses to publish if it falls too much.

**Paul's last three questions.** *What about typing errors?* Mina searches the tree also for texts that differ by one or two letters, with a penalty in the score, or lets a small model guess the intended beginning. For short beginnings she does not do this, because almost everything is one letter away from “ro”. *What about languages without spaces?* The tree stores each search under several spellings, for example in Latin letters and in kana, and the spelling that appears is the one people expect. *How fresh can it be?* The counting takes minutes, as calculated. The real limit is the check of new texts, which is done by models, and for doubtful ones by people.

## Design 2: a notification system

*“A social app can send notifications to the phone. Design the system that decides who gets which one, and when.”*

On the second evening Mina begins with a model that predicts who will tap on a notification. Paul lets her speak for five minutes. Then he asks: “And if a person taps every time and still switches everything off next month?” They start again.

### What is a notification worth?

Think of two people. Anna opens the app every morning anyway. Ben has nearly forgotten it.

| | Active tomorrow without a notification | Active with one | Taps on it |
|---|---|---|---|
| Anna | 95% | 96% | 60% |
| Ben | 20% | 32% | 15% |

A model for taps chooses Anna. But she comes in 95 of 100 cases without us. The notification adds one percentage point. For Ben it adds twelve. What we want to buy with an interruption is a *difference*:

```math
\tau(x)=\mathbb E[Y\mid x,\text{send}]-\mathbb E[Y\mid x,\text{do not send}].
```

Here $x$ is everything we know about person, message and moment, and $Y$ is the activity on the following day, for example 1 if the person was active and 0 if not. $\mathbb E$ is the average. The difference $\tau(x)$ is called the **uplift** or **incremental value**. (In Design 1 the letter $\tau$ was a length of time. Both uses are common.)

For one person we never see both sides. Either we sent or we did not. So the uplift can only be learned from groups that are alike. And old logs do not contain such groups: the old system sent to those who tap often. Whoever got nothing is a different kind of person. The way out is chance. For a small part of all cases, a coin decides whether the message goes out, and the coin's probability is stored. This is the price of knowing something.

The simplest method uses two models. One learns from the cases with a message how active people are, the other from the cases without. The difference of the two predictions is the uplift. Chapter 96 discusses better variants. Our program invents people with a habit (how often they come anyway) and an interest in the content. It learns from 200,000 randomly sent messages, and then may send to a fifth of 200,000 other people.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression

# Learn from random sends whom a notification really brings back.
nt_rng = np.random.default_rng(1003)

def people(n):
    habit = nt_rng.normal(size=n)
    interest = nt_rng.normal(size=n)
    x = np.column_stack([habit, interest])
    without = 1 / (1 + np.exp(-(-0.4 + 1.5 * habit)))
    lift = 0.25 * (1 - without) / (1 + np.exp(-(interest - 0.5)))
    return x, without, lift

n = 200_000
x, without, lift = people(n)
sent = nt_rng.random(n) < 0.5
active = nt_rng.random(n) < without + lift * sent
# A click needs somebody who is there, and who likes the content.
p_open = 0.5 * (without + lift) / (1 + np.exp(-(x[:, 1] - 0.5)))
opened = sent & (nt_rng.random(n) < p_open)

def model(rows, label):
    return LogisticRegression(max_iter=500).fit(x[rows], label[rows])

m_open = model(sent, opened)
m_sent, m_not = model(sent, active), model(~sent, active)

x_new, without_new, lift_new = people(n)
prob = lambda m: m.predict_proba(x_new)[:, 1]
scores = {
    "random": nt_rng.random(n),
    "predicted open": prob(m_open),
    "learned uplift": prob(m_sent) - prob(m_not),
    "true uplift": lift_new,
}
for name, s in scores.items():
    best = np.argsort(-s)[: n // 5]
    print(f"{name:15s} additional active people per 1,000 sends: "
          f"{1000 * lift_new[best].mean():5.1f}")
```

| Send to the fifth with the highest … | Additional active people per 1,000 messages |
|---|---|
| random number | 56 |
| predicted probability of opening | 57 |
| learned uplift | 110 |
| true uplift (known only here) | 124 |

The model for opening is no better than dice. It finds those who come anyway. The learned uplift reaches most of what is possible. The larger example in “Implementation laboratory” is even less friendly: there the choice by opening is much *worse* than chance.

### The price of silence

Now the other side of the scale. Each message annoys a little, and at some point the person switches notifications off, or deletes the app. Then we have lost not one message but all future ones. How much is this?

Let $n$ be the number of messages per day. The daily gain grows with $n$, but slower and slower, since the best messages go first. Take as an assumption $g(n)=0.30n-0.03n^2$ additional sessions per day. The probability per day that the person switches off is $h(n)$. Take $h(n)=0.002+0.001n$. The first part would happen without us.

How many days does the channel live on average? If something ends with probability $h$ each day, it lasts $1/h$ days on average. (With probability $h=1/200$ per day, we expect 200 days.) So the whole gain over the life of the channel is

```math
V(n)=\frac{g(n)}{h(n)}.
```

```python
import numpy as np

# How many notifications per day? Daily gain against the loss of the channel.
gain = lambda n: 0.30 * n - 0.03 * n ** 2
hazard = lambda n: 0.002 + 0.001 * n
print("per day   gain per day   life in days   total sessions   first 14 days")
for n in range(1, 6):
    total = gain(n) / hazard(n)
    two_weeks = total * (1 - np.exp(-hazard(n) * 14))
    print(f"{n:7d} {gain(n):14.2f} {1 / hazard(n):14.0f} {total:16.1f}"
          f" {two_weeks:15.2f}")
days = np.arange(1, 2000)
sum_of = lambda n: gain(n) / hazard(n) * (1 - np.exp(-hazard(n) * days))
print("three per day overtakes five per day on day", days[sum_of(3) > sum_of(5)][0])

# Send now or keep the place for something better? Values are uniform on [0, 1].
# best[m, b]: expected value with m candidates still to come and b sends left.
best = np.zeros((7, 3))
for m in range(1, 7):
    for b in (1, 2):
        limit = best[m - 1, b] - best[m - 1, b - 1]
        # Below the limit wait. Above it send, and keep one place less.
        best[m, b] = best[m - 1, b] + (1 - limit) ** 2 / 2
        print(f"{m} to come, {b} left: send if the value is above {limit:.3f}, "
              f"expected total {best[m, b]:.3f}")
```

| Messages per day | Gain per day | Life of the channel | Whole gain $V$ | Gain in the first 14 days |
|---|---|---|---|---|
| 1 | 0.27 | 333 days | 90 | 3.7 |
| 2 | 0.48 | 250 days | 120 | 6.5 |
| 3 | 0.63 | 200 days | **126** | 8.5 |
| 4 | 0.72 | 167 days | 120 | 9.7 |
| 5 | 0.75 | 143 days | 107 | **10.0** |

Calculate the third row yourself: $0.9-0.27=0.63$, then $h=0.005$, and $0.63/0.005=126$.

Look at the last two columns. In an experiment of two weeks, five messages per day win clearly. Over the whole life, three win. The two sums are equal only on day 223. *No experiment of two weeks can show this by its main number.* It can show it by the second number, the switch-offs, if we know what one of them costs.

And this we can derive. At the best $n$, a small change of $n$ does not change $V$. The derivative of a fraction is zero when $g'h=gh'$, and since $g/h=V$, this says

```math
g'(n)=V\thinspace h'(n).
```

In words: the gain of one more message per day must equal the additional risk of a switch-off, times the value $V$ of the channel. So the price of a switch-off is $V$, here 126 sessions. Check it: $g'(n)=0.30-0.06n$ must be $126\cdot0.001=0.126$, so $n=2.9$. This fits the table.

So the rule for a single message $i$ is: send it if

```math
\hat\tau_i-\lambda\thinspace\hat c_i-\mu\thinspace\hat d_i>\theta .
```

The hat means “predicted”. $\hat\tau_i$ is the uplift, $\hat c_i$ the tiredness from the messages of the last days, and $\hat d_i$ the additional probability of a switch-off. The weight $\mu$ is the value of the channel, as just derived. $\lambda$ translates tiredness into sessions, and $\theta$ is a threshold that we discuss next. The switch-off is a rare event. So Mina estimates $\hat d_i$ over long periods and shares strength between similar people, for example per type of message and per number of messages in the last week. A value per single person would be noise.

### Now or later?

Suppose that each person gets at most two such messages per day. At nine in the morning there is a good one. Should it go out, or shall we keep the place for something better in the afternoon?

Let the value of each candidate be a random number between 0 and 1, all equally likely. Begin at the end. If one candidate is still to come and one place is left, we take whatever comes: 0.5 on average. With two still to come, we see the first one. Sending it gives its value. Waiting gives 0.5. So send if it is above 0.5. In half of the cases it is, and then it is worth 0.75 on average. Otherwise we get 0.5 later. Together $0.5\cdot0.75+0.5\cdot0.5=0.625$. With three to come, the first must beat 0.625, and so on. The second part of the program above continues this calculation:

| Still to come, with the present one | One place left: send above | Two places left: send above |
|---|---|---|
| 1 | 0 | 0 |
| 2 | 0.500 | 0 |
| 3 | 0.625 | 0.375 |
| 4 | 0.695 | 0.500 |
| 6 | 0.775 | 0.634 |

So $\theta$ is not a constant. It is what the *place itself* is worth. It is high in the morning and falls towards the evening, and it is lower for those who still have two places. In a real app the number of candidates differs. Somebody with three friends gets few of them and should have a low threshold. From the person's last weeks one estimates how many are to come and how good they are.

If all candidates of a day were known in advance, it would be simple: sort by net value and take the best two. This is the **knapsack problem** with things of equal weight.

### The machinery

**Paul:** “How large is it?”

500 million people per day with 20 candidates each are 10 billion candidates per day, about 116,000 per second. At the peak it is several times more, for one special reason: events come in crowds. When a singer with ten million followers starts a live video, ten million candidates are born in one second. “The quantitative core of the ten designs” calculates the machines for this.

The parts are these. Services report events: a comment, a new video, a reminder. The events go into a log that is divided *by recipient*, so everything about one person arrives at the same place in order. A **decision service** keeps a small state for each person: what was sent today, when the app was last opened, settings, quiet hours, time zone. Now there are two ways. A direct message from a friend must arrive within seconds. It passes only the rules, without a competition for the two places. Everything else waits in a small box per person. At certain moments, or when something very good arrives, the service looks into the box, scores the candidates and applies the threshold. The chosen message goes to the push services of the phone makers.

**Bundling.** Twenty people like one photo. This should be one message, “Anna and 19 others like your photo”. So events of one kind wait a few minutes. The longer they wait, the fewer interruptions there are and the older is the news. A live video cannot wait, likes can.

**Time and channel.** A message at three in the morning has a negative value. From the history one estimates when a person usually looks at the phone, and moves messages that can wait. LinkedIn describes such a [model for the time until the next visit](https://arxiv.org/abs/2207.03099) and its use for the delivery time. Push, e-mail and a small number inside the app are different channels, each with its own uplift and its own tiredness.

**New people.** For somebody who installed the app yesterday there is no history. Mina starts with the average of similar people, few messages, and those kinds that rarely annoy. The first week decides whether notifications stay on. So here she would be more careful than the model.

**Abuse.** Whoever can cause events can cause interruptions. A robot that comments on a million photos would send a million messages through *our* channel. So events from new or suspicious accounts create no notification, and each sender has a limit.

### How do we know that it works?

The coin remains in operation forever, for a small part. In addition a small group of people gets clearly fewer messages for many months. This is a **long-term holdout**. It answers the question which the table above raised: are people with more messages still there after half a year? The experiment assigns *people* and not messages, because the messages of one person influence each other.

Several companies have gone one step further and learn the whole sequence of decisions with reinforcement learning: [a model of the user's future behaviour that decides whether to send](https://arxiv.org/abs/2202.08812), [learning from logged data at LinkedIn](https://arxiv.org/abs/2202.03867), and a system at Douyin that decides [not only whether to send but also when to think about it again](https://arxiv.org/abs/2608.01949). The reason is the same as ours: a rule that looks only at the next reaction would always send.

### What breaks

A sender gets no answer from the gateway and tries again: the message arrives twice. Each message has a fixed name, and the second one with the same name is dropped. A new model has an error and scores everything too high: therefore a hard daily limit stands *outside* the model, and an alarm compares the number of messages with the same hour last week. A crowd event fills the queues: urgent messages have their own queue, and the candidates with the least value are dropped first. The clocks change in spring: “quiet until eight” is calculated in the person's local time, and the night of the change is a test case.

**Paul's last question.** *The team writes texts with a language model. The rate of taps rises by a tenth. Launch?* “Only if the activity rises too and the switch-offs do not. A text that makes people curious and then disappoints them raises the taps and spends the trust.” An [overview from 2026](https://arxiv.org/abs/2605.16264) also warns that gains are often credited to the generated text although they come from targeting or timing.

## Design 3: two-sided job matching

*“Design the job recommendations of a professional network. Members see jobs that they should apply to.”*

### One hire

Mina first compares the task with something she knows. A film can be recommended to ten million people, and all can watch it. A job is gone after one hire. And a film never says no. An employer does.

This makes three differences. It is **reciprocal**: both sides must want it. Supply is **congested**: a good place at the top of a thousand lists helps one person and disappoints 999. And the truth comes late: an application after hours, an answer after days, a hire after weeks, and often outside of our app, so that we never learn of it.

**Mina:** “So I would not optimize applications. I would optimize *confirmed* applications, those with a positive answer from the employer, and look at hires where we know them. Guardrails: how unevenly applications are distributed over the jobs (often given as the **Gini coefficient**, 0 for equal shares and near 1 if a few jobs get everything), how satisfied both sides are, and equal treatment. And one question: do employers pay for places? I assume no and would put this into a separate system.”

She assumes 100 million job seekers per month and 20 million open jobs. If a third of them come on a given day and look at three pages, this is about 100 million pages per day, or 1,200 per second, and perhaps 5,000 at the peak. The recommendations in weekly mails come in addition, and those can be calculated at night. So the load is harmless.

### Both sides in one number

For member $u$ and job $j$ one model predicts two probabilities. $P(\text{apply})$ says whether the member applies if she sees the job. $P(\text{positive}\mid\text{apply})$ says whether the employer then answers positively. The score is

```math
\text{score}=P(\text{apply})\cdot P(\text{positive}\mid\text{apply})^{\alpha}.
```

| | Apply | Positive answer | $\alpha=0$ | $\alpha=1$ |
|---|---|---|---|---|
| Dream job | 0.50 | 0.02 | 0.50 | 0.010 |
| Good fit | 0.20 | 0.25 | 0.20 | 0.050 |
| Below her level | 0.02 | 0.70 | 0.02 | 0.014 |

With $\alpha=0$ only her wish counts, and the dream job wins. With $\alpha=1$ the score is the probability that both sides say yes, and the good fit wins. A very large $\alpha$ would finally put the third job first, which everybody would give her and she does not want.

The candidates for these scores come from several sources: the place, the level and the work permit as strict filters; a two-tower model that puts members and jobs into one space of vectors (Chapter 78); jobs similar to those she looked at; and new jobs of companies that she follows.

**Paul:** “From what do you learn the second probability?” From applications. And there is a trap. We know the employer's answer only for members who applied, and they applied because they thought that they fit. For a nurse who would never apply as a pilot we have no example, and the model may say anything. A model is reliable only for the kind of pairs that it has seen. So the second number is used mainly to order jobs with a reasonable first number, and even there we must check it. Both parts are trained together over *all* displayed jobs, for example with the method for conversions from Chapter 80, and in a small part of the pages somewhat unusual jobs are shown, to learn how employers react. And one more thing: no answer after three days is not a no. The label is used only when it is ripe, or its age is part of the model (Chapter 72).

### The hundredth application

Suppose that the employer finds each applicant suitable with probability $q=0.2$, independently. One hire is enough. With $n$ applicants the place is filled with probability $1-(1-q)^n$, because it stays empty only if all $n$ are unsuitable. How much does applicant number $n$ add? She counts only if all before her were unsuitable and she is suitable:

```math
(1-q)^{n-1}q.
```

The first application adds 0.2. The eighth adds $0.8^7\cdot0.2=0.042$. The thirtieth adds 0.0003. Compare this with an unknown job where our member would be suitable with probability 0.05 only and nobody has applied yet. It gets 0.05, which is more than 0.042. *A mediocre chance at an empty job is worth more than a good chance in a long queue*, for her and for the market.

So the score is multiplied by a **congestion discount** $g(n_j)$, the probability that job $j$ is still open. In the example $g(7)=0.8^7=0.21$. In practice nobody knows the independent probabilities so well. One estimates the number of applications that a job will have at its end, and lowers its score as it fills. LinkedIn described such a system under the name LiJAR ([Borisyuk, Zhang and Kenthapadi, 2017](https://doi.org/10.1145/3097983.3098028)). A second way is a **shadow price**: each job gets a price that rises as long as it has too many applicants and falls if it has too few, and the score of the job is lowered by its price. This is the same idea that slows down an advertiser's budget (Chapter 80). A third way moves the whole table of recommendations at once towards an even spread, with a method called optimal transport ([Mashayekhi et al., 2023](https://arxiv.org/abs/2308.09516)).

The program compares three rules in an invented market, with 1,000 seekers, 400 jobs and five recommendations each. Popular jobs answer more rarely.

```python
import numpy as np

# 1,000 seekers see five of 400 jobs each. One hire per job.
jm_rng = np.random.default_rng(1005)
people_n, jobs_n, shown = 1_000, 400, 5
appeal = jm_rng.normal(size=jobs_n)
taste = appeal + jm_rng.normal(size=(people_n, jobs_n))
p_apply = 1 / (1 + np.exp(-(taste - 1)))
# The chance of a "yes" from the employer is lower for popular jobs.
fit = jm_rng.normal(size=(people_n, jobs_n)) - 0.7 * appeal
p_yes = 0.3 / (1 + np.exp(-(fit - 1)))
match = p_apply * p_yes

def recommend(score, crowd):
    """Seekers come one after the other. free[j]: chance that job j is still open."""
    free = np.ones(jobs_n)
    chosen = np.zeros((people_n, shown), int)
    for i in jm_rng.permutation(people_n):
        value = score[i] * free if crowd else score[i]
        chosen[i] = np.argsort(-value)[:shown]
        free[chosen[i]] *= 1 - match[i, chosen[i]]
    return chosen

def report(name, chosen):
    rows = np.repeat(np.arange(people_n), shown)
    cols = chosen.ravel()
    applications = np.bincount(cols, p_apply[rows, cols], jobs_n)
    still_open = np.ones(jobs_n)
    np.multiply.at(still_open, cols, 1 - match[rows, cols])
    top = np.sort(applications)[-jobs_n // 10:].sum() / applications.sum()
    print(f"{name:32s} applications {applications.sum():6.0f}   jobs filled "
          f"{(1 - still_open).sum():4.0f}   top tenth of jobs gets {top:.0%}")

report("wish of the seeker only", recommend(p_apply, False))
report("both sides", recommend(match, False))
report("both sides, minus the crowd", recommend(match, True))
```

| Rule | Applications | Jobs filled (of 400) | Share of the most popular tenth |
|---|---|---|---|
| Only the wish of the seeker | 4,590 | 94 | 73% |
| Both sides | 3,422 | 293 | 20% |
| Both sides, minus the crowd | 3,169 | 316 | 13% |

The first rule has the most applications and by far the fewest hires. Whoever reports “applications” would celebrate the worst system. Most of the improvement here comes from asking the second side at all, because popular jobs say no more often. The discount adds another 8 percent. If all jobs were equally strict, the discount would do more of the work.

Note one consequence for the page: two members with the same profile now see different jobs, and tomorrow the list is different. This must be explained to the product team before the launch and not after it.

### Fair, and able to prove it

In many countries the law forbids discrimination in hiring. In the EU, systems for hiring belong to the high-risk uses of the AI Act (Chapter 97 has the dates). Leaving out sex and age as features is not enough. A gap of two years in a career, the name of a school or a postal code can carry the same information. So Mina *measures*. Among members who are qualified for well-paid jobs, how often does each group see them? The attributes for this come from people who agreed, and only the test team may see them. If there is a gap, she looks for its origin: the candidates, the model, or the old clicks. She corrects the exposure if needed. A [published system for LinkedIn's talent search](https://arxiv.org/abs/1905.01989) reorders results towards a desired share of groups at the top. In its experiment, three times as many searches had representative results, without a loss in business metrics. Each recommendation also shows a reason, “because you know Python”. This helps the member and the auditor.

There is also a danger that grows by itself. If employers in the past invited men more often for a kind of job, the second probability has learned it, and our list makes it true again. The tests by group must therefore look at $P(\text{positive}\mid\text{apply})$ separately.

### New jobs, new members, bad jobs

A new job has no history, but it has a text. The vector of the text places it next to similar jobs at once. In addition each new job is guaranteed some displays to suitable members, so that it can collect experience. New members have a profile and answer three questions at the start. The first jobs they open change the list immediately. And some jobs are not jobs: they collect data or money from people who are looking for work. New employers are checked before their jobs are recommended (Chapter 81). In this field a false recommendation does real damage.

### Test

Old data are divided by time: train until May, test in June. The ranking is compared with applications and, separately, with positive answers. The experiment is harder. If half of the members get the better system, they take the interviews away from the others. Part of the measured gain is only a transfer. Chapter 96 calculates this effect. If the market is made of separate places and professions, Mina assigns whole markets, for example nurses in Lyon, to one version. Otherwise she tests also on the side of the jobs, and compares the two results.

## Design 4: a page of personalized rows

*“Design the start page of a streaming service: rows below each other, each with a theme, and films in each row.”*

### Friday evening

It is Friday, 20:30. Somebody opens the app on the television and wants something to watch. After a minute or two without success she will do something else. So the page has one job: she shall find *something* that she then really watches and likes. Over months this means that she keeps her subscription.

**Mina:** “So the system decides a table: which rows, in which order, which films in each row, in which order. I would measure the share of visits that end with a longer viewing. Clicks are not enough. The long goal is that people stay subscribers. Guardrails: the time until something starts, variety, and that a large part of the catalogue is shown at all, because we paid for it.”

**Paul:** “Why don't you simply sort all films by the predicted interest and cut the list into rows?”

This is the right question, and the answer is the centre of the design. *The value of a film depends on what else is on the page.*

### A second thriller is worth less than the first

Suppose that we do not know her mood. With probability 0.6 she wants a thriller tonight, and with 0.4 something for the whole family. There are three possible rows. To keep the calculation small, each has one film.

| Row | Fits the mood “thriller” | Fits “family” | Alone at the top |
|---|---|---|---|
| T: thrillers | 0.50 | 0 | $0.6\cdot0.50=0.30$ |
| B: because you watched a certain thriller | 0.45 | 0 | $0.6\cdot0.45=0.27$ |
| F: family films | 0 | 0.40 | $0.4\cdot0.40=0.16$ |

The second row is seen by only 60 percent of the visitors. Which two rows do we take?

By their own values, T and B. In the mood “thriller” she finds nothing with probability $(1-0.5)(1-0.6\cdot0.45)=0.5\cdot0.73=0.365$. So she finds something with probability 0.635, and over both moods this is $0.6\cdot0.635=0.381$.

With T and F it is $0.6\cdot0.5+0.4\cdot(0.6\cdot0.40)=0.300+0.096=0.396$. This is better, although F alone is much weaker than B. B mostly helps where T has already helped.

In general, let $\pi_m$ be the probability of mood $m$, $v_{rc}$ the probability that place $c$ of row $r$ is looked at, and $a_{im}$ the probability that film $i$ satisfies mood $m$. If film $i(r,c)$ stands at this place, and all successes are independent, the page finds something with probability

```math
\sum_m\pi_m\Big(1-\prod_{r,c}\big(1-v_{rc}\thinspace a_{i(r,c),m}\big)\Big).
```

This is the coverage formula of Chapter 78, with attention added.

### How the page is built

Trying all pages is impossible. So the work is divided. First, **row generation**: templates produce perhaps 40 candidates for this person. “Continue watching”, a few genres, “because you watched …” for the last films, new things, what is popular in the country, and collections made by editors. Second, inside each row a model sorts the films by the probability that she plays and enjoys them. It knows her history, the device and the hour: long films in the evening on the television, short episodes at noon on the phone. Third, **page construction**: place one row after the other. At each step take the row that adds the most to what already stands there. A film that is already on the page adds nothing a second time, so it is removed from the later row, and the next film moves up.

Netflix described these stages in 2015: rows by fixed rules, rows scored alone, and [rows chosen step by step in view of the rows above](https://gwern.net/doc/www/netflixtechblog.com/2f5717e8bbdc98d2caf5c7a972359fbb7e7c0b28.html). They call a direct optimization of the whole page too expensive.

The program builds small pages with three of eight rows, so that all 336 possible pages can be tried.

```python
import numpy as np
from itertools import permutations

# Fill three of eight rows. The viewer is in one of four moods.
pg_rng = np.random.default_rng(1006)
look = np.outer([1.0, 0.7, 0.45], [0.9, 0.7, 0.5, 0.35])

def make_case():
    mood = pg_rng.dirichlet(np.ones(4))
    # Chance that a title fits a mood: mostly one mood per title.
    fits = pg_rng.uniform(0, 0.1, (30, 4))
    fits[np.arange(30), pg_rng.integers(0, 4, 30)] = pg_rng.uniform(0.2, 0.7, 30)
    # Each row holds nine titles of its theme, best first.
    rows = []
    for theme in range(8):
        near = fits[:, theme % 4] + pg_rng.uniform(0, 0.3, 30)
        members = np.argsort(-near)[:9]
        rows.append(members[np.argsort(-(fits[members] @ mood))])
    return mood, fits, rows

def page_value(order, case, dedup):
    """Probability that at least one title is seen and fits the mood."""
    mood, fits, rows = case
    nothing = np.ones(4)
    used = set()
    for place, r in enumerate(order):
        titles = [t for t in rows[r] if not (dedup and t in used)][:4]
        for column, t in enumerate(titles):
            if t not in used:
                nothing = nothing * (1 - look[place, column] * fits[t])
                used.add(t)
    return float(mood @ (1 - nothing))

def alone(case, dedup):
    values = [page_value([r], case, dedup) for r in range(8)]
    return list(np.argsort(values)[::-1][:3])

def stepwise(case):
    order = []
    for _ in range(3):
        rest = [r for r in range(8) if r not in order]
        order.append(max(rest, key=lambda r: page_value(order + [r], case, True)))
    return order

results = []
for _ in range(200):
    case = make_case()
    best = max(page_value(o, case, True) for o in permutations(range(8), 3))
    results.append([page_value(alone(case, False), case, False),
                    page_value(alone(case, True), case, True),
                    page_value(stepwise(case), case, True), best])
means = np.mean(results, axis=0)
for name, value in zip(("rows scored alone, repeats stay", "repeats removed",
                        "row after row", "best of all 336 pages"), means):
    print(f"{name:32s} finds something: {value:.3f}")
ratio = np.array(results)[:, 2] / np.array(results)[:, 3]
print(f"row after row reaches at least {ratio.min():.1%} of the best page")
```

| Method | The visitor finds something |
|---|---|
| Rows scored alone, repeated films stay | 0.622 |
| The same, repeated films removed | 0.711 |
| Row after row, with a look at what is above | 0.751 |
| Best of all pages | 0.754 |

Removing repetitions already brings most of the gain. Paying attention to the rows above brings the rest, almost to the best page.

Is this always so? One often hears that this greedy method reaches at least $1-1/e\approx63$ percent of the best value. The proof (Chapter 78) is about choosing a *set* of things with decreasing additional value, where each place is equally good. Our places are not equally good, and removing films changes the rows. So the theorem does not apply directly, and it is better to test with small pages, as we did. The worst of the 200 cases reached 96.6 percent.

### The first screen first

100 million people per day who open the page three times are 300 million pages, on average 3,500 per second and perhaps 10,000 at the peak. With 40 rows of 75 films, a page needs 3,000 scores, together 30 million per second. That is possible, but why calculate the thirtieth row for somebody who starts a film in the second? So Mina calculates the first screen immediately and the rest when the person scrolls. Then a second problem appears: the later part must know which films were already shown, so the state of the page travels with the request. Rules are also applied here: age limits, rights in this country, and films that the editors have fixed to a place.

“Continue watching” is a special case. It should be exact and not clever. If yesterday's episode is missing there, people are angry. So it comes from the state of the person and not from the model.

A **new member** has no history. Three titles chosen at the start and the country's favourites give the first page, with more different rows than usual, because we know less about the mood. Each start of a film then says a lot. A **new film** has no viewers. Its text, its actors and its pictures place it near similar films, and a small number of displays is reserved for such films.

### Which picture?

For the same film there are several pictures. One person reacts to the couple, another to the explosion. This is a **contextual bandit** (Chapter 31): there is a situation, the person and the film. There is an action, the picture. And there is a reward, which we see only for the chosen picture. Netflix has described such a system (Chandrashekar et al., 2017), and [slides of a talk](https://qconsf.com/sf2018/system/files/presentation-slides/2018-11_-_qcon_artwork_personalization_talk.pdf) name the difficulties: clickbait, the question whether the recommendation or the picture caused the play, and the confusion if the picture changes every day.

What is the reward? A picture that promises too much gets clicks, and after three minutes the film is stopped. So count only plays that lead to real viewing.

How can we test a new rule with old data? The logs must contain *random* choices with known probabilities. Look at five visits. The third column says how likely the shown picture was, the last one what the new rule would have chosen.

| Visit | Shown | Probability | Watched | New rule wants |
|---|---|---|---|---|
| 1 | A | 0.5 | 1 | A |
| 2 | B | 0.3 | 0 | B |
| 3 | A | 0.5 | 0 | B |
| 4 | C | 0.2 | 1 | A |
| 5 | B | 0.3 | 1 | B |

We keep the visits in which both agree: 1, 2 and 5. A picture that was shown rarely stands for more visits, so each kept result is divided by its probability: $1/0.5=2$, $0$, and $1/0.3=3.33$. The sum divided by *all* five visits is $5.33/5=1.07$. This method is called **inverse propensity weighting**. On average it is right. But look at the result: a rate above 100 percent. Five visits are far too few. The program uses 60,000.

```python
import numpy as np

# Which picture for a film? The logs come from random pictures.
aw_rng = np.random.default_rng(1007)
n = 60_000
romance = aw_rng.random(n) < 0.35
click = np.array([[0.05, 0.08, 0.13], [0.09, 0.04, 0.13]])
# The third picture promises too much: many click, few stay.
stay = np.array([0.6, 0.6, 0.2])
logged = aw_rng.choice(3, n, p=[0.5, 0.3, 0.2])
chance = np.array([0.5, 0.3, 0.2])[logged]
clicked = aw_rng.random(n) < click[romance.astype(int), logged]
played = clicked & (aw_rng.random(n) < stay[logged])

policies = {"always 1": np.zeros(n, int), "always 2": np.ones(n, int),
            "always 3": np.full(n, 2), "by taste": np.where(romance, 0, 1)}
for name, action in policies.items():
    # Keep the rows in which chance chose the same picture, and weight them.
    weight = (logged == action) / chance
    estimate = weight * played
    truth = np.mean(click[romance.astype(int), action] * stay[action])
    print(f"{name:9s} clicks {np.mean(weight * clicked):.4f}   real plays "
          f"{estimate.mean():.4f} +- {1.96 * estimate.std() / n ** 0.5:.4f}"
          f"   truth {truth:.4f}")
```

| Rule | Clicks | Real plays (estimated) | Real plays (true) |
|---|---|---|---|
| Always picture 1 | 0.063 | 0.040 ± 0.002 | 0.038 |
| Always picture 2 | 0.064 | 0.037 ± 0.003 | 0.040 |
| Always picture 3 | 0.132 | 0.026 ± 0.003 | 0.026 |
| By taste | 0.081 | 0.048 ± 0.003 | 0.050 |

Picture 3 has twice as many clicks as the others and by far the fewest real plays. The choice by taste is best, and the estimate from old data finds this without showing the new rule to anybody. The picture that a person has seen should then stay for some time.

### Test and last questions

Offline, one can take old visits and ask whether the film that was finally played stands on the new page, and where. Netflix calls one such measure Recall@m-by-n: how many of the relevant films lie in the first $m$ rows and $n$ columns, that is, on the first screen. But old visits know only films that the old page showed. The experiment assigns members for many weeks. Viewing time is the quick measure. Whether they stay subscribers shows only at the next payment, so one or two periods must pass.

**Paul:** *How do you avoid the same films every day?* “A film that was seen five times without a play loses value for some weeks, and similar rows change places. But the page must not be new every time either, because people look for things where they stood yesterday.”

*The marketing department wants the new series in first place for everybody.* “This is a decision of the company, and I would build it as a visible rule and not as a trick in the model. I would measure what it costs in found films, and offer to show it only to people who might like it.”

*Could one model write the whole page?* It is being done. [GenPage](https://arxiv.org/abs/2606.31031) (Netflix, 2026) treats the situation of the member as a prompt and generates the structured page like a text. The authors report a clear gain in an experiment against the mature system, 20 percent less latency, and two lessons: better inputs helped more than a larger model, and rules, freshness and new films needed special solutions. Mina would still begin with the stages, since each can be tested alone, and use them as the opponent that a generated page has to beat.

## Design 5: a results page blending organic and sponsored results

*“Design the search page of a large shop, with sponsored products between the normal results.”*

Chapter 79 designs the normal, **organic** search, and Chapter 80 the advertising. Here we need only the seam between them: who gets which place, and at which price? Paul plays two people tonight, the head of search and the head of advertising. They do not agree.

### Two parties, two currencies

“More ads”, says the one, “each brings money.” “Fewer ads”, says the other, “people come for good products.” As long as money and usefulness have no common scale, this dispute never ends, and whoever shouts louder wins.

So Mina gives the page a value. Let $s$ be a place and $\pi_s$ the probability that a visitor looks at it. An ad $a$ has a bid $b_a$, the money the advertiser pays for a click, and a predicted probability $`\widehat{\text{ctr}}_a`$ that a person who looks also clicks. Every product, sponsored or not, has a predicted use $\hat u$ for the visitor, for example the probability of a purchase that is not returned, times what such a purchase is worth. For a complete page $\ell$, a **layout**,

```math
V(\ell)=\sum_s\pi_s\Big(\beta\thinspace b_{a(s)}\thinspace\widehat{\text{ctr}}_{a(s)}+\gamma\thinspace\hat u_{i(s)}\Big).
```

The first part exists only at places with an ad. $\beta$ and $\gamma$ say how much a cent of revenue and a unit of use count. Only their ratio matters, so set $\beta=1$. Then $\gamma$ is the **exchange rate**: how many cents of revenue we give for one cent of use.

### What does one ad cost the page?

Take three places with attention 1, 0.6 and 0.4, and organic products with a use of 6, 5 and 4 cents per look. Without ads, the use is $1\cdot6+0.6\cdot5+0.4\cdot4=10.6$ cents. An advertiser offers 80 cents per click, and 5 percent of the lookers click, so the ad brings $0.05\cdot80=4$ cents. Its own use is 3 cents: it is a decent product.

Put it in the first place. The others move down, and the third organic product disappears. The use is now $1\cdot3+0.6\cdot6+0.4\cdot5=8.6$. We lose 2 cents of use and win 4 cents of money. The page is better with the ad if $4>2\gamma$, that is, if $\gamma$ is below 2.

A common mistake is to compare the ad only with the product whose place it takes: 6 against 3 cents, a loss of 3. But this product does not vanish. It moves to the second place. *The cost of an ad is the shift of the whole page.*

From the same calculation follows the price. Let $\gamma=1$. The ad must bring at least 2 cents per look to be worth its place. With 5 clicks per 100 lookers this is $2/0.05=40$ cents per click. So she charges 40 and not 80: the smallest bid with which the ad would still stand there. If a second ad wants the place, its value is the next hurdle instead, and the price is what is needed to beat the higher of the two hurdles. Chapter 80 explains why such prices give advertisers less reason to play games, and what changes with several places.

And there is a floor that money cannot buy. An ad with a use near zero may bid 100 euros: with this formula alone it would win. So Mina sets a **relevance reserve**: below a certain relevance an ad is not shown, whatever it pays. The relevance comes from the *same* model for ads and for organic results. Otherwise a product that search considers useless appears as an ad for the same words.

### Who sets the exchange rate?

**Paul:** “And who tells you $\gamma$?”

This is the real question. Nobody knows this number. But a company can answer another one: how much use may the page lose? For example, three percent compared with a page without ads. Then $\gamma$ follows. It is the price at which this limit is just kept, a **shadow price** (Chapter 68).

The program invents 3,000 pages with eight places. Up to three ads may stand in places 1, 3, 5 and 7, which gives only 15 possible layouts, so each page can try all of them.

```python
import numpy as np
from itertools import combinations

# A page with eight places. Up to three ads may stand in places 1, 3, 5 and 7.
bl_rng = np.random.default_rng(1008)
eye = 1 / np.arange(1, 9) ** 0.7
layouts = [c for k in range(4) for c in combinations((0, 2, 4, 6), k)]
pages = 3_000
organic = -np.sort(-bl_rng.gamma(2.0, 0.10, (pages, 40)), axis=1)[:, :8]
ad_money = bl_rng.gamma(1.5, 0.12, (pages, 3))
ad_use = bl_rng.gamma(2.0, 0.10, (pages, 3))

def page_sums(places, weight):
    """Money and use of the layout, with the ads in the order of their value."""
    order = np.argsort(-(ad_money + weight * ad_use), axis=1)
    money = np.take_along_axis(ad_money, order, 1)
    use = np.take_along_axis(ad_use, order, 1)
    m, u = np.zeros(pages), np.zeros(pages)
    next_ad = next_organic = 0
    for place in range(8):
        if place in places:
            m += eye[place] * money[:, next_ad]
            u += eye[place] * use[:, next_ad]
            next_ad += 1
        else:
            u += eye[place] * organic[:, next_organic]
            next_organic += 1
    return m, u

no_ads = page_sums((), 1.0)[1].mean()
def run(weight, allowed):
    sums = np.array([page_sums(c, weight) for c in allowed])
    best = np.argmax(sums[:, 0] + weight * sums[:, 1], axis=0)
    chosen = sums[best, :, np.arange(pages)].mean(axis=0)
    ads = np.mean([len(allowed[b]) for b in best])
    return chosen[0], chosen[1] / no_ads, ads

for name, weight, allowed in (("always ads in 1, 3, 5", 1.0, [(0, 2, 4)]),
                              ("weight 0", 0.0, layouts), ("weight 1", 1.0, layouts),
                              ("weight 2", 2.0, layouts), ("weight 4", 4.0, layouts)):
    money, use, ads = run(weight, allowed)
    print(f"{name:22s} money {money:.3f}   use {use:.1%} of a page without ads   "
          f"{ads:.2f} ads")
# Which weight keeps 97 percent of the use?
low, high = 0.0, 20.0
for _ in range(25):
    mid = (low + high) / 2
    low, high = (low, mid) if run(mid, layouts)[1] > 0.97 else (mid, high)
money, use, ads = run(high, layouts)
print(f"weight {high:.2f}: money {money:.3f}, use {use:.1%}, {ads:.2f} ads")
```

| Rule | Money per page | Use, compared with no ads | Ads per page |
|---|---|---|---|
| Always three ads, places 1, 3, 5 | 0.383 | 78% | 3.0 |
| $\gamma=0$ | 0.404 | 75% | 3.0 |
| $\gamma=1$ | 0.245 | 95.5% | 1.6 |
| $\gamma=2$ | 0.138 | 100.2% | 1.1 |
| $\gamma=1.17$, found for the limit of 97% | 0.217 | 97.0% | 1.5 |

Instead of a dispute, there is now a curve. The two heads can choose a point on it. The allocation then puts three ads on pages where they fit and none where they disturb. And at $\gamma=2$ the use is a little above 100 percent. This is no error: sometimes the sponsored product is better than the organic one that disappears, for instance because it is new and search does not know it yet.

Real pages have more relations between the products. [Cross DQN](https://arxiv.org/abs/2109.04353) learns from data how the whole arrangement of ads and normal items works, and keeps the share of ads within limits.

### The same product twice

A producer bids for “lamp”, and her lamp is already first in the organic results. Showing it twice wastes a place. Showing it only as an ad lets her pay for clicks that she would have got for free, and she will find out. Mina's rule: if the product stands organically in a place at least as good, the ad is dropped. The **blender**, which sees both lists, decides this. The two pipelines cannot, since they do not know each other.

By the way, an ad must be recognizable as an ad. This is a duty by law in many places, and it also keeps trust.

### The slow reaction

Money from ads arrives today. The loss of trust arrives next year. A small invented example: with three ads per page, 4 of 100 lookers click on each, so 0.12 clicks per page. After a year of poor ads people skip them, and it is 3 of 100: 0.09. With two better ads it begins with $2\cdot0.045=0.09$, and people learn that they are worth a look: $2\cdot0.048=0.096$. In the first month the first page wins by a third. In the second year it loses.

This is not only theory. [Hohnhold, O'Brien and Tang (2015)](https://research.google/pubs/focus-on-the-long-term-its-better-for-users-and-business/) developed experiments that measure how users of Google Search learn to look at or ignore ads. The quality of the ads they had seen decided. One consequence was that the number of ads on Google's mobile search was halved. Mina therefore keeps a small group with fewer ads for many months.

The normal experiment assigns visitors. It has a hole too: both groups take money from the *same* advertisers' budgets. If the new page spends faster, the old one finds empty budgets in the afternoon and looks worse than it is. So budgets are divided between the groups (Chapter 80).

### Serving and failure

Both searches run at the same time after the query has been understood. The blender waits until a fixed moment. If the ads have not arrived, the page appears without them. We lose a few cents, and nobody waits. The other way round there is no such choice: without organic results there is no page. The whole answer should take less than 300 milliseconds for 99 of 100 requests.

**Paul's last question.** *Revenue rose by 4 percent after the launch. Good?* “I would ask where it comes from: more ads, higher bids or better fitting ads. Only the third is good for everybody.” The hard questions below continue with this case.

## Design 6: recommendations across the surfaces of an online store

*“A large online shop wants recommendations on the start page, on the product page, in the cart, and adapted to what the visitor is doing right now.”*

### Four places, four questions

**Mina:** “These are four different situations, so I would first ask what the person wants in each.”

| Place | What the visitor asks | What helps |
|---|---|---|
| Start page | Is there something for me today? | old interests, things that run out, offers, new things |
| Product page | Is this the right one? And what else do I need for it? | similar products, and parts that belong to it |
| Cart | Did I forget something? | things that go with *all* products in the cart |
| During the visit | – | everything above shifts towards what she is doing now |

One platform serves all of them. It has the same product vectors, the same data on people and the same serving. The goal differs per place. Because of the common state, a purchase on one page changes all others at once: whoever has just bought a washing machine should not see washing machines for the next ten years.

### Instead of, or in addition

Two products can be related in two opposite ways. **Substitutes** serve the same need, like two phones. She buys one *or* the other. **Complements** are used together, like a phone and its case. Showing the wrong kind is worse than showing nothing: a second phone in the cart, after she has decided for the first one, brings the doubt back.

How can one learn from data which is which? Look at a small shop with 1,000 purchases:

| | Number of purchases |
|---|---|
| Phone | 100 |
| Case | 60 |
| Bottle of water | 300 |
| Phone and case | 40 |
| Phone and water | 30 |

Of 100 people with a phone, 40 bought a case and 30 bought water. These numbers look similar. But water is in 30 percent of *all* purchases. So the phone says nothing about water. To see this, divide by the usual share. This is the **lift**:

```math
\text{lift}(A,B)=\frac{P(B\mid A)}{P(B)}.
```

For the case it is $0.40/0.06=6.7$, for water $0.30/0.30=1$. A lift near 1 means no relation. Whoever sorts by $P(B\mid A)$ alone recommends the most popular things everywhere.

Now the other direction. Of 60 people with a case, 40 bought a phone: $P(\text{phone}\mid\text{case})=0.67$, even more than 0.40. And the lift is the same in both directions, since $P(A,B)/(P(A)P(B))$ does not change if we exchange $A$ and $B$. Should we recommend a phone to somebody who looks at a case? Certainly not. She has one already. The *order in time* shows it: many buy a case in the month after a phone, and hardly anybody buys a phone in the month after a case. So complements are learned from ordered pairs, “first A, then B”, and the relation has a direction. A [team that built such a system](https://arxiv.org/abs/2211.11583) uses exactly this example.

Substitutes show themselves elsewhere: two phones are often *looked at* in the same visit and hardly ever bought together. So views tell us about substitutes and purchases about complements. Both signals have noise. Two sizes of a shoe are bought together because one goes back. That is why returned products are removed first, and the category must help: shoe and shoe are hardly complements. For products with few data, one learns vectors, with one space for “similar” and a second, directed relation for “belongs to”. [McAuley, Pandey and Leskovec (2015)](https://arxiv.org/abs/1506.08839) did this with the texts of reviews for a large catalogue.

And one thing is no question of probability: the case must *fit* the phone. This is a fact from the catalogue and therefore a hard filter. If the fact is missing, show nothing. A case that does not fit comes back and brings anger with it.

The product page thus shows two boxes, “similar” with products of the same category and price range, and “goes with it”. The cart asks for complements of all its products together, removes what the person already owns, and prefers things that run out. If she buys coffee every 30 days and the last purchase was 28 days ago, now is the moment. The start page mixes old interests, reminders and offers, and is built from rows like the page in Design 4.

### How quickly may we forget the past?

A woman has bought children's books for years. Today she looks at running shoes. How far should the page turn?

Count her events of today, and give the past the weight of a few events. If the long history says that a share $p_0$ of her interest is running, and $x$ of the $n$ events today are about running, then take

```math
\hat p=\frac{k\thinspace p_0+x}{k+n}.
```

The history counts like $k$ events. With $p_0=0.05$ and $k=4$, the first look at a shoe gives $(0.2+1)/5=0.24$. After four events, three of them running, it is $(0.2+3)/8=0.40$. So one click does not turn the whole page, and four do.

In a large system a **sequence model** does this. It reads the last events of the visit and makes a vector from them, and a learned weight mixes it with the long-term vector. The rule above is still a good check of what the model does. Of course the event must arrive before the next page opens, within seconds. This is a matter of the platform in Design 7.

Some interests should not appear at all. The next person at this tablet may be her son, and a present for him is in the cart. Products about illness or pregnancy are not used for the start page. A recommendation can betray a secret.

### Did the recommendation sell it?

**Paul:** “Our dashboard says that 35 percent of the sales come from recommendations. Congratulations?”

**Mina:** “It says that 35 percent of the sales came *after a click* on a recommendation. This is something else.”

Most people who click “goes with it: phone case” wanted a case. Without the box they would have typed “case” into the search. The program invents such visits. Half of the visitors see the box and half do not.

```python
import numpy as np

# What a "frequently bought together" box gets credit for, and what it changes.
st_rng = np.random.default_rng(1009)
n = 400_000
wants_case = st_rng.random(n) < 0.30
sees_box = st_rng.random(n) < 0.5
# Who wants a case finds one by search in 80 percent of the visits.
finds_alone = wants_case & (st_rng.random(n) < 0.80)
# The box is clicked mostly by people who want a case anyway.
clicks = sees_box & (st_rng.random(n) < np.where(wants_case, 0.50, 0.02))
buys_from_box = clicks & (st_rng.random(n) < np.where(wants_case, 0.9, 0.3))
buys = finds_alone | buys_from_box
credit = 1000 * buys_from_box[sees_box].mean()
effect = 1000 * (buys[sees_box].mean() - buys[~sees_box].mean())
error = 1000 * 1.96 * (buys[sees_box].var() / sees_box.sum()
                       + buys[~sees_box].var() / (~sees_box).sum()) ** 0.5
print(f"purchases credited to the box: {credit:.0f} per 1,000 visits")
print(f"additional purchases by the experiment: {effect:.1f} +- {error:.1f}")
print(f"share that would have happened anyway: {1 - effect / credit:.0%}")
```

The box gets credit for 139 purchases per 1,000 visits. The experiment shows about 29 additional ones. Four of five credited purchases would have happened anyway. The numbers are invented, but the size is not absurd: [Sharma, Hofman and Watts (2015)](https://arxiv.org/abs/1510.05569) studied browsing on Amazon and estimated for the products they examined that at least 75 percent of the clicks on recommendations would probably have happened without them, by other ways.

So the main number is *all purchases per visitor*, compared between people with and without the recommendations. The clicks on the box are only a help for finding errors. The same caution holds for the training. A model that learns “a click on A, then a purchase of A” overlooks people who click on A and buy the similar B. [Zeng et al. (2025)](https://arxiv.org/abs/2507.15113) report that this happens in many of the purchases on their platform and give it an output of its own. And a shop has a goal behind the purchase: profit after returns. A box that sells many things that come back has done harm.

**Paul's last questions.** *New product, no purchases?* “Its text, picture and category give it a place among the similar products at once. For complements I take over the relations of its category: a new phone needs a case, too.” *How do you prevent that popular things become ever more popular?* “A small share of the places is for products with little data, and I compare the share of the catalogue that is shown at all, month by month.” *Which place would you build first?* “The product page. There the wish is clearest, the filters are facts, and one relation table that is calculated at night is enough for the first version.”

## Design 7: a real-time feature, embedding and user-state platform

*“Many ranking models in a large social app need facts about people and posts, as fresh as possible. Design the platform that delivers them.”*

This time there is no page to look at. The customers are other teams: the feed, the advertising, the recommendations, the notifications of Design 2. Such a question comes up where platforms are a product of their own.

Three words first. A **feature** is a number or vector that a model receives, for example “likes of this post in the last ten minutes”. An **embedding** is a vector that a model has learned for a person or a post. The **user state** is what the person did just now. Chapter 73 explains the feature store from the ground up: why training and serving must see the same values, how one reads the past correctly, and how definitions are kept in one place. Here we look at the size.

### Requirements that disagree

**Mina:** “I would ask each team for one number: how old may the value be before it hurts?”

| Kind | Example | May be old |
|---|---|---|
| State of the visit | the last 50 actions | a few seconds |
| Fast counters | likes in the last ten minutes | a minute |
| Slow facts | interests of the last 90 days, vectors | a day |
| Permissions | post deleted, person blocked | seconds, and never guess |

Then the size. The app ranks 300,000 pages per second at the peak, with 1,000 candidates each. For the person, 300,000 reads per second of about 4 KB are needed, 1.2 GB per second. A few dozen machines can do this. For the posts it is $300{,}000\cdot1{,}000=300$ million reads per second. And 5 million events per second want to be written.

“So the expensive part is the posts”, says Mina. “300 million reads per second from a database over the network is hardly affordable. But many people see the same posts. So I must cache. And here my two wishes collide: a cache is old by nature.”

### Fresh or cheap?

There are 1,000 ranking servers. Each keeps the features of the posts that it has seen in its own memory, for a fixed **lifetime** $T$ (often called TTL, time to live). After that they are fetched again.

What share of the reads finds its value in the cache? Look at one post that is asked for $\lambda$ times per second at one server. The first read is a miss. It loads the value. During the next $T$ seconds, all further reads are hits, on average $\lambda T$ of them. Then the value expires, and the next read is a miss again. So each round has one miss and $\lambda T$ hits:

```math
\text{hit share}=\frac{\lambda T}{1+\lambda T}.
```

With $\lambda=0.4$ and $T=5$ seconds this is $2/3$. For a famous post with $\lambda=100$ and $T=1$ it is 99 percent. For one that is asked for once an hour it is almost zero.

Popularity is very uneven. A common assumption is **Zipf's law**: the post at rank $r$ is read in proportion to $1/r$. The program puts 100 million posts into the formula and adds them up. It compares two ways of sending the work: any server may get any post, or each post has *one* fixed server, which is asked by all others.

```python
import numpy as np

# Item features cached in 1,000 ranking servers, for a limited time.
items, reads, servers = 10 ** 8, 300e6, 1_000

# Popularity 1/rank. Put neighbouring ranks into 4,000 groups.
edges = np.unique(np.geomspace(1, items + 1, 4_000).astype(np.int64))
width = np.diff(edges)
middle = np.sqrt(edges[:-1] * (edges[1:] - 1.0))
share = 1 / middle
share /= (share * width).sum()

def load(lifetime, copies):
    """Reads per second that reach the store, and entries held per server."""
    # Every item can be asked for at this many servers, with this rate at each.
    rate = reads * share / copies
    misses = (rate / (1 + rate * lifetime) * width).sum() * copies
    held = (rate * lifetime / (1 + rate * lifetime) * width).sum()
    return misses, held * copies / servers

for lifetime in (1, 10, 60, 600):
    a, a_held = load(lifetime, servers)
    b, b_held = load(lifetime, 1)
    for name, m, h in (("any server", a, a_held), ("fixed server", b, b_held)):
        print(f"{lifetime:4d} s, {name:12s} hits {1 - m / reads:.1%}, store "
              f"{m / 1e6:5.1f}M/s, entries per server {h / 1e6:5.2f}M")

# Check the formula with random visits: 0.4 per second and a lifetime of 5 s.
fc_rng = np.random.default_rng(1010)
t, valid_until, hits = 0.0, -1.0, 0
for _ in range(200_000):
    t += fc_rng.exponential(1 / 0.4)
    if t < valid_until:
        hits += 1
    else:
        valid_until = t + 5
print(f"simulated share of hits {hits / 200_000:.3f}, formula {2 / 3:.3f}")
```

| Lifetime | Any server: hits | Store must answer | Fixed server: hits | Store must answer |
|---|---|---|---|---|
| 1 s | 54% | 138 million/s | 90% | 31 million/s |
| 10 s | 66% | 102 million/s | 97% | 7.7 million/s |
| 60 s | 75% | 74 million/s | 99.5% | 1.6 million/s |
| 600 s | 87% | 39 million/s | 99.9% | 0.2 million/s |

Read the left half first. To halve the load on the store, one has to go from 1 second to about a minute, and even with ten minutes 39 million reads per second remain. The reason is the long tail: there are always so many rare posts. The logarithm behind this is derived in “The quantitative core of the ten designs” below.

The right half looks like magic. With a fixed server per post, all reads of a post meet at one place. Its $\lambda$ is a thousand times larger, so it stays in the cache. One second of age now costs less than ten minutes before.

**Paul:** “Then why does not everybody do this?”

Because of the most popular post. Under this law, rank 1 gets one part in $\ln(10^8)+0.577=19$ of all reads. That is 5 percent or 16 million reads per second, all at a single machine. It would die. And the values now travel from server to server over the network. So Mina combines both: each ranking server keeps the few thousand most popular posts itself for one second, and all others come from the fixed server. The popular ones need no routing because they are hit anyway, and the rare ones need it. Reads for one page are collected per target server, so that 1,000 candidates become perhaps 100 messages.

Two more consequences. Features of different age should not sit in one block. A vector that changes daily may live for an hour in the cache, while the counter beside it lives for a second. And *permissions* are not cached in this way at all. If a post was deleted, a message goes out to all caches, and the last check before showing asks the source.

For the person there is nothing to gain by caching. Each person is asked for once per page. There the solution is to divide the people among many machines and to keep their state in memory.

### Counting in a moving window

“Actions in the last seven days”: to calculate this exactly, one must store every action, because each one must leave the window at its own time. The usual way is cheaper. Divide the week into 168 hours, keep one counter per hour, add to the present one, and drop the oldest. The answer is wrong by at most one hour at the edge. Exercise 100.6 writes the program.

With 500 million people, 20 such counters each, 168 hours and 2 bytes, this is $500\cdot10^6\cdot20\cdot168\cdot2=3.4$ TB of memory. The second way needs one number instead of 168. It is the decayed counter from Design 1: with every action set $c\leftarrow c\thinspace e^{-\Delta t/\tau}+1$. If the counter is 3 and two hours later another action comes, with $\tau=4$ hours, it becomes $3\cdot e^{-0.5}+1=2.82$. Together with the time of the last change this needs 8 bytes, $500\cdot10^6\cdot20\cdot8=80$ GB. One does not have to touch it while nothing happens: the fading is calculated at the time of reading. The price is that “the last seven days” becomes “recently”, which most models accept.

### The parts

Events enter a log that is divided by person. **Stream processors** read it and keep the last actions, the counters and a quickly changing vector for each person. An event can arrive twice, so each has a name and is counted once. The results go into a key–value store in memory, in several regions. Every night, large jobs calculate the slow facts, and write them both into this store and into the archive for training. A **registry** contains each feature once, with its formula, owner, permitted age and class of privacy. Both the nightly and the streaming calculation are produced from this one definition.

**The training sees what the model saw.** The surest way is to write down the values that were used at the moment of the decision, and to wait for the outcome (“log and wait”, Chapter 73). For a new feature there is no such log. Then its past is calculated from the old events, always with the state of that moment. Late events make small differences, and these are measured before one relies on the feature.

**Vectors have versions.** A ranker that was trained with vectors of version 7 cannot read version 8, just as a word means nothing in another language. The store keeps both under different names until the last model has changed.

There are three places to calculate a person's vector: once a night (cheap and old), at every page (fresh and expensive), or a mixture. Mina takes a large nightly vector for the lasting interests, and a small model that reads the last 50 actions at the moment of the request. [Monolith](https://arxiv.org/abs/2209.07663), a published system for short videos and advertising, goes further and lets the *model itself* learn from the stream. It also describes how rarely used vectors are thrown away, because memory is finite.

### Every evening between six and eight

**Paul:** “The quality of the feed falls at this time, every day. Afterwards it is good again.”

In the evening most events arrive, and the stream processors fall behind. The counters are now 15 minutes old instead of one, exactly when most people are there. No machine reports an error. That is why every read returns the *age* of the value too. The model gets the age as an input and learns to trust old values less. If a value is older than its registered limit, the nightly value is used instead. And the graph that hangs on the wall shows the age and not only the load.

Other quiet errors: a team renames a field, and a counter remains at zero for ever. A daily comparison of each feature's distribution with the training finds it. One customer reads ten times as much after a change, and all others become slower. So every team has a quota. A region fails: the other one has a copy that is some seconds older, and the notes on “deleted” and “blocked” go before everything else.

**Paul's last question.** *A user demands the deletion of her data. What does this mean here?* “Online state, archive, vectors, and the copies in all caches. The registry tells me which features contain personal data, and a deletion travels like an event through the same stream. A vector made from her actions is also her data. Chapter 97 goes through this whole way.”

## Design 8: ranking billions of dynamic candidates under a 100 ms budget

*“You have billions of posts, products or ads. They change all the time. For every request, show the best ten within 100 milliseconds.”*

### Why not simply all of them?

Mina begins with the naive solution, because it shows the size of the problem. A small model needs perhaps one microsecond per item. For 2 billion items this is 2,000 seconds, or 33 minutes on one processor core, for a *single* request. With a thousand cores it is still two seconds. A strong model is a thousand times slower.

(One exception is worth a sentence in the interview. If the score is only a product of two short vectors, a modern accelerator can go through all of them. With 64 bytes per item, 2 billion items are 128 GB. This fits on two accelerators, which read it in about 20 milliseconds if each reads 3.35 TB per second, and many requests can share this pass. So exact search is not absurd, only expensive. Chapter 82 calculates when it pays.)

So a **cascade** is needed. Many items pass a cheap test, few pass an expensive one. Her plan for the 100 milliseconds:

| Step | Time | Items left |
|---|---|---|
| Read the request and the state of the person | 5 ms | – |
| Candidate generation, several sources at the same time | 20 ms | about 5,000 |
| Fetch features | 10 ms | 5,000 |
| Pre-ranking with a small model | 10 ms | 500 |
| Ranking with a large model on accelerators | 30 ms | 500 |
| Rules, variety, final order | 10 ms | 10 |
| Reserve for network and bad luck | 15 ms | |

An item that is lost in an early step cannot come back. Suppose that retrieval keeps 90 percent of the items that the large model would have put into its best ten, and pre-ranking keeps 95 percent of those. Then $0.90\cdot0.95=0.855$ remain, about 85 percent. This is the **recall** of the cascade. Each step is measured against the step after it: for a few thousand requests, the large model scores many more items than usual, and we count how many of its favourites the small steps would have thrown away.

There is a catch in this measure. It asks whether the early steps agree with the last one. If the last model never learned that a certain kind of post is good, because it was never shown, all steps agree and are wrong together. So a small share of places goes to random candidates, and these places are measured separately.

### Waiting for the slowest

There are eight sources: similar posts, posts by friends, new posts, popular ones in the city and so on. They work at the same time, and the step ends when the last one answers. If each source is late with a probability of 2 percent, independently, then at least one is late with probability $1-0.98^8=0.15$. A rare problem of one part is a common problem of the whole.

Chapter 69 has the methods: send a second request after a short time (**hedging**), or do not wait. Mina chooses not to wait and calculates what it costs. After 20 milliseconds she continues with what is there. If each source contributes about 3 percent of the final ten that no other source has found, then the loss is $8\cdot0.02\cdot0.03=0.5$ percent of the good items on average. That is a cheap price for a fixed time. “The quantitative core of the ten designs” shows the numbers for hedging. For the source with posts by friends she would still hedge, because its absence is noticed.

### The best things disappear first

**Paul:** “You have not said a word about ‘dynamic’.”

This is the part that distinguishes this question from Chapter 78. Products sell out, posts are deleted, an advertiser's budget ends. Suppose that the index is rebuilt every hour. In a catalogue where about 1 percent of the products sell out per hour, old data sound harmless.

They are not. What sells out? What many people want. And what stands at the top of the results? The same. Take a lamp with 50 pieces in stock that sells 100 times per hour. It is gone after half an hour. Its neighbour with 50 pieces and one sale per day lasts for seven weeks. The first one is at the top of a thousand pages, the second on none.

```python
import numpy as np
from scipy.stats import binom

# Old stock data: popular things sell out first.
dy_rng = np.random.default_rng(1011)
items = 200_000
popular = 1 / (1 + dy_rng.permutation(items)) ** 0.8
rate = 0.01 * popular / popular.mean()
fit = np.log(popular)

def test(age_minutes, requests=1_500, take=10):
    """Share sold out since the last update: whole catalogue and best ten."""
    gone = dy_rng.random(items) < 1 - np.exp(-rate * age_minutes / 60)
    bad = []
    for _ in range(requests):
        seen = dy_rng.choice(items, 2_000, replace=False)
        score = fit[seen] + dy_rng.normal(0, 1.0, len(seen))
        best = seen[np.argsort(-score)[:take]]
        bad.append(gone[best].mean())
    return gone.mean(), np.mean(bad)

for age in (1, 10, 60, 240):
    whole, top = test(age)
    print(f"data {age:3d} min old: sold out {whole:.2%} of the catalogue, "
          f"{top:.2%} of the shown places")

# How many must be fetched, so that ten remain with probability 99 percent?
for alive in (0.98, 0.8, 0.3, 0.01):
    need = 10
    while binom.sf(9, need, alive) < 0.99:
        need += 1
    print(f"share that survives the filter {alive:.2f}: mean {10 / alive:.0f}, "
          f"for 99 percent {need}")
```

| Age of the stock data | Sold out in the whole catalogue | Sold out among the shown places |
|---|---|---|
| 1 minute | 0.01% | 0.7% |
| 10 minutes | 0.15% | 5.6% |
| 60 minutes | 0.8% | 22% |
| 240 minutes | 3.0% | 50% |

The assumption is strong: every product has the same stock, however popular. Real shops store more of what sells well. But the direction stays. *The error of old data must be measured at the places that people see*, not in the catalogue. The same is true for ads whose budget is used up, since these are the ones that win most often.

So there are two roads for changes. The slow road leads into the index. A new post gets its vector and is put into a small additional index that is searched together with the large one. From time to time both are merged. A deleted post gets a mark, a **tombstone**, and disappears at the next merge (Chapter 82). The fast road leads to a small table in memory, “may this be shown now?”, which every change of stock or budget reaches within seconds. After retrieval, all candidates are checked against it, and the final ten are checked a second time.

If candidates are removed after the search, more must be fetched. How many? If a share $f$ survives and ten are needed, $10/f$ is only the average, and in half of the cases it is too few. The second part of the program calculates how many are enough with 99 percent probability:

| Share that survives | Average need | Enough in 99 of 100 cases |
|---|---|---|
| 0.98 | 10 | 12 |
| 0.80 | 12.5 | 18 |
| 0.30 | 33 | 58 |
| 0.01 | 1,000 | 1,874 |

In the last row the method becomes wasteful. If only one of a hundred items is allowed for this person, for example because of the language, then the search itself must know the condition: a separate index per language, or a search that goes around forbidden items on its way (Chapter 82). The table also assumes that the removed items are spread at random. After the last section we know that the best ones are missing more often, so the share $f$ must be measured among the *top* candidates.

### The new post

The opposite of the vanished item is the one that has just been born. A post from two minutes ago has no likes. Its counters are zero, and a model that knows only old posts reads “nobody likes this”. So the model gets the age as an input. A source of its own brings new posts, and a fixed share of places is reserved for them. The first hundred displays decide much, so they are given to people for whom the content fits. [Streaming VQ](https://arxiv.org/abs/2501.08695), used at Douyin according to its authors, attaches each new item to its place in the index immediately, instead of waiting for the next construction.

### Machines, and what to give up first

The large model runs on accelerators. These work best on many items at once, so requests that arrive within a few milliseconds are calculated together. Retrieval has its own machines, and the features lie close to the ranker. Each step can grow alone.

What if twice as many people come as planned? The order of giving up is decided in advance and practised regularly: first leave out the slowest sources, then rank 200 items instead of 500, then use the scores of the small model, and at the very end show a stored list of popular posts. A reserve plan that was never tried is only a hope.

**Paul's last question.** *Can one large model replace the cascade?* “This is being tried. [OneRec](https://arxiv.org/abs/2502.18965) describes a generative model that finds and ranks in one step and generates a whole session of videos. I would ask three things: how it learns a post that is one minute old, how it obeys a ban within seconds, and what a request costs. The fast road with its table remains in any case.”

## Design 9: ride dispatch and dynamic pricing

*“Design the machine learning of a ride-hailing service: the predicted arrival time, who drives whom, and the price.”*

### Three systems that feed each other

Chapter 84 builds each of these parts: the model for the arrival time (**ETA**, estimated time of arrival), the assignment, the price. Paul knows this. “I don't want three designs”, he says. “I want to know what happens between them.”

Mina draws a circle. A rider opens the app and sees a price and a time. If both are good, she orders. The assignment gives her a driver and uses the predicted times for this. The driver is now busy. So fewer cars are free, the times get longer, and the price rises. Some riders leave the app, some drivers come nearer. The circle begins again. *Every prediction changes what the next one sees.*

For the goal she proposes completed trips and short waiting, with the income of the drivers next to it. Guardrails: requests that find no car, cancellations, prices in emergencies, and differences between districts. And the price must be the one that the person saw before ordering.

### The parts, in short

*The time.* A map service calculates the route from the present speed on each street. A second model learns the remaining error, from the hour, the weather, the kind of trip. It is trained on real durations. If being late hurts more than being early, the loss says so.

*The assignment.* The simplest rule gives each request to the nearest free car at once. Better is to wait a few seconds, to collect requests and cars, and to look for the assignment with the smallest total time. This is the **assignment problem** (Chapter 125). A small example shows why:

| Minutes to the pickup | Car A | Car B |
|---|---|---|
| Rider 1, arrives first | 2 | 3 |
| Rider 2, two seconds later | 3 | 9 |

At once: rider 1 takes A, rider 2 waits 9 minutes for B, together 11. Collected: rider 1 takes B, rider 2 takes A, together 6.

The nearest driver is also not always the best because he can say no. Driver C is 4 minutes away and accepts with probability 0.6. Driver D is 5 minutes away and accepts with probability 0.95. A refusal costs half a minute, and the next car then needs about 8 minutes. The expected waiting time is

```math
\text{C: }0.6\cdot4+0.4\cdot8.5=5.8,\qquad\text{D: }0.95\cdot5+0.05\cdot8.5=5.2 .
```

So D is better although he is farther away. And a trip that ends at the airport leaves a driver at a good place, one that ends in a village does not. The value of the place afterwards can be added to the cost. DiDi published this idea as a [learned value function](https://arxiv.org/abs/2106.04493), and Lyft [learns it while the system runs](https://arxiv.org/abs/2310.13810) and tested it for weeks with whole markets switching between the versions.

*The price.* Suppose that in a district 150 people per ten minutes want to ride at the normal price, and 100 drivers are free. The price is multiplied by $m$. With $m$, the wishes fall to $150\thinspace m^{-a}$, and the drivers grow to $100\thinspace m^{b}$. The exponents are the **elasticities**: with $a=1$, a price that is 1 percent higher means about 1 percent fewer requests. The two sides are equal when

```math
150\thinspace m^{-a}=100\thinspace m^{b}
\quad\Longrightarrow\quad
m=\Big(\frac{150}{100}\Big)^{1/(a+b)} .
```

With $a=1$ and $b=0.5$ this is $1.5^{0.667}=1.31$. Before the drivers have reacted, $b$ is zero, and the same formula says 1.5. This is why the price should start with caution: *the drivers need twenty minutes, the riders one*. If one waits for them, a smaller multiplier is enough. Limits, small steps and a common price for neighbouring districts prevent that it jumps (Chapter 84 simulates this). The elasticities must come from randomly varied prices. In old data, prices were high when many people wanted to ride, and a naive calculation finds that high prices attract people.

### The predictions are correct and the promises are false

**Paul:** “We have tested our ETA model. Averaged over all pairs of cars and riders, the error is zero. But riders complain that the cars always come late. How can that be?”

This is the difficulty that arises only *between* the systems. Take one rider and two cars, both exactly 6 minutes away. The model errs by one minute, up or down with equal probability. So it says 5 or 7, and on average it is right. Now the assignment takes the car with the *smaller* prediction. In three of four cases at least one car shows 5. The smaller prediction is 5 on average three times and 7 once: $(5+5+5+7)/4=5.5$. The truth is 6. The rider is promised half a minute too little, although no single prediction is biased.

The more cars there are to choose from, the more the choice finds the luckiest *error*. This effect is called the **optimizer's curse**, or winner's curse. It appears wherever something is chosen because of a noisy estimate, also in auctions and in the choice of the best of many models.

What helps? One must not believe an uncertain prediction completely. Let the real times vary around the usual time $m_0$ with the variance $s^2$, and let the model add an error with the variance $e^2$. Then the best estimate after seeing the prediction $\hat t$ is

```math
m_0+\frac{s^2}{s^2+e^2}\thinspace(\hat t-m_0),
```

if both are normally distributed. A precise prediction is hardly changed. An imprecise one is pulled towards the usual time. (This is the shrinkage from Chapter 68.) With $s=2$ and $e=0.5$ the factor is $4/4.25=0.94$, with $e=2$ it is 0.5.

In the program, six of ten cars send a fresh position. The others send an old one, so their times are less certain. The assignment is solved exactly.

```python
import numpy as np
from scipy.optimize import linear_sum_assignment

# The assignment looks for small predicted times, and finds small errors.
dp_rng = np.random.default_rng(1012)
mean_time, spread = 8.0, 2.0

def round_of_matching(riders, drivers):
    true = dp_rng.normal(mean_time, spread, (riders, drivers)).clip(1)
    # Six of ten drivers send a fresh position, the others an old one.
    old = dp_rng.random(drivers) < 0.4
    noise = np.where(old, 2.0, 0.5)
    predicted = true + dp_rng.normal(size=true.shape) * noise
    # Pull uncertain predictions towards the usual time.
    trust = spread ** 2 / (spread ** 2 + noise ** 2)
    careful = mean_time + trust * (predicted - mean_time)
    out = []
    for cost in (predicted, careful):
        r, d = linear_sum_assignment(cost)
        out += [cost[r, d].mean(), true[r, d].mean(), old[d].mean()]
    return out

for drivers in (20, 40, 80):
    m = np.mean([round_of_matching(20, drivers) for _ in range(400)], axis=0)
    print(f"20 riders, {drivers} drivers. raw: promised {m[0]:.2f}, real {m[1]:.2f}, "
          f"old positions {m[2]:.0%} | careful: promised {m[3]:.2f}, "
          f"real {m[4]:.2f}, old {m[5]:.0%}")
```

| 20 riders and … cars | Raw: promised | Raw: real | Careful: promised | Careful: real | Cars with old position, raw | careful |
|---|---|---|---|---|---|---|
| 20 | 4.0 | 5.1 | 5.1 | 5.1 | 40% | 40% |
| 40 | 2.9 | 4.6 | 4.3 | 4.3 | 57% | 23% |
| 80 | 2.1 | 4.4 | 3.7 | 3.7 | 70% | 13% |

Three things are visible. With raw predictions the promise is too short, and it becomes *worse with more free cars*, a pattern that nobody would look for. The raw assignment loves cars with old positions: with 80 cars, 70 percent of the chosen ones, although they are only 40 percent of all. And the careful version not only promises honestly, it also has shorter real times, because it no longer runs after errors.

For the test this means: measure the error on the *chosen* pairs, separately by the number of cars, and not on all pairs. The rider can also be shown a different number than the one used for the choice.

We found no publication of a ride service that describes exactly this effect in its data. The mechanism is general and the calculation above proves it for our model. How large it is in a real city has to be measured.

### Test and failure

If half of the riders get shorter waits because their half has the better assignment, they take the cars away from the other half. The difference is then partly a transfer. So the *whole city* changes between the versions, every hour or two, decided by chance: a **switchback** (Chapter 96 with a full example). The first minutes of each block are left out, since the cars still stand where the old version has sent them.

What can fail? The positions of the cars are old, because the network is overloaded: use the careful formula with a larger $e$. The price model is not available: normal prices, never the last high one. An accident or an attack causes hundreds of requests: a price cap that a person can switch on, without a model. And look at every district separately. If drivers learn that a poorer district is rarely worth it and the value function learns it from them, the waiting time there grows by itself. Mina reports waiting time and unfulfilled requests by district as a guardrail.

New work tries to connect the circle in one model. [GenMatch (2026)](https://arxiv.org/abs/2608.19751) generates the assignment for a whole batch directly, because improving one step alone, as its authors write, does not necessarily improve the result.

## Design 10: search ranking for a lodging marketplace

*“Design the ranking for a website on which private hosts rent out homes. A guest enters a place, dates and the number of people.”*

### The long way to one booking

Follow one guest. On 3 March, Sofia looks for Lisbon in May. She opens five homes and saves two. On the 5th she looks again, with other dates. On the 11th she writes to a host. On the 14th she asks for a booking, and the host declines. On the 15th she books another home, which had already been on the first page on 3 March. In May she travels, and afterwards she writes a review.

**Mina:** “So success is not the click. It is a stay that really happened and was good. There are weeks between the first search and this success, and between them stand several people who can say no. What makes it different from a shop: each home exists once, for these dates only one guest can have it. The host may refuse. And there is often no text, only a place and dates. I assume that homes without free dates or enough beds are removed before the ranking.”

Airbnb describes the journey in just this way in the [Journey Ranker](https://arxiv.org/abs/2305.18431): guests compare for weeks, and a request may still be rejected or cancelled.

### A chain of probabilities

The value of a home for this search is the probability that the whole chain succeeds:

```math
P(\text{good stay})=P(\text{click})\cdot P(\text{request}\mid\text{click})\cdot P(\text{accepted}\mid\text{request})\cdot P(\text{stay}\mid\text{accepted}).
```

| | Click | Request | Accepted | Not cancelled | Product |
|---|---|---|---|---|---|
| Home X, wonderful photos | 0.20 | 0.10 | 0.50 | 0.90 | 0.0090 |
| Home Y | 0.12 | 0.10 | 0.95 | 0.97 | 0.0111 |

X gets more clicks and more requests. But its host refuses every second one. Y brings more good stays. A home with instant booking has the acceptance 1, which is worth a lot to people who travel soon.

One model has several outputs, one for each link of the chain. They share most of the network. The first links have many examples, the last ones few, so the rare ones profit from what the frequent ones have learned (Chapter 72).

At the third factor Mina stops. “This model learns from the decisions of hosts. If some hosts refuse guests of a certain origin, it learns exactly that, and then we would hide those homes from these guests and call it relevance. So this output sees the dates, the length of the stay, the number of people and the past behaviour of the host. It does not see who the guest is. And we test acceptance and visibility for groups of guests separately.” This is a point that many candidates miss.

### Which label?

Only a few searches end in a booking. If just the last search counts, almost all data are thrown away. A common proposal is: the home that Sofia booked on 15 March also gets the label 1 on 3 March, 5 March and 11 March, with less weight for older searches. The program tests this idea on invented guests. It has 20 features, 200 trips per training, and only one trip in five ends with a booking.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression

# A guest searches four times and books at most once, in the last search.
lg_rng = np.random.default_rng(1013)
# Twenty features. The last five concern the photos: they decide clicks, not bookings.
want = np.r_[lg_rng.normal(0, 0.5, 15), np.zeros(5)]
lure = np.r_[0.3 * want[:15], np.full(5, 0.6)]

def trips(count):
    """Features of 12 homes in each of 4 searches, clicks, saves, the booked home."""
    pool = lg_rng.normal(size=(count, 30, 20))
    shown = np.array([[lg_rng.permutation(30)[:12] for _ in range(4)]
                      for _ in range(count)])
    x = pool[np.arange(count)[:, None, None], shown]
    clicks = lg_rng.random((count, 4, 12)) < 1 / (1 + np.exp(-(x @ lure - 2)))
    # Guests save homes that they like, although some only for a dream.
    saves = lg_rng.random(clicks.shape) < 1 / (
        1 + np.exp(-(0.7 * x @ want + 0.2 * x @ lure - 3)))
    liking = x[:, 3] @ want + lg_rng.gumbel(size=(count, 12))
    booked = shown[np.arange(count), 3, liking.argmax(1)]
    # Eight of ten trips end without a booking.
    booked[lg_rng.random(count) < 0.8] = -1
    return x, shown, clicks, saves, booked

def quality(model, x, shown, booked):
    """Share of trips whose booked home stands among the best three."""
    rows = booked >= 0
    s = x[rows, 3] @ model.coef_[0]
    is_booked = shown[rows, 3] == booked[rows][:, None]
    place = (s > s[is_booked][:, None]).sum(1)
    return (place < 3).mean()

x_t, shown_t, _, _, booked_t = trips(20_000)
names = ("clicks", "booked in this search", "booked in this trip", "saved or booked")
scores = {name: [] for name in names}
positives = []
for _ in range(20):
    x, shown, clicks, saves, booked = trips(200)
    same = shown == booked[:, None, None]
    last = np.zeros_like(same)
    last[:, 3] = same[:, 3]
    # Earlier searches count less, because the wish may have changed since.
    weight = np.array([0.7 ** 3, 0.7 ** 2, 0.7, 1.0])[None, :, None]
    weight = np.broadcast_to(weight, same.shape)
    either = saves | same
    positives.append([clicks.sum(), last.sum(), same.sum(), either.sum()])
    one = np.ones(same.shape)
    # A booking counts ten times as much as a saved home.
    mixed = np.where(same, 10.0, 1.0)
    for name, y, w in zip(names, (clicks, last, same, either),
                          (one, one, weight, mixed)):
        m = LogisticRegression(max_iter=300)
        m.fit(x.reshape(-1, 20), y.ravel(), sample_weight=w.ravel())
        scores[name].append(quality(m, x_t, shown_t, booked_t))
count = np.mean(positives, axis=0)
for (name, s), c in zip(scores.items(), count):
    print(f"{name:22s} positive labels {c:6.0f}   booked home among the best three: "
          f"{np.mean(s):.3f} (spread {np.std(s):.3f})")
```

| Label | Positive examples | Booked home among the best three |
|---|---|---|
| Click | 1,820 | 0.46 |
| Booked in this search | 43 | 0.76 |
| Booked during this trip, older ones count less | 95 | 0.76 |
| Saved, or booked with ten times the weight | 1,071 | 0.81 |

Clicks are plenty and teach the wrong thing: photos. The second and third row are a surprise. Twice as many positive labels, and no gain at all. Why? *They are the same 43 homes.* Copying a success to earlier searches does not bring news about what guests like. The amount of evidence is the number of trips, not the number of rows. The labels of the whole trip are still right, since otherwise the later booked home would count as a failure in March. But they do not cure the lack of data.

What helps is another kind of information. Saving a home happens often and has to do with the later booking. It improves the result here, and the spread between repeated trainings falls from 0.024 to 0.007. In a real system such early signs must earn their place: a saved villa may be only a dream. The Journey Ranker uses such steps, positive and negative ones, and a newer paper from the same company reads the [whole sequence of the guest's actions](https://arxiv.org/abs/2606.19108) and discusses which events to take and how to assign the label.

From “trips, not rows” follows a rule for testing. All searches of one trip go to the same side when the data are divided, or else the model sees in training what it is asked in the test. And the division follows time.

### Place, taste, and a page that offers a choice

*Place.* Who searches “Lisbon” does not want the geometric centre. Look where people who searched for it have booked: of 200 bookings, 80 in one quarter, 60 in a second, 60 elsewhere. This distribution is the feature. For a small village with three bookings one mixes in the pattern of similar places. If the search is an address, distance counts instead. How large the area should be from which homes are taken at all is a problem of its own, which Airbnb has treated in [a paper on location retrieval](https://arxiv.org/abs/2408.13399).

*Taste.* Take the homes that guests clicked one after the other and learn a vector for each, as one learns vectors for words from their neighbours. Grbovic and Cheng (2018) did this with Airbnb's sessions. Homes that often occur in the same visits get similar vectors, also in style, which no table contains. If Sofia has opened three modern flats near the river, similar ones rise on the next page.

*Choice.* Four nearly equal flats in the first four places waste three. If Sofia did not like the first, she will not like the others. [Haldar et al. (2022)](https://arxiv.org/abs/2210.07774) show that the usual assumption, the probability of booking a home does not depend on its neighbours, is wrong, and they gained by reducing similar homes. On the map there is no first place at all, and the same group had to [think the ranking anew](https://arxiv.org/abs/2407.00091) for it.

*New homes* have no reviews and no bookings. The model compares them with similar homes nearby, and a small bonus gives them a chance, limited in time. A host who gets no guest in the first month leaves, so this bonus also serves the supply.

### Practice with matching and limited supply

Two guests search for the same weekend. Both see three suitable homes, and for both the ranking puts the same one first. Each page is optimal by itself. Together they produce one happy guest and one refusal.

So one must say what the system does with a home. Does it *recommend* it? Then nothing is used up, and any number of guests may see it. Does it *reserve* it for ten minutes, while someone pays? Then it is missing from the page of the next guest during this time. Or does it *assign* it finally? These are three different promises. The list of results only recommends. The first click on “book” reserves.

To compare two ranking rules, one can replay invented guests: one unit per home, the same order of arrival for both rules, and a note of what was free at each moment. Count finished bookings and also failed attempts, because a rule that sends everybody to the same home creates both. If hosts were promised fair visibility, count the displays per home and the bookings per home separately. The displays can be spread evenly while the bookings are not, for instance when some homes are rarely free.

### Check the price and availability of the actual offer

One day Sofia gets an offer that does not exist. She needs one place for two nights, the 12th and the 13th, and has 250 dollars. The search returns two homes.

| Offer | Free on | Per night | Fee | Total for two nights | Suitable? |
|---|---|---|---|---|---|
| A, short | 12 | 90 | 40 | $2\cdot90+40=220$ | no, the 13th is missing |
| A, complete | 12 and 13 | 120 | 30 | $2\cdot120+30=270$ | no, too expensive |
| B, complete | 12 and 13 | 108 | 20 | $2\cdot108+20=236$ | **yes** |

Home A shows “from 90 dollars”, and it is free on both nights. Both statements are true, but for *different* offers. Whoever stores one lowest price and one calendar per home mixes them and shows her a bargain that nobody can book. A lowest price is good for finding candidates. It does not prove that an offer fits.

So check the complete, present offers before the ranking. Use the same price for the filter and for the display, including all fees that must be paid. At the moment of booking check again, since somebody else may have been faster. And count how many candidates disappear because of old prices or dates. This number tells whether a bad page is the fault of the data or of the ranking.

```python
nights = {12, 13}
offers = [("A-short", {12}, 90, 40), ("A-full", {12, 13}, 120, 30),
          ("B-full", {12, 13}, 108, 20)]
eligible = {offer: rate * len(nights) + fee for offer, free, rate, fee in offers
            if nights <= free and rate * len(nights) + fee <= 250}
assert eligible == {"B-full": 236}
```

### Test

On old data one asks how high the booked home would have stood. Here again the old page has decided what could be booked. In the experiment guests are assigned, and the main number is bookings per guest that were not cancelled. Guardrails are reviews, refusals and the income of the hosts.

But both groups book from the same homes. If the new ranking leads its guests faster to the best homes, these are gone for the others. Suppose that the new version raises bookings by 2 for its half, but that 1 of these was taken from the other half. The comparison shows $+2-(-1)=3$, and the truth is 1. How strong this is depends on what is scarce: in August homes, in November guests. Airbnb researchers have [measured such errors for prices](https://arxiv.org/abs/2004.12489) by forming groups of similar homes and assigning whole groups. [Johari et al. (2020)](https://arxiv.org/abs/2002.05670) show when assigning guests is right and when assigning homes is. Chapter 96 works through both.

## The quantitative core of the ten designs

In each evening one or two numbers decided whether the plan can work. This section collects those that need more than a multiplication and explains them once more from the ground up. The program at the end calculates all of them.

**Design 1, the slowest of ten.** Mina kept the whole index on each machine. A colleague suggests to cut the 300 million searches into ten parts by a random rule. Then a request must ask all ten and wait for the last. (If one cut by first letters, a single part would be enough, but the part with “s” would be overloaded.) What does this mean for the p99 of 20 milliseconds? Let each part be late with probability $p$, independently. All ten are in time with probability $(1-p)^{10}$. This must be at least 0.99, so $p\le1-0.99^{1/10}=0.001$. *Each part must keep the limit in 999 of 1,000 cases*, not in 99 of 100. If all parts are slow together, for example because they share a machine, the calculation is different: then more copies help, and not stricter parts (Chapter 69).

**Design 2, how many machines?** 10 billion candidates per day are $10^{10}/86{,}400=116{,}000$ per second, and with a peak of three times the average 347,000. Suppose that one candidate takes 20 milliseconds on one core. By **Little's law**, the number of busy cores is the arrival rate times the duration: $347{,}000\cdot0.02=6{,}944$. Now one needs some more, because arrivals are irregular. How many more? The number of busy cores varies around $a=6{,}944$ like a Poisson number, with the standard deviation $\sqrt a=83$. A reserve of $\beta$ standard deviations gives $a+\beta\sqrt a$ cores. The exact formula of Erlang (Chapter 69) says that 7,091 are enough, so that at most 5 percent of the candidates must wait. This is $\beta=1.76$ and a load of 98 percent. Such a high load is possible only because *all* work stands in one queue in front of all cores. A hundred separate queues with 71 cores each would need much more reserve: for each, $a=69.4$, and 1.76 times $\sqrt{69.4}=8.3$ is already 15 cores of 69.

(Candidates of one person can be calculated together, which changes the durations. And for the question whether the *decisions* are good, no number of machines helps. That is the subject of the price of silence above.)

**Design 7, the logarithm in the cache.** Let the post at rank $r$ be read in proportion to $1/r$. All reads together are in proportion to $H_n=1+\frac12+\frac13+\dots+\frac1n$. This sum is nearly the area under the curve $1/x$, that is, $\ln n$, plus a constant of 0.577. A cache that always holds the $K$ most popular of $n$ posts answers the share

```math
\frac{H_K}{H_n}\approx\frac{\ln K+0.577}{\ln n+0.577}.
```

For a million of 100 million posts this is $(13.8+0.6)/(18.4+0.6)=0.76$. Each tenfold increase of the cache adds the same amount, $2.303/19=0.12$. So from 100,000 to ten million entries the share grows only from 0.64 to 0.88. With 300 million reads per second, the largest of the three still leaves 36 million per second for the store. This cache would always be up to date, which the one in Design 7 was not. That is why both calculations are needed: one for the size and one for the lifetime.

**Design 8, eight sources and one second attempt.** Each source usually needs 8 milliseconds, and with a probability of 2 percent it needs five times as long. The step waits for the slowest of eight. In 15 percent of the requests one of them has bad luck, so the p99 lies deep in the slow cases. The program finds 59 milliseconds, although the step may take only 20. Now ask a second copy as soon as a source has taken longer than it does in 95 percent of the cases. The faster answer counts. The p99 falls to 25 milliseconds, for about 5 percent more requests to the sources. This is still above 20, so Mina needs the fixed end after 20 milliseconds in addition. The program also multiplies three recalls, $0.90\cdot0.95\cdot0.98=0.838$.

**Design 10, how many guests for an experiment?** Of 100 guests two book. We want to find a rise of one percent, from 2.00 to 2.02 percent. The result of a single guest is 0 or 1 with the variance $p(1-p)=0.0196$. With $n$ guests per group, the difference of the two averages has the variance $2p(1-p)/n$. The true difference $d=0.0002$ must be 2.80 standard errors, 1.96 to be significant at 5 percent and 0.84 more to be found in 80 percent of the cases. Solve for $n$:

```math
n=\frac{2\cdot2.80^2\cdot p(1-p)}{d^2}=\frac{2\cdot7.85\cdot0.0196}{4\cdot10^{-8}}\approx7.7\text{ million guests per group}.
```

This is why one looks for more sensitive measurements: mixing two rankings on one page (interleaving, Chapter 79), or removing known differences between the guests in advance (Chapter 96).

**The other designs.** Designs 3 and 9 are about scarcity, and their central numbers are in the text: the value of the $n$-th application, and the error of the smallest prediction. Designs 4 and 6 are about things whose values cannot be added: a second thriller, a purchase that would have happened anyway. Design 5 has the shift of the page and the price that follows. For the auction, a small calculation comes later in “Advertising: prediction, auction, and budget are coupled”.

```python
# Laboratory: the quantitative core of Designs 1, 2, 7 and 8, using formulas derived in Chapters 68-70 and 73.
import math, numpy as np
qd_rng = np.random.default_rng(10001)
# Design 1: a 20 ms p99 for a request that queries 10 shards in parallel requires each shard's tail at 20 ms
# to satisfy 1 - (1 - p)^10 <= 0.01.
p_shard = 1 - 0.99 ** (1 / 10)
print(f"Design 1: per-shard P(latency > 20 ms) must be at most {p_shard:.5f}, i.e. 20 ms at the shard's {100 * (1 - p_shard):.3f}th percentile")
# Design 2: 10 billion candidate scorings a day, peak 3x average; a scorer takes 20 ms per candidate on one core.
avg = 10e9 / 86_400; peak = 3 * avg; S = 0.020
a = peak * S                                                 # offered load in busy cores (Little's law)
def erlang_c(c, a):
    """Probability of waiting in M/M/c with offered load a < c, computed in log space."""
    logs = [k * math.log(a) - math.lgamma(k + 1) for k in range(c)]
    lt = c * math.log(a) - math.lgamma(c + 1) + math.log(c / (c - a)); mx = max(logs + [lt])
    return math.exp(lt - mx) / (sum(math.exp(l - mx) for l in logs) + math.exp(lt - mx))
c = math.ceil(a)
while erlang_c(c, a) > 0.05: c += 1
print(f"Design 2: average {avg:,.0f}/s, peak {peak:,.0f}/s, offered load {a:,.0f} cores; Erlang C needs {c:,} cores for P(wait) <= 5% "
      f"(utilization {a / c:.3f}; square-root staffing a + beta sqrt(a) with beta = {(c - a) / math.sqrt(a):.2f})")
# Design 7: hit rate of a cache holding the K most popular of n items under Zipf(1) popularity.
def zipf_hit(K, n):
    return (math.log(K) + 0.5772) / (math.log(n) + 0.5772)        # H_K / H_n for Zipf exponent 1
n_items = 10 ** 8
for K in (10 ** 5, 10 ** 6, 10 ** 7):
    print(f"Design 7: cache of the top {K:,} of {n_items:,} items under Zipf(1): hit rate {zipf_hit(K, n_items):.3f}; "
          f"misses at 300M reads/s: {300e6 * (1 - zipf_hit(K, n_items)) / 1e6:.0f}M/s")
sample = qd_rng.zipf(1.0001, 2_000_000)                      # empirical check on a truncated Zipf sample
sample = sample[sample <= 10 ** 6]
print(f"  empirical check, n = 10^6 items, top 10^4 cached: hit rate {np.mean(sample <= 10 ** 4):.3f} vs formula {zipf_hit(10 ** 4, 10 ** 6):.3f}")
# Design 8: candidate generation fans out to 8 sources in parallel; each source is lognormal (median 8 ms) with 2% stalls at 5x.
def source(size):
    lat = qd_rng.lognormal(math.log(8), 0.25, size)
    return np.where(qd_rng.random(size) < 0.02, lat * 5, lat)
n_req, fan = 200_000, 8
plain = source((n_req, fan)).max(1)
p95 = np.quantile(source(1_000_000), 0.95)
first = source((n_req, fan)); second = source((n_req, fan)) + p95
hedged = np.where(first > p95, np.minimum(first, second), first).max(1)
extra = np.mean(first > p95)
print(f"Design 8: p99 of the slowest of 8 sources {np.quantile(plain, .99):.1f} ms; hedged after each source's p95 ({p95:.1f} ms): "
      f"{np.quantile(hedged, .99):.1f} ms at {extra:.1%} extra source calls")
print(f"Design 8: cascade recall 0.90 x 0.95 x 0.98 = {0.90 * 0.95 * 0.98:.3f} of the final ranker's top ten survive")
# Design 10: users needed to detect a 1% relative change in booking rate 2% with an A/B test.
p, d = 0.02, 0.0002; z = 2.8016
print(f"Design 10: A/B users per arm for 2.00% -> 2.02%: {2 * z ** 2 * p * (1 - p) / d ** 2:,.0f}")
```

| Question | Result of the program |
|---|---|
| 1: allowed share of late answers per part | 0.00100 |
| 2: busy cores, needed cores | 6,944 and 7,091 |
| 7: share of hits for $10^5$, $10^6$, $10^7$ of $10^8$ posts | 0.636, 0.758, 0.879 |
| 7: check with random reads and formula | 0.681 and 0.680 |
| 8: p99 without and with a second attempt | 58.6 ms and 25.0 ms |
| 10: guests per group | 7,691,983 |

## Implementation laboratory

This program has two parts. The first builds the tree of Design 1. Each node keeps the best ten searches below it. The function `_fill` goes to the leaves first and then joins the lists of the children on the way back. The function `suggest` walks down the typed letters and returns the finished list. For comparison, `brute_force` looks through all searches.

The second part is Design 2 without learning. We invent 100,000 people and *know* their uplift. Those who come anyway open often and gain little. Only a fifth of them may get a message. Whom do we choose?

```python
import heapq, time
import numpy as np

rng = np.random.default_rng(100)

# 1. Autocomplete trie with cached top-k completions at every node.
class Node:
    __slots__ = ("children", "top")
    def __init__(self):
        self.children, self.top = {}, []        # top: list of (-score, query)

class Autocomplete:
    def __init__(self, k=10):
        self.root, self.k = Node(), k
    def build(self, scores):
        for q, s in scores.items():                  # insert queries
            node = self.root
            for ch in q:
                node = node.children.setdefault(ch, Node())
            node.children.setdefault("$", Node()).top = [(-s, q)]
        self._fill(self.root)
    def _fill(self, node):                           # post-order merge of children's top lists
        merged = list(node.top)
        for ch, child in node.children.items():
            if ch != "$":
                self._fill(child)
            merged.extend(child.top)
        node.top = heapq.nsmallest(self.k, merged)
    def suggest(self, prefix):
        node = self.root
        for ch in prefix:
            node = node.children.get(ch)
            if node is None:
                return []
        return [q for _, q in node.top]

# A synthetic query log with Zipf-distributed popularity.
syllables = ["ca", "ro", "me", "li", "to", "sa", "ne", "ma", "ri", "po", "ta", "le"]
queries = {}
for i in range(20000):
    q = "".join(rng.choice(syllables, size=rng.integers(2, 5)))
    queries[q] = queries.get(q, 0.0) + 1.0 / (i + 1) ** 0.8
ac = Autocomplete(k=10); ac.build(queries)

def brute_force(prefix, k=10):
    return [q for _, q in heapq.nsmallest(k, ((-s, q) for q, s in queries.items() if q.startswith(prefix)))]

prefixes = ["ca", "rom", "s", "ma", "lit", "tale"]
for p in prefixes:
    assert ac.suggest(p) == brute_force(p), p
t0 = time.perf_counter(); [ac.suggest(p) for p in prefixes * 2000]; t_trie = (time.perf_counter() - t0) / 12000
t0 = time.perf_counter(); [brute_force(p) for p in prefixes[:2] * 5]; t_scan = (time.perf_counter() - t0) / 10
print(f"{len(queries)} distinct queries; trie lookup {t_trie*1e6:.1f} us, full scan {t_scan*1e3:.2f} ms")
print("suggestions for 'ro':", ac.suggest("ro")[:5])

# 2. Notifications: rank by predicted open probability versus by uplift.
# Each user has a baseline probability of an active day without a notification and an
# uplift from a notification. Users who are already active have high open rates but low uplift.
n = 100_000
baseline = rng.beta(2, 2, size=n)                       # probability of activity without a send
uplift = 0.25 * (1 - baseline) * rng.beta(2, 3, size=n)  # incremental probability from a send
p_open = np.clip(baseline + uplift, 0, 1) * 0.6          # open rate rises with baseline activity
budget = n // 5                                          # we may notify 20% of users

def incremental_actives(selected):
    return uplift[selected].sum()

by_open = np.argsort(-p_open)[:budget]
by_uplift = np.argsort(-uplift)[:budget]
random_sel = rng.choice(n, size=budget, replace=False)
for name, sel in [("random", random_sel), ("top predicted open", by_open), ("top uplift", by_uplift)]:
    print(f"{name:20s} opens {p_open[sel].sum():8.0f}   incremental active users {incremental_actives(sel):7.0f}")
```

The two methods always return the same ten searches, as the `assert` checks. With about 7,500 different searches, the tree needed roughly half a microsecond on our machine and the search through everything a few tenths of a millisecond, several hundred times as long. The times vary from run to run. What stays is this: for ten times as many searches, the second time becomes ten times longer and the first does not change.

| 20,000 messages to … | Opened | Additional active people |
|---|---|---|
| random people | 6,621 | 990 |
| the highest predicted opening | 10,008 | 401 |
| the highest uplift | 4,798 | 2,127 |

The choice by opening has twice as many opened messages as the choice by uplift, and a fifth of its effect. It is even worse than chance. Is this a law? No. We *built* the world so that active people gain little. In the program of Design 2, where the interest in the content raises both opening and uplift, the same choice was just as good as chance. In reality one must measure it. But nobody can say in advance that a high opening rate is a good sign.

## Worked product decisions and delayed outcomes

On the last evening Paul asks a question about all ten designs. “You always learn from what happened. But who tells you what *would* have happened?”

In all these products, the data are a result of the system's own decisions. A post that was not shown has no click. A purchase may come in a week. An application takes the place away from someone else. A blocked payment never proves whether it was honest. This part goes through four fields and shows the same difficulty in four forms. Take one shop as the example, with a search, advertising, sellers who share stock, and payments.

### Search: relevance, eligibility, and candidate coverage

**What may be found?** A search system has two different questions. Does the product fit the words? And may this person see and buy it now? A perfect product that is sold out does not help. A deleted document must not appear even in a stored answer from five minutes ago. So permission is checked when candidates are fetched and once more before the page goes out, for cached results too.

**Two ways to find.** The *lexical* way compares words, the *dense* way compares vectors of meaning. For the product code “XR-450” one needs the exact word. For “something against the draught at the door” one needs the meaning. The usual lexical score is **BM25**. A word $t$ of the query adds to document $d$

```math
\mathrm{IDF}(t)\thinspace\frac{f(t,d)\thinspace(k_1+1)}{f(t,d)+k_1\big(1-b+b\thinspace|d|/\overline{|d|}\big)} .
```

$\mathrm{IDF}(t)$ is large for rare words. $f(t,d)$ is how often the word stands in the document, $|d|$ the length of the document and $\overline{|d|}$ the average length. $k_1$ and $b$ are constants. Take $k_1=1.2$, $b=0.75$ and a document of average length, so the bracket is 1. One occurrence gives $1\cdot2.2/(1+1.2)=1$. Three give $6.6/4.2=1.57$, and ten give $22/11.2=1.96$. More can never bring more than 2.2. The tenth “lamp” in a text says little that the first did not say. If the document is twice as long, the bracket is $0.25+0.75\cdot2=1.75$, and three occurrences bring only $6.6/(3+2.1)=1.29$. In a long text a word occurs more easily by chance.

**Joining two lists.** The lexical scores lie around 20, the dense ones around 0.8. Adding them would mean that only the first list counts. A robust beginning uses only the *places*. **Reciprocal-rank fusion** gives a document $\sum_j1/(c+r_j)$, where $r_j$ is its place in list $j$ and $c$ a constant, often 60. A document at places 1 and 10 gets $1/61+1/70=0.0307$. One at places 3 and 3 gets $2/63=0.0317$ and wins: both lists like it. Later a trained model can join the lists better, if there are labels. If the vectors are **normalized**, that is, brought to length 1, then the inner product and the cosine give the same order. Whoever changes the normalization must build the index anew.

Corrections of the spelling are a third way and not a replacement. “Did you mean” may destroy a product code or a name. So the original query always stays in the race.

**Two kinds of “found”.** An approximate search over vectors misses some true neighbours. Compared with an exact search over the *same* vectors, this is the recall of the index. A different question is how many of the really suitable products are among the candidates. A new model can improve the second and make the first worse, because its vectors are harder to search. Measure both.

And no later model can bring back what was lost here. So measure by kinds of queries: frequent and rare ones, other languages, codes, new products. Look at searches without a result, at violated permissions (which must be zero) and at the time. An average hides that one kind is broken.

#### Clicks are measurements made by a policy

A click needs several things: the place was looked at, the title was attractive, and nothing better stood above. So it says something about the product *and* about the page. The other way round, no click can be a success, when the answer already stood in the preview. That is why clicks are joined with what follows: a purchase that is not returned, a second search, or the judgment of people.

What does a log say about a *new* rule? In Design 4 we kept the cases in which both rules agree, and divided by the probability of the old one. In general, with $n$ logged situations $x_k$, actions $a_k$ and rewards $r_k$, the old rule $\mu$ and the new rule $\pi$,

```math
\hat V(\pi)=\frac1n\sum_{k=1}^n\frac{\pi(a_k\mid x_k)}{\mu(a_k\mid x_k)}\thinspace r_k .
```

Three conditions are needed. The reward must depend on the shown action only, and not on what other people got. The probability $\mu$ must be known, and nothing that is not logged may influence both the choice and the reward. And the old rule must have had *some* chance to do everything the new one wants. If it always showed the same page for a situation, no formula helps: nobody has seen the alternative.

If $\mu$ is small, the weights become large. An action with probability 0.01 counts a hundred times, and a single purchase decides the whole result. One can cut the weights, for example at 20. Then the result varies less, but it is systematically too small, when rewards are positive. One can divide by the sum of the weights instead of $n$, which keeps the result between the smallest and largest reward but has a small error for small samples. Or one adds a model of the reward and corrects only its errors with weights (**doubly robust**). This is right if either the model or the probabilities are right. The word “robust” does not mean that it can replace missing cases.

For whole pages it is worse. If ten places are filled independently and each time the two rules agree with probability one half, the complete page agrees in one of $2^{10}=1{,}024$ cases. The probability of the *first* place alone is not enough if the reward depends on the complete page.

### Advertising: prediction, auction, and budget are coupled

First ask what the advertiser pays for. If she pays per click, one display is worth the probability of a click times the price per click. If she pays per purchase, it is the probability of a purchase times the price per purchase. These are different predictions with different delays.

In the auction, predictions become money. That is why the *order* of the predictions is not enough. A model may sort perfectly and still say 2 percent where 4 is right. Then the ad wins too rarely or pays a wrong price. Calibration must be tested where decisions are made, among the winners and near the threshold.

For one place, ad $i$ has the quality $q_i>0$, the predicted probability of a click, and the bid $b_i$. We rank by $s_i=q_ib_i$. The winner pays the smallest bid with which she would still have won:

```math
p_i=\frac{\max(r,s_{(2)})}{q_i} .
```

$s_{(2)}$ is the second-best score and $r$ the lowest score that is accepted. An example: A has quality 0.04 and bids 3 euros, B has 0.03 and also bids 3, and $r=0.02$. The scores are 0.12 and 0.09. A wins and pays $0.09/0.04=2.25$ euros per click. On average this is $0.04\cdot2.25=0.09$ euros per display, exactly the score of B. The better ad pays less than its bid *because* it is better. With several places or advertisers who react to each other, such simple prices no longer make honest bidding the best strategy in general (Chapter 80).

For later questions one must be able to repeat the decision. So the log contains not only the winner but also the scores of the others (or a short form of them), the reserve, and the versions of model and rules, for as long as the privacy rules permit. If the answer of the server is lost and the app asks again, it gets the *same* decision. A second auction for the same place could charge twice.

#### Pacing and the cost of delayed settlement

An advertiser gives 100 euros per day. If they are spent by nine in the morning, she misses the evening. A **pacer** therefore raises or lowers her bids by a factor, so that the spending follows a plan. The plan is based on when valuable visitors come, and not on equal hours.

Now the difficulty. The click comes some time after the display, and the bill even later. Suppose that at noon the bills say 40 euros. In addition, displays are under way that will probably cost another 45. A pacer that knows only the 40 believes that 60 are left. In truth it is 15. It bids high, and two hours later it brakes hard, because all bills arrive at once. Then it is too low, and so it swings. The cure is to count *pending* obligations too.

If the budget may never be exceeded, there is a rule that must hold at every moment:

```math
\text{settled}+\text{reserved}\le B .
```

Before an ad is shown, the largest possible price is reserved under a fixed name. Later the reservation is replaced by the real price, or it expires. Checking and reserving must happen in *one* indivisible step. Otherwise two servers see the same 50 euros at the same time, and each reserves 40. With prices per click, one often reserves only an expected amount and accepts a small overrun. This is allowed, but it is a different promise, and somebody must have decided who pays the difference. A number called “remaining budget” in a cache is not an account book.

![Allocation, reservation, feedback, and settlement are separate events; the feedback loop learns only from exposed actions.](../../ml-interview-book/diagrams/integrated-product-feedback.svg)

Purchases that come late mislead the model too. Suppose that 10 of 100 clicks finally lead to a purchase, and half of the purchases happen on the first day. Whoever counts yesterday's clicks finds 5 percent. A missing purchase is not a “no” but a “not yet”. The simplest repair: if one knows that a share $F=0.5$ of the purchases has arrived by now, then the final rate is about $0.05/0.5=0.10$, or 10 percent. Chapter 72 shows how a model learns the delay. The comparison of two models suffers in the same way: on fresh data, the one that predicts *less* looks better. A [study from December 2026](https://arxiv.org/abs/2612.13650) shows this on public data. There, the test on early data rejected the finally better model in every one of eight periods.

Three probabilities should be kept apart: a click after a display, a purchase after a click, and a purchase after a display. The third is the product of the first two only if “purchase” means the same in both and the second was estimated for the same population. And who gets the credit for a purchase after three ads is a rule (**attribution**). If the rule changes, all numbers change, although no customer behaves differently.

### Marketplaces: the decision changes the environment

If a customer gets the last lamp, the next one does not. If a driver goes to the north, he is missing in the south. The decision for one person changes the possibilities of the next, and a ranking for each person alone does not see it. For a group of orders at one moment one can solve an assignment problem (Chapter 125). If more orders come later, each thing gets a price for its scarcity, or a prediction of its future value, as in Designs 3 and 9.

**A forecast is not a decision.** A model says: the delivery takes three days on average. What do we promise? If the promise is three days, about half of the parcels come too late. If it should hold in nine of ten cases, we promise the 90 percent quantile, for example five days, and lose some buyers by this. The model gives the distribution, and the costs decide.

**Zero sales can mean many things.** If a product was sold out from noon on, its sales are only a lower limit of the demand. A model that takes them literally orders less, the shelf is empty even earlier, and the next forecast is lower still (Chapter 84 simulates this spiral).

**Experiments leak.** If both groups buy from the same stock, one takes from the other. Larger units help: regions, groups of similar products, or the whole market in changing time blocks. The price is a smaller number of units, effects that last into the next block, and differences between regions or hours. So say in advance how long the pause after a change is, and calculate the uncertainty with the number of *blocks* and not of customers. And do not look only at the sum. A market can grow while small sellers lose.

### Fraud and abuse: decisions, scarce review, and selective labels

A payment can be allowed, blocked, held for a while, confirmed by an additional code, or shown to a person. These actions have different costs, and only some of them ever tell us the truth.

Let $p$ be the calibrated probability of fraud. An allowed fraud costs $C_{FN}$, a blocked honest payment $C_{FP}$. Allowing has the expected loss $pC_{FN}$, blocking $(1-p)C_{FP}$. Block if the second is smaller:

```math
(1-p)\thinspace C_{FP}< pC_{FN}
\quad\Longleftrightarrow\quad
p>\frac{C_{FP}}{C_{FP}+C_{FN}} .
```

With 5 euros for an angry customer and 100 for a fraud, the limit is $5/105=4.8$ percent. It lies far below one half, because one error is so much dearer. The limit holds only if the probabilities are right for the payments of today, and if the costs are the same for all. For a payment of 2,000 euros the limit is lower. The rate of correct decisions, the **accuracy**, says almost nothing here: if one payment in a thousand is fraud, “always allow” is right in 99.9 percent.

**A person looks at it.** Suppose first that a review costs $c$ and always finds the truth. It is worth it if $c$ is smaller than both losses: $c< \min\big(pC_{FN},(1-p)C_{FP}\big)$. With $c=1$, this is the region between 1 and 80 percent. At 0.1 percent the payment goes through, at 99 percent it is blocked. People's time is limited. If only $M$ cases per hour fit, take those in which the review *saves* the most, that is, the smaller of the two losses minus $c$. These are not the cases with the highest risk. At 99 percent we know the answer already. Real reviewers make errors and need different times, so one divides the saving that is really expected by the minutes. And the queue needs an end: what happens to a payment that nobody has looked at after ten minutes? “It goes through by itself” would be an invitation.

**The truth that never comes.** If a payment was blocked, we never learn whether it was honest. If it was allowed, a complaint may come after weeks. Look at two rules for 1,000 payments with 20 frauds:

| | Rule A | Rule B |
|---|---|---|
| Blocked frauds | 5 | 12 |
| Blocked honest payments | 5 | 48 |
| Complaints that arrive later | 15 | 8 |
| Loss with 100 per fraud and 5 per honest payment | $1{,}500+25=1{,}525$ | $800+240=1{,}040$ |
| Loss with 100 per fraud and 20 per honest payment | $1{,}500+100=1{,}600$ | $800+960=1{,}760$ |

The number of complaints fell by half. Is B better? That depends on the row “blocked honest payments”, which *nobody sees* in the data. So a few payments that would be blocked are let through by chance, small ones and with a limit on the loss, or they are examined thoroughly. Only then can this row be estimated. A model that was trained on allowed payments knows only allowed payments. Complaints, judgments of reviewers, successful objections of customers and hints from rules are four different labels and stay in four different columns.

**The opponent learns too.** He changes the amount, the device, the time. Features that are hard to forge help, and connections between accounts. But connections have traps. A shared device can be a gang or a family. And a connection that was found in June must not be used to judge a payment in May. In an emergency, a rule by hand reacts faster than a model. It gets an owner, a date of expiry and a test on old data. And whoever retrains quickly during an attack should look at the data first: perhaps the attacker has written them. Chapter 81 contains the complete design.

### Implementation laboratory

Three small checks follow: the price of the auction, an account book for reservations, and the choice of three actions. The account book works for one process. In a real system, each check together with its writing must be indivisible and must survive a crash.

```python
from math import isclose

def one_slot_auction(ads, reserve_score=0):
    eligible = sorted(((q*b, key, q, b) for key, q, b in ads
                       if q > 0 and b >= 0 and q*b >= reserve_score), reverse=True)
    if not eligible:
        return None
    score, key, quality, bid = eligible[0]
    next_score = eligible[1][0] if len(eligible) > 1 else 0
    price = max(reserve_score, next_score) / quality
    assert price <= bid + 1e-12
    return key, price

key, price = one_slot_auction([('a', .04, 3), ('b', .03, 3)], .02)
assert key == 'a' and isclose(price, 2.25)

class ReservationLedger:
    # Integer minor units avoid binary floating-point money arithmetic.
    def __init__(self, budget):
        self.budget, self.settled, self.reserved = budget, 0, 0
        self.records = {}
    def reserve(self, key, cap):
        if cap < 0:
            raise ValueError('negative reservation')
        if key in self.records:
            if self.records[key]['cap'] != cap:
                raise ValueError('idempotency payload changed')
            return self.records[key]['accepted']
        accepted = self.settled + self.reserved + cap <= self.budget
        self.records[key] = dict(cap=cap, accepted=accepted, final=None)
        if accepted:
            self.reserved += cap
        return accepted
    def settle(self, key, amount):
        rec = self.records[key]
        if not rec['accepted'] or not 0 <= amount <= rec['cap']:
            raise ValueError('invalid settlement')
        if rec['final'] is not None:
            if rec['final'] != amount:
                raise ValueError('settlement changed')
            return
        self.reserved -= rec['cap']
        self.settled += amount
        rec['final'] = amount
        assert self.settled + self.reserved <= self.budget

ledger = ReservationLedger(100)
assert ledger.reserve('x', 70) and ledger.reserve('x', 70)
assert not ledger.reserve('y', 40)
ledger.settle('x', 50)
ledger.settle('x', 50)
assert ledger.settled == 50 and ledger.reserved == 0
assert ledger.reserve('z', 40)
try:
    ledger.reserve('x', 71)
except ValueError:
    pass
else:
    raise AssertionError('changed payload accepted')

def risk_action(p, false_negative=100, false_positive=5, review_cost=1):
    losses = {'allow': p*false_negative,
              'block': (1-p)*false_positive, 'review': review_cost}
    return min(losses, key=losses.get)
assert risk_action(.001) == 'allow'
assert risk_action(.2) == 'review'
assert risk_action(.99) == 'block'
print('Quality-adjusted auction, reservation retries, and three-action risk: pass')
```

Look at the ledger. The order `reserve('x', 70)` comes twice, as it does after a lost answer, and is counted once. The same name with another amount is refused, since this is an error and not a repetition. `y` gets no money, because $70+40>100$. When `x` finally costs only 50, there are 50 free again, and `z` can reserve 40.

### Exercises with solutions

**Exercise 100.R1 (score scales).** A lexical search gives scores near 20 and a dense one near 0.8. Why should one not add them? *Solution.* They have no common unit. The first depends on the words and the collection, the second on the vectors. The sum would nearly always follow the first. Begin with a method that uses only places, or learn the mixture from labels, and test it for each kind of query. One fixed factor is seldom right for all of them.

**Exercise 100.R2 (auction price).** An ad with quality 0.02 bids 8 euros. The next score is 0.12, the reserve score 0.10. What does it pay per click and on average per display? *Solution.* Its score is 0.16, so it wins. It pays $0.12/0.02=6$ euros per click, and $0.02\cdot6=0.12$ euros per display. Careful: the reserve here is a *score*. A lowest price in euros per click would be another rule.

**Exercise 100.R3 (concurrency).** Two servers see 50 free euros and each reserves 40. Which rule is broken, and what prevents it? *Solution.* 80 are reserved, so settled plus reserved exceeds the budget. Check and add in one indivisible step, or let one owner per budget do it, with a log that survives a crash. A name for each order protects against repetition of the *same* order, not against two different orders.

**Exercise 100.R4 (risk threshold).** A fraud costs 200, a wrongly blocked payment 2. Where is the limit? *Solution.* $2/202=0.0099$, about one percent. It is so low because of the costs, not because fraud is rare or frequent. It is only useful if “one percent” from the model really means one percent.

**Exercise 100.R5 (review priority).** Two payments have expected losses of 20 and 4 without a review. A perfect review costs 2, and only one fits. *Solution.* The first: it saves $20-2=18$ instead of $4-2=2$. If the first took ten times as long, one could review ten payments of the second kind in this time, and those would save 20.

**Exercise 100.R6 (unsupported policy).** The old rule never showed product $b$ in a certain situation. Can weighting tell us what happens if we always show it? *Solution.* No. Its probability was zero, so there is no such case and nothing to weight. A model can guess from similar products, but this is an assumption and must be called one. Better: show $b$ to a few people by chance, or do not use the new rule in this situation.

**Exercise 100.R7 (market interference).** The test group and the control group buy from the same small stock. Why does the difference mislead? *Solution.* What one group buys is missing for the other. The control group is therefore worse off than it would be without the test, and the difference is larger than the gain after a complete change. Assign regions or product groups, or change the whole market by time blocks, and look at the effects that last into the next block.

**Exercise 100.R8 (selective labels).** After a new rule there are fewer complaints about fraud. Is the model better? *Solution.* Not necessarily. If more is blocked, fewer frauds can happen. This would also be true for a rule that blocks at random. One needs the loss per *attempted* payment, the honest payments that were blocked, and a small random sample of the blocked ones.

## What the ten designs have in common

After ten evenings, Mina has a list of questions which she asks herself in every interview, before Paul can. The table shows her answers, and how different they are from product to product.

| Design | Something new, without data | How the system confirms itself | Who would abuse it | When the truth comes |
|---|---|---|---|---|
| Autocomplete | fast tree, minimum number of people | shown texts are typed more often | robots that push a phrase | in seconds; success after the search |
| Notifications | average of similar people, few messages | only active people get messages | accounts that cause events | switch-offs after weeks |
| Jobs | text of the job, guaranteed displays | past choices of employers | fake jobs | days to months, often never |
| Rows | more variety, a few questions | shown films are watched | pictures that promise too much | viewing today, subscription next month |
| Mixed page | places for new ads | top places collect clicks | click fraud, irrelevant ads | trust after a year |
| Store | category relations | popular things get more popular | bought reviews and purchases | returns after weeks |
| Feature platform | past calculated from old events | wrong counters train new models | false events | when the log is joined |
| Billions | reserved places, age as input | unshown items look bad | mass uploads | depends on the product |
| Rides | values from neighbouring districts | poor districts lose drivers | drivers going offline together | minutes |
| Lodging | similar homes nearby, bonus for a while | booked homes are ranked higher | false homes and reviews | weeks to months |

The way to the launch is almost the same everywhere. First the new model works in the **shadow**: it calculates for real requests, and nobody sees the result. This finds errors, missing features and slow answers. Then one percent of the people get it, for a day or two, only to be sure that nothing breaks. Then comes the real experiment, whose size and duration were calculated before. After the launch, a small group stays with the old version, because the slow effects of Designs 2, 5 and 6 appear only after months. The way back takes one switch and was tried once.

And what does it cost? Mina calculates money only roughly, but she always does. If a design has 60 billion model calls per day, a tenth of a millionth of a euro per call is 6,000 euros per day. The interviewer hears that she knows who pays for the elegant solution.

## Research state, 2023–2026

Three developments are visible in what companies publish. All results in this section are statements of the authors. We repeated none of them.

*From steps to one model.* [GenPage](https://arxiv.org/abs/2606.31031) generates the complete start page of Netflix, [OneRec](https://arxiv.org/abs/2502.18965) a session of short videos, and [GenMatch](https://arxiv.org/abs/2608.19751) the assignment of cars. The common argument is that separate steps improve separate goals, and the sum of good steps is not always a good whole. The common difficulty is what steps did easily: new items, hard rules, changes within seconds. [PageLLM](https://arxiv.org/abs/2506.09084) trains a language model for whole pages from clicks and reports that a reward for the whole page and one for single places are both needed.

*Looking at the neighbours.* The group for search at Airbnb has published a chain of papers in which the independent score per home is given up step by step: [comparison shopping](https://arxiv.org/abs/2512.04009), where the model sees the homes that a guest compares, and [comparisons of pairs that depend on the other homes](https://arxiv.org/abs/2505.09795). The latter also states, as a theorem, that no method can at the same time handle very many items, be most accurate, and always give an order without contradictions. For the first step, finding candidates, they describe an [index of vectors with changing availability](https://arxiv.org/abs/2601.06873).

*Markets and slow truth.* For recommendations in which both sides must agree, new methods spread the opportunities and look at the fairness of this: [equal chances through a product of utilities](https://arxiv.org/abs/2601.13609), and [lists that are best for each person, given the lists of all others](https://arxiv.org/abs/2608.01731). In both, the evidence comes from synthetic data and from data sets, not from a live market, as far as the abstracts say. For very large allocations with limits, [linear programs with millions of users](https://arxiv.org/abs/2606.07777) are now solved on several GPUs. And for late results, there are papers on how one is misled when *testing* and not only when training: the [study on conversions](https://arxiv.org/abs/2612.13650) named above, and a [protocol for messages](https://arxiv.org/abs/2608.11560) whose real goal is visible only after weeks.

What remains open is, in our view, the same in all three: how to test a whole page, a whole market or a whole year *before* one has built it.

## Ten opening statements

The first minute decides how the interviewer listens to the rest. Here is a good first minute for each design, in about the length in which one would say it.

**Autocomplete.** “I want people to reach a good result with less typing. The server has about 15 milliseconds, so I look up lists that were built in advance and sort only 50 of them with a small model. I see the hard part in what we suggest: every text is a statement of ours. So I will spend most of the time on privacy, manipulation and names of people.”

**Notifications.** “I would not predict taps. I want the additional activity that a message causes, minus the risk that the person switches us off, and I price this risk by the value of the channel. For this I need a small share of randomly sent messages, forever. Then I design the threshold per person and the limits outside the model.”

**Job matching.** “A match needs two yeses, and one job can be filled once. So I optimize applications that get a positive answer, and I lower the score of a job as its queue grows. Fair treatment is a legal duty here, so I measure it from the first day.”

**Page of rows.** “The page succeeds if she finds *one* thing. We do not know her mood, so a second thriller is worth less than a first comedy. I build rows, sort inside them, and place them one after the other, each in view of what is above it.”

**Mixed results page.** “I need a common scale for revenue and usefulness. I let the company say how much usefulness it is ready to give, and derive the exchange rate from this. The cost of an ad is the shift of the whole page, and this also gives its lowest price.”

**Store recommendations.** “Four places with four intentions, one platform. The first distinction is instead of or in addition. And I would judge everything by all purchases per visitor in an experiment, since most of the clicked things would have been bought anyway.”

**Feature platform.** “300,000 pages with 1,000 candidates are 300 million reads per second. This works only with caches, and caches are old. So I sort the features by how old they may be, and design one path per class. Every value comes with its age.”

**Billions of candidates.** “A cascade within 100 milliseconds. What is special is the word ‘dynamic’: what sells out first is what stands at the top. So I separate a slow road for the index and a fast road for permission, and measure errors at the places that people see.”

**Rides.** “Time, assignment and price form a circle. I would sketch each part in two minutes and then talk about the coupling, for example that the assignment prefers cars whose time was underestimated. I test with whole cities that change the version in time blocks.”

**Lodging.** “Success is a stay that took place and was good, weeks after the first search. I multiply the probabilities of the whole chain, including the host's yes. The evidence is counted in trips and not in clicks, and the experiment must respect that each home exists once.”

## Interview questions with model answers

The questions marked as reported come from a page that collects them from candidates. The wording and the answers are ours.

**“How would you make autocomplete suggestions fresh during a breaking news event?”** I keep a second, small index with a memory of about an hour, fed by a stream of counts. In our example a search that jumps from 2 to 300 per hour passes a steady one with 36 after 7 minutes. I compare rates per hour and not raw counts, because the two indexes have different memories. A burst needs a minimum number of different, trustworthy people, otherwise chance and robots create news. And new texts pass the safety filter before anybody sees them. The large index is not touched.

**“Why is predicted click-through the wrong objective for notifications?”** Because it finds people who come anyway. I want the difference between sending and not sending. This can only be learned from random sends. From the difference I subtract the tiredness and the risk of a switch-off, and that risk has a high price: the whole future value of the channel.

**“What makes job recommendation different from product recommendation?”** Both sides must agree. A job can be filled once, so the hundredth recommendation of the same job is nearly worthless. The truth comes after weeks and only for those who applied. And equal treatment is demanded by law. So my score contains both probabilities and a discount for full jobs, and I test the exposure per group.

**“How do you decide whether to show an ad in a search slot?”** I calculate the page with and without it. With it I win bid times click probability times attention, and the ad's own usefulness. I lose because all following products move down and the last one disappears. The exchange rate between money and use follows from the loss of use that the company accepts. Below a minimum relevance no bid helps. The advertiser pays the smallest bid with which the ad would still stand there.

**“How do you keep features consistent between training and serving in a real-time platform?”** One definition per feature, from which both calculations are produced. The values used at the decision are written to the log, and the training reads them from there. For new features I calculate the past with the state of each moment. And I compare logged and recalculated values for a daily sample.

**“Why batch requests before matching drivers to riders?”** Whoever decides at once gives the only near car to someone who could also have had another. If I wait two seconds, I can solve the assignment for all together. In the example the sum falls from 11 to 6 minutes. The waiting itself costs time, so the window is short, and shorter still when many cars are free.

**“Personalize the start page of a large shop. When do you repeat a product, and when not?”** *(Reported: Amazon, product manager, PracHub, 2026, in our wording.)* It depends on whether the need comes back. For each category I look at how much time passes between two purchases of the same person. For a refrigerator nearly nobody buys again within a year, so after the purchase the category disappears, and accessories take its place. Coffee returns after about 30 days, so it appears shortly before. If somebody bought and returned it, the need is still open. And I count the success by all purchases per visitor, because she would have found her coffee by search too.

**“How would you test and choose personalized notifications for a news app? The rate of openings rises, but more people switch them off.”** *(Reported: Google, product manager, PracHub, 2024, in our wording.)* I do not launch on the opening rate. I calculate: additional reading days per person, minus the additional switch-offs times the value of the channel. If this is negative, I look for the group in which it goes wrong, often people who already get many. An unconfirmed report is not sent, whatever its score, since one cannot call a message back. For a really important event the editors may override the personal order, with a limit on how often.

**“Airport demand is higher than supply. Which drivers get a message, and how many?”** *(Reported: Uber, data scientist, PracHub, 2025, in our wording.)* The circle around the airport is a bad rule. A driver five kilometres away may need 30 minutes, and if everybody gets the message, too many come, and they wait without income. I start from the gap at the time of *arrival*: missing cars in 20 minutes, minus those that come anyway. If each asked driver comes with probability 0.25 and 15 are missing, I ask about 60, in small groups, and stop when enough are on the way. I choose those with the highest additional probability of coming, not those who drive there anyway, and those who are not missed elsewhere. A rotation prevents that always the same ones get the good trips.

## Hard interview questions with worked answers

**Q1 (autocomplete privacy). “A journalist found that typing a person's name in your autocomplete suggests a private medical condition. How could this happen, and what changes?”** *First* the suggestion is blocked, with its variants and in all caches, and this takes minutes and not a release. *Then* I look for the way it took. There are three. Many people really typed it, because of a rumour or because somebody organized it. Then the threshold of 50 people was passed correctly, and the threshold was the wrong protection. Or a personal history flowed into the common counts, which would be an error in the program. Or a generated completion invented it. Each has another repair: trust-weighted counts, a strict separation of the two stores, a filter after the generator. *Afterwards* I change the principle. For beginnings with a person's name, a suggestion needs a positive reason. Only harmless patterns are allowed, and health, crime and private life are never completed. I test this every day with a list of names. That many people ask something does not mean that we may say it.

**Q2 (notification experiment). “An experiment that sends 30% more notifications shows +2% daily sessions after two weeks, and the team wants to ship. What do you check?”** I expected the plus. More messages nearly always bring more sessions at first. My question is the price. I look at the switch-offs and uninstalls per person. Suppose that a person has 1.0 sessions per day, of which 0.2 are due to notifications. The gain is 0.02 per day. If 0.3 percent more people have switched off within the two weeks, they lose 0.2 sessions per day for, say, 200 days, that is 40 sessions. $0.003\cdot40=0.12$ sessions per person is the cost of these two weeks, against $14\cdot0.02=0.28$ sessions of gain. That is still positive. But if the gain falls by half because people get used to the messages, and the losses continue every two weeks, the balance is near zero. So I look at the curve of the effect over the days, at the groups that already get many, and at the length of the sessions. And I keep a group without the change for months. If a decision is needed today, I would ship it only for people with few messages.

**Q3 (blended page). “After launching a new ad allocator, ad revenue rose 4% and organic purchase rate fell 1% in a two-week experiment. Do you launch?”** Percent of what? I make both into money first. Suppose that per 1,000 pages the ads bring 20 euros and the organic purchases 150 euros of profit. Then we win 0.80 and lose 1.50. The answer is no, even before I speak about trust. With other proportions it could be yes. Next I ask where the 4 percent come from. More ads, higher prices, or better fitting ones? And were the 1 percent of organic purchases perhaps bought through the ads instead? Then the *total* number of purchases is the right measure. Third, two weeks do not show how people learn to skip ads. Fourth, both groups shared the budgets of the advertisers, so the 4 percent may be partly taken from the other group. My proposal is not “no” but another point on the curve: a stricter relevance reserve, and a new test with divided budgets and a long-term group.

**Q4 (stale features). “A ranking model's online performance degrades every day between 6 and 8 p.m., then recovers. Features are served from a streaming platform. Hypotheses?”** The time says: load. The first suspicion is that the stream processors fall behind and the features become old, and that nobody sees it because old values are not errors. The test is one graph, age of the features by hour, over the quality. The second suspicion is that time limits are exceeded, and defaults or the small model take over. For this I count the degraded answers. The third is that nothing is broken: in the evening *other people* come, who behave differently. So I compare the quality for the same kind of users. If it is the age, then: more reserve for the peak, the age as an input of the model, the nightly value when the limit is exceeded, and first the features that matter most. As a proof I would slow down the stream for one percent of the traffic in the morning. If the quality falls there too, we have the cause.

**Q5 (dynamic candidates). “Items sold out still appear in recommendations for up to ten minutes. Why, and how do you fix it?”** Because the information “sold out” travels with the slow road, a batch every ten minutes or a cache with this lifetime. I would send each change of stock as an event to a small table that is read after the search, and once more for the final ten. In the index the product is only marked. Since some candidates now disappear, I fetch more of them, and measure the surviving share among the top ones, where it is lowest. For products with only few pieces left I would not even wait for zero. The guardrail is the share of *shown places* with sold-out products. In our example with data ten minutes old, 0.15 percent of the catalogue was sold out but 5.6 percent of the places.

**Q6 (reranking suggestions). “From logs of displayed suggestions, build a model that reorders them for every typed prefix. Say what the label is, how you correct the bias, and when you would switch it off again.”** *(Reported: Etsy, data scientist, PracHub, 2025, in our wording.)* The label is not the tap alone. I take “chosen, and in this visit something from the result was put into the cart or bought”, and as a weaker label “chosen, and no new search within 30 seconds”. Only lists that were visible long enough count as seen. For the place on the list, I swap neighbours for one percent of the visits. If a suggestion is chosen by 12 percent at place 1 and by 6 percent at place 2, then place 2 has half the attention, and a choice there gets the weight 2. I divide by time, and complete visits stay on one side. The model is a small set of trees with the features popularity, trend, match of the letters, last search and language. New words have no counts, so I use the product catalogue. Suggestions that we show are typed more often, therefore the popularity counts typed searches and chosen suggestions separately. I switch back automatically if the p99, the share of filtered texts or the success after the search crosses its limit.

**Q7 (first screen). “Fill the first screen of a streaming start page so that no title appears twice. Editors have fixed some places. Give the algorithm.”** *(Reported: Netflix, software engineer, PracHub, 2025, in our wording.)* The simple method goes through the rows and takes the best title that is not yet used. This can be bad: the first row takes the only good title of the second. If each place has a weight for attention and each title a score per row, then “each place one title, each title at most one place” is an assignment problem, the same as for cars and riders. Fixed places are filled first, and their titles are removed.

```python
import numpy as np
from scipy.optimize import linear_sum_assignment

def fill_page(scores, rows, cells, pins=None):
    """scores[row][title] = value; every title at most once on the page.
    pins maps (row, cell) to a title that the editors have fixed."""
    pins = pins or {}
    titles = sorted({t for r in scores for t in r})
    places = [(r, c) for r in range(rows) for c in range(cells) if (r, c) not in pins]
    free = [t for t in titles if t not in pins.values()]
    # Later rows and cells are looked at less often.
    look = {(r, c): 0.8 ** r * 0.9 ** c for r, c in places}
    gain = np.array([[look[p] * scores[p[0]].get(t, 0.0) for t in free]
                     for p in places])
    chosen = dict(pins)
    for i, j in zip(*linear_sum_assignment(gain, maximize=True)):
        # A gain of zero means: does not belong to the theme of this row.
        chosen[places[i]] = free[j] if gain[i, j] > 0 else None
    return chosen, gain

scores = [{"Heat": 0.9, "Up": 0.8}, {"Heat": 0.85, "Alien": 0.3, "Jaws": 0.25},
          {"Up": 0.4, "Coco": 0.35, "Jaws": 0.1}]
page, _ = fill_page(scores, 3, 1)
print("best page:", [page[r, 0] for r in range(3)])
page, _ = fill_page(scores, 3, 1, pins={(0, 0): "Heat"})
print("with 'Heat' fixed in the first row:", [page[r, 0] for r in range(3)])
shown = [t for t in page.values() if t]
assert len(shown) == len(set(shown))
```

For one title per row, going row by row takes “Heat” first and reaches $0.9+0.8\cdot0.3+0.64\cdot0.4=1.40$. The assignment puts “Up” first, “Heat” second and “Coco” third, with $0.8+0.8\cdot0.85+0.64\cdot0.35=1.70$. With 18 places and 300 candidates the assignment itself took under a millisecond on our machine. Two follow-ups. The model adds values and does not know that a second thriller is worth less, so for variety I would use the stepwise method on top. And when the person scrolls, the titles already shown are sent along, otherwise the next part repeats them. If a list is too short, a more general row fills the gap.

**Q8 (job experiment). “You have a better recommender for jobs. Which measures, which experiment, how long?”** *(Reported: LinkedIn, data scientist, PracHub, 2025, in our wording.)* Offline: the order of jobs against applications and against positive answers, on a later period. Online the main measure is applications with a positive answer per member. For the employers: jobs with at least a few suitable applicants, and how unevenly the applications are spread. Then the experiment. Members share the jobs, so a member test overestimates if the new version only wins the race for the same interviews. I would run it anyway, because it is sensitive, *and* a second test in which separate job markets get one version each. If both agree, there is little transfer. For the size: if 5 percent of the members get a positive answer in a month and I want to see a relative change of 2 percent, I need $2\cdot7.85\cdot0.05\cdot0.95/0.001^2\approx746{,}000$ members per group. The duration follows from the answers of the employers: two weeks of recommendations and then four weeks of waiting. If a group of members loses, for example beginners, I look first at whether they see fewer jobs for which they fit.

**Q9 (listing search). “Rank homes on a rental website from place, dates and number of guests. There is no search text. New and returning guests behave differently.”** *(Reported: Airbnb, machine-learning engineer, PracHub, 2026, in our wording.)* First the homes that are impossible go out: not free for all nights, too small, over the price limit with all fees. Then the model scores the chain: click, request, acceptance, no cancellation. The features are the home (price compared with similar ones nearby, reviews, photos), the search (days until the trip, length, number of people), and how well both fit. For returning guests there are the homes that they opened and saved, read as a sequence. For new guests this input is empty, and during training I empty it by chance for a part of the examples, so the model learns to do without it. The label is the booking of this trip, plus earlier signs with less weight. I divide by trips and by time. As a loss I take pairs: the booked home should be above those that were seen and not booked. Attention by place is estimated with small random swaps. The experiment counts bookings per guest that were not cancelled, with the interference in mind.

**Q10 (optimizer). “Your ranking of campaigns, models or cars always promises more than it delivers. The predictions are unbiased. Explain, and repair it.”** Whoever takes the best of many noisy estimates also takes the luckiest error. With $n$ equally good options and errors of the standard deviation $e$, the best estimate lies about $e\sqrt{2\ln n}$ above the truth (for larger $n$, and somewhat less in reality). The error is larger with more options and with more noise, and it hits those options most that we know least. The repair is to pull each estimate towards the average of similar options, more strongly if it is uncertain. This changes the order as well, not only the promised number. Or one measures the chosen option again with fresh data and reports only this second number. I check it by comparing promise and result for the *chosen* ones, not for all.

**Q11 (deadline and fairness of sources). “After you set a hard limit of 20 ms for retrieval, posts from small communities disappeared from the feed. Why?”** The limit is not neutral. The source for small communities perhaps searches many small lists and is the slowest. So it is cut off most often, and at the peak nearly always. The average recall hardly changes, because few people need this source. For those who do, everything is gone. I would report the share of late answers *per source and per group of users*. Then make this source faster (prepare its lists in advance), give it a second attempt, or start it earlier. A place on the page can be reserved for it, which is filled from a stored list if it is late. The general lesson: each rule for emergencies decides who loses something.

**Q12 (what would you build first). “You have three engineers and three months for the notifications. What do you leave out?”** In the first month: events, state per person, rules, quiet hours, a hard limit, bundling, and the log with a small random part. No model yet: per type of message a fixed threshold. This already removes the worst annoyance. In the second month: a model for the uplift per type and person, from the random part, and the price of a switch-off by a rough calculation. In the third: the experiment and the long-term group. I leave out reinforcement learning, texts from a language model and several channels. I would say so openly, with the condition under which I would add each: the sequence model only when the experiment shows that the fixed price of a switch-off is wrong for many people.

## Exercises

The first exercises need only a pencil. The last ones are harder.

**Exercise 100.1.** An autocomplete service receives 400,000 requests per second at the peak. The cache near the users answers 85 percent. Each remaining request costs 2 ms of computing. How many cores are needed at a planned load of 60 percent?

*Solution.* $0.15\cdot400{,}000=60{,}000$ requests per second remain. They need $60{,}000\cdot0.002=120$ busy cores, so $120/0.6=200$ cores. Copies in other regions come in addition.

**Exercise 100.2.** A message is sent if $\hat\tau-\lambda\hat c-\mu\hat d>\theta$. How do you set $\mu$, the weight of the probability that the person switches notifications off?

*Solution.* $\mu$ is what we lose by one switch-off, in the same unit as $\hat\tau$. This is the additional activity from all future notifications, $V=g/h$: the daily gain divided by the daily probability of losing the channel. In the text it was 126 sessions. In practice estimate the daily gain from the long-term group with few messages. Comparing people with and without notifications would be wrong, because those who switch them off are different people. Then test two or three values of $\mu$ in a long experiment.

**Exercise 100.3.** In the score $P(\text{apply})\cdot P(\text{positive}\mid\text{apply})^\alpha$, what happens with $\alpha=0$, and what with a very large $\alpha$?

*Solution.* With $\alpha=0$ only the wish of the member counts. Dream jobs are flooded with applications, employers stop answering, members are disappointed. With a large $\alpha$ only the chance counts. Members see jobs far below their level, which they would certainly get and do not want, and they stop applying. The right value is found by an experiment on applications with a positive answer.

**Exercise 100.4.** A page has three places with attention $0.5$, $0.3$, $0.2$. The organic products have uses $0.6$, $0.5$, $0.4$. Ad A brings money of $1.0$ and use of $0.1$, ad B money of $0.4$ and use of $0.2$. At most one ad is allowed, and the products below it move down. Which page is best with $\beta=\gamma=1$? What if money counts only $\beta=0.3$?

*Solution.* Without an ad: $0.5\cdot0.6+0.3\cdot0.5+0.2\cdot0.4=0.53$. Ad A is worth $1.1$ per look. In place 1: $0.55+0.18+0.10=0.83$, in place 2: $0.30+0.33+0.10=0.73$, in place 3: $0.30+0.15+0.22=0.67$. Ad B is worth $0.6$ and gives $0.58$ in place 1. In place 2 it is $0.30+0.18+0.10=0.58$ and in place 3 $0.30+0.15+0.12=0.57$. So A in place 1 is best. With $\beta=0.3$, A is worth only $0.3+0.1=0.4$. It gives $0.48$, $0.52$ and $0.53$ in the three places. The last is equal to the page without an ad, the others are worse. So $\beta$ works like a minimum of relevance.

**Exercise 100.5.** Retrieval keeps 92 percent of the good items and the pre-ranker 96 percent of the rest. Proposal 1 doubles the retrieved items: 95 percent, but 6 ms more. Proposal 2 lets more items pass the pre-ranker: 98 percent, 4 ms more. Which one is better?

*Solution.* Now: $0.92\cdot0.96=0.883$. Proposal 1: $0.95\cdot0.96=0.912$, a gain of 2.9 points. Proposal 2: $0.92\cdot0.98=0.902$, a gain of 1.8 points. Per millisecond this is $0.48$ and $0.46$ points, so nearly the same. The decision depends on which step still has time left, and on the cost: proposal 1 also needs features for twice as many items.

**Exercise 100.6.** Write a counter for the last 24 hours, with one bucket per hour. The times are given in seconds and never go back.

*Solution.* Keep 24 numbers in a ring and their sum. When a new hour begins, the oldest number leaves the sum and its place is used again. After a long pause at most 24 places must be emptied.

```python
class HourlyWindow:
    def __init__(self, hours=24):
        self.h, self.buckets, self.last, self.total = hours, [0] * hours, None, 0
    def _advance(self, hour):
        if self.last is None:
            self.last = hour; return
        for step in range(min(hour - self.last, self.h)):       # expire skipped buckets
            idx = (self.last + 1 + step) % self.h
            self.total -= self.buckets[idx]; self.buckets[idx] = 0
        self.last = max(self.last, hour)
    def add(self, t):
        hour = int(t // 3600); self._advance(hour)
        self.buckets[hour % self.h] += 1; self.total += 1
    def count(self, t):
        self._advance(int(t // 3600)); return self.total

w = HourlyWindow()
for t in [0, 10, 3600, 7200, 86000]:
    w.add(t)
assert w.count(86000) == 5          # all within the window (hours 0..23)
assert w.count(86400 + 5) == 3      # hour 24 expires hour 0 (two events)
assert w.count(86400 * 3) == 0      # far in the future: everything expired
```

The window contains the present hour and the 23 before it. All events of an hour leave together, so the count is exact for whole hours. The `_advance` step can cost up to 24 operations after a pause, and on average it costs a constant amount per hour that passes.

**Exercise 100.7.** A decayed counter with $\tau=2$ hours stands at 5 at 10:00. The next event comes at 11:00. What is its value then?

*Solution.* $5\cdot e^{-0.5}+1=3.03+1=4.03$.

**Exercise 100.8.** A search that nobody typed before is suddenly typed 100 times per hour. When does it pass a steady one with 10 per hour, if the memory is 2 hours?

*Solution.* $100\thinspace(1-e^{-t/2})=10$, so $e^{-t/2}=0.9$ and $t=0.21$ hours, about 13 minutes.

**Exercise 100.9.** Somebody wants “roast chicken” (13 characters with the space). After three letters it is on the list. How much typing is saved, and when is this number misleading?

*Solution.* Three letters and one tap instead of 13: $9/13=69$ percent. It misleads if she did not look at the list, if she reads for a long time instead of typing, or if the suggested text leads to worse results than her own.

**Exercise 100.10.** A colleague says: “We suggest only texts typed by at least 50 people, so we are safe.” Give two counterexamples.

*Solution.* A rumour about a private person that 200 neighbours have typed. And 50 false accounts that somebody has bought. The threshold protects against a single private search becoming visible. It does not judge the content, and it does not check whether the 50 are real.

**Exercise 100.11.** Three people. Active without a message: 90, 40 and 10 percent. With a message: 92, 55 and 18 percent. Who gets the only message? Who would get it from a model that predicts activity after a message?

*Solution.* The differences are 2, 15 and 8 points, so the second person. The model of activity would choose the first with 92 percent.

**Exercise 100.12.** Daily gain $g(n)=0.2n-0.02n^2$, daily risk $h(n)=0.001+0.001n$. Which whole number $n$ is best in the long run? Which one wins in a short test? What does a switch-off cost?

*Solution.* $V=0.18/0.002=90$, $0.32/0.003=107$, $0.42/0.004=105$, $0.48/0.005=96$ for $n=1$ to 4. So two messages are best. In a short test $g$ alone counts, with its maximum at $n=5$. A switch-off costs about 107 sessions.

**Exercise 100.13.** In “Now or later?”, one place is left and five candidates are still to come, after the one that we see now. What is the threshold?

*Solution.* It is the expected value with five to come. With four it is $0.742$, so with five $(1+0.742^2)/2=0.775$. In general $V_m=(1+V_{m-1}^2)/2$: with probability $1-V_{m-1}$ we take the present one, worth $(1+V_{m-1})/2$ on average, and otherwise we keep $V_{m-1}$.

**Exercise 100.14.** Each applicant is suitable with probability 0.2. How many applications does a job need to be filled with 90 percent probability? What does the next one add?

*Solution.* $1-0.8^n\ge0.9$ gives $n\ge\ln0.1/\ln0.8=10.3$, so 11. Number 12 adds $0.8^{11}\cdot0.2=0.017$.

**Exercise 100.15.** A member fits job J with probability 0.3, and two equally suitable members have applied there. She fits job K with 0.16, and nobody has applied. Which job is better for the number of hires?

*Solution.* At J her application adds $0.7^2\cdot0.3=0.147$. At K it adds $0.16$. K is slightly better.

**Exercise 100.16.** A visitor wants comedy or documentary, each with probability one half. Film 1 satisfies the comedy mood with 0.6, film 2 the same with 0.5, film 3 the documentary mood with 0.3. Both places are always seen. Which two films?

*Solution.* Films 1 and 2: $0.5\thinspace(1-0.4\cdot0.5)=0.40$. Films 1 and 3: $0.5\cdot0.6+0.5\cdot0.3=0.45$. So 1 and 3, although film 2 alone (0.25) is better than film 3 alone (0.15).

**Exercise 100.17.** Four logged visits: picture A with probability 0.8, watched 1; A with 0.8, watched 0; B with 0.2, watched 1; B with 0.2, watched 0. Estimate the rule “always B”. What is the largest value that this estimate could have had?

*Solution.* $(1/0.2+0)/4=1.25$. If both B visits had been a success, it would be $10/4=2.5$. Since real rates are at most 1, this shows how little four visits say. Dividing by the sum of the weights gives $5/10=0.5$.

**Exercise 100.18.** Two places with attention 1 and 0.5. Organic uses 8 and 6 cents. An ad brings 5 cents per look and has a use of 2. Where should it stand with $\gamma=1$? Up to which $\gamma$ is it shown at all?

*Solution.* Without the ad, the use is $8+3=11$. Ad first: money 5, use $2+4=6$, together 11. Ad second: money 2.5, use $8+1=9$, together 11.5. So second. In the second place it wins 2.5 and loses 2 of use, so it is shown if $2.5>2\gamma$, that is, $\gamma< 1.25$. In the first place it would be better than no ad only for $\gamma< 1$.

**Exercise 100.19.** Of 2,000 baskets, 200 contain pasta, 100 a certain sauce, 60 both. 800 contain milk, 85 milk and pasta. Calculate the lift for sauce and for milk. What do you recommend with pasta?

*Solution.* Sauce: $P(\text{sauce}\mid\text{pasta})=0.30$, usual share $0.05$, lift 6. Milk: $0.425$ against $0.40$, lift 1.06. The sauce, although milk is in more pasta baskets.

**Exercise 100.20.** The long history gives the interest “garden” a share of 0.02 and counts like 5 events. Today two of three events are about gardens. What is the new share? What would happen with a history that counts like 100 events?

*Solution.* $(0.1+2)/8=0.26$. With 100 it is $(2+2)/103=0.04$. The page would hardly react today.

**Exercise 100.21.** A box on the product page is credited with 40 purchases per 1,000 visitors. In the experiment, visitors with the box make 212 purchases per 1,000, those without it 203. Which share of the credited purchases was additional?

*Solution.* $9/40$, about 23 percent, if the difference is significant. The rest would have happened anyway.

**Exercise 100.22.** A post is read twice per second at a server. The cache keeps it for 3 seconds. What share of the reads are hits? Which lifetime gives 95 percent?

*Solution.* $\lambda T=6$, so $6/7=86$ percent. For 95 percent we need $\lambda T/(1+\lambda T)=0.95$, so $\lambda T=19$ and $T=9.5$ seconds.

**Exercise 100.23.** How old is the value that a reader gets on average from this cache, if the store itself is always fresh?

*Solution.* A hit falls at a random moment of the lifetime, so it is $T/2$ old on average. A miss has the age 0. Together $\frac{\lambda T}{1+\lambda T}\cdot\frac T2$. With $\lambda T=6$ and $T=3$ this is $0.857\cdot1.5=1.29$ seconds.

**Exercise 100.24.** Ten sources are asked in parallel, each is late with probability 1 percent, independently. In how many requests is at least one late? What changes if they all run on the same machine?

*Solution.* $1-0.99^{10}=9.6$ percent. On one machine they are probably slow together. In the extreme case it happens in only 1 percent of the requests, but then *all* are missing.

**Exercise 100.25.** Half of the retrieved items will not pass the filter. How many must be fetched so that ten remain with a probability of 99 percent? Estimate it with the normal distribution.

*Solution.* The number that remains has the mean $m/2$ and the standard deviation $\sqrt m/2$. We need $m/2-2.33\sqrt m/2\ge10$. With $x=\sqrt m$: $x^2-2.33x-20\ge0$, so $x\ge5.79$ and $m\approx34$. The exact calculation gives 33.

**Exercise 100.26.** Three cars are 6 minutes away. The model says 5 or 7, each with probability one half, independently. What does the smallest prediction say on average? And with $n$ cars?

*Solution.* It is 7 only if all three show 7, with probability $1/8$. So $5+2\cdot\frac18=5.25$. In general $5+2\cdot2^{-n}$, which goes to 5. More choice makes the promise worse, up to the largest possible error.

**Exercise 100.27.** Pickups usually take 8 minutes with a standard deviation of 3. For a car with an old position, the error of the prediction also has a standard deviation of 3. The model says 4 minutes. Which time do you expect? A second car with an error of 1 minute shows 5. Which one do you take?

*Solution.* First car: $8+\frac{9}{18}(4-8)=6$. Second: $8+\frac{9}{10}(5-8)=5.3$. Take the second, although its prediction is larger.

**Exercise 100.28.** 300 requests and 120 free drivers, elasticities $a=0.8$ and $b=0.4$. Which multiplier balances them? What would you do in reality?

*Solution.* $(300/120)^{1/1.2}=2.5^{0.833}=2.15$. In reality: use a cap and small steps, tell the riders that waiting helps, show the drivers the need early, and check whether this is an emergency in which prices should not rise at all.

**Exercise 100.29.** Home P: click 0.15, request 0.08, acceptance 0.6, no cancellation 0.95. Home Q: 0.10, 0.09, 1.0 and 0.9. Which one is first?

*Solution.* P: $0.15\cdot0.08\cdot0.6\cdot0.95=0.0068$. Q: $0.10\cdot0.09\cdot0.9=0.0081$. Q is first.

**Exercise 100.30.** Three days after the click, 60 percent of all later purchases have arrived. For clicks that are three days old you see 3.0 percent purchases. What do you expect in the end? What must be true for this?

*Solution.* $3.0/0.6=5.0$ percent. The delays of these clicks must be distributed as in the past. During a sale people buy faster, and then the result is too high.

**Exercise 100.31.** Fraud costs 300, a wrongly blocked payment 10, a perfect review 2. Three payments have risks of 2, 50 and 90 percent. Which should a person see first?

*Solution.* Without a review the smaller loss is $\min(6,9.8)=6$, $\min(150,5)=5$ and $\min(270,1)=1$. After subtracting 2, the savings are 4, 3 and −1. So first the one with 2 percent, then the one with 50 percent. The third is blocked without a review.

**Exercise 100.32 (hard).** In the model of the price of silence, let $g(n)=an-bn^2$ and $h(n)=h_0+h_1n$. Find the best $n$ as a formula, and check it with the numbers of the text.

*Solution.* $g'h=gh'$ is $(a-2bn)(h_0+h_1n)=(an-bn^2)h_1$. Multiply out: $ah_0-2bh_0n-bh_1n^2=0$. The positive solution is

```math
n=\frac{-bh_0+\sqrt{b^2h_0^2+abh_0h_1}}{bh_1}=\frac{h_0}{h_1}\Big(\sqrt{1+\frac{ah_1}{bh_0}}-1\Big).
```

With $a=0.3$, $b=0.03$, $h_0=0.002$ and $h_1=0.001$ this is $2\thinspace(\sqrt6-1)=2.90$. If messages do not annoy at all ($h_1\to0$), the root becomes $1+ah_1/(2bh_0)$ and $n\to a/(2b)=5$, the short-term answer.

**Exercise 100.33 (hard).** Many posts have the rate $\lambda_i$ at one server. Show that asking *one* fixed server instead of any of $S$ servers never increases the load on the store.

*Solution.* With $S$ servers, each gets the rate $\lambda_i/S$, and the misses are $S\cdot\frac{\lambda_i/S}{1+\lambda_iT/S}=\frac{\lambda_i}{1+\lambda_iT/S}$. With one server they are $\frac{\lambda_i}{1+\lambda_iT}$, and this denominator is at least as large. For popular posts ($\lambda_iT\gg S$) the factor between the two is nearly $S$. For rare ones ($\lambda_iT\ll1$) there is no difference, since no cache helps them.

**Exercise 100.34 (hard, code).** Events may arrive twice. Write a decayed counter that counts each event once, and that can be read at any time without being changed. The number of remembered names must be limited.

*Solution.* Store the value and the time of the last change. Remember the names of the last events in the order of their arrival, and forget the oldest.

```python
import math
from collections import OrderedDict

class DecayedCounter:
    def __init__(self, tau, remember=1_000):
        self.tau, self.remember = tau, remember
        self.value, self.changed = 0.0, 0.0
        self.seen = OrderedDict()

    def read(self, now):
        return self.value * math.exp(-(now - self.changed) / self.tau)

    def add(self, name, now):
        if name in self.seen:
            return False
        self.value = self.read(now) + 1
        self.changed = now
        self.seen[name] = True
        if len(self.seen) > self.remember:
            self.seen.popitem(last=False)
        return True

counter = DecayedCounter(tau=4.0)
for k in range(3):
    counter.add(f"a{k}", 0.0)
assert counter.add("b", 2.0) and not counter.add("b", 2.1)
assert abs(counter.read(2.0) - 2.82) < 0.01
print("counter after a repeated event:", round(counter.read(2.0), 2))
```

If a repetition comes after its name has been forgotten, it is counted again. So the memory must be longer than the longest time after which a sender tries again. Late events are another matter: here time never goes back, and a late event counts as if it happened now.

**Exercise 100.35 (hard).** A page gets the revenue $M(\gamma)$ and the use $U(\gamma)$, when for each request the layout with the largest $M+\gamma U$ is chosen. Show that $U$ does not fall when $\gamma$ grows.

*Solution.* Take $\gamma_1< \gamma_2$ with the results $(M_1,U_1)$ and $(M_2,U_2)$. Because each is best for its own $\gamma$: $M_1+\gamma_1U_1\ge M_2+\gamma_1U_2$ and $M_2+\gamma_2U_2\ge M_1+\gamma_2U_1$. Add both: $\gamma_1U_1+\gamma_2U_2\ge\gamma_1U_2+\gamma_2U_1$, so $(\gamma_2-\gamma_1)(U_2-U_1)\ge0$. That is why the program could find the right $\gamma$ by always halving an interval.

**Exercise 100.36 (hard, spoken).** Take ten minutes and answer aloud: “Design ‘people you may know’ for a social network.” Which is the one difficulty in the centre?

*Solution (one possibility).* Both sides must agree, as with jobs, but nothing is used up. The candidates are friends of friends, counted by common friends, with less weight for common friends who know thousands. The label is an accepted request, and later a real exchange of messages. The centre is not the model but the question what a suggestion *reveals*. If two patients of the same therapist are suggested to each other, the system has betrayed something. So address books, places and visits are used only with permission or not at all, blocked people never appear, and everybody can remove herself from the suggestions. The test must assign connected groups, because a request reaches somebody in the other group.

### Check the small calculations of this chapter

The program repeats the calculations that were done by hand in the text, in the answers and in the exercises.

```python
# The small hand calculations of this chapter.
import math
import numpy as np
from scipy.stats import binom

def near(x, y, tol=6e-3):
    return np.allclose(x, y, atol=0, rtol=tol)

# Design 1: load, memory, news, saved typing.
assert near([1e5 * 4 * 0.15 * 0.002, 120 / 0.6, 3e8 * 25 / 1e9], [120, 200, 7.5])
assert near([3e8 / 50, 6e6 * 25 * 50 * 4 / 1e9, 36 * 240], [6e6, 30, 8640])
until = -math.log(264 / 298)
assert near([until, until * 60, until * 240, 8 / 11], [0.121, 7.3, 29, 0.73], 0.01)
# Design 2: uplift, the price of silence, now or later.
gain = lambda n: 0.30 * n - 0.03 * n ** 2
risk = lambda n: 0.002 + 0.001 * n
whole = [gain(n) / risk(n) for n in range(1, 6)]
assert near(whole, [90, 120, 126, 120, 107]) and near((0.30 - 0.126) / 0.06, 2.9)
waits = [0.5]
for _ in range(5):
    waits.append((1 + waits[-1] ** 2) / 2)
assert near(waits, [0.5, 0.625, 0.695, 0.742, 0.775, 0.800])
assert near([1e10 / 86_400, 3e10 / 86_400 * 0.02, 1e8 / 86_400],
            [116_000, 6_944, 1_157])
# Design 3: both sides, the queue for one job.
assert near([0.5 * 0.02, 0.2 * 0.25, 0.02 * 0.7], [0.010, 0.050, 0.014])
assert near([0.8 ** 7 * 0.2, 0.8 ** 29 * 0.2, 0.8 ** 7], [0.042, 0.0003, 0.21], 0.04)
assert near(316 / 293, 1.08)
# Design 4: two moods, and five weighted visits.
assert near([0.6 * (1 - 0.5 * 0.73), 0.3 + 0.4 * 0.24], [0.381, 0.396])
assert near([(2 + 1 / 0.3) / 5, 3e8 / 86_400, 1e4 * 40 * 75], [1.07, 3_472, 3e7])
# Design 5: what one ad moves.
without = 6 + 0.6 * 5 + 0.4 * 4
assert near([without, 3 + 0.6 * 6 + 0.4 * 5, 2 / 0.05], [10.6, 8.6, 40])
assert near([3 * 0.04, 3 * 0.03, 2 * 0.045, 2 * 0.048], [0.12, 0.09, 0.09, 0.096])
# Design 6: lift, and the mixture of old and new interests.
assert near([0.40 / 0.06, 0.30 / 0.30, 40 / 60], [6.7, 1, 0.67])
assert near([1.2 / 5, 3.2 / 8], [0.24, 0.40])
# Design 7: reads, cache, windows.
harmonic = lambda n: math.log(n) + 0.5772
assert near([3e8, 3e5 * 4e3 / 1e9, 3e8 / harmonic(1e8) / 1e6], [3e8, 1.2, 16],
            0.02)
assert near([0.4 * 5 / 3, 100 / 101, 5e8 * 20 * 168 * 2 / 1e12, 5e8 * 160 / 1e9],
            [0.667, 0.99, 3.4, 80], 0.02)
assert near([3 * math.exp(-0.5) + 1, 2.303 / harmonic(1e8)], [2.82, 0.12], 0.02)
# Design 8: everything, late sources, sold-out lamps.
assert near([2e9 / 1e6 / 60, 1e9 * 64 / 3.35e12, 0.9 * 0.95], [33.3, 0.019, 0.855],
            0.01)
assert near([1 - 0.98 ** 8, 8 * 0.02 * 0.03], [0.149, 0.0048])
# Design 9: refusals, balance, the smallest of two predictions, trust.
assert near([0.6 * 4 + 0.4 * 8.5, 0.95 * 5 + 0.05 * 8.5], [5.8, 5.175])
assert near([1.5 ** (2 / 3), (5 + 5 + 5 + 7) / 4, 4 / 4.25], [1.31, 5.5, 0.94])
# Design 10: the chain.
assert near([0.2 * 0.1 * 0.5 * 0.9, 0.12 * 0.1 * 0.95 * 0.97], [0.0090, 0.0111])
# The core: ten parts, square root, experiment.
assert near([1 - 0.99 ** 0.1, 6944 ** 0.5, (7091 - 6944) / 83.3, 1.76 * 69.4 ** 0.5],
            [0.001, 83, 1.76, 15], 0.03)
assert near(2 * 2.8016 ** 2 * 0.0196 / 0.0002 ** 2, 7.7e6)
# BM25, fusion, prices, payments.
bm = lambda f, bracket: f * 2.2 / (f + 1.2 * bracket)
assert near([bm(1, 1), bm(3, 1), bm(10, 1), bm(3, 1.75)], [1, 1.57, 1.96, 1.29])
assert near([1 / 61 + 1 / 70, 2 / 63, 0.09 / 0.04, 5 / 105],
            [0.0307, 0.0317, 2.25, 0.048], 0.01)
assert [15 * 100 + 5 * c for c in (5, 20)] == [1525, 1600]
assert [8 * 100 + 48 * c for c in (5, 20)] == [1040, 1760]
# Answers.
assert near([0.003 * 0.2 * 200, 14 * 0.02, 15 / 0.25], [0.12, 0.28, 60])
assert near([0.9 + 0.24 + 0.256, 0.8 + 0.68 + 0.224], [1.40, 1.70])
assert near(2 * 7.85 * 0.05 * 0.95 / 0.001 ** 2, 746_000)
# Exercises.
page = lambda w, a, u, k: sum(
    e * v for e, v in zip((0.5, 0.3, 0.2),
                          ([0.6, 0.5, 0.4][:k] + [w * a + u] + [0.6, 0.5, 0.4][k:])))
assert near([page(1, 1, 0.1, k) for k in range(3)], [0.83, 0.73, 0.67])
assert near([page(1, 0.4, 0.2, k) for k in range(3)], [0.58, 0.58, 0.57])
assert near([page(0.3, 1, 0.1, k) for k in range(3)], [0.48, 0.52, 0.53])
assert near([0.92 * 0.96, 0.95 * 0.96, 0.92 * 0.98], [0.883, 0.912, 0.902])
assert near([2.88 / 6, 1.84 / 4, 5 * math.exp(-0.5) + 1], [0.48, 0.46, 4.03])
assert near(-2 * math.log(0.9), 0.21) and near(0.21 * 60, 12.6)
assert near([0.18 / 0.002, 0.32 / 0.003, 0.42 / 0.004, 0.48 / 0.005],
            [90, 106.7, 105, 96])
assert near([math.log(0.1) / math.log(0.8), 0.8 ** 11 * 0.2, 0.49 * 0.3],
            [10.3, 0.017, 0.147], 0.02)
assert near([0.5 * (1 - 0.4 * 0.5), 0.5 * 0.6 + 0.5 * 0.3], [0.40, 0.45])
assert near([5 + 2 + 4, 2.5 + 8 + 1, 60 / 200 / 0.05, 85 / 200 / 0.4],
            [11, 11.5, 6, 1.06])
assert near([2.1 / 8, 4 / 103, 9 / 40, 6 / 7, 6 / 7 * 1.5, 1 - 0.99 ** 10],
            [0.26, 0.039, 0.225, 0.857, 1.29, 0.096], 0.011)
enough = next(m for m in range(10, 99) if binom.sf(9, m, 0.5) >= 0.99)
root = (2.33 + math.sqrt(2.33 ** 2 + 80)) / 2
assert enough == 33 and near([root, root ** 2], [5.79, 33.5])
assert near([5 + 2 / 8, 8 - 2, 8 - 2.7, 2.5 ** (1 / 1.2)], [5.25, 6, 5.3, 2.15])
assert near([0.15 * 0.08 * 0.6 * 0.95, 0.10 * 0.09 * 0.9], [0.0068, 0.0081])
assert near([2 * (6 ** 0.5 - 1), 0.03 / 0.6], [2.90, 0.05])
print("all small examples agree")
```

## Fundamentals and follow-up

### Costing product designs

**Fundamentals.** One call of a model costs one cent. A product makes 100,000 calls per day. What do the calls cost per day?

**Follow-up.** In another design, a cheaper model with a tenth of the price sees every request, and the expensive one only 20 percent of them. What does this cost per day? How would you compare the quality?

### Worked solutions

**Fundamentals.** $100{,}000\cdot0.01=1{,}000$ euros per day. Machines, storage and people come in addition.

**Follow-up.** The cheap model costs $100{,}000\cdot0.001=100$ euros, the expensive one $20{,}000\cdot0.01=200$, together 300. For the quality, let both designs answer the *same* requests, or assign users at random. Look at the whole and then especially at the requests that the expensive model no longer sees. The saving is paid for there. And look at the choice itself: how often did the cheap model wrongly believe that it needs no help?

## Further reading

**Autocomplete.** Dante Everaert et al., ["AmazonQAC: a large-scale, naturalistic query autocomplete dataset"](https://arxiv.org/abs/2411.04129) (2024). Adam Block et al., ["Counterfactual learning to rank for utility-maximizing query autocompletion"](https://arxiv.org/abs/2204.10936) (2022). Adithya Rajan et al., ["Synthetic prefixes to mitigate bias in real-time neural query autocomplete"](https://arxiv.org/abs/2510.01574) (2025). Google, [how autocomplete predictions work](https://support.google.com/websearch/answer/7368877). Ziv Bar-Yossef and Naama Kraus, "Context-sensitive query auto-completion" (WWW 2011). Fei Cai and Maarten de Rijke, "A survey of query auto completion in information retrieval" (2016).

**Notifications.** Yiping Yuan et al., ["A state transition model for mobile notifications via survival analysis"](https://arxiv.org/abs/2207.03099) and ["Offline reinforcement learning for mobile notifications"](https://arxiv.org/abs/2202.03867) (2022). Conor O'Brien et al., ["Should I send this notification?"](https://arxiv.org/abs/2202.08812) (2022). Zhao-Yu Zhang et al., ["A self-triggered agentic push recommendation system"](https://arxiv.org/abs/2608.01949) (2026). Nilesh Agrawal, ["LLM-based intelligent notification composition"](https://arxiv.org/abs/2605.16264) (2026).

**Matching with two sides.** Fedor Borisyuk, Liang Zhang and Krishnaram Kenthapadi, ["LiJAR: a system for job application redistribution towards efficient career marketplace"](https://doi.org/10.1145/3097983.3098028) (KDD 2017). Yoosof Mashayekhi et al., ["ReCon: reducing congestion in job recommendation using optimal transport"](https://arxiv.org/abs/2308.09516) (2023). Sahin Cem Geyik, Stuart Ambler and Krishnaram Kenthapadi, ["Fairness-aware ranking in search and recommendation systems with application to LinkedIn talent search"](https://arxiv.org/abs/1905.01989) (KDD 2019). Yoji Tomita and Tomohiko Yokoyama, ["Balancing fairness and high match rates in reciprocal recommender systems"](https://arxiv.org/abs/2601.13609) (2026). Yoji Tomita, ["MODE"](https://arxiv.org/abs/2608.01731) (2026). Luiz Pizzato et al., "RECON: a reciprocal recommender for online dating" (RecSys 2010).

**Pages.** Netflix, ["Learning a personalized homepage"](https://gwern.net/doc/www/netflixtechblog.com/2f5717e8bbdc98d2caf5c7a972359fbb7e7c0b28.html) (2015, as an archived copy). Ashok Chandrashekar et al., "Artwork personalization at Netflix" (Netflix technology blog, 2017), and [slides of a talk on the same subject](https://qconsf.com/sf2018/system/files/presentation-slides/2018-11_-_qcon_artwork_personalization_talk.pdf) (2018). Carlos Gomez-Uribe and Neil Hunt, "The Netflix recommender system" (ACM TMIS, 2015). Lequn Wang et al., ["GenPage"](https://arxiv.org/abs/2606.31031) (2026). Xinyuan Wang et al., ["PageLLM"](https://arxiv.org/abs/2506.09084) (2025). Guogang Liao et al., ["Cross DQN"](https://arxiv.org/abs/2109.04353) (2021). Henning Hohnhold, Deirdre O'Brien and Diane Tang, ["Focus on the long-term: it’s better for users and business"](https://research.google/pubs/focus-on-the-long-term-its-better-for-users-and-business/) (KDD 2015).

**Stores.** Julian McAuley, Rahul Pandey and Jure Leskovec, ["Inferring networks of substitutable and complementary products"](https://arxiv.org/abs/1506.08839) (KDD 2015). Srinivas Virinchi, Anoop Saladi and Abhirup Mondal, ["Recommending related products using graph neural networks in directed graphs"](https://arxiv.org/abs/2211.11583) (2022). Amit Sharma, Jake Hofman and Duncan Watts, ["Estimating the causal impact of recommendation systems from observational data"](https://arxiv.org/abs/1510.05569) (2015). Xiangyu Zeng et al., ["Click A, buy B"](https://arxiv.org/abs/2507.15113) (2025).

**Large and fresh systems.** Zhuoran Liu et al., ["Monolith"](https://arxiv.org/abs/2209.07663) (2022). Xingyan Bin et al., ["Real-time indexing for large-scale recommendation by streaming vector quantization retriever"](https://arxiv.org/abs/2501.08695) (2025). Jiaxin Deng et al., ["OneRec"](https://arxiv.org/abs/2502.18965) (2025).

**Rides.** Xiaocheng Tang et al., ["A deep value-network based approach for multi-driver order dispatching"](https://arxiv.org/abs/2106.04493) (KDD 2019). Xabi Azagirre et al., ["A better match for drivers and riders: reinforcement learning at Lyft"](https://arxiv.org/abs/2310.13810) (2023). Chuang Liu et al., ["GenMatch"](https://arxiv.org/abs/2608.19751) (2026).

**Lodging.** Malay Haldar et al., ["Applying deep learning to Airbnb search"](https://arxiv.org/abs/1810.09591) (KDD 2019), ["Learning to rank diversely at Airbnb"](https://arxiv.org/abs/2210.07774) (2022), ["Learning to rank for maps at Airbnb"](https://arxiv.org/abs/2407.00091) (2024) and ["Beyond pairwise learning-to-rank at Airbnb"](https://arxiv.org/abs/2505.09795) (2025). Mihajlo Grbovic and Haibin Cheng, "Real-time personalization using embeddings for search ranking at Airbnb" (KDD 2018). Chun How Tan et al., ["Optimizing Airbnb search journey with multi-task learning"](https://arxiv.org/abs/2305.18431) (2023). Daochen Zha et al., ["JourneyFormer"](https://arxiv.org/abs/2606.19108) (2026). Jie Tang et al., ["Learning to comparison-shop"](https://arxiv.org/abs/2512.04009) (2025). Mustafa Abdool et al., ["Applying embedding-based retrieval to Airbnb search"](https://arxiv.org/abs/2601.06873) (2026). Dillon Davis et al., ["Transforming location retrieval at Airbnb"](https://arxiv.org/abs/2408.13399) (2024).

**Markets, tests and late results.** Ramesh Johari et al., ["Experimental design in two-sided platforms: an analysis of bias"](https://arxiv.org/abs/2002.05670) (2020). David Holtz et al., ["Reducing interference bias in online marketplace pricing experiments"](https://arxiv.org/abs/2004.12489) (2020). Zhe Dong, ["When early offline evaluation rejects better conversion models"](https://arxiv.org/abs/2612.13650) (2026). Sang Su Lee et al., ["When offline evaluation misleads"](https://arxiv.org/abs/2608.11560) (2026). Aida Rahmattalabi et al., ["Large-scale regularized matching on GPU clusters"](https://arxiv.org/abs/2606.07777) (2026).

**In this book.** Chapter 68 explains the method of the interview, Chapter 69 estimates and waiting times, Chapter 72 labels and logs, Chapter 73 features, Chapter 78 recommendations, Chapter 79 search, Chapter 80 advertising, Chapter 81 fraud, Chapter 82 vector search, Chapter 84 forecasts and markets, Chapter 96 experiments, Chapter 97 privacy and fairness. Chapter 143 builds the parts of autocomplete and of notifications that do not learn.

**What was checked.** The abstracts of all papers that are linked to arXiv were read in December 2026, and the sentences here were compared with them. The complete papers were not read, and none of their results was repeated. Of LiJAR we saw the bibliographic record and an extract of the abstract in a search. The abstract of Hohnhold et al. and Google's rules for autocomplete were read as summaries of the pages, the article of Netflix from 2015 as a summary of an archived copy, and of the slides the extracted text. The blog article on artwork could not be opened. The papers without a link were not opened either. What the text says about Grbovic and Cheng rests on extracts from a search. That nearly nobody publishes the error of the *chosen* arrival times rests on a short search only.

All numbers of companies, people, prices and probabilities in the ten designs are invented, unless a source stands beside them. The programs show how a mechanism works in a world that we built ourselves. They do not show how large the effect is in a real product.

The questions marked as reported come from PracHub: [the start page of a shop](https://prachub.com/interview-questions/personalizing-amazons-homepage-shopper-intents-candidate-ranking-and-page-layout) (Amazon), [messages of a news app](https://prachub.com/interview-questions/design-and-test-a-personalized-push-notification-system-for-a-news-app) (Google), [messages to drivers](https://prachub.com/interview-questions/optimize-surge-notifications-for-rideshare-drivers) (Uber), [suggestions in a new order](https://prachub.com/interview-questions/design-ml-ranking-for-query-suggestions) (Etsy), [a screen without repetitions](https://prachub.com/interview-questions/design-viewport-dedup-for-netflix-home-page) (Netflix), [the test of job recommendations](https://prachub.com/interview-questions/evaluate-job-you-may-be-interested-in-recommender) (LinkedIn), [the ranking of homes](https://prachub.com/interview-questions/design-listing-search-ranking-for-a-home-rental-marketplace) and [the search without a text](https://prachub.com/resources/airbnb-search-ranking-without-a-text-query) (Airbnb). Their origin was not verified. The years are those on the pages and need not be the years of the interviews.

**Primary course material (Appendix E).** [D03: StaffML: machine-learning systems interview preparation (paper)](source:D03); [D08: Recommendation and ranking systems papers](source:D08).
