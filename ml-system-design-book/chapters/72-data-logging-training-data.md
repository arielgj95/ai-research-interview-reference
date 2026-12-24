# Data architecture, logging, and training-data construction

A shopper sees the same pair of shoes on Monday and again on Wednesday, and buys them on Thursday. The telephone of the shopper has no connection at that moment, so the order reaches the shop's computers only on Saturday, and because of the bad connection it arrives twice. A week later somebody trains a model that should predict which products people buy. What does the table for this training look like? Did the display on Monday lead to a purchase, or the one on Wednesday, or both? Was the display on Wednesday a failure on Friday evening, when no order was known yet? And how many purchases were there?

None of these questions is about models. Yet the answers decide what the model learns, and a wrong answer produces no error message. A model trained on wrong rows trains without problems, gets good numbers on a test set that contains the same mistakes, and then disappoints in use.

This chapter is about building such tables. We follow a row from the moment at which the system makes a decision until the moment at which the row is used for training. On the way we write the programs that are asked for in interviews: joining displays with clicks, removing repeated events, reconstructing what was known at a certain time, and checking a table before use. We also study the statistical traps in depth, because they are the main reason why data from a running system cannot simply be “collected and used”.

## Start from the data-generating process

### Every row has passed through filters

Take a table with the columns “customer, product, clicked”. It looks like a neutral record of what people like. To see that it is not, follow how one of its rows came into being. A person opened the shop. A search step picked 500 of ten million products. A ranking model sorted them. The page showed the first ten. The person looked at perhaps four of them, and clicked on one. Only the ten that were shown can have a row in the table at all, and of these, six say “not clicked” only because nobody looked at them.

So the row for a product exists because the *old* system chose this product. If the old system never showed hiking boots to people from Naples, the table contains nothing about hiking boots in Naples, and a new model trained on it will not discover that people there would have bought them. It has only learned about the world as the old system presented it.

The same holds in other fields. In a bank, whether a payment was fraud becomes known only if the payment was approved, because a blocked payment cannot be complained about. In a social network, a text is judged by a person only if a program or a user has reported it. In a hospital, a tissue sample is taken only if a doctor already had a suspicion. In each case somebody or something decided which cases we get to see, and the decision was related to the very thing that we want to predict.

It helps to write down precisely what the table can teach. A model that is trained on displays and clicks estimates

```math
P(\text{click}\mid x,\ \text{shown at place }k\text{ by the old system}),
```

where $x$ stands for everything we know about the customer and the product. The part after the vertical bar is the condition, and it belongs to the result. What we would like to know is a different quantity, $P(\text{the person likes the product}\mid x)$. Several sections of this chapter are about getting from the first to the second.

### Four questions for every data set

Before using a table, ask four questions. They sound simple, and most real mistakes are violations of one of them.

The first is about **collection**: how did each row come into the table, and which part of that was decided by our own system? The second is about **meaning**: what exactly does the label say, and from when on can it no longer change? “Bought” may mean ordered, paid, or not returned within 30 days. The third is about **time**: could any input contain something that was not yet known when the decision was made? The fourth is about **representation**: do the rows come from the same kind of cases for which the model will be used later?

An example shows how these questions work. A company wants to predict which customers will cancel their contract. The table contains all customers with their age, their contract and the number of calls to the service desk, and the label “has cancelled”. The question about time reveals a problem: people often call the service desk *in order to* cancel, so the number of calls contains the answer. The question about meaning reveals another: a customer who cancelled last week and one who cancelled two years ago have the same label, but their inputs are those of today, long after the event. The question about collection reveals that customers who left more than a year ago were deleted for legal reasons, so the table contains too few cancellations. None of this can be seen in the numbers themselves. One finds it by asking how they came about.

## Logging architecture

### What the system must write down

The best source for training data is a **decision log**. Each time the system decides something, it writes down what it decided and what it knew at that moment. For a page with recommendations, one entry contains a unique number for the request, the time, the customer or the visit, the device and the page, all candidates with the source they came from, their scores, the version of the model and of its inputs, the final list with the places, and the input values that the model actually used. If chance played a part in the choice, the entry also contains the *probability* with which each product was chosen. We will see later that this single number makes whole classes of questions answerable.

What people do afterwards, such as clicks and purchases, is written to a separate log. Each of these **events** carries the number of the request that it belongs to. Because of this number, the two logs can be joined later with certainty. Without it, one has to guess (“the same customer, the same product, some time before”), and each guess adds errors to the labels.

Why should the entry contain the input values, although they could be looked up in a database later? Because the database changes. The price is different tomorrow, and the number of clicks has grown. If the values are stored with the decision, the training row contains exactly what the model saw. Chapter 73 describes how much damage is done when the two differ.

It is worth estimating the size at once. Suppose that there are 10,000 pages per second at the busiest time and half of that on average, 20 products per page, and 500 bytes for each product. This gives $5000\cdot20\cdot500=50$ million bytes per second, or 4.3 TB per day. That is affordable for some weeks, but not for years. So one keeps the complete entries for perhaps 30 days and a random part of them for longer. The random part must be chosen by the *request* and not by single products, because otherwise the lists fall apart.

### The same event may arrive twice

Networks fail. A telephone sends “purchase”, waits for a confirmation, gets none, and sends again. Perhaps the first message had arrived and only the confirmation was lost. The shop then has the purchase twice. This is not a defect of a particular product but a consequence of a choice: a sender without confirmation can either stop, and risk losing the event, or repeat, and risk doubling it. For purchases, almost everybody repeats. This behaviour is called **at-least-once delivery** (Chapter 70).

So each event gets a unique number, and it gets it *at the source*, on the telephone, before the first attempt. If the number were given by the receiving computer, the two copies would get different numbers and could no longer be recognized. The receiver keeps the numbers it has seen and ignores repetitions. It cannot keep them for ever, so one decides for how long, for example seven days, and counts how many repetitions arrive later than that.

### Every event has two times

The event “purchase” has the time at which it happened, the **event time**, and the time at which our system learned about it, the **arrival time** or ingestion time. Usually they differ by a second. For a telephone in an aeroplane they differ by hours, and for files from a partner company that are delivered once per night, by up to a day.

Both times are needed, for different purposes. When we ask *what happened in the seven days after the display*, we use the event time, because the purchase on Thursday belongs to Thursday even if we heard of it on Saturday. When we ask *what could the model have known at noon*, we use the arrival time, because an event that had not arrived could not be used. Mixing up the two is one of the most frequent mistakes in this field, and we will meet it several times.

### Rules for the form of the data

The form of the entries, the **schema**, is written down explicitly and has a version. New columns may be added, but the meaning of an existing column must never be changed. If the price has been stored in euros and should be stored in cents from now on, a new column with a new name is needed, such as `price_cents`. Otherwise old and new rows look alike and mean different things, and no program can notice this.

At the entrance, simple checks run on each entry: are the required columns there, is the price a positive number, is the country one of the known ones? Entries that fail are not thrown away. They go to a separate place, a **quarantine**, where one can look at them and process them again after a repair. Finally, for each table it is recorded from which other tables and with which version of the program it was made. This **lineage** answers the question that comes up after every discovered fault: which tables and which models are affected?

## From raw events to a table of results

### An interview task: the click rate of each campaign

The following task has been reported from an interview at Roblox (PracHub, 2026, in our wording). There are two lists. The first contains displays of advertisements, each with a number, a campaign and a time. The second contains clicks, each with the number of the display that was clicked and a time. For each campaign, calculate how many displays there were in the last 24 hours and which share of them was clicked. People sometimes click twice on the same advertisement, and only the earliest click counts. Clicks that belong to no known display are ignored.

Before writing the program, look for the places where a careless solution goes wrong. If a display was clicked twice and both clicks are counted, a campaign with one display gets a click rate of 200 percent. If clicks and displays are joined and the rows are then counted, the display with two clicks appears twice, so even the number of *displays* is wrong. And there is a subtle point in the order of the steps. Suppose that the first click on a display was 25 hours ago and a second one an hour ago. If we first remove everything outside the window and then look for the earliest click, the second click becomes “the earliest” and is counted. If we look for the earliest click first, it lies outside the window and nothing is counted. The task says that a display has one valid click, its earliest, so the second order is the right one.

The program follows this reasoning in four steps. It uses dictionaries, so each entry is touched once, and the time grows in proportion to the number of entries (apart from the final sorting of the campaigns).

```python
from datetime import datetime, timedelta

def campaign_ctr(impressions, clicks, query_ts, window_hours=24):
    """Click rate of each campaign in the last hours. At most one click per impression counts: the earliest."""
    end = datetime.fromisoformat(query_ts); start = end - timedelta(hours=window_hours)
    inside = lambda ts: start < datetime.fromisoformat(ts) <= end

    campaign_of = {}                                   # 1. which campaign does an impression belong to? (all, not only recent)
    shown = {}                                         # 2. count the impressions inside the window, each number once
    for r in impressions:
        if r["imp_id"] in campaign_of: continue        # the same impression was sent twice
        campaign_of[r["imp_id"]] = r["campaign_id"]
        shown.setdefault(r["campaign_id"], 0)
        shown[r["campaign_id"]] += inside(r["ts"])

    first = {}                                         # 3. the earliest click of each impression, before looking at the window
    for c in clicks:
        i = c["imp_id"]
        if i in campaign_of and (i not in first or datetime.fromisoformat(c["ts"]) < datetime.fromisoformat(first[i])): first[i] = c["ts"]

    clicked = {}
    for i, ts in first.items():                        # 4. count these clicks if they lie inside the window
        if inside(ts): clicked[campaign_of[i]] = clicked.get(campaign_of[i], 0) + 1
    return [(k, n, clicked.get(k, 0), round(clicked.get(k, 0) / n, 4) if n else 0.0) for k, n in sorted(shown.items())]

imps = [dict(imp_id="i1", campaign_id="A", ts="2026-03-02T10:00:00"), dict(imp_id="i2", campaign_id="A", ts="2026-03-02T11:00:00"),
        dict(imp_id="i3", campaign_id="B", ts="2026-03-02T12:00:00"), dict(imp_id="i3", campaign_id="B", ts="2026-03-02T12:00:00")]
clks = [dict(imp_id="i1", ts="2026-03-02T10:06:00"), dict(imp_id="i1", ts="2026-03-02T10:05:00"), dict(imp_id="unknown", ts="2026-03-02T10:07:00")]
assert campaign_ctr(imps, clks, "2026-03-02T13:00:00") == [("A", 2, 1, 0.5), ("B", 1, 0, 0.0)]
assert campaign_ctr([], [], "2026-03-02T13:00:00") == []
# The first click lies before the window, a repeated one inside. The repeated one must not count.
assert campaign_ctr(imps, clks, "2026-03-03T10:05:30") == [("A", 1, 0, 0.0), ("B", 1, 0, 0.0)]
print(campaign_ctr(imps, clks, "2026-03-02T13:00:00"))
```

The third test is the important one. It checks exactly the case with the first click before the window. In an interview, proposing this test yourself shows that you have understood the problem.

If the events arrive as an endless stream instead of a list, the same ideas apply with bounded memory. One keeps the displays and the first clicks of the last 24 hours in dictionaries and a queue ordered by time. When a new event arrives, one first removes from the front of the queue everything that has become too old and corrects the counts, and then adds the new event. If events may be up to ten minutes late, one waits ten minutes before a count is declared final, or one publishes a preliminary count and corrects it. A click can also arrive before its display. Then it is put aside and looked up again when the display comes.

### The same in SQL, and a join with two clocks

In a company, such tables are usually built in a database. The next program uses SQLite, which is part of Python, so you can run it as it is. The first query answers a second task reported from Roblox: for each day and campaign, the number of displays, the number of paid clicks and the income per 1,000 displays, where each advertising request pays for its first click only.

The central tool is `ROW_NUMBER()`. It divides the rows into groups (`PARTITION BY`: one group for each request and type of event), sorts each group (`ORDER BY`: from old to new), and numbers the rows. Keeping only number 1 leaves the earliest click of each request and, at the same time, removes repeated deliveries. The second trick is `NULLIF(..., 0)`. A day can have a click but no display, if the display was shortly before midnight and the click shortly after. Division by zero would then stop the query. `NULLIF` turns the zero into “unknown”, the division gives “unknown”, and `COALESCE` turns this into the agreed value 0.

The second query looks up the price of a product for each decision, as it was known at that time. The shoe cost 10 from hour 8 on, and this was known from hour 9 on. At hour 9 the price was changed to 12, but the change reached our database only at hour 11. For a decision at hour 10, the right answer is 10. The 12 was already valid in the shop, but our system did not know it. This is why the query has two conditions, one for each clock.

```python
import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE ad_events(event_id TEXT, dt TEXT, event_time TEXT, ad_request_id TEXT, campaign_id INT, event_type TEXT, revenue_cents INT);
INSERT INTO ad_events VALUES
 ('e1','2026-03-01','2026-03-01T10:00','r1',1,'impression',0),
 ('e2','2026-03-01','2026-03-01T10:02','r1',1,'click',50),      -- the click that is paid
 ('e3','2026-03-01','2026-03-01T10:03','r1',1,'click',70),      -- a second click on the same request: ignored
 ('e2','2026-03-01','2026-03-01T10:02','r1',1,'click',50),      -- the first click, delivered twice
 ('e4','2026-03-01','2026-03-01T11:00','r2',1,'impression',0),
 ('e5','2026-03-02','2026-03-02T00:01','r3',1,'click',30);      -- a click on a day without an impression
CREATE TABLE prices(product TEXT, price INT, valid_from INT, known_at INT);
INSERT INTO prices VALUES ('shoe',10,8,9),('shoe',12,9,11);
CREATE TABLE decisions(id INT, product TEXT, t INT); INSERT INTO decisions VALUES (1,'shoe',10),(2,'shoe',11),(3,'boot',10);
""")
daily = """
WITH ranked AS (                         -- number the events of each request and type from old to new
  SELECT *, ROW_NUMBER() OVER (PARTITION BY ad_request_id, event_type ORDER BY event_time, event_id) AS nr FROM ad_events),
one AS (SELECT * FROM ranked WHERE nr = 1)  -- keep one impression and one click per request
SELECT dt, campaign_id,
       SUM(event_type = 'impression') AS shown, SUM(event_type = 'click') AS clicked,
       COALESCE(1.0 * SUM(event_type = 'click') / NULLIF(SUM(event_type = 'impression'), 0), 0) AS ctr,
       COALESCE(10.0 * SUM(CASE WHEN event_type = 'click' THEN revenue_cents ELSE 0 END) / NULLIF(SUM(event_type = 'impression'), 0), 0) AS rpm
FROM one GROUP BY dt, campaign_id ORDER BY dt"""
rows = db.execute(daily).fetchall(); print(rows)
assert rows == [("2026-03-01", 1, 2, 1, 0.5, 250.0), ("2026-03-02", 1, 0, 1, 0, 0)]

as_of = """
SELECT d.id, d.t, (SELECT p.price FROM prices p
                   WHERE p.product = d.product AND p.valid_from <= d.t AND p.known_at <= d.t   -- both clocks
                   ORDER BY p.valid_from DESC LIMIT 1) AS price
FROM decisions d ORDER BY d.id"""
print(db.execute(as_of).fetchall())
assert db.execute(as_of).fetchall() == [(1, 10, 10), (2, 11, 12), (3, 10, None)]
```

Such a lookup of “the newest value not after a certain time” is called an **as-of join** or a point-in-time join. In a large system it is not done with a separate search for each decision, as here. One sorts decisions and prices by product and time and goes through both lists together, remembering the latest known price. The result is the same.

## Constructing labels

### A label is a question about the future

At the time $t$, the system shows a product. The label for this row is the answer to a question about what happens afterwards, for example “was the product bought within seven days?”. If we write $\Delta$ for the length of the waiting time, the label depends on all events with a time later than $t$ and at most $t+\Delta$. The inputs, in contrast, may depend only on events before $t$. The time $t$ is the border between the two, and most of the mistakes in this chapter come from events that end up on the wrong side of it.

The waiting time $\Delta$ is a choice, and each choice costs something. With one day, the labels are ready quickly, but somebody who thinks about expensive shoes for three days and then buys them is recorded as “not bought”. With 60 days, almost every purchase is caught, but the newest rows that can be used are two months old, and many purchases after 50 days have nothing to do with the display any more. A practical way is to plot, for old displays, which share of all later purchases had happened after one day, two days, and so on. If 95 percent happen within seven days, seven days are a reasonable choice.

### What does a click mean?

There are two kinds of signals from people. **Explicit** ones are given on purpose: stars, a thumb, a complaint. They say clearly what is meant, but few people give them, and those who do are not typical. Somebody who is annoyed writes a review more often than somebody who is satisfied. **Implicit** signals arise as a side effect: clicks, purchases, the time spent on a page. There are a thousand times more of them, and each is ambiguous. Somebody clicks because the headline promised something and leaves after two seconds. Somebody does not click because the product was below the visible part of the screen.

So one makes labels more meaningful by combining signals. “Clicked and stayed for at least 30 seconds” excludes many disappointed clicks. “Bought and not returned within 30 days” is better than “bought”. For products that were not clicked, one can demand evidence that they were seen at all, for example that they were visible for at least one second, and leave out the others instead of counting them as rejected.

### Rare and frequent goals together

The shop wants purchases. But if 5 percent of the displays are clicked and only 0.5 percent lead to a purchase, there are ten times as many examples for clicks, and they arrive within minutes. A model for purchases alone learns slowly. A model for clicks alone learns quickly to do the wrong thing, namely to find attractive pictures.

One can use both with the simple rule $P(\text{buy})=P(\text{click})\cdot P(\text{buy}\mid\text{click})$. With our numbers, $P(\text{buy}\mid\text{click})=0.005/0.05=0.1$. It is tempting to train the second factor only on displays that were clicked, because only for them the question makes sense. But later the model is applied to *all* products, also to those that nobody clicks. Products that were clicked are special: they have better pictures, lower prices and stood higher on the page. The model would be used on cases of a kind that it has never seen.

The **entire-space model** (ESMM, Ma et al., 2018) avoids this. It has two outputs, one for the click and one for the purchase after a click, but it is trained with two labels that exist for *every* display: “was clicked” and “was clicked and bought”. The first output is compared with the first label. The *product* of the two outputs is compared with the second label. The factor $P(\text{buy}\mid\text{click})$ never gets a label of its own. It is determined indirectly, because it is the number by which the first output must be multiplied to give the second label. In this way it is trained on all displays, and the two tasks share their lower layers, so that the many clicks help the few purchases.

### Which display gets the credit?

We return to the shoes that were shown twice. For each display there should be one row in the training table, but the purchase should count only once. We need a rule for the credit, the **attribution**. A common one gives it to the last display of the same product to the same person before the purchase, if it was at most seven days earlier.

Now time enters. We number the days from the first display. The shoes are shown on day 0 and on day 4 and bought on day 6. The order arrives on day 8, twice, with the same number. When may we write the label of a display? After seven days, plus a reserve for late messages, say two days. So the label of the first display can be written on day 9 and that of the second on day 13.

On day 9 we build a table. It contains the first display. Its label must be 0, because the purchase belongs to the second one. But to know this, the program has to look at the second display, although this one does not get a row yet. A program that first removes all “unripe” displays and then distributes the credit sees only the first display and gives it the purchase. The row would be wrong, and it would remain wrong for ever. The rule is: use *everything* that is known for the distribution of the credit, and only then decide which rows are ready to be written.

```python
def attributed_labels(impressions, purchases, cutoff):
    # One shopper and product. IDs are unique, except for exact order replays.
    credited = set()
    for _, bought_at, arrived_at in set(purchases):
        if arrived_at > cutoff:
            continue
        eligible = [(shown_at, impression_id)
                    for impression_id, shown_at in impressions
                    if shown_at < bought_at <= shown_at + 7]
        if eligible:
            _, impression_id = max(eligible)
            credited.add(impression_id)
    return {impression_id: int(impression_id in credited)
            for impression_id, shown_at in impressions
            if shown_at + 7 + 2 <= cutoff}

impressions = [("early", 0), ("later", 4)]
purchase = ("order17", 6, 8)
assert attributed_labels(impressions, [purchase, purchase], 9) == {"early": 0}
assert attributed_labels(impressions, [purchase, purchase], 13) == {"early": 0, "later": 1}

# A purchase at the outcome deadline counts. One after it does not.
single = [("only", 4)]
assert attributed_labels(single, [("order18", 11, 13)], 13) == {"only": 1}
assert attributed_labels(single, [("order18", 12, 12)], 13) == {"only": 0}
assert attributed_labels(single, [("order18", 11, 14)], 13) == {"only": 0}
assert attributed_labels(single, [("order18", 11, 14)], 14) == {"only": 1}
```

The last two tests show what happens to an order that arrives after the reserve of two days. The table of day 13 must not change afterwards, because models have been trained with it and one wants to be able to repeat this. A later table, with a new number, may contain the corrected label. If this happens often, the reserve was too short. So count how many orders arrive after each number of days.

## Delayed and censored labels

### Why the newest rows lie

Suppose that 8 percent of the clicks lead to a purchase, and that the time between click and purchase has a mean of three days. Today we take all clicks of the last days and give the label 1 to those with a purchase and 0 to the others. For a click from two weeks ago, this is almost certainly right. For a click from this morning, it is almost certainly too early: the person may still buy tomorrow. The label 0 means “not bought” for the old one and “not bought *yet*” for the new one. In statistics, such an observation is called **censored**.

How large is the error? Let $p$ be the true probability of a purchase, and let $F(e)$ be the probability that a purchase, if it comes at all, comes within the first $e$ days. A click of age $e$ has the label 1 if both things happen: the person buys, and does so within $e$ days. So

```math
\mathbb E[\text{label}]=p\cdot F(e).
```

If the waiting time follows an exponential distribution with mean 3 days, then $F(e)=1-e^{-e/3}$. After one day, $F(1)=0.28$. Instead of 8 percent, we see 2.3 percent. After seven days we see 7.2 percent, and after 14 days 7.9. The newest rows are the most wrong, and they are exactly those that we want for a model that should know the present.

### Wait, correct, or model

There are three ways to handle this, and it is worth understanding what each of them costs.

**Waiting** means using only clicks that are at least $w$ days old. The error falls to $p\cdot(1-F(w))$, which becomes small quickly. But the model then describes the world of $w$ days ago. If the purchase rate rises by 2 percent per day, two weeks of waiting mean a rate that is far too low again, for a different reason. So the total error is large for a very short waiting time, falls, and rises again. In the experiment below, where the rate rises by 2 percent per day, seven days are the best of the four tested values.

**Correcting** means using all clicks and taking into account which share of the purchases can already have been seen. An example: we have 1,000 clicks from each of the last three days, with ages of 1, 2 and 3 days, and the mean waiting time is 2 days. The shares are $F(1)=0.393$, $F(2)=0.632$ and $F(3)=0.777$. We have seen 20, 31 and 39 purchases, 90 in total. If all clicks had been fully observed, the expected number would be $3000p$. With the partial observation it is $1000\cdot(0.393+0.632+0.777)\thinspace p=1802p$. So we estimate $p=90/1802=5.0$ percent, while the naive calculation gives $90/3000=3.0$. In general, divide the number of purchases by the sum of the shares $F(e_i)$ over all clicks. The young clicks contribute little to this sum, which is right, because they carry little information.

The correction needs the distribution $F$. One obtains it from old clicks whose fate is known. It assumes that people today take as long to decide as people did then, and that the waiting time does not depend on things that also influence the purchase. If expensive products take longer, calculate $F$ separately for expensive and cheap ones.

```python
import numpy as np, math
# Estimating the conversion rate of the last 7 days of impressions when conversions arrive with an
# exponential delay (mean 3 days) and the rate drifts upward by 2% (relative) per day.
dl_rng = np.random.default_rng(7201)
dl_T, dl_per_day, dl_mean_delay = 40, 20_000, 3.0
def dl_p(day): return 0.04 * (1 + 0.02 * day)
def dl_once(w):
    days = np.arange(dl_T)
    est = {}
    target = dl_p(np.arange(dl_T - 7, dl_T) + 0.5).mean()
    pool = lambda lo, hi: np.concatenate([d + dl_rng.random(dl_per_day) for d in range(lo, hi)])
    # mature window: impressions from [T-w-7, T-w), labels observed by now treated as final
    t = pool(dl_T - w - 7, dl_T - w); conv = dl_rng.random(t.size) < dl_p(t)
    seen = conv & (t + dl_rng.exponential(dl_mean_delay, t.size) <= dl_T)
    est['mature'] = seen.mean()
    # most recent 7 days: naive (immature labels as negatives) and censoring-corrected
    t = pool(dl_T - 7, dl_T); conv = dl_rng.random(t.size) < dl_p(t)
    seen = conv & (t + dl_rng.exponential(dl_mean_delay, t.size) <= dl_T)
    F = -np.expm1(-(dl_T - t) / dl_mean_delay)           # P(delay <= elapsed time)
    est['naive'] = seen.mean(); est['corrected'] = seen.sum() / F.sum()
    return est, target
print(f"target: mean conversion rate of the last 7 days = {dl_once(0)[1]:.5f}")
for w in [0, 3, 7, 14]:
    runs = [dl_once(w) for _ in range(100)]
    e = np.array([r[0]['mature'] for r in runs]); tgt = runs[0][1]
    print(f"mature window w={w:2d} days: bias {e.mean() - tgt:+.5f}, rmse {np.sqrt(((e - tgt) ** 2).mean()):.5f}")
runs = [dl_once(0) for _ in range(100)]
for k in ['naive', 'corrected']:
    e = np.array([r[0][k] for r in runs]); tgt = runs[0][1]
    print(f"last 7 days, {k:9s}: bias {e.mean() - tgt:+.5f}, rmse {np.sqrt(((e - tgt) ** 2).mean()):.5f}")
```

In this experiment the true rate of the last seven days is 6.92 percent. The naive estimate is too low by 2.7 percentage points, which is 40 percent of the value. Waiting for 3, 7 or 14 days leaves errors of 1.2, 0.8 and 1.1 points. The correction has an error of 0.06 points.

**Modelling** goes one step further and learns the purchase rate and the waiting time together, separately for each kind of click. This is the idea of Chapelle (2014). For each click we write down the probability of what we have seen, in terms of the unknown quantities. Let $p$ be the probability of a purchase at some time and $\lambda$ the rate of the waiting time, so that its mean is $1/\lambda$ days.

If a purchase was seen after $d$ days, two things have happened: the person was a buyer, with probability $p$, and the waiting time was $d$, with density $\lambda e^{-\lambda d}$. The contribution is $p\thinspace\lambda e^{-\lambda d}$. If no purchase has been seen after $e$ days, there are two explanations. Either the person will never buy, with probability $1-p$, or the person will buy but later than $e$, with probability $p\thinspace e^{-\lambda e}$. The contribution is the sum:

```math
1-p+p\thinspace e^{-\lambda e}.
```

Take $p=0.3$ and $\lambda=0.5$ as an example, and three clicks. The first led to a purchase after one day: $0.3\cdot0.5\cdot e^{-0.5}=0.091$. The second is one day old and has no purchase: $0.7+0.3\cdot e^{-0.5}=0.882$. The third is six days old and has no purchase: $0.7+0.3\cdot e^{-3}=0.715$. Multiply the three numbers and look for the $p$ and $\lambda$ that make the product largest. This is maximum likelihood, as in Chapter 4. For a model with inputs, $p$ and $\lambda$ are outputs of the model that depend on the customer and the product.

The formula also says how much hope there is for an open click. For the second one, the probability of a later purchase is the share of the second explanation in the sum: $0.3\cdot e^{-0.5}/0.882=0.21$. For the third it is $0.3\cdot e^{-3}/0.715=0.02$. So the same label “0” means something quite different for the two, and the model takes this into account. The laboratory at the end of the chapter fits this model. It finds a rate of 7.97 percent where the truth is 8 and the naive value is 6.3, and a mean waiting time of 3.01 days.

Systems that are trained continuously use a variation. They first feed each click as “not bought” and feed it *again* as “bought” if a purchase arrives. This gives too many negative rows, and the weights in the training are chosen so that the error cancels (Ktena et al., 2019).

### Labels that never arrive

Waiting does not help if the system itself has prevented the observation. A bank blocks a payment, and nobody will ever know whether it was fraud. A shop has no size 42 left, and nobody will ever know how many pairs would have been sold. This is the problem of **selective labels**.

What can be said without further assumptions? Suppose that 90 percent of the payments were approved and 1 percent of them were fraud. For the blocked 10 percent, the share of fraud can be anything between 0 and 100 percent. So the share among all payments lies between $0.9\cdot0.01+0.1\cdot0=0.9$ percent and $0.9\cdot0.01+0.1\cdot1=10.9$ percent. The width of the interval is exactly the share of cases without an observation. These are the bounds of Manski (1989). They are wide, but they are honest: everything narrower rests on an additional assumption.

The best additional information is a small experiment. Let the system approve a payment that it would block with a probability of 5 percent, and write this probability down. Among 1,000 such payments, about 50 are approved, and we learn their fate. Suppose that 10 of them are fraud. Each of the 50 stands for 20 payments, because $1/0.05=20$. So the estimate is $10\cdot20=200$ frauds among 1,000, or 20 percent. The share among all payments is then $0.9\cdot0.01+0.1\cdot0.20=2.9$ percent.

Why is this weighting correct? Let $D_i$ be 1 if payment $i$ was approved and 0 otherwise, let $\pi_i$ be the probability with which it was approved, and let $Y_i$ be 1 for fraud. We form the average of $D_iY_i/\pi_i$ over all payments. For a single payment, the expected value over the random approval is $\pi_i\cdot Y_i/\pi_i+(1-\pi_i)\cdot0=Y_i$. So on average each payment contributes its true value, whether we happened to see it or not. This method is called **inverse propensity weighting**, and it will come back in the next section. It needs $\pi_i>0$ for every payment. If some kind of payment is *never* approved, no weight can replace the missing observation. This condition has a name, **positivity**, and one should mention it whenever such weights come up in an interview.

The experiment costs money, because some fraud passes. The price can be calculated in advance: with 5 percent of the blocked 10 percent, 0.5 percent of the payments pass although they look suspicious, and a limit for the amount keeps the damage small. In the program, exploration with 1, 5 and 20 percent gives the right share of fraud on average each time. The spread of the estimate falls from 0.35 to 0.15 and 0.10 percentage points.

```python
# Selective labels. A deployed fraud policy declines transactions whose score exceeds a threshold, so
# fraud outcomes exist only for approved ones. Goal: the fraud rate over ALL transactions, which a new,
# more permissive policy would face. Exploration approves a random fraction eps of would-be declines.
sl_rng = np.random.default_rng(7202)
def sl_once(eps, n=200_000):
    x = sl_rng.normal(0, 1, n)                                # risk feature seen by the model
    u = sl_rng.normal(0, 1, n)                                # risk the model does not see
    p = 1 / (1 + np.exp(-(-4.0 + 1.5 * x + 1.0 * u)))         # true fraud probability
    y = sl_rng.random(n) < p
    declined = x > 1.2                                        # deployed policy
    explored = declined & (sl_rng.random(n) < eps)
    approved = ~declined | explored
    w = np.where(declined, 1 / max(eps, 1e-12), 1.0)          # inverse propensity of being approved
    naive = y[~declined].mean()
    lo = y[~declined].sum() / n                               # Manski: declined all legitimate ...
    hi = (y[~declined].sum() + declined.sum()) / n            # ... or all fraudulent
    ipw = (w * y * approved).sum() / n if eps > 0 else float('nan')
    return y.mean(), naive, lo, hi, ipw, declined.mean()
truth, naive, lo, hi, _, dec = sl_once(0.0)
print(f"declined share {dec:.3f}; true fraud rate {truth:.4f}; naive (approved only) {naive:.4f}; "
      f"bounds without assumptions [{lo:.4f}, {hi:.4f}]")
for eps in [0.01, 0.05, 0.2]:
    runs = np.array([sl_once(eps) for _ in range(50)]); est = runs[:, 4]
    print(f"exploration eps={eps:4.2f}: IPW estimate mean {est.mean():.4f} (true rate averaged over runs {runs[:, 0].mean():.4f}), "
          f"std {est.std():.4f}; "
          f"cost: {eps * dec:.4f} of all transactions approved despite a decline decision")
# Missing at random given x? Fit the fraud rate as a function of x on approved data and extrapolate.
x = sl_rng.normal(0, 1, 200_000); u = sl_rng.normal(0, 1, 200_000)
y = sl_rng.random(x.size) < 1 / (1 + np.exp(-(-4.0 + 1.5 * x + u)))
m = x <= 1.2
A = np.c_[np.ones(m.sum()), x[m]]; beta = np.zeros(2)
for _ in range(50):                                            # logistic regression by Newton's method
    q = 1 / (1 + np.exp(-A @ beta)); H = A.T @ (A * (q * (1 - q))[:, None])
    beta += np.linalg.solve(H, A.T @ (y[m] - q))
pred = 1 / (1 + np.exp(-(beta[0] + beta[1] * x)))
print(f"model fitted on approved data, extrapolated to declined: predicted fraud rate there {pred[~m].mean():.4f}, "
      f"true {y[~m].mean():.4f}")
```

If even a small experiment is impossible, one can look for a **substitute** for the missing result. What did the blocked customers do afterwards? Did they pay in another way, and was that fraud? Do other banks report the same card? Such substitutes help, but each brings its own question of whether it really measures the same thing.

There is one more case in which the missing results can be calculated: if the decision depended *only* on columns that are stored, and if similar payments were sometimes approved and sometimes blocked. Then the approved ones among similar payments stand for the blocked ones. With a fixed limit (“everything above 0.9 is blocked”), this fails exactly where it is needed, because above the limit nothing was ever approved. A model that is fitted below the limit can be extended beyond it, but only as far as one believes that the curve continues in the same way. In the program, this extension predicts 25.0 percent fraud among the blocked payments, and the truth is 23.2. Here it went well, because the invented world follows the same formula as the model.

Without an experiment, one can compare an old rule and a new one only where the new one is *stricter*. If the new rule blocks a payment that the old one approved, its fate is known. If the new one approves something that the old one blocked, it is not.

## Biases introduced by the system's own decisions

### The place on the page

People look at the first result more often than at the tenth. So the first result gets more clicks even if it is not better. If a model learns from these clicks, it learns that the products which the old system placed at the top are good, and it places them at the top again. The old order confirms itself. This is **position bias**.

To remove it, we need a model of how clicks come about. The simplest one, the **examination hypothesis**, says that a click needs two things. The person must look at the place, and the product must be relevant to them. If the two are independent, the probabilities multiply:

```math
P(\text{click on product }i\text{ at place }k)=\theta_k\cdot\gamma_i,
```

where $\theta_k$ is the probability that the place $k$ is looked at, and $\gamma_i$ is the probability that product $i$ is clicked once it has been seen. We set $\theta_1=1$, because only the products matter. A product at place 1 with a click rate of 10 percent then has $\gamma=0.10$. A product at place 5 with a click rate of 6 percent and $\theta_5=0.3$ has $\gamma=0.06/0.3=0.20$. It is twice as attractive, although it was clicked less.

Where do we get the numbers $\theta_k$ from? We cannot simply compare the average click rates of the places, because the products at the top *are* better on average. We must compare the *same product* at different places. For such a product, the ratio of the click rates is $\theta_k\gamma_i/(\theta_1\gamma_i)=\theta_k$, and the unknown $\gamma_i$ has vanished. For this, the same product must appear at both places, and a fixed ranking does not do that. So in a small part of the traffic one exchanges the product at place 1 with one at a random place. This disturbs users a little and gives the needed comparison.

With the $\theta_k$ in hand, the correction is again a weighting by the inverse probability. Each click at place $k$ counts $1/\theta_k$. A click at place 5 counts 3.3, because for each person who looked at this place and clicked, there are 3.3 people who would have clicked if they had all looked. The next program simulates such a shop, estimates the $\theta_k$ from the exchanged pages, and applies the weights. Its second part belongs to the section on leakage below.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
pb_rng = np.random.default_rng(7210)
# 200 products with a hidden relevance. An old ranking shows ten of them; people look at lower places less often.
pb_rel = pb_rng.beta(2, 8, 200); pb_old = pb_rel + pb_rng.normal(0, .12, 200); pb_look = 1 / np.arange(1, 11) ** 0.8
def pb_log(pages, swap):
    shown = np.array([np.argsort(-(pb_old + pb_rng.normal(0, .05, 200)))[:10] for _ in range(pages)])
    if swap:                                           # in this part of the traffic, place 1 changes places with a random one
        j = pb_rng.integers(0, 10, pages); a = np.arange(pages); shown[a, 0], shown[a, j] = shown[a, j].copy(), shown[a, 0].copy()
    return shown, pb_rng.random(shown.shape) < pb_look * pb_rel[shown]
s_shown, s_click = pb_log(40_000, True); shown, click = pb_log(200_000, False)
# Thanks to the exchanges, many products are seen at place 1 and at place k. For the same product, the ratio of the
# two click rates is the ratio of the two probabilities of looking, because its relevance cancels.
count = np.array([np.bincount(s_shown[:, k], minlength=200) for k in range(10)])
rate = np.array([[s_click[s_shown[:, k] == i, k].mean() if count[k, i] > 30 else np.nan for i in range(200)] for k in range(10)])
both = ~np.isnan(rate); look = np.array([np.sum(count[k][both[k] & both[0]] * rate[k][both[k] & both[0]]) / np.sum(count[k][both[k] & both[0]] * rate[0][both[k] & both[0]]) for k in range(10)])
print("probability of looking, true     ", pb_look.round(2)); print("probability of looking, estimated", look.round(2))
views = np.bincount(shown.ravel(), minlength=200); ok = views > 2000
raw = np.bincount(shown.ravel(), click.ravel(), 200) / np.maximum(views, 1)
fair = np.bincount(shown.ravel(), (click / look).ravel(), 200) / np.maximum(views, 1)
corr = lambda a: np.corrcoef(a[ok], pb_rel[ok])[0, 1]
print(f"{ok.sum()} products; correlation with the true relevance: raw click rate {corr(raw):.2f}, weighted by 1/looking {corr(fair):.2f}")

# Leakage by choosing the inputs before the split: 100 patients, 5,000 random columns, a random result.
lk_rng = np.random.default_rng(7211); aucs = {"chosen on all data": [], "chosen inside each fold": []}
for _ in range(20):
    X = lk_rng.normal(size=(100, 5000)); y = np.repeat([0, 1], 50); lk_rng.shuffle(y); fold = np.arange(100) % 5
    best = lambda r: np.argsort(-np.abs((X[r] * (y[r] - y[r].mean())[:, None]).mean(0)))[:20]
    for name in aucs:
        p = np.zeros(100)
        for f in range(5):
            tr, te = fold != f, fold == f; c = best(np.arange(100) if name == "chosen on all data" else np.where(tr)[0])
            p[te] = LogisticRegression(max_iter=300).fit(X[tr][:, c], y[tr]).predict_proba(X[te][:, c])[:, 1]
        aucs[name].append(roc_auc_score(y, p))
print({k: round(float(np.mean(v)), 2) for k, v in aucs.items()}, "(the truth is 0.50)")
```

The estimated probabilities agree with the true ones to within 0.01. The raw click rate of a product has a correlation of 0.61 with its true relevance, and the weighted one 0.99. The model behind the correction is simple, and reality deviates from it. For example, people trust the first result and click on it even if it does not fit. So test the corrected ranking in an experiment with real users.

### Other forms of the same problem

**Exposure bias** is the extreme case of position bias: products that were never shown have no data at all. No weighting helps here, because their probability of being shown was zero. They need a guaranteed number of displays from time to time.

**Selection bias** is the general name for all cases in which the chance of getting into the table is related to the result. A model for fraud that is trained on payments that somebody has *checked* learns from suspicious payments only, because only those were checked. It has no idea what normal payments look like and raises an alarm for harmless things that never appeared in its training.

**Survivorship bias** is the case in which only those who remain are observed. A study asks active users why they like the product. Those who were disappointed have left and are not asked. In a famous example from the Second World War, the statistician Abraham Wald pointed out that armour should be added where the *returning* aeroplanes had no holes, because aeroplanes that were hit there had not returned.

The general tool for all situations in which we know the probabilities is the one from above. If the old system chose action $a$ with probability $\mu(a\mid x)$ and we would like to know how a new system with the probabilities $\pi(a\mid x)$ would have done, we weight each recorded result by $\pi(a\mid x)/\mu(a\mid x)$. Chapter 96 works through an example. For this chapter, the conclusion is about logging: store the probabilities, because they cannot be reconstructed later, and let a small part of the decisions be random, because a system that never varies cannot be corrected.

## Negative examples and negative sampling

### Against what should the model compare?

A model that searches for suitable products learns from pairs of a customer and a product. The positive pairs are clear: the products that the customer has bought. But what are the negative ones? The customer has not bought ten million other products, and for almost all of them we do not know why. We must choose some as counterexamples, and this choice decides which distinctions the model learns.

**Random products** are easy to get. For somebody who is looking for a “wireless gaming mouse”, a random product is a kitchen chair. The model learns quickly that chairs are wrong, and after that these examples teach it nothing more. It still cannot tell a wireless mouse from a mouse with a cable.

**Hard negatives** are products that the current model considers good and that were not chosen, such as the mouse with a cable. They teach the fine distinctions. But they are dangerous, because some of them are not wrong at all. The customer may have wanted either of two mice and could buy only one. If the model is punished for finding the second one, it becomes worse. One therefore leaves out the very best few, uses the ranking of a slightly older model, or lets a stronger model check the examples. One also mixes them with random ones, because a model that sees only hard negatives forgets that kitchen chairs are wrong too.

**Displayed but not clicked** products are the natural negatives for a ranking model, because later it must sort exactly such products. They carry the position bias from the last section.

This leads to a general principle. Each stage of a system should be trained on examples that look like its later inputs. The first stage selects a few hundred from ten million products, so it needs random negatives. The ranking stage gets only the selected ones, so it needs negatives that have passed the first stage.

### Negatives from the same batch

There is a trick that gives negatives for free. In the training, one processes, say, 1,000 pairs of customer and bought product at once. For each customer, the 999 products of the *others* serve as negatives. Their vectors have been calculated anyway. For customer $i$, let $s_{ij}$ be the score of product $j$. The loss is

```math
L_i=-\ln\frac{e^{s_{ii}/\tau}}{\sum_je^{s_{ij}/\tau}}.
```

This is the usual cross-entropy for the question “which of the 1,000 products did customer $i$ buy?”. The number $\tau$, the temperature, determines how strongly differences between the scores count. An example with three products, $\tau=1$ and the scores 2 for the right one and 1 and 0 for the others: the fraction is $7.39/(7.39+2.72+1)=0.665$, and the loss is 0.41.

The trick has a flaw. Popular products are bought often, so they appear in many batches, and there they serve as negatives for everybody else. The model learns to give them low scores, just because they are popular.

We can calculate what the model learns. Consider one customer $u$ and the products in the batch. One of them is the bought product, drawn from the distribution $p(v\mid u)$ that we want to learn. The others are drawn from the general popularity $Q(v)$. We see the products and ask how probable it is that product $j$ is the bought one. If it is, then $j$ was drawn from $p$ and all others from $Q$. The probability of this is $p(v_j\mid u)\prod_{i\ne j}Q(v_i)$. Write the product over *all* $i$ and divide by the one factor too many:

```math
p(v_j\mid u)\prod_{i\ne j}Q(v_i)=\frac{p(v_j\mid u)}{Q(v_j)}\cdot\prod_iQ(v_i).
```

The last product is the same for every $j$. So the right answer is proportional to $p(v_j\mid u)/Q(v_j)$, and the best score is $\ln p(v_j\mid u)-\ln Q(v_j)$ plus a constant. The model does not learn how likely a product is for this customer, but how much *more* likely it is than for the average person.

Take a customer who buys a popular song with probability 0.10 and a rare one with 0.02. In the batches they have the shares 0.05 and 0.001. The ratios are 2 and 20. The model prefers the rare song by far, although the customer would choose the popular one five times as often. The cure is to subtract $\ln Q(v_j)$ from each score *during the training*, inside the loss. Then the score itself must become $\ln p(v_j\mid u)$ for the difference to be right. This is the **logQ correction**. In use, one takes the score without the subtraction. The shares $Q$ are estimated by counting how often each product appears in the batches.

If the same product, or another product that customer $i$ has bought, appears elsewhere in the batch, it would be a false negative. Set its score to minus infinity in this row, so that it drops out of the sum.

## Class imbalance and the calibration correction

### Leaving out negatives

Out of 1,001 million displays, one million led to a purchase. For the training, a thousand negatives for each positive are far more than needed, because most of them say the same. One keeps all positives and a random 1 percent of the negatives, so ten million. The table is now almost a hundred times smaller, and the training is accordingly cheaper.

But the world in this table is different. The share of purchases was 0.1 percent, and in the table it is $1/11=9.1$ percent. A model that is trained on it will predict probabilities that are much too high. How can we convert them back?

Let $p$ be the true probability of a positive for certain inputs, and let $w$ be the share of the negatives that were kept. Imagine many cases with these inputs. A share $p$ of them is positive, and all of these are kept. A share $1-p$ is negative, and of these $w(1-p)$ are kept. So among the kept cases, the share of positives is

```math
q=\frac p{p+w(1-p)}.
```

This is what the model learns. To invert the formula, look at the odds, the ratio of the probability to its opposite. Among the kept cases they are $q/(1-q)=p/(w(1-p))$. Leaving out negatives has multiplied the odds by $1/w$, and nothing else. So multiply by $w$ to get back:

```math
\frac p{1-p}=w\cdot\frac q{1-q}\quad\Longrightarrow\quad p=\frac{wq}{1-q+wq}.
```

With $w=0.01$ and $q=0.2$, the odds are $0.2/0.8=0.25$. Multiplied by 0.01 they are 0.0025, so $p=0.0025/1.0025=0.249$ percent. For a logistic model, whose output before the final function is the logarithm of the odds, one simply adds $\ln w=-4.6$ to this output.

Two consequences are worth remembering. The *order* of the cases does not change, because multiplying odds by a constant keeps their order. So measures such as the AUC show nothing, even if the correction was forgotten. And every use of the *number* is wrong without the correction. In an auction for advertisements, where the bid is multiplied by the click probability, a true rate of 1 percent would be reported as 50 percent.

```python
import numpy as np, pandas as pd
from scipy.optimize import minimize
rng = np.random.default_rng(4)

# 1. Negative downsampling and the prior correction p = wq / (1 - q + wq).
n = 400_000
x = rng.normal(size=n)
p_true = 1 / (1 + np.exp(-(-6.0 + 1.5 * x)))           # rare positives, about 0.5%
y = rng.random(n) < p_true
w = 0.02
keep = y | (rng.random(n) < w)
from sklearn.linear_model import LogisticRegression
model = LogisticRegression(C=1e6, max_iter=1000).fit(x[keep, None], y[keep])
q = model.predict_proba(x[:, None])[:, 1]
p_corrected = w * q / (1 - q + w * q)
print(f"base rate {y.mean():.4f}; mean prediction: downsampled {q.mean():.4f}, corrected {p_corrected.mean():.4f}")
print(f"intercept {model.intercept_[0]:.2f} vs true -6.00 + ln(1/w) = {-6 + np.log(1/w):.2f}")
assert abs(p_corrected.mean() - y.mean()) < 0.1 * y.mean()
```

In the program, 2 percent of the negatives are kept. The mean prediction is 18 percent instead of the true 0.7. After the correction it is 0.7. The constant of the logistic model has moved by almost exactly $\ln(1/0.02)=3.9$.

The formula assumes that each negative is kept with the *same* probability. If one keeps more of the negatives that the model finds difficult, $w$ is different for each row. Then store $w$ in the row and give each negative the weight $1/w$ in the loss, so that the few that were kept stand for those that were not. Store the value of $w$ with the table in any case and never write it as a constant into the program of the service. The day on which somebody changes the share from 1 to 2 percent would otherwise make all prices wrong.

### Weights and other methods

Instead of leaving out rows, one can give the rare class a larger weight in the loss. If each positive counts 100 times, the model sees odds that are 100 times too large, and the same correction applies. The training is not cheaper, but no information is lost.

**Focal loss** gives small weights to examples that the model already gets right. With $p_t$ for the probability that it gives to the true class, the loss is $-(1-p_t)^2\ln p_t$. For an easy example with $p_t=0.9$, the usual loss is 0.105, and the factor $0.1^2$ reduces it to 0.001. For a hard one with $p_t=0.1$, the usual loss is 2.30, and the factor 0.81 leaves 1.87. So the ratio between hard and easy grows from 22 to about 1,800. It was invented for finding objects in pictures, where almost every place shows background. The predicted probabilities are no longer right after this, and there is no simple formula to repair them. One must calibrate on fresh data (Chapter 11).

**Copying** the rare examples has a similar effect as weights. **Inventing** new ones by mixing two similar rare examples (SMOTE) can help for tables with few columns and rarely helps for large models. If one copies or invents, this must happen *after* the division into training and test data. Otherwise copies of the same case lie on both sides.

Whatever the method, the test data keep their natural mixture. Otherwise the measured precision describes a world that does not exist.

## Human annotation and weak supervision

### When people must decide

Whether a text violates the rules of a platform, whether a spot on an X-ray is a tumour, or which of two answers of an assistant is better cannot be read from clicks. People have to look at the cases and decide. This work is a small factory of its own, with instructions, quality checks and costs.

Everything begins with the **instruction**. It says what counts and what does not, and above all it contains examples of the difficult cases. “Mark insults” sounds clear until somebody has to decide about irony among friends. Each version of the instruction gets a number, and each label carries this number, because labels that were made under different instructions are different labels, even if they have the same name.

To see whether the instruction is clear, give some cases to two people independently and compare. The simplest measure is the share of equal decisions. It is misleading when one answer is much more frequent. Suppose that 3 percent of the texts are violations and that two people answer “no” every time without reading. They agree in 100 percent of the cases and have done nothing.

**Cohen's kappa** compares the agreement with what chance alone would produce. An example: two people judge 1,000 texts. The first marks 100 of them and the second 120. They agree on 900 texts. The observed agreement is $p_o=0.90$. How much would we expect if both marked the same numbers of texts but at random? Both would say “yes” in $0.10\cdot0.12=1.2$ percent of the cases and both “no” in $0.90\cdot0.88=79.2$ percent, together $p_e=80.4$ percent. So of the possible improvement over chance, $1-0.804=0.196$, they have achieved $0.90-0.804=0.096$. The ratio is

```math
\kappa=\frac{p_o-p_e}{1-p_e}=\frac{0.096}{0.196}=0.49.
```

A kappa of 1 means complete agreement and 0 means no better than chance. The value 0.49, which looks so different from the 90 percent, says that the two often disagree on the cases that matter. The right reaction is usually not to buy more labels but to look at the disagreements together and to improve the instruction.

### Aggregating annotators, and correcting rates measured with noisy labels

If five people have judged a case, one can take the majority. But this treats a careful person and a careless one alike. Can we find out who is careful without knowing the truth? Surprisingly, yes. Somebody who usually agrees with the others is probably careful, and somebody whose answers have nothing to do with those of the others is probably guessing.

The **Dawid–Skene model** (1979) turns this into a calculation. It describes each person by two numbers: with which probability do they say “yes” when “yes” is true (the sensitivity), and with which probability do they say “no” when “no” is true (the specificity)? It assumes that the people make their mistakes independently of each other. Then it alternates between two steps.

In the first step, the abilities are taken as known, and the probability of the truth is calculated for each case by Bayes' rule. Suppose that 20 percent of all cases are “yes”. Person A has a sensitivity of 0.90 and a specificity of 0.95. Person B has 0.60 and 0.60, and person C has 0.55 and 0.50. So B and C are almost guessing. A says “yes”, B and C say “no”. The majority is “no”. For the calculation we multiply for each possible truth. If the truth is “yes”: $0.20\cdot0.90\cdot0.40\cdot0.45=0.0324$. If the truth is “no”: $0.80\cdot0.05\cdot0.60\cdot0.50=0.0120$. So the probability of “yes” is $0.0324/(0.0324+0.0120)=73$ percent. One reliable voice outweighs two unreliable ones.

In the second step, these probabilities are taken as if they were the truth, and the abilities are calculated again. For the sensitivity of A, add up the probabilities of “yes” over all cases in which A said “yes”, and divide by the sum over all cases. With the new abilities, the first step is repeated, and so on, until nothing changes any more. This alternation is the **EM algorithm** from Chapter 10. One starts with the shares of the votes as first probabilities.

```python
# Aggregating five annotators on a binary task (prevalence 0.2) with the Dawid-Skene model, fitted by EM.
ds_rng = np.random.default_rng(7203)
ds_n = 5000
ds_truth = ds_rng.random(ds_n) < 0.2
ds_sens = np.array([0.90, 0.85, 0.80, 0.60, 0.55])         # P(says 1 | truth 1)
ds_spec = np.array([0.95, 0.90, 0.85, 0.60, 0.50])         # P(says 0 | truth 0); the last two are near-random
L = np.where(ds_truth[:, None], ds_rng.random((ds_n, 5)) < ds_sens, ds_rng.random((ds_n, 5)) >= ds_spec).astype(float)
def dawid_skene(L, iters=100):
    q = L.mean(axis=1)                                       # start from the vote share
    for _ in range(iters):
        pi = q.mean()
        se = (q[:, None] * L).sum(0) / q.sum()               # M-step: sensitivity and specificity
        sp = ((1 - q)[:, None] * (1 - L)).sum(0) / (1 - q).sum()
        l1 = np.log(pi) + (L * np.log(se) + (1 - L) * np.log(1 - se)).sum(1)       # E-step
        l0 = np.log(1 - pi) + ((1 - L) * np.log(sp) + L * np.log(1 - sp)).sum(1)
        q = 1 / (1 + np.exp(l0 - l1))
    return q, pi, se, sp
q, pi, se, sp = dawid_skene(L)
vote = L.mean(axis=1) > 0.5
print(f"majority vote accuracy {np.mean(vote == ds_truth):.4f}; Dawid-Skene accuracy {np.mean((q > 0.5) == ds_truth):.4f}")
print(f"prevalence: truth {ds_truth.mean():.4f}, vote share {vote.mean():.4f}, Dawid-Skene {pi:.4f}")
print("estimated sensitivity", np.round(se, 3), "specificity", np.round(sp, 3))
# Rogan-Gladen: one annotator labels everything; correct its positive rate with sensitivity and specificity
# measured on a 300-item gold set.
gold = ds_rng.choice(ds_n, 300, replace=False)
a = 2                                                        # annotator with sens 0.80, spec 0.85
se_g = L[gold, a][ds_truth[gold]].mean(); sp_g = 1 - L[gold, a][~ds_truth[gold]].mean()
raw = L[:, a].mean()
print(f"annotator {a}: raw positive rate {raw:.4f}; Rogan-Gladen corrected {(raw + sp_g - 1) / (se_g + sp_g - 1):.4f} "
      f"(gold-set sens {se_g:.3f}, spec {sp_g:.3f}); truth {ds_truth.mean():.4f}")
```

In the program there are five people, and two of them almost guess. The majority is right in 92.4 percent of the cases and the model in 97.1. It also recognizes the abilities of all five with an error of about 0.03.

The method has two conditions. There must be at least three people per case who are better than guessing. Otherwise “yes” and “no” could be exchanged in all calculations with the same result. And the mistakes must be independent. If all five have misunderstood the instruction in the same way, they agree with each other, and the model believes them.

**The share of positives.** Mistakes also distort counts. A person with a sensitivity of 0.80 and a specificity of 0.85 marks cases of which 20 percent are really positive. They will mark $0.80\cdot0.20+0.15\cdot0.80=28$ percent. The many negative cases produce more false marks than the few positive ones lose. If the two abilities are known from cases with known truth, one can calculate back: $(0.28+0.85-1)/(0.80+0.85-1)=0.13/0.65=0.20$. This is the Rogan–Gladen formula, which Chapter 77 derives and uses for automatic judges.

**The measured quality of a model.** Suppose that 10 percent of the labels in a test set are wrong, independently of the model's mistakes. A model that is truly right in 95 percent of the cases agrees with the label if both are right, or if both are wrong (with two classes, two wrong answers are equal). This happens in $0.95\cdot0.90+0.05\cdot0.10=86$ percent. A second model that is truly right in 90 percent gets $0.90\cdot0.90+0.10\cdot0.10=82$. The real difference of 5 points has shrunk to 4. In general, with a share $\varepsilon$ of wrong labels, each difference is multiplied by $1-2\varepsilon$, and no model can be measured better than $1-\varepsilon$. For the test set, a few carefully checked labels are therefore worth more than many doubtful ones.

### How many labels are needed?

We want to know how often a filter is right, and we let people check $n$ random cases. If the true share is $p$, the measured share has the standard error $\sqrt{p(1-p)/n}$. With 95 percent probability, the measurement lies within 1.96 standard errors of the truth. If the distance should be at most $m$, we need

```math
1.96\sqrt{\frac{p(1-p)}n}\le m\quad\Longrightarrow\quad n\ge\frac{1.96^2\thinspace p(1-p)}{m^2}.
```

For $p=0.8$ and $m=0.03$ these are 683 cases. For a share near one half and $m=0.02$ it is 2,401. If nothing is known about $p$, use $0.5$, where $p(1-p)$ is largest. To halve the distance, four times as many are needed.

For *rare* cases one must be smarter. If one text in a thousand is a violation, 2,000 random texts contain two of them, and nothing can be said about the share that the filter finds. Then one draws more of the texts that the model considers suspicious and corrects the result by the known probabilities of being drawn, with the same weighting as for the blocked payments. Chapter 77 calculates an example.

### Which cases should be labelled first?

If the money suffices for 1,000 labels, random cases are not the best choice for the *training*. **Active learning** lets the model choose. It asks for labels where it is most uncertain, for example where its probability is near one half, or where several models disagree. A case with a probability of 0.99 would probably teach nothing. The danger is that the model asks for strange and unreadable cases, because it is uncertain there too, and that it asks for 50 almost equal cases. So one mixes in random ones and chooses cases that differ from each other. And the *test* set is always drawn at random, never by the model. A test set of difficult cases says nothing about the usual quality.

### Rules instead of labels

Sometimes an expert can write down rules faster than labels: “If the message contains the word *unsubscribe*, it is advertising.” “If the sender is in the address book, it is not.” Each rule covers only some cases, and each makes mistakes. The idea of **weak supervision** (Snorkel, 2017) is to let many such rules vote and to combine the votes according to their reliability.

How should three votes be combined? Suppose that the rules are right in 90, 70 and 60 percent of the cases and make mistakes independently, and that both answers are equally frequent. The first says “advertising”, the other two say “no”. By Bayes' rule, the odds for “advertising” are the product of the single odds: $\frac{0.9}{0.1}\cdot\frac{0.3}{0.7}\cdot\frac{0.4}{0.6}=9\cdot0.43\cdot0.67=2.57$. This is a probability of $2.57/3.57=72$ percent. In logarithms, each rule has the weight $\ln\frac a{1-a}$, where $a$ is its reliability: 2.20, 0.85 and 0.41. The reliabilities can be estimated from the agreement among the rules, as for people. Then a model is trained with these probabilities as labels. It can become better than the rules, because it also sees all the other words.

Rules that copy each other are the main danger. If five rules look for the same word in five spellings, they are not five independent witnesses. One should group them or measure how strongly they depend on each other.

### Language models as annotators

Today a large part of the labels for texts comes from language models. They cost a small fraction of the price of people, never get tired, and always follow the same instruction. For many simple questions, studies have found that they come close to the agreement of experts among themselves. But their mistakes are not like random slips. They are *systematic*, and this can do more damage than their number suggests.

Consider a study that compares two groups of texts, for example comments from two countries. We want to know in which group complaints are more frequent. In truth, there are 30 percent in both. The model recognizes 90 percent of the complaints in both groups. But it takes harmless comments for complaints in 5 percent of the cases in the first group and in 20 percent in the second, perhaps because the people there write more directly. It reports $0.9\cdot0.3+0.05\cdot0.7=30.5$ percent for the first and $0.9\cdot0.3+0.20\cdot0.7=41$ for the second. The study finds a difference of 10.5 points where there is none. And because 20,000 texts were labelled, the result looks extremely certain. More labels of the same kind make it even more certain and not less wrong.

The repair needs people, but not many. Let experts label a small random sample from each group. On this sample we know both labels and can calculate by how much the model is wrong *on average*. This difference is added to the average of the model over all texts:

```math
\hat p=\underbrace{\frac1N\sum_{\text{all }N}\text{model}}_{\text{precise but shifted}}+\underbrace{\frac1n\sum_{\text{sample of }n}(\text{expert}-\text{model})}_{\text{estimate of the shift}}.
```

Why is this right on average, whatever the model does? The average of “model” over the random sample is, in expectation, the same as over all texts. So the first and the last term cancel, and the average of the experts remains, which is the truth. The better the model, the smaller the differences in the second sum, and the smaller the uncertainty. This is the idea of prediction-powered inference (Angelopoulos et al., 2023) and, with a further refinement, of design-based supervised learning (Egami et al., 2023). The latter authors showed that conclusions can be seriously wrong even if the model is right in 80 to 90 percent of the cases.

```python
import numpy as np
ms_rng = np.random.default_rng(7212)
# Income is missing for three different reasons. True mean: 40. Older people earn more here.
ms_n = 200_000; age = ms_rng.uniform(20, 70, ms_n); income = 40 + 0.6 * (age - 45) + ms_rng.normal(0, 8, ms_n)
def report(name, gone):
    seen = ~gone; b = np.polyfit(age[seen], income[seen], 1)
    filled = np.where(seen, income, np.polyval(b, age))
    print(f"{name:34s} {gone.mean():.0%} missing: mean of the rest {income[seen].mean():5.1f}, filled in from the age {filled.mean():5.1f}")
report("by pure chance", ms_rng.random(ms_n) < 0.3)
report("young people answer less often", ms_rng.random(ms_n) < np.clip(0.9 - (age - 20) / 50, 0.05, 1))
report("rich people do not want to answer", ms_rng.random(ms_n) < np.clip((income - 30) / 40, 0, 0.9))

# Learning from one's own output. Each round estimates a mean from T values and creates T new ones.
T, rounds, reps = 100, 20, 4000
def generations(keep):
    m = ms_rng.normal(0, 1 / np.sqrt(T), reps); total = m.copy(); err = [np.mean(m ** 2) * T]
    for i in range(2, rounds + 1):
        new = m + ms_rng.normal(0, 1 / np.sqrt(T), reps)         # mean of T values made by the last model
        total += new; m = total / i if keep else new; err.append(np.mean(m ** 2) * T)
    return np.array(err)
a, b = generations(False), generations(True)
print("error in units of 1/T after 1, 5, 20 rounds: only the newest data", a[[0, 4, 19]].round(1), " all data kept", b[[0, 4, 19]].round(2),
      " theory", np.cumsum(1 / np.arange(1, 21) ** 2)[[0, 4, 19]].round(2))

# A language model labels 20,000 texts of two groups. Its mistakes depend on the group. People check 400 per group.
g = ms_rng.random(20_000) < 0.5; truth = ms_rng.random(20_000) < 0.30
machine = np.where(truth, ms_rng.random(20_000) < 0.90, ms_rng.random(20_000) < np.where(g, 0.20, 0.05))
est = {"machine only": [], "people only": [], "both": []}
for _ in range(1000):
    r = {}
    for k in (0, 1):
        ids = np.where(g == k)[0]; c = ms_rng.choice(ids, 400, replace=False)
        r[k] = machine[ids].mean(), truth[c].mean(), machine[ids].mean() + (truth[c].astype(float) - machine[c]).mean()
    for j, name in enumerate(est): est[name].append(r[1][j] - r[0][j])
print("difference between the groups (true value %.3f):" % (truth[g].mean() - truth[~g].mean()), {k: f"{np.mean(v):+.3f} +- {np.std(v):.3f}" for k, v in est.items()})
```

The last line of the output shows the case from above, with 20,000 texts and 400 checked by people in each group. The model alone reports a difference of 9.8 points. The experts alone find the truth on average, but with an uncertainty of 3.3 points. Both together also find the truth, with an uncertainty of 2.3 points. To reach this precision with experts alone, one would need twice as many of their labels. (The first two parts of the output belong to sections below.)

If the labels of a language model are used to *train* a smaller model, the same warning applies: the small model learns the systematic mistakes too. Store the version of the language model and the instruction with each label, check a random sample by hand, and compare the mistakes between groups.

## Leakage

### Knowing too much

A model for predicting cancellations is right in 95 percent of the cases in the test, and hardly better than guessing in use. When something is much better in the test than in reality, the reason is almost always **leakage**: during the training or the test, the model had access to information that it will not have when it is needed.

This is not a beginner's problem. Kapoor and Narayanan (2023) collected reviews from 17 scientific fields, from medicine to political science, in which such mistakes had been found. They affected 294 published papers. In one of their own examples, complicated models had appeared to predict civil wars much better than simple ones. After the leaks had been removed, the advantage had practically disappeared. We go through the kinds of leakage in the order in which they are most often met in practice.

### The future in the inputs

The first kind concerns **time**. For a payment on 5 May, the input “number of frauds with this card” is calculated from the whole table, which also contains the frauds of June. Or the average rating of a seller is taken from today's list, although the order was placed a year ago. Each input must be calculated from what was *known* at the time of the decision, and we have seen that “known” means the arrival time and not the event time.

Take a product whose price was changed twice. The price 10 is valid from hour 8 and was known from hour 9. The price 12 is valid from hour 9 and was known from hour 11. For a decision at hour 10, the training row must contain 10. Someone who looks only at the first clock gets 12, a value that the model could not have seen. The SQL query at the beginning of the chapter handles exactly this case.

A particularly well hidden form is an average that contains the row's own result. “Share of the purchases of this customer among their displays” includes the purchase that we want to predict. For a customer with a single display, the input *is* the label. Chapter 73 shows that even leaving out the row itself is not enough and explains the safe ways.

### The test data in the preparation

The second kind arises when something is calculated from *all* data before they are divided. This looks harmless, because “only the preparation” is concerned.

How bad it can be is shown by the second half of the program in the section “Biases introduced by the system's own decisions”, whose last line belongs here. There are 100 patients with 5,000 measured values each, and all values are pure chance. The label is chance too, so no model can be better than a coin, which means an AUC of 0.50. Now we choose the 20 values that are most strongly related to the label among all 100 patients. Among 5,000 random columns there are always some that fit the label by accident. Then we test a model with these 20 columns by cross-validation, carefully, with separate training and test patients. The AUC is 0.95. The accident that made us choose the columns also contains the test patients, so the test only confirms what we had looked for. If the columns are chosen anew inside each training part, the AUC is 0.48.

The rule is: *everything* that is learned from data belongs inside the training part. This includes the choice of columns, the mean values for filling gaps, the scaling, the invention of rare examples, and the choice of the model itself. In scikit-learn, one puts all these steps into a `Pipeline`, and the cross-validation repeats all of them for each part.

### Relatives on both sides

The third kind arises when rows in the training and in the test belong together. If a patient has ten images and they are distributed at random, some land in the training and some in the test. The model recognizes the *patient*, for example by an old scar, and not the disease. If the model should work for new patients, all images of one patient must be on the same side. If it should work for new hospitals, whole hospitals must be on one side. The question is always: what will be new when the model is used?

The simplest way to do this reliably is a calculated division. One forms a hash of the patient's number, a number between 0 and 1 that looks random but is always the same for the same patient. Below 0.1 means test, up to 0.2 validation, and everything else training. Nothing has to be stored, and a new image of an old patient automatically lands on the right side, even a year later. The function `part` in the program at the end of this chapter does this.

**Copies** are a special case. The same news article appears on 50 websites, the same photograph exists in three sizes. If one copy is in the training, the test asks for something learned by heart. So remove copies, also almost equal ones, *before* the division (Chapter 71).

### The past predicted from the future

For anything that develops over time, a random division is wrong. If displays from January to June are distributed at random, the model learns from June and is tested on March. It already knows which product became popular in April. In use, it will never know the future. So train on January to April and test on June. Why is May missing? Because the labels need time. If the waiting time is seven days, a row from 30 April gets its label only on 7 May. Without a gap of at least this length, the training labels would contain events from the test period.

To test several times, move the border: train until March and test on May, train until April and test on June, and so on. This also shows how much the quality varies from month to month, which a single test does not.

### How to search for a leak

If a result looks too good, look at which single input carries it. Train a model with only this input. If it alone gives an AUC of 0.97 on a hard problem, find out how it is calculated and when. Then take 100 rows from the log of the running system and compare the value that the model saw with the value in the training table. Each difference must have an explanation. Finally, test on data that were created after the model was finished. No leak from the preparation can reach into these.

After a leak has been repaired, the measured quality *falls*. This is not a step back. The old number had never been true.

## Data quality

### Why is a value missing?

A gap in a table is not just an inconvenience. The reason for the gap decides what may be done with it. There are three cases, and their traditional names are clumsy but common.

The value can be **missing completely at random** (MCAR): a cable was loose in 30 percent of the measurements. The remaining values are then a fair sample, and the mean of the rest is right. The value can be **missing at random given other columns** (MAR), which is an unfortunate name for the following: young people fill in the field “income” less often, but among people of the *same* age, the gap has nothing to do with the income. The mean of the rest is then too high, because older people, who earn more in this example, are overrepresented. But the age is known, and so one can estimate the income of the others from people of the same age. Finally, the value can be **missing not at random** (MNAR): people with a high income do not want to state it. The reason for the gap is the missing value itself. No calculation with the other columns can repair this completely, because the table does not contain what would be needed.

The first part of the program in the section “Language models as annotators” shows the three cases. The true mean is 40. With gaps by chance, the rest gives 40.0. If young people answer less often, the rest gives 43.9, and filling in from the age gives 40.0 again. If rich people do not answer, the rest gives 36.1, and filling in from the age improves this only to 38.0.

From the data alone, one cannot tell the second case from the third. One must ask how the gap came about, or call some of the people who did not answer.

For a prediction, the gap itself can be a useful signal. Add a column “was missing” with 0 or 1, and fill the original column with a fixed value such as the median from the *training* data. The model can then learn that people without a stated income behave differently. Decision trees such as those in XGBoost learn for each question into which branch the gaps go. But remember that this works only as long as the gaps arise in the same way in use. If the cable is repaired, the meaning of the column changes.

### Other faults

**Extreme values** can be mistakes or the most important cases of all. A price of one billion is a typing error. A customer who buys for 50,000 euros is rare and real. Values that are impossible are treated as missing. Values that are only unusual are kept, perhaps limited or on a logarithmic scale. For a model that looks for fraud, removing everything unusual would remove exactly what it should find.

**New categories** will appear in use: a country in which the shop has just opened, a new type of telephone. The model needs an answer for them. One reserves a value “unknown” and makes sure that it occurs in the training, by treating the rarest categories as unknown there. Otherwise the model has a place for “unknown” that was never trained and contains a random number.

**Completeness by group.** “95 percent of the customers have this column” sounds good. If the missing 5 percent are all customers from one country, the model is blind for a whole country. So calculate the share of gaps for each important group.

## Synthetic data and learning from one's own output

### Artificial examples

Language models can write training examples: questions with answers, rare error messages, dialogues in small languages. Simulators create traffic scenes with rain at night that nobody would want to produce in reality. Such **synthetic data** are useful where real ones are rare, expensive or private.

They contain, however, only what the generator knows. Its preferences and gaps are carried over. So one keeps them recognizable, with a column that says where a row came from. One checks them automatically where this is possible: does the generated program run, is the calculated result right? One measures the benefit on *real* test data only. And one tries several mixtures, because a little can help and much can hurt.

### What happens if this is repeated?

The internet fills with texts written by models, and the next models learn from them. Does this go wrong? Reports of a “model collapse” have attracted much attention. A small calculation shows on what it depends.

Our “model” is as simple as possible. It estimates a single number, the mean $\mu$ of a distribution with variance $\sigma^2$, from $T$ measured values. Its first estimate $m_1$ is the average of real values, and its squared error is $\sigma^2/T$ on average. Then this model produces $T$ new values with mean $m_1$, and the next model learns from them.

**First version: each model learns only from the output of the previous one.** The second estimate is $m_2=m_1+e_2$, where $e_2$ is a new random error with variance $\sigma^2/T$. The third is $m_3=m_2+e_3$, and so on. The errors add up. After $n$ rounds the squared error is $n\sigma^2/T$. It grows without limit, and the origin is forgotten. This is the collapse.

**Second version: all data are kept, the real ones and all generated ones.** After $n$ rounds there are $n$ blocks of $T$ values. The estimate $m_n$ is the average of the averages of the blocks. The first $n-1$ blocks have the average $m_{n-1}$ together, because this is how the previous model was calculated. The newest block was produced with the mean $m_{n-1}$ and has the average $m_{n-1}+e_n$. So

```math
m_n=\frac{(n-1)\thinspace m_{n-1}+(m_{n-1}+e_n)}n=m_{n-1}+\frac{e_n}n.
```

The new error enters only with the factor $1/n$, because the new block is only one of $n$. The squared error is the sum of the squares:

```math
\frac{\sigma^2}T\Big(1+\frac14+\frac19+\dots+\frac1{n^2}\Big)<\frac{\sigma^2}T\cdot\frac{\pi^2}6\approx1.64\thinspace\frac{\sigma^2}T.
```

The sum of the inverse squares never exceeds $\pi^2/6$, a famous result of Euler. So the error stays limited for ever, at most 64 percent above that of the real data alone. The second part of the same program confirms it. After 20 rounds, the error is 20.7 times the first one in the first version and 1.64 times in the second, where the theory gives 1.60.

Gerstgrasser et al. (2024) proved the same formulas for linear regression and found the same contrast in experiments with language models and image generators. The lesson is not that generated data are harmless. In the second version too, they did not make the estimate *better*, and all the work of 19 rounds was useless. The lesson is that real data must never be thrown away, and that generated data help only if something new comes in, for example a check of the results by a program or a person.

## Reproducibility, versioning, and backfills

### Building the same table twice

In March a model was trained. In June it makes strange decisions, and somebody wants to repeat the training to investigate. Setting the random seed is not enough. If the table has been overwritten since then, the old training is lost.

So each table for training is an unchangeable **snapshot** with a number. Together with it one stores a short description, the **manifest**: from which sources and which of their snapshots it was built, with which version of the program, how many rows it has, and a hash of its content. The hash is a short number calculated from all rows. If a single character changes, the hash changes too, so two tables with the same hash can be regarded as equal. The model stores the number of its table. Then one can go back from any decision to the model, from the model to the table, and from the table to the raw events.

The program shows a small but complete version. The function `part` divides the rows by the hash of the customer. The function `check` compares a table with a written agreement, about which more below. The function `build` refuses a table that violates the agreement, sorts the rows, so that their order does not matter, and returns the manifest.

```python
import hashlib, json

def part(key, salt="ranking-v1", test=0.1, valid=0.1):
    """The same key always lands in the same part, on every machine and in every build."""
    u = int.from_bytes(hashlib.sha256(f"{salt}:{key}".encode()).digest()[:8], "big") / 2 ** 64
    return "test" if u < test else "valid" if u < test + valid else "train"

CONTRACT = {"key": "request_id", "rows": (0.7, 1.3), "positive_rate": (0.5, 2.0),
            "columns": {"price": dict(low=0.01, high=100_000, missing=0.02), "country": dict(allowed={"IT", "FR", "DE"}, missing=0.0)}}

def check(rows, contract, last):
    """Return a list of violations. `last` holds the row count and the share of positives of the last good build."""
    bad = []; keys = [r[contract["key"]] for r in rows]
    if len(set(keys)) < len(keys): bad.append(f"{len(keys) - len(set(keys))} repeated keys")
    lo, hi = contract["rows"]
    if not lo <= len(rows) / last["rows"] <= hi: bad.append(f"{len(rows)} rows, last time {last['rows']}")
    share = sum(r["label"] for r in rows) / max(1, len(rows)); lo, hi = contract["positive_rate"]
    if not lo <= share / last["positive_rate"] <= hi: bad.append(f"share of positives {share:.3f}, last time {last['positive_rate']:.3f}")
    for name, rule in contract["columns"].items():
        values = [r.get(name) for r in rows]; here = [v for v in values if v is not None]
        gone = 1 - len(here) / max(1, len(rows))
        if gone > rule["missing"]: bad.append(f"{name}: {gone:.1%} missing")
        if "low" in rule and any(not rule["low"] <= v <= rule["high"] for v in here): bad.append(f"{name}: value outside the range")
        if "allowed" in rule and set(here) - rule["allowed"]: bad.append(f"{name}: unknown values {sorted(set(here) - rule['allowed'])}")
    return bad

def build(rows, sources, code, last):
    problems = check(rows, CONTRACT, last)
    if problems: raise ValueError("; ".join(problems))              # no silent repair: a broken table must not be trained on
    rows = sorted(rows, key=lambda r: r["request_id"]); text = "\n".join(json.dumps(r, sort_keys=True) for r in rows)
    return {"rows": len(rows), "content": hashlib.sha256(text.encode()).hexdigest()[:16], "sources": sources, "code": code,
            "parts": {p: sum(part(r["user"]) == p for r in rows) for p in ("train", "valid", "test")}}

good = [dict(request_id=f"r{i}", user=f"u{i % 300}", price=5 + i % 90, country=("IT", "FR", "DE")[i % 3], label=int(i % 20 == 0)) for i in range(1000)]
last = {"rows": 1000, "positive_rate": 0.05}
m1 = build(good, {"clicks": "snapshot 812"}, "commit 4f1c", last); m2 = build(good[::-1], {"clicks": "snapshot 812"}, "commit 4f1c", last)
assert m1 == m2; print(m1)
for name, broken in {"a source was missing": good[:400], "delivered twice": good + good[:50], "new country": [dict(r, country="HR") if i == 7 else r for i, r in enumerate(good)],
                     "labels lost": [dict(r, label=0) for r in good]}.items():
    try: build(broken, {}, "commit 4f1c", last); print(name, "-> accepted")
    except ValueError as err: print(f"{name:22s} -> refused: {err}")
```

The first assertion builds the table twice, once with the rows in reverse order, and gets the same manifest. Then four typical accidents follow: a source delivered nothing, a file was delivered twice, a new country appeared, and the labels were lost. In each case the program stops with an explanation. It deliberately does not repair anything by itself. If a source is missing, a table of 400 rows looks perfectly normal, a model can be trained on it, and since the test set comes from the same broken table, even the test would look fine.

### Calculating the past anew

Sometimes the past must be calculated again, because a new input was invented or a mistake was found. This is a **backfill**. The goal is to calculate what the running system *would have* calculated on each past day. This is often impossible, because some things were never stored, such as the stock at 10:42 on a certain day. This is the strongest argument for writing down the input values at the moment of the decision.

A backfill must be built so that it can be interrupted and repeated without damage. Each run replaces complete days instead of adding rows, so a repetition gives the same result. This property is called **idempotence**. And before the new values are used, compare them with the values that the system stored at the time, for some days on which both exist.

## Sampling, weighting, and mixing

### How much should the past count?

People change their behaviour, so newer rows are more valuable. A simple way is a weight that halves every $h$ days, $w=2^{-a/h}$ for a row of age $a$ days. With $h=15$, a row from 30 days ago counts a quarter.

What does this cost? With unequal weights, the data are worth fewer rows than they have. For the variance of a weighted mean, the relevant number is the **effective sample size** $(\sum w_i)^2/\sum w_i^2$. For one row per day and weights that halve every $h$ days, the sums are approximately integrals: $\int_0^\infty2^{-a/h}da=h/\ln2$ and $\int_0^\infty4^{-a/h}da=h/(2\ln2)$. The ratio of the squared first to the second is $2h/\ln2=2.9\thinspace h$. So with a half-life of 15 days, one effectively learns from 43 days, no matter how many years are stored. A shorter half-life follows changes more quickly and makes the estimate noisier. Which one is best is found by testing on later data.

A second danger of short memory is forgetting what happens rarely. A model that learns only from the last month does not know Christmas in November. So one mixes in a fixed share of older rows, especially from the same season and of rare kinds.

### Small sources next to large ones

Suppose that there are a million examples in English and 10,000 in Icelandic. In a random mixture, one percent is Icelandic, and the model hardly learns the language. If both were drawn equally often, each Icelandic example would be repeated a hundred times as often and learned by heart. A compromise draws a source with $n_s$ rows with a probability proportional to $n_s^\alpha$ for some $\alpha$ between 0 and 1. For $\alpha=1$ we get the natural mixture and for $\alpha=0$ the equal one. For $\alpha=0.5$ the shares are $\sqrt{1000000}:\sqrt{10000}=1000:100$, so 9 percent is Icelandic, and each of its rows is used ten times as often as an English one. Measure the quality for each language separately, because the average hides the small one.

## The training dataset as an assembled product

### Three parts, built separately

We can now put everything together. A training table is assembled from three parts (Figure 72.1).

![Figure 72.1. Assembling a training dataset. The spine comes from decision logs, labels from outcome events after the window matures, and features from a point-in-time join against values available before each decision. The result is an immutable, versioned snapshot.](../diagrams/sd-dataset-assembly.pdf)

The first part is the **backbone**: one row for each decision, with its number, its time, and what is known about the situation. It comes from the decision log. The second part is the **labels**. They are calculated from the later events, after the waiting time is over, and joined by the number of the request. The third part is the **inputs**, taken from the log if they were stored, or looked up as of the time of the decision.

One could do all this in one long query. It is better to build the three parts separately. If the definition of the label changes, the inputs need not be calculated again. Each part can be checked by itself. And the delicate rule about time stands in one place only.

### Models that disturb each other

Two effects reach beyond the single table. If the *search* model is replaced by a better one, other products are shown, and the data for the *ranking* model change, although nobody touched it. It must now sort products of a kind that it hardly knows. So before one model is replaced, one checks which other models learn from its results.

And if the output of a model becomes the input of a table from which it, or another model, learns, mistakes can strengthen themselves. A program assigns categories to products, and a second model takes these categories as truth. The next version of the first program is trained on data that contain its own old answers. One recognizes such circles only if the lineage also records models as sources. They are broken by regularly bringing in labels from outside, made by people or measured in reality.

## Data contracts, ownership, and monitoring

### An agreement between teams

The team that builds the app renames a field, and three weeks later the recommendations are worse. The team did not know that anybody used this field. A **data contract** prevents this. It is a written agreement between those who produce a table and those who use it: which columns exist, what they mean, in which unit, how fresh they are, how many rows are to be expected, and how changes are announced. It becomes effective only if a program checks it automatically, already when somebody *proposes* a change to the app. And for each table there is a person who is responsible.

What should be watched? The number of rows compared with the same weekday, the age of the newest row, the share of missing and of impossible values, and the *share of positive labels*. The last one is especially revealing. If the share of purchases falls from 0.5 to 0.1 percent overnight, people have hardly changed so suddenly. Much more often, a join no longer finds its partners.

### How such pipelines break, and how to test them

Certain accidents come up again and again, and it pays to know them. A source delivers only a part, for example all countries except one, and the total looks merely a little low. A repeated run writes the same day twice. Clocks use different time zones, so events seem to happen one hour before their cause. Late events are written into the day of their arrival. And a join multiplies rows.

The last one deserves an example, because it is so easy to overlook. A table of 1,000 displays is joined with a table of products to add the category. By mistake, 20 products are listed twice. If 50 displays belong to these products, the result has 1,050 rows, and these 50 displays now count double in the training. No error appears. The protection is one line: compare the number of rows before and after each join, and stop if a join that should only *add columns* has changed it.

Tests exist on three levels. Single steps are tested with a handful of invented rows, one for each special case: a repeated event, a late one, a missing value, an event exactly at the border of the window. The complete pipeline is tested with one real day whose correct result is known. And before a changed pipeline replaces the old one, both run side by side for some days, and one compares their tables column by column. This last step is called **canarying**, as for a new model. Differences are not forbidden, but each must be the one that was intended.

### What a PSI value means

To compare the distribution of a column with that of last month, the **population stability index** is often used. The values are divided into $B$ classes, $e_i$ is the old share of class $i$ and $a_i$ the new one, and one adds up $(a_i-e_i)\ln(a_i/e_i)$. Chapter 77 calculates an example. A usual rule says that values above 0.2 are alarming. But how large does the value become by *pure chance*, when nothing has changed?

Let $p_i$ be the true shares, equal on both days. The measured shares deviate a little: $a_i=p_i+\delta_i$ and $e_i=p_i+\varepsilon_i$. For small deviations, $\ln(a_i/e_i)=\ln(1+\delta_i/p_i)-\ln(1+\varepsilon_i/p_i)\approx(\delta_i-\varepsilon_i)/p_i$. So each term of the sum is approximately $(\delta_i-\varepsilon_i)^2/p_i$.

What is the average of $(\delta_i-\varepsilon_i)^2$? A measured share from $n$ rows has the variance $p_i(1-p_i)/n$, and one from $m$ rows has $p_i(1-p_i)/m$. The two days are independent, so the variances add up, to $p_i(1-p_i)(\frac1n+\frac1m)$. Divide by $p_i$ and add up over all classes. Since the $p_i$ sum to 1, the sum of $1-p_i$ is $B-1$:

```math
\mathbb E[\mathrm{PSI}]\approx\Big(\frac1n+\frac1m\Big)\sum_{i=1}^B(1-p_i)=(B-1)\Big(\frac1n+\frac1m\Big).
```

With ten classes and 100 rows on each day, this is $9\cdot0.02=0.18$. So the alarm at 0.2 rings about every second day although nothing has happened. With a million rows it is 0.000018, and an alarm at 0.2 would sleep through every change that is not dramatic.

```python
# PSI between two samples drawn from the SAME distribution, with B = 10 equal-probability bins.
# Theory: PSI * n*m/(n+m) is approximately chi-square with B-1 degrees of freedom, so
# E[PSI] ~ (B-1)(1/n + 1/m) and the 99th percentile is ~ chi2_{0.99, B-1} (1/n + 1/m).
ps_rng = np.random.default_rng(7204)
edges = np.quantile(ps_rng.normal(size=1_000_000), np.linspace(0, 1, 11)[1:-1])
def psi(a, b):
    pa = np.bincount(np.searchsorted(edges, a), minlength=10) / len(a)
    pb = np.bincount(np.searchsorted(edges, b), minlength=10) / len(b)
    pa, pb = np.maximum(pa, 1e-6), np.maximum(pb, 1e-6)
    return np.sum((pa - pb) * np.log(pa / pb))
chi2_99 = 21.67                                             # 99th percentile of chi-square with 9 df
for n in [100, 1000, 10_000, 1_000_000]:
    vals = np.array([psi(ps_rng.normal(size=n), ps_rng.normal(size=n)) for _ in range(300 if n < 1e6 else 30)])
    print(f"n=m={n:>9,}: no shift, mean PSI {vals.mean():.5f} (theory {9 * 2 / n:.5f}), 99th percentile "
          f"{np.quantile(vals, 0.99):.5f} (theory {chi2_99 * 2 / n:.5f}); P(PSI > 0.1) {np.mean(vals > 0.1):.2f}, P(PSI > 0.2) {np.mean(vals > 0.2):.2f}")
big = ps_rng.normal(size=1_000_000)
print(f"a 0.1-standard-deviation mean shift with n=m=1,000,000: PSI {psi(big, ps_rng.normal(0.1, 1, 1_000_000)):.4f}")
```

In the program, 43 percent of the comparisons with 100 rows exceed the limit of 0.2 without any change. So choose the limit for each group from its number of rows. A formula for the 99th percentile of chance is given in the program. And demand in addition that the change is large enough to matter for the model.

## Privacy, deletion and manipulation

### Data about people

Training tables often contain traces of people. The first protection is to leave out what is not needed. If the model needs only the region, do not store the address. If the age group is enough, do not store the birthday.

Replacing names by random-looking codes (**pseudonyms**) helps, but it does not make the data anonymous. If the code is simply a hash of the telephone number, anyone can calculate the hashes of all possible numbers and look up which one fits. There are only some ten billion, a small task for a computer. One needs a secret key as part of the calculation. And even without a name, the combination of birthday, gender and postal code identifies a large part of a population.

When a person asks for their data to be deleted, the row in the main table is the easy part. The person is also in the logs, in the snapshots for training, in backups, and in calculated values. Unchangeable snapshots and the duty to delete seem to contradict each other. A common solution stores personal data encrypted, with a separate key for each person. Deleting the key makes all copies unreadable at once. What a trained model has already learned is a harder question. Usually the person is removed from the tables, and the next regular training no longer contains them (Chapters 57 and 97).

### Data from people who want to deceive

A model that learns from the behaviour of users can be influenced by them. Somebody opens thousands of accounts and lets them click on a product, and the recommender believes that it is popular. One limits the influence of each single account, gives new accounts little weight, and looks for groups with unusually similar behaviour. A sudden rise of a product that comes from accounts created in the same week is suspicious. For texts from the internet, one records the sources and prefers those with a known history. And before each training, one compares the new model with the old one on a fixed, carefully protected test set that nobody outside can influence.

## The same questions in other fields

The examples in this chapter came from shops and banks. The four questions, about collection, meaning, time and representation, are the same elsewhere, but they show up in different clothes.

For a **language model**, the rows are texts from the internet. Collection means: which websites were visited, and which were blocked? If the same paragraph appears 100,000 times, it has 100,000 times the weight of a normal one, and the model learns it by heart. So removing copies is a decision about weights. For **preference data**, in which people choose the better of two answers, the question about collection is: which model wrote the answers? If all come from one old model, the new one learns nothing about the mistakes that only it makes (Chapter 91).

For a **robot**, the question about time becomes a matter of milliseconds. The camera delivers 30 pictures per second, the joints 500 values. If the picture is stored with the time at which it was *processed* instead of the time at which it was *taken*, and the processing needs 80 milliseconds, then each picture is paired with a movement that happened two or three pictures later. The model learns to react too late. All devices need a common clock, and the training must use the same delay that the robot will have in use.

For **medicine**, the question about meaning is central. Is “pneumonia” what a doctor wrote after looking at the picture, or what a laboratory confirmed? A model that is trained on the first can at best imitate the doctor.

## A worked interview example: training data for e-commerce search ranking

**The question.** “Design the training data for the ranking of search results in an online shop.”

**What is one row?** A search result that was *shown*. Pairs of a query and any product would not do, because nobody could react to products that were never displayed. From the decision log, each row gets the number of the search, the query, the customer or visit, the product, its place, the source it came from, the time, the versions, and the input values that the model used.

**What is the label?** We use several degrees, because they say different things. A purchase that was not returned within 30 days gets 3, putting into the basket gets 2, a click with at least 30 seconds on the page gets 1, and everything else 0. A product that was never visible on the screen for a full second gets no row at all. For a product above the lowest click, we can assume that it was seen, so its 0 is meaningful. For the others, the 0 is doubtful, and they are weighted lower.

**When is the label ready?** The clicks after minutes, the purchases after some days, the returns after a month. If we waited a month, the model would never know the current season. So the purchase counts at first, and the few returns are corrected in later tables. For the purchase we wait seven days. Rows of the last week are used with the correction for late purchases.

**Which biases are there?** The place on the page is the strongest. On one percent of the searches, we exchange the first product with a random one among the first ten, and from this we estimate how often each place is looked at. Clicks get the inverse of this as a weight, limited to at most 10, so that a single click at place 40 does not dominate.

**The inputs** are taken from the log. For a new input we calculate the past with both clocks. The rate at which a product was bought must not contain the purchase of the row itself.

**How many rows?** Suppose that there are 20 million searches per day with 20 visible products each. These are 400 million rows per day. We keep all searches with a purchase and 5 percent of the others, as complete lists, and store the weight 20 with the latter. This gives perhaps 40 million rows per day. For 60 days, with a kilobyte each, we need 2.4 TB, which is easy to handle.

**How do we divide?** By time: training on 60 days, a gap of seven days, test on the following week. In addition, we test separately on queries that did not occur in the training, and on new products, because there the model must generalize.

**What do we check before each training?** The number of rows for each country and device, the share of purchases, the age of the newest row, gaps in the most important inputs, and for 1,000 rows, whether the inputs in the table agree with those that the system had used. If one of these fails, there is no training, and the old model stays.

**Likely further questions.** *Why not only purchases?* They are too rare and too late. The clicks help to learn the general structure. *Why not a random division?* Because the model has to work next week. *What if the training takes too long?* First find out what takes the time. If the last half of the data improves the result by almost nothing, take fewer. If reading is slow, improve the reading. *What would you do first if you had only two weeks?* Store the decisions correctly from today on. Everything else can be improved later, but data that were not stored are lost.

## Implementation laboratory

The following three programs complete those in the text. The first fits the model for late purchases by maximum likelihood. From clicks with ages between 0 and 14 days, it finds a purchase rate of 7.97 percent and a mean waiting time of 3.01 days. The truth is 8 percent and 3 days. Treating all open clicks as “not bought” gives 6.3 percent.

```python
# 2. Delayed feedback: conversions arrive with exponential delays (mean 3 days).
# At training time, example i has been observed for e_i days (0 to 14).
n = 200_000
p_conv, mean_delay = 0.08, 3.0
converts = rng.random(n) < p_conv
delay = rng.exponential(mean_delay, n)
elapsed = rng.uniform(0, 14, n)
observed_pos = converts & (delay <= elapsed)
naive = observed_pos.mean()

def nll(params):
    p = 1 / (1 + np.exp(-params[0])); lam = np.exp(params[1])
    ll_pos = np.log(p) + np.log(lam) - lam * delay[observed_pos]
    e = elapsed[~observed_pos]
    ll_neg = np.log(1 - p + p * np.exp(-lam * e))
    return -(ll_pos.sum() + ll_neg.sum())
fit = minimize(nll, x0=[0.0, 0.0], method="Nelder-Mead")
p_hat = 1 / (1 + np.exp(-fit.x[0])); delay_hat = 1 / np.exp(fit.x[1])
print(f"true p={p_conv}; naive (immature = negative) {naive:.4f}; delayed-feedback MLE {p_hat:.4f}, mean delay {delay_hat:.2f} days")
assert abs(p_hat - p_conv) < 0.005 and naive < p_conv - 0.01
```

The second compares two versions of the input “earlier frauds of this customer”. One counts only what was known at the time, the other everything in the table. The honest one reaches an AUC of 0.85 and the leaking one 0.97. In use, only the first would be available.

```python
# 3. Point-in-time join versus a leaky join. Each user has a fraud chargeback history;
# the feature "prior chargebacks" must use only chargebacks known before the transaction.
users = 2_000
tx = pd.DataFrame({"user": rng.integers(0, users, 30_000),
                   "t": rng.uniform(0, 365, 30_000)}).sort_values("t").reset_index(drop=True)
risky = rng.random(users) < 0.05
tx["fraud"] = rng.random(len(tx)) < np.where(risky[tx.user], 0.3, 0.005)
# a chargeback becomes known 30 days after the fraudulent transaction
cb = tx[tx.fraud][["user", "t"]].assign(known_at=lambda d: d.t + 30)
cb = cb.sort_values("known_at")
cb["prior_cb"] = cb.groupby("user").cumcount() + 1
pit = pd.merge_asof(tx, cb[["user", "known_at", "prior_cb"]], left_on="t", right_on="known_at",
                    by="user", direction="backward", allow_exact_matches=False)
tx["feature_pit"] = pit["prior_cb"].fillna(0).values
tx["feature_leaky"] = tx.user.map(cb.groupby("user").size()).fillna(0)   # all chargebacks, ever
from sklearn.metrics import roc_auc_score
train, test = tx[tx.t < 250], tx[tx.t >= 250]
for name in ["feature_pit", "feature_leaky"]:
    m = LogisticRegression().fit(np.log1p(train[[name]]), train.fraud)
    auc = roc_auc_score(test.fraud, m.predict_proba(np.log1p(test[[name]]))[:, 1])
    print(f"{name:14s} offline AUC {auc:.3f}")
```

The third calculates Cohen's kappa for two people who agree in 98.5 percent of the cases. Because violations are rare, kappa is 0.83. It also calculates the numbers of labels from the formula above.

```python
# 4. Annotation statistics: Cohen's kappa and gold-set sizes.
def cohen_kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = np.mean(a == b)
    pe = sum(np.mean(a == c) * np.mean(b == c) for c in np.union1d(a, b))
    return (po - pe) / (1 - pe)
truth = rng.random(5_000) < 0.05                     # 5% violations
ann1 = np.where(rng.random(5_000) < 0.9, truth, rng.random(5_000) < 0.05)
ann2 = np.where(rng.random(5_000) < 0.9, truth, rng.random(5_000) < 0.05)
print(f"raw agreement {np.mean(ann1 == ann2):.3f}, Cohen's kappa {cohen_kappa(ann1, ann2):.3f}")
from sklearn.metrics import cohen_kappa_score
assert abs(cohen_kappa(ann1, ann2) - cohen_kappa_score(ann1, ann2)) < 1e-12
for p, m in [(0.5, 0.02), (0.9, 0.02), (0.05, 0.01)]:
    print(f"estimate p~{p} within +/-{m}: n = {int(np.ceil(1.96**2 * p * (1 - p) / m**2))}")
```

### Research on delayed, selective and noisy labels

**Late labels.** After Chapelle (2014), many variants for continuous training have appeared. Ktena et al. (2019) compared five loss functions, Yasui et al. (2020) corrected the shift by weights, and Yang et al. (2020) drew the rows by the time that had passed. The open question is what to do when the waiting time itself changes quickly, as on a day with special offers.

**Labels that depend on decisions.** Lakkaraju et al. (2017) studied this problem with the decisions of judges. Judges differ in strictness, and one can use the more generous ones to learn about cases that the strict ones would have detained.

**Labels by language models** are the liveliest subject at present. A comparison of the two correction methods on four data sets (Audinet de Pieuchon et al., 2025) found that both have little bias for large samples, that design-based supervised learning often removes more of it, and that its results vary more between data sets. How the few expert labels should be distributed is still open.

**Generated data.** The simple theory above explains why keeping the real data prevents the worst. How much generated data *improve* a model, and how one recognizes them on the internet, is still being investigated.

## Interview questions with model answers

**“How do you choose negatives for a retrieval model?”** I mix three kinds. Products from the same batch cost nothing, but they need a correction for popularity, because popular products appear there too often. Random products cover the whole catalogue. A smaller part consists of difficult ones that the last model ranked highly, from which I remove those that are probably right. The ranking model afterwards gets other negatives, namely products that were really shown.

**“Labels arrive seven days late. How do you keep the model fresh?”** I can wait and accept old data, or use new rows and correct for the purchases that are still missing, or model the waiting time together with the purchase. In addition, the *inputs* can be fresh even if the labels are not. The clicks of the last minute influence the result without any new training.

**“Why did your offline AUC drop after you fixed a bug in a feature?”** Probably the bug had let in information from the future, and the old value was never real. I check this by comparing the input in the training table with the one that the running system had stored at the time. If they now agree and did not before, the lower value is the honest one.

**“How do you know if annotators are reliable?”** I let them judge some cases twice, by different people, and calculate an agreement that is corrected for chance. Among the cases I hide some with a known answer. If two careful people disagree often, the instruction is unclear, and more labels would not help.

**“What do you log at serving time to make training data trustworthy?”** The number of the request, the time, the situation, all candidates with places and scores, the versions, the probabilities if chance was involved, and the inputs that the model really used. What people do afterwards is stored separately with the same number.

**“What is the difference between event time and arrival time, and when do you need which?”** The first says when something happened, the second when we learned of it. For the label I ask what happened within seven days, so I use the first. For the inputs I ask what the model could have known, so I use the second.

**“Precision and recall look great with 50 percent positives in the test set. In production there is 1 percent. What changes?”** The recall stays the same, because it concerns only the positives. The precision falls sharply. With a recall of 90 percent and 5 percent false alarms, the precision is $0.45/(0.45+0.025)=95$ percent in the test and $0.009/(0.009+0.0495)=15$ percent in production. So a test set needs the natural mixture, or the result must be converted.

**“You may label 1,000 examples. How do you choose them?”** First I need a random test set, say 300. For the training, I choose most of the rest where the model is uncertain, take care that the cases differ from each other, and add some random ones, so that I notice kinds of cases that the model is wrongly sure about.

**“How do you split the data of a hospital with several images per patient?”** By patient, never by image. If the model should also work in other hospitals, I keep one complete hospital for the test.

## Hard interview questions with worked answers

**Q1 (selection bias). “A fraud model is retrained on transactions with known outcomes. Approval rates rise after each retraining, and fraud losses rise six months later. Explain.”** The model sees only payments that its predecessor approved. The dangerous kinds were blocked, so their fate is unknown and they are missing in the table. The new model learns from a world that looks more harmless than the real one, and it approves more. The fraud among these is reported only after months, so for a long time everything seems fine. With each round, the picture becomes rosier.

I would let a small random part of the blocked payments pass, for example 2 percent with an upper limit for the amount, store the probability, and give these rows the corresponding weight. The blocked region then has labels again. This also gives me an early warning: I watch the share of fraud in exactly this group. Until enough such data exist, I would keep the old rules for the regions in which the new model has no data.

**Q2 (downsampling). “Your ads click model was trained with 1% negative downsampling and its predicted CTRs are fed into an auction. Advertisers complain of overcharging. What happened, and what is the fix?”** Leaving out 99 percent of the negatives multiplies the odds by 100. A true rate of 1 percent, with odds of $1/99$, becomes $100/99$, which is a probability of 50 percent. If the auction multiplies the bids by this number, all values are far too high. I convert the odds back by multiplying by 0.01, or add $\ln0.01$ to the score before the last function. The share must be read from the description of the training table and must not be a constant in the program, because somebody will change it. Then I compare the sum of the predicted clicks with the real ones, for each country and place, and set an alarm on this ratio. The AUC would not have shown the mistake, because the order is unchanged.

**Q3 (leakage). “A churn model has AUC 0.95 offline and 0.70 in production. List the checks in order.”** First time: are there inputs that change *because of* the cancellation, such as a closed account, a last conversation with the service desk, or a final invoice? I train with each strong input alone, and look at how it is calculated. Second, the division: was it random, or are the same customers on both sides? Third, the definition: if “cancelled” means “no login for 30 days”, then the input “days since the last login” is almost the label itself. Fourth, the running system: for 1,000 customers, do the inputs there agree with those in the table? Fifth, the world: have prices or customers changed since the training? For each check I take the suspicious part out, train again and see whether the offline value falls towards 0.70. When it does, I have found the cause.

**Q4 (annotation). “Two annotators label content for a rare policy violation with 97% raw agreement. Is the label reliable?”** Not necessarily. If 3 percent of the cases are violations and both almost always say “no”, they agree in about 94 percent by chance alone. I calculate kappa: $(0.97-0.94)/(1-0.94)=0.5$. Even more direct is the question: of the cases that at least one of them marked, how many did both mark? If it is only a third, the labels are unreliable exactly where they matter. Then I discuss the disagreements with both, add examples to the instruction, and let an expert decide the marked cases. For the evaluation, I select more suspicious cases than chance would give and correct for it by weights.

**Q5 (selective labels). “Our fraud model declines 10% of transactions. The team wants to evaluate a new model that would approve some of them. How?”** For payments that the new model would approve and the old one blocked, no result exists. Without assumptions, I can only state limits: suppose they are 3 percent of all payments, then the share of fraud is uncertain by up to 3 points. Where the new model is *stricter*, I can compare exactly, because the results of the approved payments are known. I would do this first. For the rest I need an experiment: a random 5 percent of the payments in question are approved, with a limit for the amount. Each of them then counts twenty times. The team often proposes to extrapolate from the approved ones instead. This works only if the relationship continues in the same form in a region without data, and nobody can check that.

**Q6 (drift thresholds). “We alert when PSI exceeds 0.2 per feature per country. Small countries alert every day and the large ones never do. Why?”** Because the value also contains chance. With ten classes, it is on average $9\cdot(1/n+1/m)$ even if nothing has changed. For 100 rows on each side this is 0.18, just below the limit, so chance alone exceeds it almost every second day. For a million rows, chance is negligible, and 0.2 would be an enormous change. I calculate the limit for chance from the number of rows for each country. In addition, I demand a minimal size of the change that matters for the predictions. Small countries are compared over a whole week.

**Q7 (coding). “Given impressions and clicks, compute the click-through rate per campaign for the last 24 hours. Count at most one click per impression.”** *(Reported: Roblox, PracHub, 2026.)* The first program of this chapter is a complete solution. In the interview I would first ask three questions: may a number occur twice among the impressions, which of several clicks counts, and is a click valid if its impression lies outside the window? Then I say the order aloud: assign each impression to its campaign, find the earliest click of each impression, and only then apply the window. The time is proportional to the number of events. I test an empty input, a double click, a click without an impression, and an earliest click just outside the window.

**Q8 (coding, stream). “Events arrive out of order and twice. Compute CTR and revenue per 1,000 impressions per day and campaign, with only the first click of each request charged.”** *(Reported: Roblox, PracHub, 2026.)* For each request I keep a small record: whether an impression was seen and on which day, and the time and price of the earliest click. When a click arrives that is earlier than the stored one, I subtract the old one from its day and add the new one. So a late event only causes a correction. Repeated events change nothing, because neither the impression nor the click becomes earlier. Records older than 24 hours are deleted, so the memory depends only on the number of requests per day. If a day has clicks but no impressions, I return zero instead of dividing. The SQL version is the second program of this chapter.

**Q9 (design). “Design a service that counts clicks and impressions of advertisements, by minute and by day, although events may be repeated or late.”** *(Reported: Meta, PracHub, 2026.)* The events go into a distributed log, divided by the number of the advertisement, so that all events of one advertisement reach the same worker. Each worker removes repetitions with the numbers of the last hours and counts by the minute in which the event *happened*. It waits, for example, two minutes for late events and publishes the count. If more arrive later, it publishes a corrected value for the same minute. The receiving table replaces the old value by the new one instead of adding, so that a repeated message does no harm. If a worker fails, another one continues from the last saved state.

For the daily numbers, on which invoices are based, I would calculate everything once more at night from the complete raw events and compare. A very popular advertisement would overload one worker, so its events are divided over several, whose partial counts are added at the end. With 10,000 events per second and 200 bytes each, the raw events need 170 GB per day, which is easy to keep for months.

**Q10 (language model labels). “We let a language model label a million comments and want to compare two countries. The model agrees with our experts in 90 percent of the cases. Is that good enough?”** That depends on *where* the other 10 percent lie. If the model makes more false alarms in one country, a difference appears that does not exist, and a million comments make it look certain. I let experts label a random 400 from each country and calculate the average difference between model and expert there. This correction is added to the result of the model. The interval must contain the uncertainty of these 800 labels, and it is much wider than the one from a million. If the correction differs between the countries, I have found exactly the problem that would have led to a wrong conclusion.

**Q11 (cleaning). “Clean a stream of web documents for the training of a language model in one pass and with little memory. Explain every removal.”** *(Reported in outline: xAI, PracHub, 2026.)* Each document passes a chain of checks from cheap to expensive: length, share of letters, repeated lines, language, and at the end comparison with documents seen before. The first check that fails is recorded as the reason, together with the website, so that later one can say for each source what was removed and why. Exact copies are found by a hash of the normalized text. For almost equal ones, I calculate a short signature that is similar for similar texts (MinHash, Chapter 71). If the memory does not suffice for all hashes, a Bloom filter decides with a small, known rate of false alarms. Of the removed documents I keep a random sample, because the most important question is what was removed *wrongly*.

## Exercises

**Exercise 72.1.** A model trained with negatives downsampled at $w=0.05$ outputs 0.2 for an example. What is the corrected probability?

*Solution.* The odds are $0.2/0.8=0.25$. Multiplied by 0.05 they are 0.0125. The probability is $0.0125/1.0125=1.23$ percent.

**Exercise 72.2.** Conversion delay is exponential with mean 2 days, and 10% of clicks eventually convert. What fraction of eventual conversions has been observed one day after the click? If yesterday's clicks are labelled now, what conversion rate is observed?

*Solution.* $F(1)=1-e^{-1/2}=39$ percent of the later purchases have happened. So $0.10\cdot0.39=3.9$ percent of the clicks have the label 1, less than half of the true rate.

**Exercise 72.3.** A position-1 item has CTR 8% and a position-4 item CTR 3%, with examination probabilities 1.0 and 0.25. Which is more relevant under the examination hypothesis?

*Solution.* Divide by the probability of looking: $0.08/1.0=0.08$ and $0.03/0.25=0.12$. The product at place 4 is more relevant, although it was clicked less often.

**Exercise 72.4.** Two annotators label 1,000 items; annotator A says positive for 100, B for 120, and they agree on 900 items, of which 60 are both positive. Compute kappa.

*Solution.* $p_o=0.90$. By chance both say “yes” in $0.10\cdot0.12=0.012$ and both “no” in $0.90\cdot0.88=0.792$, together $p_e=0.804$. So $\kappa=0.096/0.196=0.49$. Look also at the marked cases: at least one marked $100+120-60=160$, and both marked 60. They agree on only 38 percent of these.

**Exercise 72.5.** Choose a half-life for recency weighting such that data from 30 days ago has a quarter of the weight of today's.

*Solution.* A quarter is two halvings, so 30 days are two half-lives, and $h=15$ days.

**Exercise 72.6.** How many randomly sampled items are needed to estimate a classifier's precision of about 0.8 to within $\pm0.03$ at 95% confidence?

*Solution.* $1.96^2\cdot0.8\cdot0.2/0.03^2=683$. They must be drawn from the cases that the classifier has *marked*, because the precision concerns only these.

**Exercise 72.7.** Conversions have an exponential delay with mean 4 days. A model is trained on impressions that are 2 days old, labelling unconverted ones negative. By what factor does it underestimate the conversion rate?

*Solution.* $F(2)=1-e^{-2/4}=0.393$. The model sees 39 percent of the purchases, so its predictions are too low by a factor of 2.5. After 12 days, $F=1-e^{-3}=0.95$, and the factor is only 1.05.

**Exercise 72.8.** An LLM judge flags 12% of answers as unsupported. On a gold set its sensitivity is 0.85 and its specificity 0.95. What is the corrected rate?

*Solution.* $(0.12+0.95-1)/(0.85+0.95-1)=0.07/0.80=8.75$ percent. Of the 12 percent marked, $0.05\cdot0.9125=4.6$ are false alarms, more than a third.

### More practice, from easy to hard

All questions, numbers and solutions below are ours. The label “interview topic” marks subjects that public interview reports or guides name.

**Exercise 72.9 (easy).** For each table, name one kind of case that cannot appear in it: (a) reviews of a restaurant, (b) results of a medical test in a hospital, (c) grades of accepted students.

*Solution.* (a) Guests who did not write anything, often those who found it neither good nor bad. (b) Ill people to whom no doctor gave the test. (c) Applicants who were rejected and might have had good grades. A model that is supposed to judge applicants learns only from the accepted ones.

**Exercise 72.10 (easy).** An event happened at 23:58 on Monday and arrived at 0:03 on Tuesday. To which day does it belong in a daily statistic of purchases? Which time decides whether a model that ran at 0:01 could have used it?

*Solution.* It belongs to Monday, because the event time counts. The model at 0:01 could not know it, because the arrival time counts there. So the statistic for Monday may only be closed after a reserve for late events.

**Exercise 72.11 (easy).** You have a million rows, of which 2,000 are positive. You keep all positives and 5 percent of the negatives. How many rows remain, and what is the share of positives before and after?

*Solution.* $2000+49900=51{,}900$ rows. The share rises from 0.2 to 3.9 percent.

**Exercise 72.12 (easy).** A column has 20 percent gaps. A colleague fills them with the mean of the whole table, test rows included. What are the two mistakes?

*Solution.* The mean must be calculated from the training rows only, otherwise the test influences the preparation. And the information *that* a value was missing is lost. Add a column for it, and ask why the values are missing.

**Exercise 72.13 (easy).** Which division fits: (a) recognizing the disease in images of new patients, (b) predicting the sales of next month, (c) recognizing the language of a sentence?

*Solution.* (a) By patient. (b) By time, with a gap for late labels. (c) At random, after removing copies, or by source, if the model should work for new kinds of texts.

**Exercise 72.14 (medium).** Clicks have ages of 1, 3 and 10 days, 2,000 of each. The waiting time is exponential with a mean of 3 days. 28, 63 and 97 purchases have been seen. Estimate the purchase rate naively and with the correction.

*Solution.* Naively: $188/6000=3.1$ percent. The shares are $F(1)=0.283$, $F(3)=0.632$ and $F(10)=0.964$. The sum over all clicks is $2000\cdot1.880=3760$. The estimate is $188/3760=5.0$ percent.

**Exercise 72.15 (medium).** Use the model for late purchases with $p=0.2$ and a mean waiting time of 4 days. A click is 8 days old and has no purchase. What is the probability that a purchase will still come?

*Solution.* The open explanation has the probability $0.2\cdot e^{-2}=0.0271$. Never buying has 0.8. So $0.0271/0.8271=3.3$ percent.

**Exercise 72.16 (medium).** Of 10,000 loan applications, 7,000 were approved, and 350 of these were not paid back. In which range does the share among *all* applications lie? 3 percent of the rejected ones had been approved at random, 90 in number, and 18 of them were not paid back. Give an estimate.

*Solution.* Without assumptions: at least $350/10000=3.5$ percent and at most $(350+3000)/10000=33.5$. With the experiment, the share among the rejected is $18/90=20$ percent. (We count the 90 as part of the 3,000 rejected.) So the total is $(350+0.20\cdot3000)/10000=9.5$ percent.

**Exercise 72.17 (medium).** Product X has 300 clicks from 5,000 displays at place 2 and 40 clicks from 2,000 displays at place 6. Product Y has 500 clicks from 5,000 displays at place 1. The probabilities of looking are 1, 0.6 and 0.2 for places 1, 2 and 6. Which one is more relevant?

*Solution.* X: the expected number of looks is $5000\cdot0.6+2000\cdot0.2=3400$, with 340 clicks, so 10 percent. Y: $500/5000=10$ percent. They are equal, although the raw rates are 4.9 and 10 percent. (Here we divided the clicks by the expected looks. Weighting each click by the inverse probability gives $300/0.6+40/0.2=700$ on 7,000 displays, also 10 percent.)

**Exercise 72.18 (medium).** Three rules with reliabilities of 80, 80 and 60 percent judge an email. The first says “advertising”, the other two say “no”. Before the rules, advertising has a probability of 50 percent. What is it after the votes? What if advertising makes up 90 percent of all emails?

*Solution.* The odds are $\frac{0.8}{0.2}\cdot\frac{0.2}{0.8}\cdot\frac{0.4}{0.6}=0.67$, so 40 percent. With 90 percent, the odds before are 9, and after the votes $9\cdot0.67=6$, so 86 percent.

**Exercise 72.19 (medium).** A test set has 5 percent wrong labels. Model A agrees with it in 92 percent of the cases and model B in 90. What is the true accuracy of each, if the wrong labels are independent of the models and there are two classes?

*Solution.* The agreement is $\alpha\cdot0.95+(1-\alpha)\cdot0.05=0.05+0.9\alpha$. So $\alpha=(0.92-0.05)/0.9=96.7$ percent for A and 94.4 for B. The true difference is 2.2 points instead of 2.

**Exercise 72.20 (medium).** In a batch with four products, the scores for a customer are 3 (bought), 2, 2 and 1. The products have the shares 0.01, 0.10, 0.01 and 0.01 in the batches. Calculate the loss with $\tau=1$ without and with the correction for popularity.

*Solution.* Without: $e^3/(e^3+2e^2+e)=20.1/(20.1+14.8+2.7)=0.534$, and the loss is 0.63. With the correction, each score is reduced by $\ln Q$, so each term is divided by $Q$. The terms are $2009$, $73.9$, $739$ and $272$. The share is $2009/3093=0.649$, and the loss is 0.43. The popular second product hardly counts as a counterexample now.

**Exercise 72.21 (medium).** Three sources have 900,000, 90,000 and 10,000 rows. Calculate the shares in the mixture for $\alpha=1$, $0.5$ and $0$. How often is a row of the smallest source used compared with one of the largest for $\alpha=0.5$?

*Solution.* For $\alpha=1$: 90, 9 and 1 percent. For $\alpha=0.5$: the roots are 949, 300 and 100, so 70, 22 and 7 percent. For $\alpha=0$: 33 each. For $\alpha=0.5$, a small row is used $\frac{100/10000}{949/900000}=9.5$ times as often.

**Exercise 72.22 (hard).** Show that a single input cannot be recognized as a leak by the quality of the model alone. Give an example of a legitimate input with an AUC above 0.95 and one of a leak that improves the AUC only from 0.80 to 0.82.

*Solution.* Legitimate: whether a machine is running now predicts whether it will be running in one minute. The value is known in time and is simply a good predictor. A small leak: the average rating of a product, calculated over all of history, contains some ratings that were written after the decision. The effect is small, because most of the ratings are old. So the size of the effect gives a hint of where to look, but the proof is always the question of when the value was known.

**Exercise 72.23 (hard).** In the experiment with chance columns, 20 of 5,000 columns are chosen by all 100 patients. Estimate how strong the best correlation of a pure chance column with the label is. Why does the danger grow with the number of columns and fall with the number of patients?

*Solution.* For $n$ patients, the correlation of a chance column with the label has a standard deviation of about $1/\sqrt n=0.1$. The largest of $m$ independent normal values is about $\sqrt{2\ln m}$ standard deviations. For both signs, $m=10{,}000$, and this gives about 4.3 (a little less in reality). So the best column has a correlation of about 0.4 by pure chance. More columns raise the factor $\sqrt{2\ln m}$ slowly, and more patients reduce $1/\sqrt n$. With 10,000 patients, the largest chance correlation is only 0.04.

**Exercise 72.24 (hard).** Derive the learned probability if positives are kept with probability $a$ and negatives with probability $b$. What has to be added to the output of a logistic model? What goes wrong if $b$ depends on an input, for example if more negatives are kept in Italy?

*Solution.* Among the kept cases, the odds are $\frac{ap}{b(1-p)}$. So the odds are multiplied by $a/b$, and one adds $\ln(b/a)$ to the output to undo it. If $b$ is 0.1 in Italy and 0.01 elsewhere, the necessary addition is different: $\ln0.1$ and $\ln0.01$. With a common correction, all predictions for Italy would be too low by a factor of about ten in relation to the others. One adds the value that belongs to the country, or uses the weight $1/b$ for each kept negative in the training.

**Exercise 72.25 (hard).** Rows of age $a$ days get the weight $2^{-a/h}$. The purchase rate rises linearly by 0.01 percentage points per day, and there are $r$ rows per day. Which systematic error does the weighted mean have, and how does its random error depend on $h$? Which $h$ would you choose for a small shop and which for a large one?

*Solution.* The mean age of the weighted rows is $h/\ln2=1.44\thinspace h$ days (the integral of $a\thinspace2^{-a/h}$ divided by that of $2^{-a/h}$). So the estimate is too low by $0.0144\thinspace h$ percentage points. The random error is $\sqrt{p(1-p)/(2.9\thinspace h\thinspace r)}$. The first grows with $h$, and the second falls. A small shop with few rows needs a long memory because of the second term. A large one can afford a short one and follows changes more quickly.

**Exercise 72.26 (hard, programming, interview topic).** Write a function that divides rows into training, validation and test, such that all rows of a customer stay together, the division is the same every day, and no list of customers has to be stored. Which tests do you write?

*Solution.* The function `part` in this chapter: a hash of a fixed word and the customer's number, converted into a number between 0 and 1, and compared with two limits. The fixed word allows another project to have a different division. Tests: the same customer always gets the same part, also in another process. (The built-in function `hash` in Python changes between processes for texts, so it must not be used.) For 100,000 invented customers, the shares are close to 80, 10 and 10 percent. If the limit for the test grows from 10 to 12 percent, no customer leaves the test set. An empty number raises an error.

**Exercise 72.27 (hard, programming, interview topic).** You have a table of customers with columns “premium from” and “premium until”, and a table of decisions. For each decision, find out whether the customer was premium at that time. Several periods per customer are possible, and an open period has no end. Which mistakes are typical?

*Solution.* Join on the customer and the condition that the start is not after the decision and the end is after the decision or unknown. Typical mistakes: a decision exactly at the end belongs to both periods if both limits are included, so include the start and exclude the end. Overlapping periods give two rows for one decision, so count the rows before and after the join and stop if the number has grown. An ordinary join drops customers without any period, so use a left join and treat “nothing found” as “not premium”. And a period may have been entered late, so the time at which it was entered must also lie before the decision.

**Exercise 72.28 (hard, interview topic).** A model for recognizing defects is right in 99 percent of the test images and fails in the factory. All images of defective parts were taken on Tuesdays, when an expert was present, and the good parts on other days. Explain the failure. How would you have found it before?

*Solution.* The model has probably learned the light, the background or the camera setting of Tuesdays and not the defects. The random division put Tuesdays on both sides, so the test could not show it. One finds it by asking how the rows came about. A test with an unrelated question helps too: can a model recognize the *day* from the image margins without the part? If so, the days are distinguishable and the danger is real. The remedy is to collect good and defective parts on the same days, with the same camera, and to test on days and machines that do not occur in the training.

**Exercise 72.29 (hard).** In the second version of learning from generated data, each round adds as many generated as original values. What changes if in each round $c$ times as many generated values are added? Calculate the factor for the error after many rounds for $c=1$ and $c=2$.

*Solution.* After $n$ rounds there are $T+(n-1)cT$ values. The newest block has $cT$ values, so its random error has the variance $\sigma^2/(cT)$, and it enters with the share $\frac{c}{1+(n-1)c}$. Its contribution to the squared error is $\frac{\sigma^2}{cT}\cdot\frac{c^2}{(1+(n-1)c)^2}=\frac{\sigma^2}T\cdot\frac c{(1+(n-1)c)^2}$. Adding up from $n=2$ and the 1 of the first round gives for $c=1$: $\pi^2/6=1.64$. For $c=2$: $1+2\thinspace(\frac19+\frac1{25}+\frac1{49}+\dots)$. The sum of the inverse squares of all odd numbers is $\pi^2/8$, so the bracket is $\pi^2/8-1=0.234$ and the factor is 1.47. More generated values per round make the error *smaller*, because each block then repeats the last estimate more faithfully. But no amount makes it better than the 1 of the real data.

**Exercise 72.30 (hard, design).** A start-up wants to recognize whether calls to a hotline are urgent. There are 50,000 recorded calls without labels and a budget of 5,000 euros. A person needs three minutes for a call and costs 20 euros per hour. A language model labels a transcript for one cent. Plan the labels.

*Solution.* One human label costs one euro, so 5,000 at most, and all 50,000 by the model would cost 500 euros. First, two people write an instruction and label the same 200 calls (400 euros). If kappa is below about 0.6, they improve the instruction. Then 1,000 *random* calls are labelled by people and kept as the test (1,000 euros). They also show how often the language model is wrong, separately for dialects, short calls and noise. If it is good enough, it labels all 50,000 (500 euros). A small model is trained with these. People label 1,500 calls on which the two models disagree or are uncertain, and these get a higher weight (1,500 euros). The remaining 1,600 euros are kept for calls from the first weeks of real use, because these will differ from the recorded ones. Before the start, check whether the callers have agreed to the recording and whether the transcripts may be sent to an outside service at all.

### Check the small calculations of this chapter

The next program repeats the calculations that we did by hand. If a number in the text were wrong, one of the tests would fail.

```python
# The small hand calculations of this chapter.
import math
import numpy as np
near = lambda x, y, tol=6e-3: np.allclose(x, y, atol=tol, rtol=0); e, ln = math.exp, math.log; F = lambda d, m: 1 - e(-d / m)
assert near([5000 * 20 * 500 * 86400 / 1e12, 10000 * 200 * 86400 / 1e9, .005 / .05], [4.32, 172.8, .1]) and near([.08 * F(1, 3), .08 * F(7, 3), .08 * F(14, 3)], [.023, .072, .079], 6e-4)
def rate(ages, clicks, bought, mean): return sum(bought) / (clicks * len(ages)), sum(bought) / (clicks * sum(F(a, mean) for a in ages))
assert near(rate([1, 2, 3], 1000, [20, 31, 39], 2), [.03, .04994], 1e-4) and near(rate([1, 3, 10], 2000, [28, 63, 97], 3), [.0313, .05], 1e-4)
late = lambda p, m, a: (p * e(-a / m), p * e(-a / m) / (1 - p + p * e(-a / m))); assert near([.3 * .5 * e(-.5), .7 + late(.3, 2, 1)[0], .7 + late(.3, 2, 6)[0], late(.3, 2, 1)[1], late(.3, 2, 6)[1], late(.2, 4, 8)[1]], [.091, .882, .715, .21, .02, .033], 6e-4 * 10)
assert near([.1 * F(1, 2), F(2, 4), F(12, 4)], [.039, .393, .95]) and near([.9 * .01, .9 * .01 + .1, .9 * .01 + .1 * .2, (350 + 3000) / 1e4, (350 + 600) / 1e4], [.009, .109, .029, .335, .095], 1e-6)
assert near([.06 / .3, .03 / .25, 340 / 3400, (300 / .6 + 40 / .2) / 7000], [.2, .12, .1, .1], 1e-9)
# Negatives from a batch; leaving out negatives; weights for hard cases.
def loss(s, Q=None): t = np.exp(s) / (1 if Q is None else np.array(Q)); return -ln(t[0] / t.sum())
assert near([loss(np.array([2., 1, 0])), loss(np.array([3., 2, 2, 1])), loss(np.array([3., 2, 2, 1]), [.01, .1, .01, .01])], [.41, .63, .43]) and near([.10 / .05, .02 / .001], [2, 20])
back = lambda q, w: w * q / (1 - q + w * q); kept = lambda p, w: p / (p + w * (1 - p)); assert near([back(.2, .01), back(.2, .05), kept(.01, .01), back(kept(.37, .02), .02)], [.00249, .01235, .5025, .37], 5e-5)
assert near([ln(.01), 1 / 11, 51900 - 2000 - 49900, 2000 / 51900], [-4.605, .0909, 0, .0385], 6e-4) and near([-ln(.9), -.01 * ln(.9), -ln(.1), -.81 * ln(.1)], [.105, .001, 2.303, 1.865], 6e-4)
# People, rules and models as judges.
kappa = lambda a, b, agree: (agree - a * b - (1 - a) * (1 - b)) / (1 - a * b - (1 - a) * (1 - b)); assert near([kappa(.1, .12, .9), kappa(.03, .03, .97), 60 / 160], [.49, .485, .375])
yes, no = .2 * .9 * .4 * .45, .8 * .05 * .6 * .5; assert near([yes, no, yes / (yes + no)], [.0324, .012, .73]) and near([.8 * .2 + .15 * .8, .13 / .65, .07 / .8], [.28, .2, .0875])
seen = lambda a, eps: a * (1 - eps) + (1 - a) * eps; assert near([seen(.95, .1), seen(.90, .1), (.92 - .05) / .9, (.90 - .05) / .9], [.86, .82, .967, .944], 6e-4)
n = lambda p, m: 1.96 ** 2 * p * (1 - p) / m ** 2; assert near([n(.8, .03), n(.5, .02)], [683, 2401], .5) and near([9 * 3 / 7 * 2 / 3, 18 / 25, 4 * .25 * 2 / 3, 6 / 7], [2.571, .72, .667, .857], 6e-4) and near([ln(9), ln(7 / 3), ln(1.5)], [2.20, .85, .41])
assert near([.9 * .3 + .05 * .7, .9 * .3 + .2 * .7], [.305, .41], 1e-9) and near([.45 / .475, .009 / (.009 + .0495)], [.947, .154], 6e-4)
# Generated data: exact recursion of the squared error against the sums of the text.
def rounds(c, N):
    err = 1.0
    for k in range(2, N + 1): err += c / (1 + (k - 1) * c) ** 2
    return err
assert near([rounds(1, 20), rounds(1, 10 ** 5), math.pi ** 2 / 6, rounds(2, 10 ** 5), 1 + 2 * (math.pi ** 2 / 8 - 1)], [1.596, 1.645, 1.645, 1.467, 1.467], 6e-4)
# Memory of weights, mixtures, chance in the PSI, chance correlations.
w = 2.0 ** (-np.arange(0, 3000, .01) / 15); a = np.arange(0, 3000, .01); assert near([w.sum() ** 2 / (w ** 2).sum() * .01, (a * w).sum() / w.sum()], [2 * 15 / ln(2), 15 / ln(2)], .02) and near([2 / ln(2), 1 / ln(2), 30 / ln(2)], [2.89, 1.44, 43.3], .02)
mix = lambda ns, al: np.array(ns, float) ** al / (np.array(ns, float) ** al).sum(); assert near(mix([1e6, 1e4], .5)[1], 1 / 11) and near(mix([9e5, 9e4, 1e4], .5), [.703, .222, .074], 6e-4) and near((100 / 1e4) / (948.7 / 9e5), 9.49, .01)
assert near([9 * (1 / 100 + 1 / 100), 9 * 2e-6], [.18, 1.8e-5], 1e-9) and near(math.sqrt(2 * ln(1e4)), 4.29) and near([400e6 * .05 / 1e6, 40e6 * 60 * 1000 / 1e12], [20, 2.4])
print("all small examples of this chapter: passed")
```

## Fundamentals and follow-up

### Point-in-time training records

**Fundamentals.** A product price changes at noon. You train a predictor for decisions made at 11 a.m. Which version of the price belongs in that example?

**Follow-up.** Events arrive late and sometimes carry a timestamp earlier than their upload time. Define an offline join that reproduces what the model saw.

### Worked solutions

**Fundamentals.** The price that the system knew at 11 a.m. The new price from noon did not exist yet, and a model that sees it in the training would know the future.

**Follow-up.** For each decision, consider only entries that had both happened *and arrived* before the decision. Among these, take the one with the latest time of validity, and decide ties by a running number, just as the running system does. To test the join, take one past day, calculate the inputs of all its decisions, and compare them with the values that the system stored. Look at every difference, especially for late and repeated events.

## Further reading

Olivier Chapelle, "Modeling delayed feedback in display advertising" (KDD 2014), introduces the delayed-conversion likelihood, and Sofia Ira Ktena et al., "Addressing delayed feedback for continuous training with neural networks in CTR prediction" (RecSys 2019), the importance-weighted alternatives. Xiao Ma et al., "Entire space multi-task model" (SIGIR 2018), addresses sample selection in conversion modelling. Thorsten Joachims, Adith Swaminathan and Tobias Schnabel, "Unbiased learning-to-rank with biased feedback" (WSDM 2017), formalizes position-bias correction. Xinran He et al., "Practical lessons from predicting clicks on ads at Facebook" (ADKDD 2014), describes negative downsampling with recalibration. Alexander Ratner et al., "Snorkel: rapid training data creation with weak supervision" (VLDB 2017), presents weak supervision. Neoklis Polyzotis et al., "Data validation for machine learning" (MLSys 2019), and Eric Breck et al., "Data validation for machine learning" at Google, describe production data validation. Shachar Kaufman et al., "Leakage in data mining: formulation, detection, and avoidance" (TKDD 2012), catalogues leakage. A. P. Dawid and A. M. Skene (1979) introduced annotator-confusion models. Chapter 65 develops point-in-time joins in SQL, and Chapter 57 the theory of distribution shift. For the theory added in this edition: Charles Manski, "Anatomy of the selection problem" (Journal of Human Resources, 1989); Himabindu Lakkaraju et al., "The selective labels problem" (KDD 2017); A. Philip Dawid and Allan Skene, "Maximum likelihood estimation of observer error-rates using the EM algorithm" (Applied Statistics, 1979); Walter Rogan and Beth Gladen, "Estimating prevalence from the results of a screening test" (American Journal of Epidemiology, 1978); Sofia Ira Ktena et al. ([arXiv:1907.06558](https://arxiv.org/abs/1907.06558)), Shota Yasui et al. ([arXiv:2002.02068](https://arxiv.org/abs/2002.02068)) and Jia-Qi Yang et al. ([arXiv:2012.03245](https://arxiv.org/abs/2012.03245)) on delayed feedback; and Eric Breck et al., "Data validation for machine learning" (MLSys 2019).

**Primary course material (Appendix E).** [D01: Machine Learning Systems, Volume I: Introduction to Machine Learning Systems](source:D01); [D06: Production ML engineering: technical debt and readiness](source:D06); [D07: Distributed-systems foundations: MapReduce, Dynamo, Spanner, Raft](source:D07).

*Added in December 2026.* Read as full pages or detailed summaries: Kapoor and Narayanan, [Leakage and the reproducibility crisis in machine-learning-based science](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856) (Patterns, 2023); Gerstgrasser et al., [Is model collapse inevitable? Breaking the curse of recursion by accumulating real and synthetic data](https://arxiv.org/abs/2404.01413) (2024). Read as abstracts and search extracts: Kazdan et al., [Collapse or thrive?](https://arxiv.org/abs/2410.16713) (2024); Egami et al., [Using imperfect surrogates for downstream inference: design-based supervised learning](https://arxiv.org/abs/2306.04746) (2023); Audinet de Pieuchon et al., [Benchmarking debiasing methods for LLM-based parameter estimates](https://arxiv.org/abs/2506.09627) (2025). Named as the standard reference and not read again: Angelopoulos et al., [Prediction-powered inference](https://arxiv.org/abs/2301.09633) (2023). The questions marked as reported come from PracHub: [click rate with deduplication](https://prachub.com/interview-questions/implement-streaming-ctr-with-deduplication) and [click rate and revenue over a stream](https://prachub.com/interview-questions/implement-deduped-ctr-rpm-aggregator-over-event-stream) (Roblox), [counting service for advertisements](https://prachub.com/interview-questions/design-an-ad-click-aggregation-service) (Meta), and [cleaning in one pass](https://prachub.com/interview-questions/build-a-one-pass-data-cleaning-pipeline) (xAI, of which only a one-line outline is public). Their origin was not verified, and the wording here is ours.

