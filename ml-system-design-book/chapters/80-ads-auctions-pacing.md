# Ads, auctions, and budget pacing

An advertiser offers to pay for a click. Another offers to pay for a completed purchase. Both want the same empty place on the same page, and the page is being loaded right now. To compare the two offers, you need to express them in the same units. That is a calculation with probabilities. But suppose that the second advertiser wins, the shopper sees the ad and buys. Was the purchase caused by the ad, or would the shopper have bought anyway?

These are two different calculations. The first helps to choose and price an ad under the rules of an auction. The second helps to estimate the value of showing it. A good advertising system needs both, and a surprising number of mistakes come from answering one question with the other's number. In this chapter we work through both, together with the limits that make them difficult in practice: budgets that must last a whole day, pages with little space, and people who came to read something and not to see ads.

You need no knowledge of advertising. We follow one small shop that sells bicycle lamps, from its first ad to the question whether the money was well spent.

## A shop that sells bicycle lamps

### From a picture on a screen to a sale

A shop sells bicycle lamps on the internet. It would like more people to know this. So it writes a short text, adds a picture of a lamp, and asks a news app to show this ad to people who read about cycling.

The words that we need describe what can happen next. Each time the ad appears in front of a person, this is one **impression**. Some people touch the ad and arrive at the shop. This is a **click**. Some of those who arrive buy a lamp. The action that the advertiser hopes for in the end is called a **conversion**. Here it is a purchase, for another company it may be an installed program, a booked table or a request for information.

Suppose the shop has 100,000 impressions, 2,000 clicks and 100 purchases. Two fractions summarize this:

```math
\text{click-through rate (CTR)}=\frac{2{,}000}{100{,}000}=2\%,\qquad\text{conversion rate (CVR)}=\frac{100}{2{,}000}=5\%.
```

Notice that the two fractions have different denominators. The CTR divides by impressions, the CVR divides by *clicks*. So the share of impressions that end with a purchase is not 5 percent but

```math
\frac{100}{100{,}000}=0.02\cdot0.05=0.001,
```

one in a thousand. Much confusion in this field comes from forgetting which denominator belongs to a rate.

The steps from impression to click to purchase form a **funnel**, wide at the top and narrow at the bottom. After the purchase there can be further steps. Some lamps are sent back. Some customers return and buy a second one.

### What is one impression worth?

A lamp costs the customer 45 euros, and after paying for the lamp itself, the postage and the packaging, 20 euros remain for the shop. We call this 20 euros the *value* of a purchase. From it we can calculate backwards. A click leads to a purchase in 5 of 100 cases, so on average a click is worth $0.05\cdot20=1$ euro. An impression leads to a click in 2 of 100 cases, so an impression is worth $0.02\cdot1=0.02$ euros, two cents.

If the shop pays more than two cents per impression, it loses money. If it pays less, it earns something. This number, the largest price at which the ad still makes sense, is the reason why everything in this chapter depends on predicting probabilities well.

Two cents is an awkward number to talk about, so the field multiplies by one thousand. A thousand impressions are worth 20 euros to the shop. The price or value of a thousand impressions is called **CPM**, *cost per mille*, from the Latin word for thousand.

### Who sells, who buys, and who stands between them

The owner of the app or the website that shows ads is the **publisher**. A **platform** runs the system that decides which ad appears. In a social network, a search engine or a large online shop, publisher and platform are the same company, and the whole chapter could happen within its computers.

On the open web, more companies take part. The publisher uses a program that offers its empty places for sale, a **supply-side platform** (SSP). The advertisers use a program that buys for them, a **demand-side platform** (DSP). They meet at an **ad exchange**, which holds an auction for each single impression while the page is loading. This is **real-time bidding**: the exchange sends a description of the empty place to the buyers, waits a fraction of a second for their offers, and announces the winner. Each company on the way keeps a part of the money, so what the advertiser pays and what the publisher receives are different numbers.

The places differ too. In **search advertising** the person has just typed what they want, for example “bright bicycle lamp”, and advertisers bid on such words. In **display advertising** the ad stands next to an article, and the system knows only the topic of the page and perhaps something about the reader. **Sponsored products** in an online shop look like normal search results but are paid for. They have a special property: the shop also earns when the product is sold, so a bad ad costs it twice. And in a feed, ads appear between the posts of friends. The calculations below are the same for all of these. What changes is how much we know about the person's wishes.

## Stakeholders and objectives

### Three parties at one table

An ad system serves three parties, and they want different things. The **users** want to read their news. They accept ads if these are relevant, few and not annoying. The **advertisers** want purchases, or whatever their conversion is, at an acceptable cost, and they want their budget to be spent as planned. The **platform** wants revenue. But it wants it next year too, and this requires that the users and the advertisers are still there.

It is easy to earn more this week. Show twice as many ads. The users dislike it, open the app less often, and after some months there are fewer places to sell. It is also easy to charge advertisers more than the ads are worth to them. They notice it, reduce their budgets and leave. So the goal is not the revenue of the day. It is a combination of advertiser value, platform revenue and user experience, with a limit on each that must not be crossed, a **guardrail**.

For each party there are numbers that show how it is doing. The platform looks at revenue, profit and the speed of its answers. The advertiser looks at purchases, at whether the budget was delivered, and at **return on investment** (ROI), the profit divided by the cost. The users' side is seen in how often they come back, how often they hide an ad and how many ads they get. And there is the market as a whole: how many advertisers take part, whether one of them wins nearly everything, whether small ones can enter. A report with only one of these four groups of numbers hides the trouble in the others.

The best known number of the first group is **revenue per mille** (RPM), the revenue per thousand impressions:

```math
\mathrm{RPM}=\frac{\text{revenue}}{\text{impressions}}\times1000 .
```

If 54,000 impressions brought 1,080 euros, the RPM is 20 euros. It is useful for comparing days of different size. But be careful with it as a goal. Remove the half of the impressions that earns less, and the RPM rises while the revenue falls.

### Different ways to pay

Advertisers buy on different terms, and the terms say who carries the risk. With a **CPM** campaign the advertiser pays per thousand impressions, whether anybody clicks or not. The risk lies with the advertiser. With a **CPC** campaign, *cost per click*, it pays only for clicks. Now the platform loses if it shows the ad to people who never click. With a **CPA** campaign, *cost per action*, it pays per conversion, and the platform also carries the risk that people click but do not buy. Finally, in a **value-optimization** campaign the advertiser does not name a price at all. It gives a budget and says “bring me as much sales value as possible”, or “at least 4 euros of sales for each euro of advertising”. This last number is a target for the **return on ad spend** (ROAS), sales value divided by ad cost. ROAS uses the sales, ROI uses the profit. The lamp shop with a ROAS of 4 pays 11.25 euros for a sale of 45 euros and keeps $20-11.25=8.75$.

How can one auction compare a bid per impression, a bid per click and a bid per purchase? By asking the same question of each: *how much money do we expect from one impression of this ad?* For the CPC campaign, the payment happens only if there is a click. So the expected payment is the bid times the probability of a click. For the CPA campaign, it is the bid times the probability that there is a click *and* a purchase after it. If we multiply by one thousand, we get the **effective CPM**, or **eCPM**:

```math
\text{eCPM}=1000\times\begin{cases}b_{\text{CPM}}/1000 & \text{CPM bid}\\ b_{\text{CPC}}\cdot\hat p_{\text{click}} & \text{CPC bid}\\ b_{\text{CPA}}\cdot\hat p_{\text{click}}\cdot\hat p_{\text{conv}\mid\text{click}} & \text{CPA bid}\end{cases}
```

Here $b$ is the bid in the unit of the campaign and $\hat p$ is a predicted probability. The hat reminds us that it comes from a model. In reports the predictions are often called **pCTR** and **pCVR**.

The lamp shop bids what a purchase is worth to it, 20 euros per purchase. Its eCPM is $1000\cdot20\cdot0.02\cdot0.05=20$ euros. Four others want the same place, and each bids in its own way. A small program does the calculation for all of them:

```python
# One free place, five offers in three different units. Bids are in euros.
offers = [
    # name, unit of the bid, bid, P(click), P(purchase | click)
    ("lamp shop", "CPA", 20.00, 0.020, 0.05),
    ("bike tours", "CPC", 0.80, 0.030, 0.02),
    ("helmet brand", "CPM", 15.00, 0.010, 0.01),
    ("casino game", "CPC", 3.00, 0.004, 0.10),
    ("bank", "CPA", 90.00, 0.005, 0.04),
]

def value_per_display(unit, bid, p_click, p_buy):
    """The expected payment for ONE display, in euros."""
    if unit == "CPM":
        return bid / 1000
    if unit == "CPC":
        return bid * p_click
    if unit == "CPA":
        return bid * p_click * p_buy
    raise ValueError(f"unknown unit {unit}")

table = []
for name, unit, bid, p_click, p_buy in offers:
    ecpm = 1000 * value_per_display(unit, bid, p_click, p_buy)
    table.append((ecpm, name, unit, bid))
table.sort(reverse=True)
for ecpm, name, unit, bid in table:
    print(f"{name:13s} bids {bid:6.2f} per {unit}: eCPM {ecpm:5.1f}")
```

| Advertiser | Bid | Predicted click | Predicted purchase after a click | eCPM in euros |
|---|---|---|---|---|
| bike tours | 0.80 per click | 3% | 2% | 24 |
| lamp shop | 20 per purchase | 2% | 5% | 20 |
| bank | 90 per purchase | 0.5% | 4% | 18 |
| helmet brand | 15 per thousand impressions | 1% | 1% | 15 |
| casino game | 3.00 per click | 0.4% | 10% | 12 |

Look at the casino game. It offers by far the most for a click, almost four times as much as the bike tours, and it comes last, because almost nobody would click on it. Ranking by the bid alone would show the ad that earns least and annoys most. Now look at the tours and compare them with an imaginary ad that is clicked by 10 percent of the people but offers only one cent per click. Its eCPM is 1 euro. Ranking by the click rate alone would show it. Neither number is sufficient, but their product has a clear meaning: it is an amount of money.

This is why the predictions must be right as *numbers* and not only in their order. A bid times a probability is an amount of money. If the probability is too high by a fifth, the amount is too high by a fifth.

One mistake occurs so often that it has become an interview question. The formula for the CPA bid needs the probability of a purchase *given a click*. Some models predict the probability of a purchase *per impression*. For the lamp shop these are 0.05 and 0.001. If the second kind of model is multiplied by the click probability once more, the shop's eCPM becomes $1000\cdot20\cdot0.02\cdot0.001=0.4$ instead of 20, and it never wins again. The multiplication is right only if the definitions of the two models fit together: the same meaning of “click”, the same time limit for a purchase, and the condition in the second model equal to the event in the first.

### The ranking score

The platform usually does not rank by the money alone. A typical score adds two terms for the user:

```math
\text{score}=\text{eCPM}+\alpha\cdot\text{quality}-\beta\cdot\text{user cost}.
```

The **quality** is a predicted positive reaction: is the ad relevant, does the shop's page load quickly and contain what the ad promised? The **user cost** is a predicted negative reaction: the person hides the ad, reports it, or closes the app. The factors $\alpha$ and $\beta$ translate these into euros per thousand impressions.

With $\beta=2$ euros for each predicted hide per thousand impressions, an ad with eCPM 24 that will be hidden 3 times per thousand gets $24-6=18$ and loses against the lamp shop with 20, hidden 0.5 times, which gets 19. Where does the 2 come from? It is a statement about the future: how much revenue is lost, on average, because a person hid an ad and now uses the app less? This can be estimated by long experiments, and we return to it in the section about ad load.

Quality terms also protect against **manipulation**. An advertiser can raise its click rate with a picture that promises something that the page does not contain. Such **clickbait** makes the predicted click probability larger, so the ad wins more often, although nobody buys. This is an example of *Goodhart's law*: when a measure becomes a target, it ceases to be a good measure. A system that looks at what happens *after* the click is harder to fool.

### Going deeper into the funnel

If purchases are better than clicks as a goal, why stop at purchases? For a shop that also pays for returned goods, we could predict the whole chain: click, product put into the basket, purchase, return. For ad number $i$, a value per impression could then be

```math
U_i=p_{\text{purchase},i}\cdot\text{value}_i-\lambda\thinspace p_{\text{return},i}\cdot\text{cost}_i ,
```

where $\lambda$ says how seriously the platform takes the cost of a return. Take two lamps, both with 1 purchase per thousand impressions and 20 euros of profit. The first is returned in 5 percent of the purchases, the second in 40 percent, and a return costs 8 euros. With $\lambda=1$, a thousand impressions of the first are worth $20-0.05\cdot8=19.6$ euros and of the second $20-0.4\cdot8=16.8$. (A complete calculation would also subtract the lost profit. Then the second falls to 8.8.)

But each step down the funnel has a price. There were 2,000 clicks, only 100 purchases, and perhaps 10 returns, and the returns arrive three weeks later. So a deeper goal is closer to what we want and at the same time harder to learn, because its labels are rarer and later. This exchange, *deeper business signal against sparser and later supervision*, comes back again and again. The usual answer is to predict several steps with one model, so that the many clicks help to learn something useful for the few purchases.

## Architecture

### From the empty place to the bill

Figure 80.1 shows the way of one request. The app reports: “a person who reads about cycling in Italy has an empty place in the feed”. Then the following happens, usually within some tens of milliseconds.

![Figure 80.1. An ad-serving system. Prediction estimates value; the auction and pacing decide allocation and price; billing and attribution turn events into money and labels. Prediction, policy, pricing and budget state are separate components.](../diagrams/sd-ads-architecture.pdf)

First the system collects the campaigns that *may* take part. This is **eligibility**. The advertiser has described whom it wants to reach, by place, language, interests or search words. This description is called **targeting**. A campaign also needs money left in its budget, must be within its dates, must be allowed for this person by law and by the rules of the platform, and must not have been shown to this person too often already.

The campaigns that remain may still be many thousands. **Ad retrieval** picks the promising ones quickly, with simple models. Today many advertisers leave the choice of the audience to the platform, and then retrieval does most of the work that targeting did before. Often this is a **two-tower model**: one network turns the person into a vector, another one turns the ad into a vector, and ads with a large inner product are candidates. The vectors of the ads can be calculated in advance. A **pre-ranker** reduces the thousands to some hundreds. Then the **prediction models** estimate for each remaining ad how likely a click, a purchase and a negative reaction are.

Now comes the **auction**. It combines these probabilities with the bids, applies minimum prices, and determines who wins and what the winner pays. It also uses a factor for each campaign that makes its money last until the evening. This is **pacing**, to which a long section is devoted. At the end, **allocation** decides where the ads stand between the other contents of the page, or whether there should be no ad at all.

Afterwards the events come in: the ad was visible, somebody clicked, somebody bought. They are stored, duplicates are removed, and clicks by robots are filtered out. What remains is sent to the **billing** system, and to the training data of tomorrow.

### Targeting is not ranking

The two words *targeting* and *ranking* are sometimes used as if they were the same. Targeting answers a question with yes or no: *may this ad take part?* Ranking answers a question of degree: *which of the permitted ads is best?* The first is a rule that the advertiser has signed. A very good prediction cannot overrule it.

For the yes-or-no question we do not go through all campaigns one by one. We prepare, for each attribute, a list of the campaigns that accept it: one list for “Italy”, one for “cycling”. Such a list, from the attribute to the campaigns, is an **inverted index**, the same data structure as in a search engine. For a request, we join the lists within one attribute (cycling *or* news) and intersect them over the attributes (country *and* topic). A campaign that has no wish about the topic stands in a special list that always counts.

```python
from collections import defaultdict

# Which campaigns may take part? One list of campaign numbers per attribute.
campaigns = {}
def add(number, name, country, topic, budget, cap):
    campaigns[number] = dict(name=name, country=country, topic=topic,
                             budget=budget, cap=cap)
add(1, "lamp shop", {"IT", "DE"}, {"cycling"}, budget=100, cap=3)
add(2, "bike tours", {"IT"}, {"cycling", "travel"}, budget=0, cap=3)
add(3, "helmet brand", {"IT"}, {"cycling"}, budget=50, cap=2)
add(4, "bank", {"IT", "FR"}, set(), budget=900, cap=5)
add(5, "ski hotel", {"IT"}, {"skiing"}, budget=70, cap=3)
index = defaultdict(set)
for number, c in campaigns.items():
    for field in ("country", "topic"):
        # An empty set means "no restriction": file it under a wildcard.
        for item in c[field] or {"*"}:
            index[field, item].add(number)

def eligible(request, seen):
    """seen[number]: how often this person has seen the campaign today."""
    result = None
    for field in ("country", "topic"):
        matching = set(index[field, "*"])
        for item in request[field]:
            matching |= index[field, item]
        result = matching if result is None else result & matching
    reasons = {}
    for number in sorted(result):
        c = campaigns[number]
        if c["budget"] <= 0:
            reasons[c["name"]] = "no budget left"
        elif seen.get(number, 0) >= c["cap"]:
            reasons[c["name"]] = "shown often enough"
        else:
            reasons[c["name"]] = "takes part"
    return reasons

request = dict(country={"IT"}, topic={"cycling", "news"})
print(eligible(request, seen={3: 2}))
```

The ski hotel is not in the output at all, because its topic does not match. The other four match, but only two take part. The bike tours have no budget left, and this person has already seen the helmet ad twice. In a real system the lists are stored in a compressed form and the budget is asked last, because it changes every second and the lists change rarely.

The steps before the auction set a limit for everything after them. If the best ad for a person is thrown away by retrieval, the most accurate prediction model never sees it. So one measures the **recall** of the early steps: of the ads that the full model would have put on top, how many survived? Chapter 78 calculates how many candidates the early steps must keep.

### Prediction and policy stay separate

There is a design rule that experienced teams defend. The models only estimate: this ad will be clicked with probability 0.02. The decisions about money, that is bids, minimum prices, pacing, limits and payments, are made by a separate program, the **auction engine**, which calculates with fixed and readable rules.

Why not one large network that gets everything and returns the winner and the price? Imagine that an advertiser asks why it paid 0.67 euros for a click yesterday. With the separate engine, the answer is a line of arithmetic with stored numbers. With the large network, there is no answer. Imagine further that the company wants to change the minimum price. With the separate engine this is a new number, tested in the afternoon. With the large network, it is a new training. And a new version of the click model would silently change the prices.

The same argument answers a frequent question: *why not optimize revenue directly?* One can train a model on past revenue. But past revenue is the result of the old auction, the old bids and the old budgets. An estimate of “how likely is a click” remains useful when these rules change. An estimate of “how much did we earn” does not. Whoever wants to learn the whole decision from data needs experiments and methods for learning from decisions that were not taken, which are much harder than predicting a click.

## Prediction

### Click models

The first prediction is $\hat p_{\text{click}}=P(\text{click}\mid\text{person, ad, place, moment})$. As a learning problem it looks simple: each impression is an example, and the label is 1 if it was clicked. Three things make it special. There are enormous numbers of examples, billions per day on a large platform. The label 1 is rare, a few percent or less. And the inputs are mostly **categories** with very many values: the person, the ad, the advertiser, the campaign, the picture or text (the **creative**), the place on the page, the search words, the device.

What does a model do with an input such as “ad number 7,312,554”? The simplest way gives each value its own weight. The probability is then

```math
\hat p=\frac1{1+e^{-s}},\qquad s=w_0+w_{\text{ad}}+w_{\text{topic}}+w_{\text{place}}+\dots
```

This is **logistic regression**. The weight $w_0$ sets the general level. With $w_0=-3.9$ and all others zero, $\hat p=1/(1+e^{3.9})=0.02$. An ad with weight $+0.7$ multiplies the odds of a click by $e^{0.7}\approx2$, so its probability is about 4 percent.

But weights that are simply added cannot express “this person likes cycling, and *this ad is about* cycling”. Liking cycling says little alone, and being about cycling says little alone. Only the combination matters. So one adds a **feature cross**, a new category for each pair of values, here “likes cycling AND about cycling”, with its own weight. The number of such pairs is huge. To keep the table of weights at a fixed size, one calculates a number from the text of the feature and uses it as the position in the table. This is **hashing**. Now and then two features fall into the same position. With a large table this happens rarely and does little harm.

The weights are learned **online**: the examples come one after the other, the model predicts, sees the label, and changes the weights a little. For features that are seen millions of times, the steps should become small, and for a feature that has just appeared they should be large. The method **FTRL-Proximal**, described for Google's click prediction by McMahan and colleagues in 2013, does this with a separate step size for each weight. It also keeps a weight at exactly zero until there is enough evidence for it, so that the table of the weights that are really used stays small.

The method stores two numbers for each feature. The first, $n$, is the sum of the squared gradients so far. For one example with prediction $\hat p$ and label $y$, the gradient of the loss is simply $\hat p-y$ for each feature that is present. The second, $z$, is the sum of these gradients, corrected for the places where the weight stood when they were measured. From both, the weight is calculated when it is needed. It is the $w$ that minimizes

```math
z\thinspace w+\frac12\left(\frac{\beta+\sqrt n}{\alpha}+\lambda_2\right)w^2+\lambda_1\vert w\vert .
```

The first term pushes the weight against the gradients. The second one keeps it near zero, more strongly the more data there are, and this is what makes the steps smaller. The third one asks a fixed price for being different from zero. For a positive $w$ the derivative is $z+(\dots)w+\lambda_1$, and it is zero at $w=-(z+\lambda_1)/(\dots)$. This is positive only if $z$ is below $-\lambda_1$. By symmetry, the weight is exactly zero whenever $\vert z\vert\le\lambda_1$. For example, let $z=-2$, $n=9$, $\alpha=0.1$, $\beta=1$, $\lambda_1=0.5$ and $\lambda_2=1$. The bracket is $4/0.1+1=41$, and $w=1.5/41=0.037$. With $z=-0.4$ the weight would be zero, and the feature need not be stored in the model that serves the requests.

```python
import zlib
import numpy as np

# A click model for sparse categories, trained in one pass over a stream.
cm_rng = np.random.default_rng(8010)
BUCKETS = 2 ** 16

def slots(fields, crosses):
    """Turn {"user": 3, "ad": 7} into positions of a long table of weights."""
    names = [f"{k}={v}" for k, v in fields.items()]
    names += [f"{a}={fields[a]}&{b}={fields[b]}" for a, b in crosses]
    return np.array([zlib.crc32(s.encode()) % BUCKETS for s in names] + [BUCKETS])

class FTRL:
    """Logistic regression with one step size per weight and an L1 penalty."""
    def __init__(self, alpha=0.1, beta=1.0, l1=0.5, l2=1.0):
        self.alpha, self.beta, self.l1, self.l2 = alpha, beta, l1, l2
        self.z = np.zeros(BUCKETS + 1)
        self.n = np.zeros(BUCKETS + 1)

    def weights(self, i):
        z = self.z[i]
        scale = (self.beta + np.sqrt(self.n[i])) / self.alpha + self.l2
        w = -(z - np.sign(z) * self.l1) / scale
        return np.where(np.abs(z) <= self.l1, 0.0, w)

    def predict(self, i):
        return 1 / (1 + np.exp(-self.weights(i).sum()))

    def update(self, i, p, y):
        g = p - y
        sigma = (np.sqrt(self.n[i] + g * g) - np.sqrt(self.n[i])) / self.alpha
        self.z[i] += g - sigma * self.weights(i)
        self.n[i] += g * g

# The truth: 20 topics, 200 ads. Interest and topic of the ad must match.
T = 120_000
user_topic = cm_rng.integers(0, 20, T)
ad = cm_rng.integers(0, 200, T)
place = cm_rng.integers(0, 3, T)
ad_topic = cm_rng.integers(0, 20, 200)
ad_quality = cm_rng.normal(0, 0.4, 200)
logit = -3.6 + ad_quality[ad] - 0.5 * place + 1.8 * (ad_topic[ad] == user_topic)
p_true = 1 / (1 + np.exp(-logit))
y_click = cm_rng.random(T) < p_true

def entropy(p, y):
    return -np.mean(np.where(y, np.log(p), np.log(1 - p)))

late = np.arange(T) >= T // 2
base = np.full(late.sum(), y_click[late].mean())
variants = {"single features": [], "with likes x about": [("likes", "about")]}
for name, crosses in variants.items():
    model = FTRL()
    p_hat = np.empty(T)
    for t in range(T):
        row = dict(likes=user_topic[t], ad=ad[t],
                   about=ad_topic[ad[t]], place=place[t])
        i = slots(row, crosses)
        # Predict first, learn afterwards: every prediction is an honest test.
        p_hat[t] = model.predict(i)
        model.update(i, p_hat[t], y_click[t])
    ne = entropy(p_hat[late], y_click[late]) / entropy(base, y_click[late])
    ratio = p_hat[late].sum() / y_click[late].sum()
    used = np.count_nonzero(model.weights(np.arange(BUCKETS + 1)))
    print(f"{name}: normalized entropy {ne:.3f}, "
          f"predicted/observed {ratio:.3f}, weights in use {used}")
best = entropy(p_true[late], y_click[late]) / entropy(base, y_click[late])
print(f"the true probabilities: normalized entropy {best:.3f}")
```

To read the output, we need a measure for the quality of probabilities. The **log loss** of one prediction is $-\ln\hat p$ if there was a click and $-\ln(1-\hat p)$ if not. It is small if the model gave a high probability to what happened. But its size depends on how rare clicks are. A model that says 2 percent for everybody has the log loss $-0.02\ln0.02-0.98\ln0.98=0.098$, which looks excellent and means nothing. Therefore one divides by exactly this number, the log loss of the constant prediction. The result is the **normalized entropy** (NE). An NE of 1 means that the model is no better than a constant. Smaller is better.

| Model | Normalized entropy | Predicted clicks divided by observed clicks | Weights in use |
|---|---|---|---|
| only single features | 0.982 | 1.001 | 232 |
| with the cross “likes × about” | 0.966 | 0.999 | 605 |
| the true probabilities | 0.935 | – | – |

The cross almost doubles the progress. Even the true probabilities have an NE of 0.935. Whether a particular person clicks at a particular moment is mostly chance, and no model removes this. So in this field an improvement of the NE from 0.966 to 0.963 can be worth a release, although it looks tiny.

The history of click models is a history of learning the crosses without writing them by hand. **Factorization machines** give each value a small vector and use the inner product of two vectors as the weight of the pair. So the model can say something about a pair that it has never seen. **Wide and Deep**, **DeepFM** and **DCN** combine such products with a neural network. **DLRM** is a design with very large tables of vectors, whose training Chapter 75 treats. He and colleagues at Facebook reported in 2014 that decision trees whose outputs feed a logistic regression were better than either alone by over 3 percent. They also found that the most important thing is to have the right features, and that those describing the *history* of the person or the ad dominate all others. Current systems read this history as a sequence of past actions, as Chapter 78 describes for recommendation.

*Why not one giant transformer for everything?* This is a common follow-up in interviews. A transformer over the history of a person, or over the text and picture of an ad, is useful, and many systems have one. But note when these parts change: the picture of the ad never, the history of the person every few minutes. So they can be calculated once and stored. What must be calculated for hundreds of ads within milliseconds is only the last part, which brings person, ad and moment together. A large model there must earn its cost by a measured gain. Often a large model is used as a *teacher* instead, from which a small and fast one learns. After such a distillation the probabilities must be calibrated again, because the small model need not inherit the correct level.

### Conversion models and the clicks that were never made

The second prediction is the purchase after a click. Its difficulty lies in the data. We know whether somebody bought only for those who clicked. A model that learns from clicked impressions sees people who had a reason to click, on ads that the old system chose to show. But in the auction it must answer for *every* candidate ad, including those that this person would hardly ever click. This is **selection bias**: the examples for learning are not a fair sample of the cases in which the model is used.

A small table shows the size of the problem. Suppose there are two kinds of people:

| Kind | Impressions | Click rate | Purchase rate if they click | Purchases per impression |
|---|---|---|---|---|
| cyclists | 1,000 | 10% | 10% | 1% |
| others | 9,000 | 1% | 1% | 0.01% |

There are 100 clicks by cyclists with 10 purchases, and 90 clicks by others with 0.9 purchases. The purchase rate among the clicks is $10.9/190=5.7$ percent. If the model does not know who is a cyclist, it learns 5.7 percent and applies it to all impressions. But an average impression comes from somebody who would buy after a click with probability $0.1\cdot10+0.9\cdot1=1.9$ percent. The clicked examples give three times too much.

What helps? First, good features, because the bias disappears to the extent that the model can tell the two kinds apart. Second, the **entire-space model** (ESMM). It has one output for the click and one for the purchase after a click, but it is trained on all impressions with the two labels “clicked” and “clicked and bought”. The product of the two outputs is compared with the second label. The purchase rate after a click is then obtained indirectly, as a ratio, and it is fitted over all impressions instead of only the clicked ones. Chapter 72 derives it step by step and also names its limits.

The **conversion value**, the amount of the purchase, needs a model of its own in campaigns that optimize value. Most purchases are of 20 to 50 euros, and one in a thousand is of 3,000. Such *heavy-tailed* amounts make averages jump. One usually predicts the logarithm, or the probability of several ranges of amounts, and limits the influence of the largest ones.

### Purchases that come late

A click happens within seconds. A purchase may follow days later: the customer compares, waits for the salary, comes back on another device. So the platform must fix an **attribution window**, for example seven days, within which a purchase is counted for the ad.

The consequence for training is unpleasant. Yesterday's clicks have few purchases, not because they were bad but because it is too early. If we label them “no purchase” and train on them, the model learns too low a rate, and it learns this especially for the newest ads. We have three basic choices.

We can **wait** until the window has passed. The labels are then right, but the model never knows anything about the last week. We can treat young clicks as **censored**: we know only that there was no purchase *so far*. Chapelle (2014) adds a second model for the delay, and an old click without purchase then counts almost as a “no”, a young one almost not at all. Chapter 72 derives this likelihood. Or we can **enter each click twice**. This idea fits a system that learns continuously, and it needs only a small calculation, so we do it here.

Each click enters the training at once with the label “no”. When the purchase arrives, the same click enters again with the label “yes”. The first entry was wrong, and we do not remove it. What will the model learn? Take 100 clicks with a true purchase rate $p$ of 5 percent. The training sees 100 entries with “no” and 5 with “yes”, so the learned rate is $b=5/105=4.76$ percent. In general

```math
b=\frac{p}{1+p}\qquad\Longrightarrow\qquad p=\frac{b}{1-b}.
```

The second formula undoes the double entry: $0.0476/0.9524=0.05$. The false “no” of each buyer has a known effect, and because it is known, it can be calculated away. Ktena and colleagues compared several losses of this kind for continuously trained click models in 2019.

The program compares the three ways over 60 days. On day 30 a sale begins, and the true rate jumps from 5 to 8 percent. Purchases take three days on average.

```python
import numpy as np

# Purchases come late. Three ways to train every day on the newest clicks.
dl = np.random.default_rng(8011)
DAYS, PER_DAY, MEAN_DELAY = 60, 4000, 3.0
# The true rate is 5% and rises to 8% on day 30 (a sale begins).
rate = np.where(np.arange(DAYS) < 30, 0.05, 0.08)
buy_day = []
for day in range(DAYS):
    buys = dl.random(PER_DAY) < rate[day]
    delay = dl.exponential(MEAN_DELAY, PER_DAY)
    # np.inf: this person never buys.
    buy_day.append(np.where(buys, day + dl.random(PER_DAY) + delay, np.inf))

def smooth(old, new, share=0.2):
    return new if old is None else (1 - share) * old + share * new

naive, waiting, twice = None, None, None
history = {}
for today in range(DAYS):
    now = today + 1
    # 1. Yesterday's clicks; whoever has not bought yet counts as "no".
    naive = smooth(naive, np.mean(buy_day[today] <= now))
    # 2. Only clicks that are ten days old.
    if today >= 10:
        waiting = smooth(waiting, np.mean(buy_day[today - 10] <= now))
    # 3. Every click enters at once as "no"; each purchase enters again as "yes".
    arrived = sum(np.sum((b > today) & (b <= now)) for b in buy_day[:now])
    twice = smooth(twice, arrived / (PER_DAY + arrived))
    history[today] = (naive, waiting, twice)
print("day  truth  naive  wait ten days  enter twice  corrected")
for day in (29, 32, 35, 40, 59):
    a, b, c = history[day]
    # Undo the double entry.
    p = c / (1 - c)
    print(f"{day:3d}  {rate[day]:.3f}  {a:.3f}  {b:13.3f}  {c:11.3f}  {p:9.3f}")
```

| Day | True rate | Yesterday's clicks, no purchase yet = “no” | Wait ten days | Enter twice, corrected |
|---|---|---|---|---|
| 29 | 5.0% | 0.8% | 4.9% | 4.9% |
| 32 | 8.0% | 1.0% | 4.9% | 5.6% |
| 35 | 8.0% | 1.0% | 4.7% | 6.6% |
| 40 | 8.0% | 1.1% | 5.6% | 7.4% |
| 59 | 8.0% | 1.2% | 7.6% | 7.9% |

The naive way is wrong by a factor of six and stays wrong. Waiting gives the right level but reacts ten days late. The double entry reacts within days. It is not immediate either, because the purchases themselves need time to arrive. No method can know the future purchases of a sale that began an hour ago.

The delay is a danger not only for training but also for *comparing* models. A recent study with the title “When early offline evaluation rejects better conversion models” (Dong, December 2026) compared two models on Criteo data shortly after the clicks and again after 30 days. The model trained with a delayed-feedback loss was better on the mature labels in all eight windows, and the early comparison rejected it every time. The early comparison favours the model that predicts less, because many purchases are still missing.

### Calibration

A model is **calibrated** if its probabilities can be taken literally: among all impressions with a prediction of 2 percent, about 2 percent are clicked. In symbols, with $Y=1$ for a click,

```math
P(Y=1\mid\hat p=p)\approx p\qquad\text{for each value }p.
```

In many applications it is enough to put the best candidate first. There the **AUC** is a good measure, the probability that a random clicked example has a higher score than a random unclicked one. But the AUC does not notice if all scores are doubled, because the order remains the same. In an auction, a doubled score is a doubled offer. That is why calibration matters more in ads than in almost any other ranking problem.

The basic instrument is the **ratio of predicted to observed clicks**. Add the predicted probabilities of all impressions of yesterday, divide by the number of clicks. If the model predicts 120 clicks and 100 come, the ratio is 1.2, and the model is 20 percent too high. The ratio is calculated in total and for many groups: by advertiser, campaign type, age of the campaign, place, country and device. (Some teams use the inverse, observed divided by predicted. Always say which one.)

There are several frequent reasons for a wrong level. The first is made by ourselves. Since unclicked impressions are so numerous, one often keeps only a part of them for training, for example 10 percent. This saves computing time, but now clicks look ten times as frequent. The repair follows from the odds. In the full data, let there be $C$ clicks and $U$ impressions without a click, so the odds of a click are $C/U$. After keeping the share $r$ of the unclicked ones, they are $C/(rU)$, larger by the factor $1/r$. If the model says $q$, its odds $q/(1-q)$ must be multiplied by $r$. Solving for the probability gives

```math
p=\frac{q}{q+(1-q)/r}.
```

For $q=0.17$ and $r=0.1$ we get $0.17/(0.17+8.3)=0.02$. The $r$ in this formula must be the rate that was really used when the data were written. If somebody changes the sampling and forgets to tell the correction, all prices in the market shift overnight.

Other reasons are changes in the world: a holiday, a new place on the page, a new kind of ad. Then one puts a small **calibration layer** behind the model. It learns from the most recent data how to translate the model's output into a correct probability. **Platt scaling** fits a logistic regression with the model's score as input. It has two numbers and needs little data. **Isotonic regression** fits a staircase that never goes down. It is more flexible and needs more data. Chapter 74 explains both. The point that matters here is *for which groups* the layer can be right. The next program shows it. The raw model has two faults: it was trained with 10 percent of the unclicked impressions, and it does not know that people on phones click more often.

```python
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

# A raw model that is wrong in two ways: trained with 10% of the non-clicks,
# and too low on phones. Repair it step by step and look at two groups.
ca = np.random.default_rng(8012)
N = 400_000
phone = ca.random(N) < 0.5
x = ca.normal(0, 1, N)
true_logit = -4.0 + 0.8 * x + 0.5 * phone
clicked = ca.random(N) < 1 / (1 + np.exp(-true_logit))
KEEP = 0.10
kept = clicked | (ca.random(N) < KEEP)
fit = np.arange(N) < N // 2
raw = LogisticRegression().fit(x[fit & kept][:, None], clicked[fit & kept])
q = raw.predict_proba(x[:, None])[:, 1]
# Leaving out non-clicks multiplies the odds by 1 / KEEP. Divide them again.
fixed = q / (q + (1 - q) / KEEP)

def logit(p):
    return np.log(p / (1 - p))

# The second half: 100,000 rows to learn a correction, 100,000 to judge it.
learn = (np.arange(N) >= N // 2) & (np.arange(N) < 3 * N // 4)
test = np.arange(N) >= 3 * N // 4
iso = IsotonicRegression(out_of_bounds="clip").fit(fixed[learn], clicked[learn])
one_curve = iso.predict(fixed)
inputs = np.column_stack([logit(fixed), phone])
platt = LogisticRegression(C=1e6).fit(inputs[learn], clicked[learn])
by_group = platt.predict_proba(inputs)[:, 1]
print("predicted / observed   all    phone  computer")
for name, p in [("raw", q), ("sampling corrected", fixed),
                ("one isotonic curve", one_curve), ("Platt with device", by_group)]:
    cells = [test, test & phone, test & ~phone]
    r = [p[c].sum() / clicked[c].sum() for c in cells]
    print(f"{name:20s} {r[0]:6.2f} {r[1]:7.2f} {r[2]:8.2f}")
```

| Stage | Predicted / observed, all | Phone | Computer |
|---|---|---|---|
| raw model | 6.99 | 5.65 | 9.17 |
| after the sampling correction | 0.99 | 0.80 | 1.30 |
| one isotonic curve for all | 0.97 | 0.78 | 1.27 |
| Platt scaling that also sees the device | 0.97 | 0.97 | 0.96 |

After the sampling correction the total is almost perfect, and a dashboard with one number would be green. But phones are 20 percent too low and computers 30 percent too high. The isotonic curve does not help, although it is flexible. It receives only the score, and at the same score there are people on phones and on computers. A correction can only repair a difference that it can see. Pan and colleagues (2019) make this point for advertising and propose a measure of the error *per value of an important field*.

If a large change comes, should one recalibrate or train anew? If the order of the ads is still good and only the level is wrong, the small layer is sufficient, and it can be fitted every hour. If the order has become worse too, only training helps.

### Practice finding a calibration error hidden by totals

Two groups have 100 impressions each. In the first there are 10 clicks, in the second 30. The model predicts 20 clicks for each group. Predicted and observed clicks are both 40 in total, so the ratio of the totals is exactly one. Yet the first group is predicted twice too high, and the second a third too low.

Do these errors cancel for the business too? Not in general. In the first group the ads win auctions that they should lose, in the second they lose auctions that they should win. Two mistakes in opposite directions are two mistakes. If the advertisers in the two groups bid differently, even the effect on the revenue does not cancel.

So compare the numbers at similar scores and within each group that matters, and always write the size of the group next to the ratio. How far can a small group be off by pure chance? If about $n$ clicks are expected, the observed number scatters by about $\sqrt n$. With 10 expected clicks, observing 13 or 7 is normal, a ratio between 0.77 and 1.43. With 10,000 expected clicks, the scatter is 1 percent. An alarm that ignores this will ring every day for small advertisers.

And do not forget the purchases that happen without a click. Suppose that 10 percent of the impressions are clicked and 5 percent of the clicks convert. Then $0.10\cdot0.05=0.005$ is the probability of a click *followed by* a purchase. Somebody may also see the ad, not click, and buy the lamp the next day by typing the address of the shop. If the business counts such purchases, a second branch must be added:

```math
P(\text{purchase}\mid\text{impression})=P(\text{click})\thinspace P(\text{purchase}\mid\text{click})+P(\text{no click})\thinspace P(\text{purchase}\mid\text{no click}).
```

If 0.1 percent of those who do not click buy, the second branch adds $0.9\cdot0.001=0.0009$. Neither branch says how many purchases were *caused* by the ad. For that we need people who did not see it, as we will discuss later.

### What a calibration error does in the auction

Let us follow one error through the system. The lamp shop pays per click. It bids 1 euro and its true click rate is 2 percent, so its fair eCPM is 20 euros. The model overestimates it by 30 percent and says 2.6 percent. The best competitor has an eCPM of 24 and a correct prediction.

With the correct number, the competitor wins, and a thousand impressions are worth 24 euros to the advertisers. With the wrong number, the lamp shop has an eCPM of 26 and wins. The thousand impressions will bring 20 clicks and not 26. So the value has fallen by 4 euros, the competitor has lost a place that it deserved, and the platform receives less than it expected. What does the lamp shop pay? As we will see soon, it pays as much per click as was necessary to win, *calculated with the wrong prediction*: $24/(1000\cdot0.026)=0.92$ euros per click instead of the $1.20$ that would really have been needed. An overestimated ad wins too often *and* pays too little per click. An underestimated one loses too often and pays too much per click when it wins.

So for a model that is too high for one advertiser, someone else pays. In interviews this is the shortest answer to the question why calibration is a matter of *fairness* between advertisers and not only of accuracy. The implementation laboratory at the end of the chapter measures the shift: with a prediction that is 30 percent too high for half of the ads, their share of the won auctions rises from 50 to 54 percent, although nothing about the ads has changed.

If one advertiser complains while the global numbers are fine, take the complaint seriously. Calculate the ratio for this advertiser, then for its campaigns, places and devices. Ask whether the campaign is new and whether its audience was changed recently. A good global AUC proves nothing about one advertiser among a hundred thousand.

### Features that must not be used

Some inputs look helpful and are poisonous. The price that was paid and the place that was won are known only *after* the auction. If they are used in training, the model learns from information that it will not have when it must predict. This is **leakage** of the future.

The bid is a more subtle case. It is known before the auction. But ads with high bids win better places, and ads in better places get more clicks. A model with the bid as an input learns “high bid, high click rate”. Now an advertiser raises its bid, the predicted click rate rises too, and the score rises twice. The advertiser has bought a better *prediction*. The bid belongs into the auction, where its effect can be seen and checked.

The place on the page needs special treatment. An ad at the top is clicked more often because it is seen more often. One common way is to let the model learn the effect of the place as a separate part and to use the same standard place for all ads when they are compared. Chapter 72 derives this correction and others. Without it, an ad that was once at the top looks good forever, because it was at the top.

### How should the model be tested?

If the impressions are divided at random into training and test data, the same ad appears on both sides. The test then answers the question “how well do we predict future impressions of ads that we know?” This is a legitimate question, but not the only one. For new ads, make a second test in which whole advertisers or whole ads are kept out of the training. For the change over time, test on days that lie after the training days. The way of dividing the data must match the question that the model will meet in use.

Look also at the hours. In the evening many good campaigns have spent their money. The candidates at 8 p.m. are different from those at 9 a.m., and a model that is good on average may be bad exactly when traffic is highest. An offline test over the whole day hides this **distribution shift**. So show the results by time of day.

And a model for ranking is not a model for planning. When an advertiser asks “how many clicks will 100 euros bring me next week?”, a **forecast** is needed: how many matching people will come, how strong will the competitors be, how much will be spent? The ranker answers a question about one impression, the forecast one about a week. One model for both is convenient, but usually it is better to build two, because their errors matter in different ways.

## Auction mechanisms

The auction decides which ads are shown and what the advertisers pay. Its rules influence how advertisers bid. The bids influence which ads are shown, and the shown ads become the data for the models. So a small change of a rule can come back from an unexpected side. We begin with one empty place and simple bids.

### One place: who wins, and what should the winner pay?

Three advertisers want one place. A thousand impressions are worth 24 euros to the bike tours, 20 to the lamp shop and 18 to the bank. Each of them knows only its own value. The platform asks for sealed offers and gives the place to the highest one.

The obvious rule is that the winner pays its own bid. This is a **first-price auction**. Think as the bike tours. If you bid 24, you win but gain nothing, because you pay exactly what the place is worth to you. So you bid less. But how much less? If you knew that the next bid is 20, you would bid 20.01. You do not know it, so you guess, and everybody else guesses too. The offers now say something about the guesses and not only about the values.

Vickrey proposed another rule in 1961. The highest bidder wins but pays the *second-highest* bid. This is the **second-price auction**. The tours win and pay 20. Now an astonishing thing happens: guessing the others is useless, and the best you can do is to tell the truth.

Here is the proof. Let $v$ be your value and $r$ the highest bid of the others. Suppose you consider a bid $b$ that is different from $v$.

If you bid more than your value, $b>v$, compare it with bidding $v$. When $r$ is below $v$, you win both times and pay $r$ both times. When $r$ is above $b$, you lose both times. A difference exists only if $r$ lies between $v$ and $b$. Then the higher bid wins and pays $r>v$, a loss. The truth would have avoided it.

If you bid less than your value, $b< v$, a difference exists only if $r$ lies between $b$ and $v$. Then the lower bid loses, and the truth would have won at the price $r< v$, a gain. You have given it away.

So bidding the value is never worse and sometimes better, *whatever the others do*. Such a strategy is called **dominant**, and an auction in which the truth is dominant is called **truthful**. The reason behind it can be said in one sentence: your bid decides *whether* you win, but not *what* you pay.

With the lamp shop's value of 20, the four possible situations look like this:

| Highest other bid | Bid 15 | Bid 20 (the truth) | Bid 25 |
|---|---|---|---|
| 12 | wins, gains 8 | wins, gains 8 | wins, gains 8 |
| 17 | loses, 0 | wins, gains 3 | wins, gains 3 |
| 23 | loses, 0 | loses, 0 | wins, *loses 3* |
| 30 | loses, 0 | loses, 0 | loses, 0 |

### Prices when ads have different quality

Now the offers are per click, and the ads have different click rates. We rank by the product. Let $b_i$ be the bid per click of advertiser $i$ and $q_i$ its predicted click probability or, more generally, its quality score. The ranking score is $s_i=b_iq_i$.

What does the winner pay per click? We translate the second-price idea: *the smallest bid with which it would still have won*. If advertiser 1 wins and advertiser 2 is next, then the smallest sufficient bid $p$ satisfies $p\thinspace q_1=b_2q_2$, so

```math
p=\frac{b_2q_2}{q_1}.
```

From the table of offers: the tours have $q_1=0.03$, and the lamp shop is next with $0.02$ euros per impression. The tours pay $0.02/0.03=0.67$ euros per click, although they bid 0.80. A better ad pays less for the same place. Google's help pages describe the price of a click in its search ads in this way: one pays the minimum that is required to clear the thresholds and to beat the ad rank of the competitor immediately below.

### Several places: the generalized second price

A page with search results has several places for ads. The upper ones are clicked more often. Let $\alpha_1>\alpha_2>\dots$ be the click rates of the places.

The simplest extension puts the ads in the order of their scores, and each one pays the smallest bid that keeps its place. The advertiser in place $i$ pays per click

```math
p_i=\frac{b_{i+1}\thinspace q_{i+1}}{q_i}.
```

This is the **generalized second-price auction** (GSP). It was used for search advertising for many years. It looks like the second-price auction, and it is tempting to believe that it is truthful too. It is not.

Take three places with click rates 0.10, 0.06 and 0.03, and four advertisers with equal quality and the values 5, 4, 3 and 1 euro per click. If all bid the truth, the first advertiser gets the top place and pays 4 per click. Its gain per impression is $0.10\cdot(5-4)=0.10$ euros. Now it bids only 3.50. It falls to the second place, where it gets fewer clicks but pays only 3 for each. Its gain is $0.06\cdot(5-3)=0.12$. Lying was better. The reason is that the second place is *almost as good and much cheaper*. The step from one place to the next has a price that GSP does not calculate correctly.

### VCG: pay for what the others lose

The correct extension follows from another view of the second price. In the auction with one place, why does the winner pay the second-highest bid? Because this is exactly what its presence costs the others. Without the winner, the second bidder would have had the place and its value. With the winner, it has nothing.

**VCG** (named after Vickrey, Clarke and Groves) uses this for any number of places. Each winner pays the harm that it does to the others, called its **externality**: the total value that the others would have without it, minus the total value that they have with it.

In the example, remove the advertiser with value 5. The others move up and have $0.10\cdot4+0.06\cdot3+0.03\cdot1=0.61$. With it, they have $0.06\cdot4+0.03\cdot3=0.33$. So it pays $0.61-0.33=0.28$ euros per impression. Under GSP it paid $0.10\cdot4=0.40$.

Why is VCG truthful? Let $W$ be the total value of all *others*, calculated from their bids, in the allocation that is chosen, and let $H$ be their total value if advertiser $i$ were absent. The gain of advertiser $i$ is its own value, minus the payment $H-W$:

```math
\text{gain}_i=\text{own value}_i-(H-W)=\underbrace{\text{own value}_i+W}_{\text{total value of all}}-H .
```

Advertiser $i$ cannot influence $H$. So it wants the first part to be as large as possible. But this is exactly the quantity that the platform maximizes *if it is told the true value*. A lie can only make the platform choose something that is worse in the eyes of the liar.

The program compares both rules and tries the deviation from above.

```python
import numpy as np
rng = np.random.default_rng(12)

# 1. GSP vs VCG for 3 slots with position click-through rates; values per click.
alpha = np.array([0.10, 0.06, 0.03])            # click probability by slot (same for all ads)
values = np.array([5.0, 4.0, 3.0, 1.0])          # advertisers' values per click, truthful bids
def gsp(bids):
    order = np.argsort(-bids); prices = np.zeros(len(bids)); clicks = np.zeros(len(bids))
    for slot in range(len(alpha)):
        w = order[slot]; clicks[w] = alpha[slot]
        prices[w] = bids[order[slot + 1]] if slot + 1 < len(bids) else 0.0      # price per click
    return order, prices, clicks
def vcg(bids):
    order = np.argsort(-bids); payments = np.zeros(len(bids))
    for slot in range(len(alpha)):
        w = order[slot]
        # externality: others' welfare without w minus with w
        others = [i for i in order if i != w]
        without = sum(alpha[s] * bids[others[s]] for s in range(min(len(alpha), len(others))))
        with_w = sum(alpha[s] * bids[order[s]] for s in range(len(alpha)) if order[s] != w)
        payments[w] = without - with_w
    return payments
order, p_gsp, clicks = gsp(values)
pay_vcg = vcg(values)
for i in order[:3]:
    print(f"advertiser value {values[i]}: GSP pays {p_gsp[i] * clicks[i]:.3f} per impression, VCG pays {pay_vcg[i]:.3f}")
# Under GSP, can the top advertiser gain by bidding lower (taking slot 2)?
def utility(i, bids):
    _, prices, clk = gsp(bids); return clk[i] * (values[i] - prices[i])
truthful = utility(0, values)
shaded = utility(0, np.array([3.5, 4.0, 3.0, 1.0]))
print(f"top advertiser utility under GSP: truthful {truthful:.3f}, bidding 3.5 {shaded:.3f}")
```

| Advertiser with value | GSP, euros per impression | VCG, euros per impression |
|---|---|---|
| 5 | 0.400 | 0.280 |
| 4 | 0.180 | 0.120 |
| 3 | 0.030 | 0.030 |

With the *same bids*, GSP collects more. This does not mean that a platform earns more with it, because under GSP the advertisers would not bid like this. We come back to this below, with a surprising result. In practice, both exist. Decarolis and colleagues name Google, Microsoft Bing and Yahoo as users of GSP and Facebook as a user of VCG (2020).

### Minimum prices

If only one advertiser wants the place, a second-price auction sells it for nothing. So platforms set a **reserve price**, a minimum below which nothing is sold. The winner pays the larger of the reserve and the second-highest bid. A minimum also protects the users, since ads that are worth very little are not shown.

How high should it be? Take one bidder. The platform does not know its value $v$, only that it is spread evenly between 0 and 1. With the minimum $r$, the bidder buys if $v\ge r$, which has probability $1-r$, and pays $r$. The expected revenue is $r(1-r)$. A minimum of 0.2 brings 0.16, a minimum of 0.8 also brings 0.16, and between them, at 0.5, lies the maximum 0.25.

In general let $F(r)$ be the probability that the value is below $r$, and $f$ the density of the values. The expected revenue is $R(r)=r\thinspace(1-F(r))$. At the maximum its derivative is zero:

```math
1-F(r)-r f(r)=0\qquad\Longrightarrow\qquad r=\frac{1-F(r)}{f(r)}.
```

The left side of the first equation shows the exchange. Raising the minimum a little brings a little more from everybody who still buys, $1-F(r)$, and loses the whole price $r$ from those who just drop out, $f(r)$. For the even distribution $F(r)=r$ and $f=1$, so $r=1-r$ and $r=0.5$. Notice that the best minimum accepts that half of the places remain empty. The share of offered places that are filled is the **fill rate**. With several bidders the same idea holds: the revenue is the probability that the place is sold, multiplied by the average price if it is sold. The first factor falls with the minimum, the second rises, and the best point lies somewhere between.

In practice the distribution of the values is not known and differs between places, countries and hours. The minimum prices are therefore set per segment and tested. In a large field experiment on search ads, guided by this theory, revenues increased substantially (Ostrovsky and Schwarz, 2011). But an empty place is not only lost money. Advertisers see that their budgets are not delivered, and publishers see empty boxes. The fill rate and the delivery are guardrails for every such test.

### First-price auctions and bid shading

For a long time, exchanges for display ads used second prices. In 2019 most of them changed to first prices. Google moved its Ad Manager in steps between June and October 2019, and AdSense for content followed in November 2021. Google announced the step as a simplification of the market. One can see what is meant if one imagines several exchanges one behind the other, each with its own second price: then nobody can say what a bid really means. With first prices the rule is simple: you pay what you bid.

But now the bidder has the problem of the bike tours: how much below the value should it bid? Reducing the bid is called **bid shading**. Let $G(b)$ be the probability that the bid $b$ wins, that is, that the highest rival bid lies below $b$. This function is called the **bid landscape**. With the value $v$, the expected gain is

```math
u(b)=(v-b)\thinspace G(b).
```

The first factor falls with the bid, the second one rises. Setting the derivative to zero gives $(v-b)\thinspace G'(b)=G(b)$, or

```math
b=v-\frac{G(b)}{G'(b)}.
```

If the highest rival bid is spread evenly between 0 and 30 euros, then $G(b)=b/30$ and $G'(b)=1/30$, so $b=v-b$ and $b=v/2$. The lamp shop with its value of 20 bids 10, wins a third of the auctions and gains 10 each time, 3.33 on average. By bidding 20 it would win twice as often and gain nothing.

In reality $G$ must be learned from old bids. After a lost auction one often learns only *that* it was lost, not what the winner paid. This is enough. We know for each old bid whether it won, and this is a classification problem with the bid as input. The program learns the curve in this way and then chooses the best bid.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression

# First price: the winner pays its own bid. Learn the chance of winning from
# old bids, then choose the bid with the largest expected profit.
fp = np.random.default_rng(8013)

def rivals(n):
    """The highest rival bid per 1,000 displays, in euros: median 12."""
    return 12 * np.exp(fp.normal(0, 0.4, n))

# Old auctions: we know our bid and whether we won, not the rival's bid.
old_bid = fp.uniform(4, 30, 50_000)
won = old_bid > rivals(50_000)
curve = LogisticRegression(C=1e6).fit(np.log(old_bid)[:, None], won)
grid = np.arange(2, 30, 0.05)
p_win = curve.predict_proba(np.log(grid)[:, None])[:, 1]

def shaded(value):
    return grid[np.argmax((value - grid) * p_win)]

test = rivals(400_000)
print("value  rule              bid  wins  profit per 1,000 auctions")
for value in (10, 20, 30):
    best = max(grid, key=lambda b: np.mean((value - b) * (test < b)))
    for rule, b in [("bid the value", value), ("learned shading", shaded(value)),
                    ("best possible", best)]:
        win = test < b
        profit = np.mean((value - b) * win)
        print(f"{value:5d}  {rule:15s} {b:5.2f}  {win.mean():.2f}  {profit:6.2f}")
    print(f"       second price, bid the value:    "
          f"{np.mean((value - test) * (test < value)):6.2f}")
```

| Value | Rule | Bid | Wins | Gain per thousand auctions |
|---|---|---|---|---|
| 10 | bid the value | 10.00 | 32% | 0.00 |
| 10 | learned shading | 7.90 | 15% | 0.31 |
| 20 | bid the value | 20.00 | 90% | 0.00 |
| 20 | learned shading | 12.95 | 58% | 4.06 |
| 30 | bid the value | 30.00 | 99% | 0.00 |
| 30 | learned shading | 15.55 | 74% | 10.74 |

The learned rule is practically as good as the best possible fixed bid. (The word “gain” is measured in euros per thousand *impressions offered*, averaged over won and lost auctions.) Notice that the shading is not a fixed percentage. The bidder with the value 10 bids 79 percent of it, the one with 30 only 52 percent. For the first the rivals are strong, and a deep reduction would mean never winning. For the second they are weak. In production the curve depends on the page, the hour and the person. A network for this purpose is described by Zhou and colleagues (2021), who report improvements of the advertisers' return between 2.4 and 8.6 percent in a live system.

The bid landscape answers another common question of advertisers: *what happens if I raise my bid by 10 percent?* More auctions are won, but these additional ones are the more expensive ones. The average cost hides this. One should compare the additional purchases with the additional money.

### Machines that bid

Few advertisers choose bids for single auctions today. They state a goal: “spend 100 euros per day and bring me as many purchases as possible”, or “as many purchases as possible, but not more than 20 euros for each”. A program of the platform then chooses the bid for every single auction. This is **autobidding**. The second goal contains a **target CPA**, a limit for the average cost per purchase.

In a truthful auction such an agent has a simple best rule. It bids $b=\kappa\cdot\hat v$, the predicted value of the impression times one common factor, and it adjusts this factor so that the limit is just kept. Finding the factor is the same problem as making a budget last all day. We derive the rule further below, after we have understood truthful auctions in general.

### Single-item auction theory: Myerson's lemma, revenue equivalence and reserves

So far we have two truthful auctions, second price for one place and VCG for several. Are there others? There is a complete answer, and it can be derived in half a page.

We look at one bidder and keep the bids of all others fixed. Let $x(b)$ be what the bidder receives with the bid $b$. For one place this is the probability of winning, for several places it is the click rate of the place it gets. Let $p(b)$ be its payment. A bidder with the value $v$ per unit has the gain $v\thinspace x(b)-p(b)$. Who bids zero pays nothing.

**Myerson's lemma** says that telling the truth is a dominant strategy *exactly if* two conditions hold. A higher bid never gets less, so $x$ never decreases. And the payment is

```math
p(b)=b\thinspace x(b)-\int_0^{b}x(z)\thinspace dz .
```

*The conditions are necessary.* Take two values $z< y$. A bidder with the value $z$ must not gain by pretending $y$, and the other way round:

```math
z\thinspace x(z)-p(z)\ge z\thinspace x(y)-p(y),\qquad y\thinspace x(y)-p(y)\ge y\thinspace x(z)-p(z).
```

Solve both for the difference of the payments:

```math
z\thinspace\big(x(y)-x(z)\big)\le p(y)-p(z)\le y\thinspace\big(x(y)-x(z)\big).
```

The left end must not exceed the right end. Since $y>z$, this is possible only if $x(y)-x(z)\ge0$. So $x$ does not decrease. Now let $y$ come very close to $z$. Both ends become $z$ times the small change of $x$, so $dp=z\thinspace dx$. The payment grows only where the allocation grows, and at the bid $z$ each additional unit costs $z$. Adding up all these small amounts from 0 to $b$ gives $p(b)=\int_0^bz\thinspace dx(z)$, and integration by parts gives the formula.

*They are sufficient.* Insert the payment into the gain of a bidder with the value $v$ who bids $y$. With the truth, the gain is $\int_0^vx(z)dz$. With $y$ it is $(v-y)x(y)+\int_0^yx(z)dz$. For $y< v$, the difference is

```math
\int_y^v x(z)\thinspace dz-(v-y)\thinspace x(y)=\int_y^v\big(x(z)-x(y)\big)\thinspace dz\ge0,
```

because $x$ does not decrease. The case $y>v$ works in the same way. This completes the proof.

A calculation makes the formula concrete. Return to the example with three places and look at the first advertiser. The others bid 4, 3 and 1. With a bid below 1 it gets no place. Above 1 it gets the last place with 0.03, above 3 the second with 0.06, above 4 the first with 0.10. So $x$ is a staircase with steps of height 0.03 at 1, 0.03 at 3 and 0.04 at 4. Each additional unit costs the bid at which it appears:

```math
p=1\cdot0.03+3\cdot0.03+4\cdot0.04=0.28 .
```

This is exactly the VCG payment. And for one place there is one step of height 1 at the highest rival bid, so the winner pays the second-highest bid. The price $b_2q_2/q_1$ is again such a threshold. All truthful prices are the same thing: *for each unit that you receive, pay the smallest bid with which you would have received it*.

The lemma has a famous consequence. Suppose the values of $n$ bidders are drawn independently from the same distribution, and compare two auctions that both give the item to the bidder with the highest value and take nothing from a bidder with value zero. Then the *expected* revenue is the same. This is **revenue equivalence**. The reason: in equilibrium, a bidder must not gain by behaving like a bidder with another value. This is the same pair of inequalities as above, now for expected amounts. So the expected payment of each bidder follows from the allocation alone.

Let us calculate it for values spread evenly between 0 and 1. A bidder with the value $v$ wins if all $n-1$ others are below $v$, so $X(v)=v^{n-1}$. The formula gives the expected payment

```math
P(v)=v\cdot v^{n-1}-\int_0^vz^{n-1}dz=v^n-\frac{v^n}n=\frac{n-1}n\thinspace v^n .
```

There are $n$ bidders, and the average of $v^n$ is $1/(n+1)$. So the revenue is $n\cdot\frac{n-1}{n}\cdot\frac1{n+1}=\frac{n-1}{n+1}$. For two bidders it is one third.

The same calculation tells us how people bid in a first-price auction. There a bidder pays its bid $b(v)$ and only if it wins, so its expected payment is $b(v)\thinspace v^{n-1}$. This must equal $P(v)$. Hence

```math
b(v)=\frac{n-1}n\thinspace v .
```

With two bidders everybody bids half of the value, with ten bidders 90 percent. More competition, less shading.

If the allocation decides the revenue, more revenue needs another allocation. Myerson (1981) found the best one. Take the average of the payment over all values. In the second term, exchange the order of the two integrals: the allocation at the point $z$ is subtracted for all bidders with a value above $z$, whose share is $1-F(z)$. This gives

```math
\mathbb E[P(v)]=\int X(v)\left[v-\frac{1-F(v)}{f(v)}\right]f(v)\thinspace dv .
```

The bracket $\varphi(v)=v-\frac{1-F(v)}{f(v)}$ is called the **virtual value**. The expected revenue of an auction is the expected virtual value of its winner. So, to maximize the revenue, give the item to the bidder with the highest virtual value, and keep it if all virtual values are negative. If $\varphi$ increases with $v$, the highest virtual value belongs to the highest value, and the best auction is a second-price auction with the minimum price $r$ for which $\varphi(r)=0$. For even values $\varphi(v)=2v-1$ and $r=1/2$, the minimum that we found for a single bidder. It does not depend on the number of bidders.

But the *benefit* depends on it very much. With two bidders, the revenue with the minimum is

```math
\int_{1/2}^1(2x-1)\cdot2x\thinspace dx=\left[\tfrac43x^3-x^2\right]_{1/2}^1=\tfrac13+\tfrac1{12}=\tfrac5{12}=0.417
```

instead of 0.333, where $2x$ is the density of the larger of the two values. That is 25 percent more. With five bidders, somebody is nearly always above one half anyway, and the gain is less than one percent. The program checks all these statements by simulation.

```python
import numpy as np
from scipy import integrate
# Single-item auctions with values i.i.d. uniform on [0, 1]. Second price (truthful bids), first price
# with the equilibrium bid b(v) = (n-1)/n * v, and second price with Myerson's reserve r = 1/2.
au_rng = np.random.default_rng(8001)
for n in [2, 5]:
    v = np.sort(au_rng.random((200_000, n)), axis=1)
    sp = v[:, -2].mean()                                   # second-highest value
    fp = ((n - 1) / n * v[:, -1]).mean()                   # winner pays own (shaded) bid
    pay_r = np.where(v[:, -1] >= 0.5, np.maximum(v[:, -2], 0.5), 0.0).mean()
    theory_r = integrate.quad(lambda x: n * (2 * x - 1) * x ** (n - 1), 0.5, 1)[0]   # E[max(phi(v_(1)), 0)]
    print(f"n={n}: revenue second price {sp:.4f}, first price {fp:.4f}, theory (n-1)/(n+1) = {(n-1)/(n+1):.4f}; "
          f"second price with reserve 0.5: {pay_r:.4f} (virtual-value formula {theory_r:.4f})")
# Best response in a first-price auction against n-1 opponents bidding (n-1)/n of their values.
n, v_me = 5, 0.8
opp = au_rng.random((400_000, n - 1)).max(axis=1) * (n - 1) / n
for shade in [0.6, 0.7, 0.8, 0.9, 1.0]:
    b = shade * v_me
    print(f"  first price, n={n}, value 0.8, bid {shade:.1f} x value: expected utility {np.mean((opp < b) * (v_me - b)):.4f}")
```

| | Two bidders | Five bidders |
|---|---|---|
| second price, truthful | 0.3327 | 0.6665 |
| first price, equilibrium bids | 0.3334 | 0.6662 |
| theory $(n-1)/(n+1)$ | 0.3333 | 0.6667 |
| second price with minimum 0.5 | 0.4171 | 0.6714 |
| theory with minimum | 0.4167 | 0.6719 |

The last part of the program tries five bids for a bidder with the value 0.8 against four rivals. The expected gain is 0.0416, 0.0576, 0.0656, 0.0524 and 0 for bids of 60, 70, 80, 90 and 100 percent of the value. The best is $(n-1)/n=80$ percent, as derived.

Real markets violate the assumptions. Bidders have budgets, they are not alike, they fear losses, and automatic bidders maximize something other than value minus price. So revenue equivalence is a starting point for thinking and not a forecast. Whether a change from second to first prices brings more revenue in a particular market must be measured.

### Equilibria of position auctions: why GSP and VCG raise the same minimum revenue

GSP is not truthful, yet search engines used it for years and earned well. How is this possible? We must ask how bidders behave after they have had time to learn.

Let there be $K$ places with the click rates $\alpha_1>\alpha_2>\dots>\alpha_K$, and let $\alpha_{K+1}=0$. The advertisers are sorted by their value per click, $v_1>v_2>\dots$. In the best allocation, place $i$ goes to advertiser $i$.

First the VCG payment. If advertiser $i$ disappears, everybody below moves up by one place. Advertiser $j+1$ moves from place $j+1$ to place $j$ and gains $(\alpha_j-\alpha_{j+1})v_{j+1}$. So per impression

```math
P_i^{\mathrm{VCG}}=\sum_{j\ge i}\big(\alpha_j-\alpha_{j+1}\big)\thinspace v_{j+1}.
```

Now GSP. The advertiser in place $i$ pays $G_i=\alpha_ib_{i+1}$ per impression. Edelman, Ostrovsky and Schwarz (2007) and Varian (2007) study situations in which nobody envies the place above: no advertiser would rather have the next higher place *at the price that is paid there*. Such an equilibrium is called **locally envy-free**. For the advertiser in place $i$ this means

```math
\alpha_iv_i-G_i\ge\alpha_{i-1}v_i-G_{i-1}\qquad\Longrightarrow\qquad G_{i-1}\ge(\alpha_{i-1}-\alpha_i)\thinspace v_i+G_i .
```

Read this from the bottom to the top. The advertiser that gets no place pays nothing. So the last place costs at least $(\alpha_K-0)\thinspace v_{K+1}$, which is its VCG price. The place above costs at least this plus the next term of the sum, and so on. Hence in *every* locally envy-free equilibrium each advertiser pays at least its VCG price. And if every inequality is an equality, it pays exactly this price. The simple auction with its lies earns at least as much as the complicated truthful one, once the bidders have settled in such an equilibrium. This is why the lack of truthfulness did not ruin the search engines. It does not say that real bidders always reach this state, and they never stop looking for something better.

A small example. Two places have the click rates 0.2 and 0.1, and three advertisers have the values 6, 4 and 1. The second place costs $0.1\cdot1=0.1$ per impression. The first costs $(0.2-0.1)\cdot4+0.1=0.5$. In the lowest envy-free equilibrium of GSP, the bids are therefore $0.5/0.2=2.50$ for the second advertiser and $0.1/0.1=1$ for the third. The second advertiser bids 2.50 although a click is worth 4 to it. This is the shading that GSP provokes.

The next program does the same with four places.

```python
import numpy as np
# Position auction: K slots with click rates alpha (decreasing), K+1 advertisers with per-click values v
# (decreasing, sorted). VCG charges slot i its externality; GSP charges the next bid per click.
pa_alpha = np.array([0.30, 0.18, 0.10, 0.04])
pa_v = np.array([10.0, 8.0, 7.0, 4.0, 3.0])
K = len(pa_alpha); a = np.r_[pa_alpha, 0.0]
vcg = np.array([sum((a[j] - a[j + 1]) * pa_v[j + 1] for j in range(i, K)) for i in range(K)])   # per impression
# Lowest locally envy-free GSP equilibrium: bidder i+1 bids the VCG per-click price of slot i.
b = np.r_[pa_v[0], vcg / pa_alpha]                      # b[0] for the top bidder (any value above b[1])
gsp_pay = pa_alpha * b[1:K + 1]                         # slot i pays alpha_i * next bid
print("VCG payment per impression    ", np.round(vcg, 4), "total", round(vcg.sum(), 4))
print("GSP equilibrium bids          ", np.round(b, 4))
print("GSP payment per impression    ", np.round(gsp_pay, 4), "total", round(gsp_pay.sum(), 4))
def pa_utility(i, j, bids):            # bidder in slot i moving to slot j (0-based), others fixed
    if j < i:  price = bids[j]          # must outbid the current holder of slot j, pays that bid
    else:      price = bids[j + 1]      # drops to slot j, pays the bid below it
    return a[j] * (pa_v[i] - price)
dev = max(pa_utility(i, j, b) - pa_utility(i, i, b) for i in range(K) for j in range(K) if j != i)
print(f"largest gain from moving to another slot at the equilibrium bids: {dev:.4f} (no profitable deviation)")
# Envy of the bidder in slot i (i >= 1) for slot i-1 at that slot's current price b[i]: zero means indifferent.
bb = np.r_[b, 0.0]
envy = [a[i - 1] * (pa_v[i] - bb[i]) - a[i] * (pa_v[i] - bb[i + 1]) for i in range(1, K + 1)]
print("envy of each lower bidder for the slot above, at its price:", np.round(envy, 6))
truthful = pa_alpha * pa_v[1:K + 1]
print(f"GSP revenue if everyone bid truthfully: {truthful.sum():.4f} (not an equilibrium)")
```

The click rates are 0.30, 0.18, 0.10 and 0.04, the values 10, 8, 7, 4 and 3. Both auctions collect 1.88, 0.92, 0.36 and 0.12 euros per impression, 3.28 in total. The GSP bids of the second to the fifth advertiser are 6.27, 5.11, 3.60 and 3.00. Each advertiser is exactly indifferent towards the place above it, and nobody gains by moving; the best deviation loses 0.08. If everybody bid the truth, GSP would collect 4.18, but this is no equilibrium.

### The winner's curse: calibrated predictions are biased among winners

Here is a riddle that has cost many teams a week. The click model is tested on random impressions. Predicted and observed clicks agree perfectly. Then one looks at the ads that were really shown, and the model is 20 percent too high. Is there a bug?

Take two ads that both have a true click rate of 2 percent. The predictions contain errors: each is 1.5 or 2.5 percent, with equal probability and independently. On average each prediction is right. The auction shows the ad with the higher prediction. In three of four cases at least one of them is 2.5, so the winner's prediction is on average $\frac34\cdot2.5+\frac14\cdot1.5=2.25$ percent. The winner's true rate is 2 percent. So among winners the model is 12.5 percent too high, although it is calibrated and has no bug. The auction *selects the lucky errors*.

With normally distributed errors of standard deviation $s$ around equal rates, the winner's error is on average $s\thinspace\mathbb E[\max_iZ_i]$, where the $Z_i$ are independent standard normal numbers. For two candidates $\mathbb E[\max]$ is 0.56, for ten 1.54, for a hundred 2.51. The more candidates and the more uncertain the predictions, the larger the effect. This is the **winner's curse**. If the true rates and the bids differ between the ads, the size changes, and it must be measured under the real selection rule.

What can be done? Do not scale all predictions down. That would punish the old ads whose predictions are precise. The right remedy treats uncertain predictions more carefully than certain ones. In the example, an estimate of 2.5 percent from a noisy source should not be believed literally. We should ask: *given this estimate, what is the average true rate?* This is a **posterior mean**.

Why does this cure the curse? Let $\mathcal D$ be all the information that the auction uses, including the bids, and let the score of ad $i$ be $\widetilde p_i=\mathbb E[p_i\mid\mathcal D]$, the average true rate given this information. The auction chooses the ad $J$. Since the choice depends only on $\mathcal D$, it is a fixed ad once $\mathcal D$ is given, so

```math
\mathbb E[p_J\mid\mathcal D]=\sum_i\mathbf1[J=i]\,\mathbb E[p_i\mid\mathcal D]=\widetilde p_J .
```

The score of the winner is right on average, whatever the selection rule. There is a condition in the small print. The score must use everything that the selection knows and that says something about the rate. If the bids of the others reveal that today is a holiday, and the scores ignore it, the guarantee is lost. Independent errors alone are not enough if all rates share an unknown influence of the day.

How does one calculate such a mean? A convenient model works with the logarithm $u=\log p$. Before any data, $u$ is normal with mean $\mu$ and variance $\tau^2$: most ads have rates around $e^\mu$. We observe $y=u+s\varepsilon$ with a standard normal error $\varepsilon$. The two sources of knowledge are weighted by their precision, which is one over the variance. Adding the quadratic terms $(u-\mu)^2/(2\tau^2)$ and $(u-y)^2/(2s^2)$ and completing the square gives again a normal distribution, with

```math
m=\mu+w\thinspace(y-\mu),\qquad w=\frac{\tau^2}{\tau^2+s^2},\qquad\text{variance }v=w s^2,
```

and the average rate itself is $\mathbb E[e^u\mid y]=e^{m+v/2}$, by the formula for the mean of a log-normal number. Take a typical rate of 2 percent, $\tau=0.3$, and an estimate of 4 percent. For an old ad with $s=0.15$ the weight is $0.09/0.1125=0.8$, and the posterior mean is 3.5 percent. For a new ad with $s=0.6$ the weight is only $0.09/0.45=0.2$, and the posterior mean is 2.4 percent. The same estimate, two very different conclusions. (The model is an approximation for small rates, because a log-normal number can exceed one.)

```python
import numpy as np
# Winner's curse in an ad auction. True log-CTRs ~ N(mu, tau^2). Each ad's prediction adds independent
# N(0, s^2) error on the log scale (s = 0.15 for established ads, 0.6 for new ones), shifted so that it is
# mean-calibrated on random impressions. The ad with the highest predicted CTR (equal bids) wins.
# Shrinkage replaces each prediction by the posterior mean E[CTR | prediction] for its own noise level.
wc_rng = np.random.default_rng(8003)
wc_mu, wc_tau, wc_R = np.log(0.02), 0.3, 40_000
for n in [1, 2, 5, 20, 100]:
    s = np.where(wc_rng.random((wc_R, n)) < 0.5, 0.15, 0.6)
    t = wc_mu + wc_tau * wc_rng.standard_normal((wc_R, n))
    y = t + s * wc_rng.standard_normal((wc_R, n))                  # raw log-scale estimate
    pred = np.exp(y - s**2 / 2)                                    # calibrated: E[pred | t] = CTR
    w = wc_tau**2 / (wc_tau**2 + s**2)
    post = np.exp(wc_mu + w * (y - wc_mu) + 0.5 * w * s**2)        # E[CTR | y]
    rows = np.arange(wc_R); ctr = np.exp(t)
    for name, score in [("raw", pred), ("shrunk", post)]:
        win = np.argmax(score, axis=1)
        print(f"{n:3d} bidders, {name:6s}: winners' predicted/true CTR {score[rows, win].mean() / ctr[rows, win].mean():.3f}, "
              f"new ads win {np.mean(s[rows, win] == 0.6):.2f}, true CTR of winner {ctr[rows, win].mean():.5f}")
print(f"predicted/true over all ads (no selection): {pred.mean() / ctr.mean():.3f}")
```

| Ads in the auction | Raw scores: predicted / true among winners | Share of new ads among winners | Posterior means: predicted / true | Share of new ads |
|---|---|---|---|---|
| 1 | 1.000 | 50% | 1.001 | 50% |
| 2 | 1.163 | 45% | 0.999 | 52% |
| 5 | 1.380 | 54% | 0.998 | 41% |
| 20 | 1.867 | 77% | 1.000 | 17% |
| 100 | 2.777 | 96% | 1.000 | 2% |

Half of the ads in the program are old, half are new, and the new ones are not better on average. Over all ads, the raw predictions are calibrated. Among the winners of auctions with a hundred ads they are 2.8 times too high, and 96 percent of the winners are new ads that were lucky. With posterior means the ratio is one at every level, and the true click rate of the winner rises from 2.87 to 3.72 percent.

Three consequences follow. Watch the calibration on *shown* impressions, and expect a value above one if the scores are raw. Remember that prices inherit the error: an inflated $\hat p$ of the winner lowers its price $b_2q_2/q_1$, and an inflated runner-up raises it. And see the last column: careful scores almost never show a new ad. So a separate mechanism must give new ads a chance on purpose. We return to it under “Exploration and cold start”.

### Autobidding: why one multiplier is the whole policy, and what it costs the market

Now we derive the rule for the automatic bidder. The lamp shop says: “As many purchases as possible, at most 20 euros per purchase on average, at most 100 euros in total.” It does not say “maximize value minus cost”. It wants volume, within limits. Such a bidder is called a **value maximizer**.

Number the auctions of the day by $t$. Auction $t$ would bring the value $v_t$ and has the predicted purchase probability $q_t$. For a shop that counts purchases, $v_t=q_t$. In a truthful auction, winning costs $c_t$, the price set by the others, whatever we bid above it. Let $x_t$ be 1 if we win and 0 if not, or a number between if we win only a part of the time. With the budget $B$ and the target $\tau$ per purchase, the problem is

```math
\max_x\sum_tv_tx_t\quad\text{subject to}\quad\sum_tc_tx_t\le B,\qquad\sum_tc_tx_t\le\tau\sum_tq_tx_t .
```

To find the structure of the solution, we give each limit a price. We charge $\lambda\ge0$ for each euro of budget and $\mu\ge0$ for each euro of cost above the target. This is the method of **Lagrange multipliers**. Collecting everything that belongs to auction $t$, its contribution is

```math
\big(v_t+\mu\tau q_t-(\lambda+\mu)c_t\big)\thinspace x_t .
```

The auctions no longer influence each other. Each is won if its bracket is positive, that is, if $c_t$ is below

```math
b_t=\frac{v_t+\mu\tau q_t}{\lambda+\mu}.
```

And a truthful auction does precisely this if we bid $b_t$: we win when the price is below our bid. For $v_t=q_t$ the bid is $b_t=\kappa q_t$ with $\kappa=(1+\mu\tau)/(\lambda+\mu)$. A policy for millions of auctions has shrunk to *one number*. This optimality of **uniform bidding** in truthful auctions is the starting point of Aggarwal, Badanidiyuru and Mehta (2019). In a first-price auction, $c_t$ depends on our own bid, so a common factor is no longer exactly optimal, and shading must be added.

Four auctions show how the target works. The numbers are per thousand impressions of each kind.

| Kind | Purchases | Cost | Cost per purchase |
|---|---|---|---|
| A | 2 | 20 | 10 |
| B | 1 | 15 | 15 |
| C | 3 | 60 | 20 |
| D | 1 | 50 | 50 |

With a target of 20, a careful person would buy A, B and C and refuse D. But A, B and C together cost 95 for 6 purchases, 15.83 each. There is room: 6 purchases would be allowed to cost 120, so 25 euros are left. Each unit of D costs 30 euros more than its allowance of 20. So we can buy $25/30=83$ percent of D. The average is then exactly 20. The best factor $\kappa$ is 50 and not 20.

This is right for what the shop has *asked*, and perhaps not for what it wants. The last purchases cost 50 euros each and bring 20. A target for the average allows bad purchases to hide behind good ones. An advertiser that wants no purchase above 20 euros must bid 20 times $q_t$ and ignore the average. In interviews, the difference between **average and marginal cost** is a favourite point.

The next program runs an automatic bidder that does not know the future. After each block of auctions it looks at two alarms: is a purchase too expensive on average, and is the money leaving too fast? It lowers $\kappa$ if the worse of the two is above zero, and raises it otherwise.

```python
import numpy as np

# An automatic bidder: many purchases, at most 20 euros each, at most the budget.
# It bids kappa * q, where q is the predicted chance of a purchase, and corrects
# kappa after every block of auctions.
ab = np.random.default_rng(8014)

def market(n):
    q = 0.001 * np.exp(ab.normal(0, 0.6, n))
    # The highest rival bid for one display; better displays cost more.
    price = 0.030 * (q / 0.001) ** 0.5 * np.exp(ab.normal(0, 0.5, n))
    return q, price

def best_constant(q, price, target, budget):
    """The largest kappa that respects both limits, known only afterwards."""
    good = 0.0
    for kappa in np.arange(1, 100, 0.25):
        win = kappa * q > price
        cost, buys = price[win].sum(), q[win].sum()
        if cost <= budget and cost <= target * buys:
            good = kappa
    win = good * q > price
    return good, price[win].sum(), q[win].sum()

def online(q, price, target, budget, blocks=200):
    kappa, cost, buys = target, 0.0, 0.0
    for b, part in enumerate(np.array_split(np.arange(len(q)), blocks), 1):
        win = kappa * q[part] > price[part]
        cost += price[part][win].sum()
        buys += q[part][win].sum()
        if cost >= budget:
            break
        # Two alarms: too expensive per purchase, or too fast for the budget.
        too_dear = cost / (target * buys) - 1
        too_fast = cost / (budget * b / blocks) - 1
        kappa *= np.exp(-0.3 * max(too_dear, too_fast))
    return kappa, cost, buys

q, price = market(400_000)
print("budget  method           kappa    cost  purchases  cost per purchase")
for budget in (1000, 50_000):
    for name, rule in [("bid 20 x q", None), ("best constant", best_constant),
                       ("online control", online)]:
        if rule is None:
            win = 20 * q > price
            win &= np.cumsum(np.where(win, price, 0)) <= budget
            kappa, cost, buys = 20.0, price[win].sum(), q[win].sum()
        else:
            kappa, cost, buys = rule(q, price, 20.0, budget)
        print(f"{budget:6d}  {name:14s} {kappa:7.2f} {cost:7.0f} {buys:10.1f}"
              f" {cost / buys:18.2f}")
```

| Budget | Method | κ | Cost | Expected purchases | Cost per purchase |
|---|---|---|---|---|---|
| 1,000 | bid 20 × q until the money is gone | 20 | 1,000 | 70.7 | 14.14 |
| 1,000 | best constant, known afterwards | 14.75 | 971 | 87.4 | 11.12 |
| 1,000 | online control | 15.11 at the end | 1,001 | 86.8 | 11.53 |
| 50,000 | bid 20 × q | 20 | 2,366 | 167.6 | 14.12 |
| 50,000 | best constant, known afterwards | 33.25 | 6,563 | 328.9 | 19.95 |
| 50,000 | online control | 33.40 at the end | 6,678 | 330.7 | 20.19 |

With the small budget, the money is the limit, and the best factor lies *below* the target. With the large budget, the target is the limit, and the best factor lies *above* it. The simple controller finds both. It ends 1 percent above the target and one block above the budget, because it notices a violation only after it has happened. A real system keeps a safety distance.

**What does this do to the market?** Suppose all advertisers bid in this way. Do the places still go to those who value them most? To measure this for bidders with limits, one uses the **liquid welfare**, the amount that the advertisers would be willing to pay within their limits. For a return target this is the total value won. The **price of anarchy** (PoA) is the best possible welfare divided by the welfare of the worst equilibrium.

There is an example with two bidders in which half is lost. Both may spend at most as much as the value they receive. In query 1 only bidder A is interested, with value 1. In query 2, bidder B has the value 1, and A has the tiny value 0.01. The best allocation gives query 1 to A and query 2 to B, in total 2. But A gets query 1 for nothing, because nobody else bids. It has collected value 1 and spent 0, so it is allowed to waste. It multiplies its bids by 200 and bids 2 for query 2. B will not bid above 1, because it would pay more than it receives. So A wins query 2 and pays 1. Its value is 1.01, its cost is 1, and its limit is satisfied. The total value is 1.01 instead of 2.

If there are return targets but no budgets, it cannot get worse than a factor of two in a second-price auction, and the proof is short. Call $W$ the total value in the equilibrium. Look at the queries one by one. For some the right bidder has won, and they contribute their full value. For each other query, the right bidder has lost. Value maximizers with return targets have no reason to bid below their value, so the winner paid at least the value of the right bidder. The sum of these values is thus at most the sum of all payments. And because nobody pays in total more than the value received, the payments are at most $W$. So the best welfare is at most $W+W=2W$.

Can another auction do better? The following statements are taken from the abstracts of the papers. The bound of 2 under VCG is tight already for two bidders. Mehta (2022) gives a randomized truthful auction with a PoA of about 1.896 for two bidders and shows that no anonymous truthful auction stays strictly better than 2 when the number of bidders grows. Liaw, Mehta and Perlroth (2022) show that the first-price auction also has a PoA of exactly 2 and that a randomized auction that is not truthful reaches 1.8 for two bidders. With budgets in addition (Liaw, Mehta and Zhu, 2023), the PoA of the first-price auction can be as large as the number $n$ of bidders; it is at most 2 if no single query is worth more than a bidder's total budget. In September 2026, Cai and colleagues reported that an auction in which the chance of winning is proportional to the bid reaches 1.5 for two bidders, and that no auction can do better if it treats all bidders alike and never punishes a higher bid. They also reported that a sharper version stays below 2 for every finite number of bidders. Deng and colleagues (2023) look at an advertiser that buys through several platforms. If it sets only a return target for each platform, the result can be arbitrarily bad. Setting only a budget for each can reach the best result.

The practical lesson is modest. Automatic bidding does not make a market efficient by itself, and the form of the goal that advertisers can enter is a part of the mechanism.

### Practice with a price threshold and slate constraints

Three advertisers bid 4, 5 and 3 euros per click. Their quality scores are 0.5, 0.2 and 0.3, so their ranking scores are 2, 1 and 0.9. The first wins. It would have needed a bid of $1/0.5=2$ euros to reach the score of the second. So its price is 2 euros per click. If equal scores are decided against it, it needs a little more, one step of the smallest currency unit. A minimum price can raise it further.

Now the page has two places, and there are rules: at most one ad per advertiser, and at most one ad per category. A group of ads that appears together is a **slate**. Choosing the best ads one by one is then not always right. Suppose the lamp shop offers a lamp with the score 10 (category lights) and a lamp bag with 9 (category bags). Another shop offers a torch with 8 (category lights), and the bike tours have 3. If we take the best first, we take the lamp. The bag is excluded because it comes from the same advertiser, and the torch because of the category. We fill up with the tours and have 13. But the bag together with the torch gives 17.

In general one writes the value of a slate $S$ as

```math
U(S)=\sum_{i\in S}u_i-\lambda\thinspace\text{redundancy}(S)-\gamma\thinspace\text{user harm}(S),
```

where the second term punishes ads that are too similar to each other and the third punishes too many or annoying ads. Then the $K$ highest single scores need not form the best slate. This is the same problem as the composition of a page of recommendations in Chapter 78.

And what do the winners pay? The formula “score of the next divided by my quality” no longer makes sense, because it is not clear who is next. But the idea of VCG still works. Calculate the best page without the advertiser, and charge what the others lose.

```python
from itertools import combinations

# A page with two places and rules. Search the best page, then price each ad
# by what it costs the others (VCG).
ads = {
    # name: (value of the display per 1,000, advertiser, category)
    "lamp": (10, "lamp shop", "lights"),
    "lamp bag": (9, "lamp shop", "bags"),
    "torch": (8, "torch shop", "lights"),
    "tours": (3, "bike tours", "travel"),
}

def allowed(page):
    owners = [ads[a][1] for a in page]
    kinds = [ads[a][2] for a in page]
    return len(set(owners)) == len(owners) and len(set(kinds)) == len(kinds)

def total(page):
    return sum(ads[a][0] for a in page)

def best_page(names, places=2):
    pages = [p for k in range(places + 1) for p in combinations(names, k)]
    return max((p for p in pages if allowed(p)), key=total)

def greedy_page(names, places=2):
    page = []
    for a in sorted(names, key=lambda a: -ads[a][0]):
        if len(page) < places and allowed(page + [a]):
            page.append(a)
    return tuple(page)

print("greedy:", greedy_page(ads), total(greedy_page(ads)))
page = best_page(ads)
print("best:  ", page, total(page))
for a in page:
    owner = ads[a][1]
    # The page without this ADVERTISER, not only without this ad.
    others = [x for x in ads if ads[x][1] != owner]
    without = total(best_page(others))
    now = total(page) - ads[a][0]
    print(f"{a}: others get {without} without it, {now} with it: pays {without - now}")
```

Without the lamp shop, the best page is torch and tours, worth 11 to the others. With the lamp shop, the others have 8. So the bag pays 3. Without the torch shop, the best page is lamp and tours, 13, and with it the others have 9, so the torch pays 4. Note that we remove the whole advertiser and not only one of its ads. Otherwise a company could lower its own price by the ads that it enters itself. The search over all pages is possible for four ads. For hundreds one restricts it to the best few or uses an integer program with a time limit. With an inexact search, however, the proof of truthfulness no longer holds, because it used that the platform finds the best allocation.

## Budget pacing

### Why money must be slowed down

The lamp shop has 100 euros for the day. At 100 euros per day and about 50 cents per click it can buy 200 clicks. But the app has so many readers of cycling articles that the shop could buy 200 clicks before nine o'clock in the morning. If nobody intervenes, this is exactly what happens. The ad runs at full speed after midnight and is gone at breakfast. The people who read about cycling after work, and who perhaps buy more, never see it.

Advertisers therefore expect that a budget is spent over the whole period. They also expect that it *is* spent. A shop that has reserved 100 euros and gets an account of 30 at the end of the day is disappointed too. **Pacing** is the control of the speed of spending between these two mistakes, **over-delivery** and **under-delivery**.

There are two ways to brake. **Throttling** lets the campaign take part in only some of the auctions, chosen by chance, for example in 30 percent of them, with its full bid. **Bid modification** lets it take part in all auctions but multiplies its bid by a factor $m$ between 0 and 1. With a smaller bid it wins fewer auctions, and it wins them at lower prices.

Which is better? Take five auctions of the day. For each we know what winning would be worth and what it would cost:

| Auction | Value | Price | Value per euro |
|---|---|---|---|
| 1 | 10 | 4 | 2.5 |
| 2 | 6 | 5 | 1.2 |
| 3 | 12 | 3 | 4.0 |
| 4 | 8 | 4 | 2.0 |
| 5 | 9 | 6 | 1.5 |

All five would cost 22, but the budget is 11. Without pacing, the campaign buys auctions 1 and 2, has 2 left, and can afford none of the others. It has the value 16. Throttling with probability one half buys on average half of everything, a value of $45/2=22.5$. Now divide all values by 1.8 and use the results as bids: 5.6, 3.3, 6.7, 4.4 and 5. The campaign wins auctions 1, 3 and 4, pays exactly 11 and has the value 30.

The reason is visible in the last column. A bid $v/1.8$ wins if $v/1.8\ge c$, that is, if the value per euro $v/c$ is at least 1.8. A common factor on all bids is a filter that keeps the *best bargains*. Throttling keeps a random sample.

Throttling still has its uses. It does not change the bid that the advertiser has chosen, it needs no prediction in the auction, and a campaign that is throttled out saves the computing time for its prediction.

### The plan and the controller

What does “evenly” mean? Not the same amount in each hour. At four in the morning there is almost nobody to buy from. If the plan demands as much money in this hour as in the evening, the campaign must pay any price for the few people who are awake. A good plan follows the expected traffic. If 6 percent of the day's visitors come between 8 and 9, about 6 percent of the budget should be spent in this hour. The curve of the planned total spending over the day is the **target spend curve**.

During the day, a **controller** compares the real spending with the plan and corrects the factor $m$. The simplest type looks only at the present error. Let $e_t$ be the planned spending minus the real one at time $t$, as a share of the budget. Suppose that at noon the plan says 45 euros and the campaign has spent 52. Then $e_t=-0.07$. With $m_{\text{new}}=m\cdot e^{2e_t}$, the factor is multiplied by $e^{-0.14}=0.87$. The bids fall by 13 percent. If the campaign is behind the plan, the error is positive and the bids rise.

Two additions make it better. A small error that persists for hours never causes a strong reaction, so one also sums up the past errors. And if the error is growing quickly, one should react before it is large, so one also looks at its last change. This is the **PID controller**, proportional, integral and derivative:

```math
m_{t+1}=m_t\cdot\exp\negthinspace\big(k_pe_t+k_i\textstyle\sum_{\tau\le t}e_\tau+k_d(e_t-e_{t-1})\big).
```

The factors $k_p,k_i,k_d$ are called **gains**. The exponential function keeps $m$ positive, and equal errors above and below the plan cancel.

How large should the gains be? Consider the simplest case. Suppose a correction removes the share $g$ of the error until the next measurement, so $e_{t+1}=(1-g)\thinspace e_t$. With $g=0.5$, an error of 8 becomes 4, 2, 1. With $g=1$ it is gone at once. With $g=1.8$ it becomes $-6.4$, then $5.1$, then $-4.1$: the campaign jumps between too fast and too slow but calms down slowly. With $g=2.2$ it becomes $-9.6$, $11.5$, $-13.8$, and never calms down. A controller that is too eager is worse than a lazy one. If the measurement is delayed, for example because clicks arrive late, the limit is even lower, since the controller continues to correct an error that it has already corrected.

Small campaigns are the most difficult ones. If a click costs 50 cents and the budget is 10 euros, there are 20 clicks per day, and the spending moves in jumps. A controller that answers each jump will never rest. One remedy is to do nothing as long as the error stays within a band, and to correct in proportion to the error outside of it. Apparaju and colleagues (2025) describe such a controller for small budgets. In real auctions it reduced the pacing error by 13 percent and the fluctuation of the multiplier by 54 percent compared with a baseline.

The program sends one campaign through a day with a small peak at noon and a large one in the evening, once without and once with the controller.

```python
# 2. Budget pacing: a campaign with budget 1,000 over a day of traffic with an evening peak.
minutes = np.arange(1440)
traffic = 50 + 40 * np.exp(-((minutes - 1200) / 120.0) ** 2) + 20 * np.exp(-((minutes - 720) / 90.0) ** 2)
target_share = np.cumsum(traffic) / traffic.sum()            # target cumulative spend follows traffic
budget, value_mean = 1000.0, 1.0
def simulate(pacing):
    m, spend, integral, prev_err, value = 1.0, 0.0, 0.0, 0.0, 0.0
    exhausted_at = None
    for t in minutes:
        n = rng.poisson(traffic[t])
        v = rng.exponential(value_mean, n)                  # advertiser's value per auction
        competitor = rng.exponential(0.8, n)                 # highest competing bid (second price)
        bids = m * v if pacing else v
        win = bids > competitor
        cost = competitor[win].sum()
        if spend + cost > budget:
            if exhausted_at is None: exhausted_at = t
            continue
        spend += cost; value += v[win].sum()
        if pacing:
            err = (target_share[t] * budget - spend) / budget
            integral += err
            m = float(np.clip(m * np.exp(2.0 * err + 0.02 * integral + 1.0 * (err - prev_err)), 0.05, 1.0))
            prev_err = err
    return spend, value, exhausted_at
for pacing in [False, True]:
    spend, value, ex = simulate(pacing)
    print(f"pacing={pacing!s:5s}: spent {spend:7.1f}, advertiser value {value:7.1f}, "
          f"value per unit spend {value / spend:.2f}, budget exhausted at minute {ex}")
```

| | Spent | Value | Value per euro | Money gone at |
|---|---|---|---|---|
| without pacing | 999.8 | 3,332.5 | 3.33 | minute 79, that is 1:19 at night |
| with pacing | 999.3 | 15,726.0 | 15.74 | minute 1,439, the last one |

Both spend the budget. The paced campaign gets 4.7 times as much for it. The unpaced one has bought everything it could at one o'clock at night and then slept through the day. The factor is so large because this budget covers only a small part of the traffic. If the budget were enough for the whole day anyway, pacing would change nothing.

### Pacing as optimization

The factor $m$ can be derived, and this explains what the controller is looking for. We want

```math
\max\sum_tv_tx_t\qquad\text{subject to}\qquad\sum_tc_tx_t\le B,
```

where $x_t=1$ if auction $t$ is won, $v_t$ is its value, $c_t$ its price and $B$ the budget. As before, charge a price $\lambda\ge0$ for each euro of the budget. The contribution of auction $t$ becomes $(v_t-\lambda c_t)\thinspace x_t$. So we should win if $v_t>\lambda c_t$, and in a truthful auction we achieve this with the bid $v_t/\lambda$. The factor of the controller is $m=1/\lambda$.

There is a second version of the problem, and mixing the two causes confusion in books and in interviews. If the advertiser wants to maximize its *surplus*, the value minus the cost, then the contribution is $v_t-c_t-\lambda c_t$. We win if $v_t>(1+\lambda)c_t$, and the bid is

```math
\frac{v_t}{1+\lambda}.
```

Here $\lambda=0$ means that the budget is no limit, and the bid is the full value. Both versions sort the auctions by $v_t/c_t$, so for the same binding budget they choose the same auctions. They only count the multiplier differently.

What does $\lambda$ mean? In the example with five auctions, let the budget be 14 instead of 11. After auctions 3, 1 and 4 there are 3 euros left, which pay for half of auction 5, if we allow fractions. The value is $30+4.5=34.5$. One more euro buys another sixth of auction 5 and brings 1.5. This is the value per euro of the auction at the border, and it equals $\lambda$ in the first version. The multiplier is the **shadow price** of the budget: what one additional euro would bring. In the second version it would bring a surplus of $0.5$. In optimization such a multiplier is also called the **dual variable** of the limit. We will meet a method that is named after it. For the advertiser this is useful information. If one more euro of budget brings 1.5 euros of value, the budget is too small.

### Pacing changes the ranking

The factor $m$ enters the score of the auction, $m\cdot b\cdot\hat p_{\text{click}}$. So the order of the ads depends not only on what they are worth now but also on how the day has gone for each campaign. Take a very good campaign with eCPM 30 that is ahead of its plan. Its factor is 0.6, so it scores 18 and loses against the lamp shop with 20. An hour later its factor has risen to 0.8, it scores 24 and wins.

Some platforms also allow factors above one for a campaign that is behind its plan. This helps delivery, but then the advertiser bids more than it wanted, and this must be covered by the contract.

The factors influence each other too. If the good campaign brakes, others win more, spend faster and must brake themselves. Do such mutual reactions ever settle? For second-price auctions, Conitzer and colleagues proved that a set of factors with which everybody is content always exists, but that there can be several, and that finding the best one is computationally hard. For first-price auctions they showed that the resting state is unique. A paper of November 2026 by Afiouni and Kroer gives a condition for second prices: if the spending of each bidder reacts more strongly to its own factor than to all other factors together, there is one resting state, and the usual updates find it.

A warning about cause and effect. When a campaign spends its money too early, this is first of all a problem of *control*, not of the click model. But the controller lives on predictions: of the traffic, of the win rate, of the click rate. If the click rate of a campaign is overestimated, more or less money flows than planned. So check these numbers first, and tune the controller only if they are right. A campaign with very uncertain predictions, for example a new one, should be started carefully, with a smaller speed, until its real cost is known.

### Pacing algorithms compared, and overspend from delayed billing

The best $\lambda$ depends on all auctions of the day, and the day has not happened yet. How can one find it while buying?

**Online dual descent** does this with one line. Let $T$ be the number of auctions and $\rho=B/T$ the money that may be spent per auction on average. After each auction,

```math
\lambda_{t+1}=\max\big(0,\thinspace\lambda_t-\eta\thinspace(\rho-c_tx_t)\big).
```

If nothing was spent, $c_tx_t=0$, then $\lambda$ falls by $\eta\rho$ and the next bid is a little higher. If the auction was won at a price above $\rho$, then $\lambda$ rises and the next bid is lower. An example with $\rho=2$, $\eta=0.1$ and $\lambda=1.8$: winning at the price 4 gives $1.8+0.2=2.0$, losing the next one gives $1.8$ again. If half of the auctions are won at the price 4, the spending is right on average and $\lambda$ stays where it is.

Why does this work? The square of $\lambda$ gives a short argument. Write $g_t=\rho-c_tx_t$ for the unspent amount. The update is $\lambda_{t+1}\le\vert\lambda_t-\eta g_t\vert$, so

```math
\lambda_{t+1}^2\le\lambda_t^2-2\eta\lambda_tg_t+\eta^2g_t^2 .
```

Add this over all auctions. The left and right squares cancel except for the first and the last, and if every $\vert g_t\vert$ is at most $G$, we obtain

```math
\sum_t\lambda_tg_t\le\frac{\lambda_1^2}{2\eta}+\frac{\eta\thinspace T\thinspace G^2}{2}.
```

What is the left side? If the auctions of the day are independent draws from the same distribution, then for each $\lambda_t$ the choice “win if $v>\lambda_tc$” maximizes the expected value of $v_tx_t+\lambda_tg_t$. This maximum is at least the average value per auction of the best policy, because that policy also keeps the budget. So our expected value is at least the best one minus $\sum_t\lambda_tg_t$, minus a small amount if the money runs out shortly before the end. The bound is smallest if both terms are equal, with $\eta$ proportional to $1/\sqrt T$, and then the total loss grows only like $\sqrt T$. For 200,000 auctions $\sqrt T$ is 447, so the loss *per auction* tends to zero. Balseiro, Lu and Mirrokni (2020) prove this for a whole family of such updates, also for some kinds of traffic that changes over the day, and with a fixed fraction of the optimum when the auctions are chosen by an adversary. The PID controller is a relative of this rule that works with the total error instead of the last one.

Now the comparison. The program creates 200,000 auctions with random values and prices, and a budget that pays for 5 percent of all costs. In the update, it divides $\rho-c_tx_t$ by $\rho$, so that the step has no unit. “Optimum” is the choice that knows the whole day in advance.

```python
import numpy as np
# Budget-constrained bidding against fixed second-price costs c_t (highest competing bid).
# Value v_t and cost c_t are correlated log-normals; budget = 5% of what winning every auction would cost.
bp_rng = np.random.default_rng(8004)
bp_T = 200_000
z = bp_rng.standard_normal((bp_T, 2))
bp_v = np.exp(0.6 * z[:, 0]); bp_c = np.exp(0.5 * (0.6 * z[:, 0] + 0.8 * z[:, 1]))
bp_B = 0.05 * bp_c.sum()
# Offline optimum of the LP relaxation: take auctions in decreasing v/c until the budget is spent.
order = np.argsort(-bp_v / bp_c); cum = np.cumsum(bp_c[order])
k = np.searchsorted(cum, bp_B); opt = bp_v[order[:k]].sum() + bp_v[order[k]] * (bp_B - cum[k - 1]) / bp_c[order[k]]
# Uniform bidding b_t = v_t / lam with the lam that spends the budget (bisection).
lo, hi = 1e-3, 1e3
for _ in range(100):
    lam = np.sqrt(lo * hi); spend = bp_c[bp_v / lam >= bp_c].sum()
    lo, hi = (lam, hi) if spend > bp_B else (lo, lam)
uni = bp_v[bp_v / hi >= bp_c].sum()
# Online dual descent: bid v_t / lam_t; lam_{t+1} = max(0, lam_t - eta * (rho - spend_t)), rho = B / T.
def bp_dual(eta):
    rho, lam, spent, val, path = bp_B / bp_T, 1.0, 0.0, 0.0, []
    for t in range(bp_T):
        win = (bp_v[t] / max(lam, 1e-9) >= bp_c[t]) and (spent + bp_c[t] <= bp_B)
        cost = bp_c[t] if win else 0.0
        spent += cost; val += bp_v[t] if win else 0.0
        lam = max(0.0, lam - eta * (rho - cost) / rho)
        if t in (49_999, 99_999, 149_999): path.append(round(lam, 2))
    return val, spent, path
# Throttling: bid the true value (lam = 1) in a random fraction theta of auctions, theta set to spend B.
elig = bp_v >= bp_c; theta = min(1.0, bp_B / bp_c[elig].sum())
thr = np.mean([bp_v[elig & (bp_rng.random(bp_T) < theta)].sum() for _ in range(5)])
print(f"offline optimum {opt:,.0f}; uniform bidding with the best lam={hi:.3f}: {uni / opt:.4f} of it; "
      f"throttling: {thr / opt:.4f}")
for eta in [0.02, 0.002, 0.0002]:
    val, spent, path = bp_dual(eta)
    print(f"dual descent, step {eta}: {val / opt:.4f} of optimum, {spent / bp_B:.3f} of budget spent, "
          f"lam after 50k, 100k, 150k auctions {path}")
# Billing delay: a CPC campaign is billed when clicks arrive, an exponential delay after the impression.
# Serving stops when billed spend reaches the budget; clicks still in flight are billed afterwards.
for D in [1.0, 10.0, 60.0]:                                  # mean click delay, minutes
    over, pred = [], []
    for rep in range(200):
        g = np.random.default_rng(80040 + rep)
        rate, cpc, B = 50.0, 1.0, 5_000.0                     # 50 clicks per minute while serving
        n = int(3 * B / cpc)
        t_click = np.cumsum(g.exponential(1 / rate, n)); bill = t_click + g.exponential(D, n)
        order_b = np.sort(bill); t_stop = order_b[int(B / cpc) - 1]   # billed spend reaches B
        over.append(np.sum((t_click <= t_stop) & (bill > t_stop)) * cpc)
        pred.append(rate * cpc * D * (1 - np.exp(-t_stop / D)))
    print(f"mean click delay {D:4.0f} min: overspend {np.mean(over):7.1f} +/- {np.std(over):5.1f} "
          f"(r D = {rate * cpc * D:.0f}; r D (1 - exp(-t_stop/D)) = {np.mean(pred):.0f})")
```

| Method | Share of the optimum |
|---|---|
| one factor for the whole day, $\lambda=2.124$, chosen afterwards | 99.99% |
| dual descent, step 0.002 | 99.56% |
| dual descent, step 0.0002 | 98.90% |
| dual descent, step 0.02 | 96.67% |
| throttling | 57.15% |

One number is really enough. The online rule finds it almost without loss. With a large step, $\lambda$ jumps around (2.95, 2.09 and 2.65 after 50,000, 100,000 and 150,000 auctions). With a tiny step, it needs long to leave its bad starting value 1, and it spends too much meanwhile. Throttling is far behind, because it buys good and bad bargains in the proportion in which they come. In this simulation, 89 percent of its money goes to auctions that the best factor would refuse.

The second part of the program shows a problem that no clever factor can solve. A click is billed when it happens, and this may be minutes after the impression. When the bills reach the budget and the system stops, more clicks are on the way, on ads that are already on the screens.

How many? Let the campaign spend $r$ euros per minute, and let the delay of a click be random with an exponential distribution of mean $D$. An impression that was shown $a$ minutes ago has not been billed yet with probability $e^{-a/D}$. After $t$ minutes of serving, the amount still on the way is

```math
\int_0^tr\thinspace e^{-a/D}\thinspace da=rD\big(1-e^{-t/D}\big),
```

which is close to $rD$ after some time. With 50 euros per minute and a mean delay of 10 minutes, 500 euros are always on the way. For a budget of 5,000 this is 10 percent too much.

| Mean delay | Overspend in the simulation | Formula |
|---|---|---|
| 1 minute | 49.3 | 50 |
| 10 minutes | 499.5 | 500 |
| 60 minutes | 2,772 | 2,776 |

The remedy is to count differently. At the moment of the impression we already know what to expect: the probability of a click times its price. This is the **committed spend**. Pace and stop on this number and not on the bills. The delay then no longer matters. What remains is chance: if 200 clicks are expected, the real number scatters by about $\sqrt{200}=14$, that is 7 percent. For a campaign with 10,000 clicks it is 1 percent.

But committed spend trusts the predictions. If the click rate is overestimated by 50 percent, the campaign believes that it has spent 100 euros when the bills say 67, and it stops too early. So one combines both. For impressions that are older than, say, an hour, use the bills. For the younger ones use the expectation. In this way a wrong prediction is corrected after an hour.

Who pays for the rest? This is written in the contract. Google's help pages, for example, say that on a single day most campaigns may cost up to twice the average daily budget, and that this is balanced over the month. Other platforms do not charge the excess. Then the platform gives away impressions, and the tolerance has a price for it.

### Distributed budget state

Up to now we have pretended that one computer knows how much is left. In reality thousands of servers hold auctions at the same time, in several regions of the world. All of them spend from the same 100 euros. A counter in one place that every server asks before every impression would be too slow, and it would be a single point that can fail.

If each server works with an old copy of the counter, all of them continue to spend until the news arrives. With $r$ euros per second and a copy that is $D$ seconds old, the overspend is about $rD$ again.

A better design hands out money in portions. A coordinator holds the budget. A server asks for a portion, a **lease** or **budget token**, for example 10 cents. The coordinator subtracts it *immediately* from the budget. The server may spend it without asking again, and when it is used up, the server asks for the next one. The sum of all portions can never be larger than the budget, so there is no overspend at all, regardless of how slow the network is. The price is a different one: money can lie unused at a server that has little traffic.

```python
import numpy as np

# One budget, many servers. A server asks the coordinator for a small allowance
# (a lease) and serves only while it still has some.
ls = np.random.default_rng(8015)
SERVERS, BUDGET, SECONDS = 200, 10_000, 60
# Servers differ: some see ten times more traffic than others.
# On average there are 1,000 purchases of displays per second, 1 cent each.
load = ls.pareto(1.5, SERVERS) + 0.2
load *= 1000 / load.sum()

def delayed_counter(delay):
    """Every server stops when a counter that is `delay` seconds old is full."""
    spent = [0]
    while spent[max(0, len(spent) - 1 - delay)] < BUDGET:
        spent.append(spent[-1] + ls.poisson(load).sum())
    return spent[-1] - BUDGET

def leases(size, shrink):
    left, calls = BUDGET, 0
    held = np.zeros(SERVERS, dtype=int)
    for second in range(SECONDS):
        for s, wanted in enumerate(ls.poisson(load)):
            for _ in range(wanted):
                if held[s] == 0 and left > 0:
                    # Near the end, hand out less at a time.
                    limit = max(1, left // (2 * SERVERS)) if shrink else size
                    grant = min(size, limit, left)
                    left -= grant
                    held[s] = grant
                    calls += 1
                if held[s] > 0:
                    held[s] -= 1
    return BUDGET - left - held.sum(), held.sum(), calls

for delay in (1, 5, 30):
    print(f"counter {delay:2d} s old: overspend {delayed_counter(delay):6d}")
for size, shrink in [(1, False), (10, False), (100, False), (100, True)]:
    spent, unused, calls = leases(size, shrink)
    kind = "shrinking" if shrink else "fixed"
    print(f"lease {size:3d} {kind:9s}: spent {spent:5d}, stranded {unused:4d}, "
          f"calls {calls:5d}")
```

| Method | Result with a budget of 10,000 cents |
|---|---|
| counter, 1 second old | overspend 1,195 |
| counter, 5 seconds old | overspend 5,099 |
| counter, 30 seconds old | overspend 31,287 |
| portions of 1 cent | exact, but 10,000 questions to the coordinator |
| portions of 10 cents | exact, 1,000 questions |
| portions of 100 cents | 1,230 cents not spent after a minute, 100 questions |
| portions of at most 100 that shrink towards the end | exact, 1,908 questions |

The last row is the usual compromise: large portions while there is much money, small ones near the end. (All numbers belong to this small example with a budget that is used up within ten seconds.)

One keeps two views of the money. The **ledger** is the durable and exact record made from billing events. It may be some minutes behind. The **pacing estimator** gives a quick and approximate value. Decisions within a second use the estimate, bills and disputes use the ledger, and a process compares the two all the time.

*What if the budget service is down?* In an interview, begin with the question what was promised. If the budget is a hard limit, a server may spend what it still holds and must then stop. This is called **failing closed**. If a small excess is tolerated, it can continue for a while with the last known state and a safety distance. Which of the two is right does not follow from machine learning. It follows from the contract and from the cost of an empty place.

### Practice preserving the budget when the allocator is offline

A campaign has a budget of €1,000. The coordinator gives €100 to each of four regions and records this durably. In the ledger, €400 are now *committed*. This is not overspending. The money has been subtracted, and at most €600 can still be given out.

Now the coordinator fails. A region that has spent €60 may still spend its other €40. It must not reason “the other regions have probably not used theirs, so I take some of it”. If two regions reason in this way at the same time, the budget is broken.

The details decide whether this is really safe. Each portion needs a permanent identity, so that a message that arrives twice is applied once. A region that restarts must first find out what is left of its portion. If it simply starts with a full €100 again, it spends money twice. A portion may be taken back only when it is certain that the region can no longer spend it, for example after an agreed time has expired, and after its last bills are known. And clicks that are still on the way must be included, as we saw above.

The test for this is short to describe. Send the same portion twice, as happens when a confirmation is lost. Stop a region in the middle. Then check at every moment that the settled spending plus everything that is still promised never exceeds the budget. If the company allows a small temporary excess, then its size must be written down and tested. It should not simply be whatever the size of the portions happens to produce.

## Frequency, ad load, and user experience

### How often should one person see an ad?

The first time Ada sees the lamp ad, she notices it. The third time she may click. The tenth time she is annoyed, by the shop and by the app. The click rate of an ad falls with the number of times that the same person has seen it. This is **ad fatigue**.

Suppose the click rates for the first, second, third and fourth impression are 3.0, 2.0, 1.2 and 0.6 percent. The four impressions bring $0.068$ expected clicks, 1.7 percent on average. If a new person can be reached at the same price, the money for Ada's fourth impression is better spent on somebody else's first: 3.0 against 0.6 percent.

**Frequency caps** are hard limits, for example “at most 3 times per day and 2 times per hour”. In addition, the prediction model gets the number of earlier impressions and the time since the last one as inputs. So it learns the falling curve by itself. The cap protects the person, the inputs improve the choice below the cap.

To enforce the cap, the system needs a counter for each pair of person and campaign, and it must read it during the auction. The difficulties are those of the budget: many servers and late events. The program below keeps the times of the last impressions and checks several windows. The important detail is the **reservation**. Between the decision and the moment when the ad is really seen, some seconds pass. A second page that loads in this time would not know about the first one. So the place is reserved, and the reservation expires if no impression follows.

```python
from collections import defaultdict, deque

class FrequencyCap:
    """At most `limit` displays per person and campaign in each time window."""
    def __init__(self, rules, hold=30):
        # rules: list of (seconds, limit). hold: life of an unused reservation.
        self.rules, self.hold = rules, hold
        self.shown = defaultdict(deque)
        self.reserved = defaultdict(dict)
        self.logged = set()

    def check_and_reserve(self, person, campaign, request, now):
        key = (person, campaign)
        pending = self.reserved[key]
        for r in [r for r, end in pending.items() if end <= now]:
            del pending[r]
        if request in pending:
            # The same question twice: give the same answer, count it once.
            return True
        shown = self.shown[key]
        longest = max(seconds for seconds, _ in self.rules)
        while shown and shown[0] <= now - longest:
            shown.popleft()
        for seconds, limit in self.rules:
            recent = sum(t > now - seconds for t in shown)
            if recent + len(pending) >= limit:
                return False
        pending[request] = now + self.hold
        return True

    def log_display(self, person, campaign, request, now):
        if request in self.logged:
            return
        self.logged.add(request)
        self.reserved[person, campaign].pop(request, None)
        self.shown[person, campaign].append(now)

HOUR = 3600
cap = FrequencyCap([(HOUR, 2), (24 * HOUR, 3)])
def ask(request, now):
    return cap.check_and_reserve("Ada", "lamps", request, now)

assert ask("r1", 0) and ask("r1", 1)
cap.log_display("Ada", "lamps", "r1", 2)
cap.log_display("Ada", "lamps", "r1", 3)
# r2 is reserved, but the page is closed before the ad appears.
assert ask("r2", 10)
assert not ask("r3", 11)
# After 30 seconds the place is free again.
assert ask("r3", 41)
cap.log_display("Ada", "lamps", "r3", 42)
assert not ask("r4", 100)
assert ask("r5", HOUR + 50)
cap.log_display("Ada", "lamps", "r5", HOUR + 51)
assert not ask("r6", 5 * HOUR)
assert ask("r7", 24 * HOUR + 10)
print("frequency cap: all cases as expected")
```

Follow the calls. The request r1 is asked twice, for example because the network repeated the message, and is counted once. Its impression is reported twice and also counted once. The request r2 reserves a place, but the page is closed. Until 30 seconds have passed, r3 is refused, afterwards it is accepted. Then the limit of two per hour is reached, and later the limit of three per day. In a real system, the times of thousands of campaigns per person would need too much memory. One then stores counts for each hour instead of single times, and accepts that the window moves in steps. A small violation of a cap is usually harmless. An exception are limits that the law or a contract demands. For these one uses a strict counter in one place.

### How many ads should a page have?

The share of places given to ads is the **ad load**. More ads bring more revenue today. They also push away what people came for.

For a single place this can be calculated. In a feed, the place could show a friend's photo instead of the ad. If the photo keeps the person in the app a little longer, it has a value too, because more pages mean more ads later. This is the **opportunity cost** of the ad. Suppose the photo is worth 12 euros per thousand impressions in this sense. The lamp ad, with eCPM 20 and a user cost of 1, brings 19. It should be shown. An ad that brings 11 should not, *although it is the best ad available*. The auction for a place in a feed thus has one more bidder, the ordinary content, and its bid is the value of the photo.

The value of 12 is the hard part. It is a long-term effect and is measured by experiments in which some people see more ads and others fewer for months. In a short test, more ads usually look good, because the revenue rises at once and the people leave later. Chapter 96 discusses such long experiments.

In addition there are rules that do not depend on a calculation: a minimum distance between ads (**spacing**), and not the same advertiser twice on a page. Often the load is adapted to the person. Who reacts badly to ads, sees fewer of them.

## Exploration and cold start

### A new ad has no past

The strongest inputs of a click model are the history of the ad. A new ad has none. A new advertiser does not even have other ads. This is the **cold start**.

The first estimate must come from what is known: the other ads of this advertiser, the average of the category, the text and the picture. Then the estimate moves from this **prior** to the own data. A simple form adds imaginary impressions. If the category has a click rate of 2 percent, act as if the ad had already had 500 impressions with 10 clicks. After 100 real impressions with 5 clicks, the raw rate is 5 percent. The smoothed one is

```math
\frac{10+5}{500+100}=2.5\% .
```

After 10,000 impressions with 500 clicks it is $510/10{,}500=4.86$ percent, and the prior hardly matters. How many imaginary impressions are right? As many as the variation between ads justifies: few if ads are very different, many if they are all alike.

Now remember the winner's curse. A careful estimate protects against lucky errors. But it has a side effect. If the prior is too low for a good new ad, the ad never wins an auction. So it never gets impressions, and its estimate is never corrected. The system will never find out what it has missed. The ad is not bad. It is *unknown*, and stays so.

### Buying information

The way out is **exploration**: show uncertain ads sometimes, not because they are the best choice now but to learn. In advertising this costs real money. If the new ad is worth 14 euros per thousand impressions in truth and displaces one worth 20, then a thousand exploratory impressions cost 6 euros. In return, a good ad is found from time to time and earns more for weeks.

There are three common ways. One can choose an ad at random in a small share of the auctions. One can add a bonus for uncertainty to the estimate, an **upper confidence bound**: an ad with 1.5 percent and an uncertainty of 1.2 percentage points is treated as if it had up to 2.7. Or one draws a random number from what is currently believed about each ad and takes the ad with the largest draw. This is **Thompson sampling**. An ad about which little is known has widely scattered draws and sometimes wins. With more data the draws concentrate around the truth, and the exploration ends by itself. Chapter 31 derives these methods.

The next program has ten old ads that are known well and ten new ones whose first estimate is too low.

```python
import numpy as np

# 20 ads, one place. 10 old ads are known well. 10 new ones have no history,
# and the first guess about them is too low (1.5% instead of 2% on average).
ts = np.random.default_rng(8016)
ROUNDS, REPEAT = 40_000, 20

def run(policy, seed):
    g = np.random.default_rng(seed)
    ctr = 0.02 * np.exp(g.normal(0, 0.35, 20))
    # Beta counts: "clicks" and "no clicks" seen so far (or imagined).
    a = np.r_[ctr[:10] * 50_000, np.full(10, 1.5)]
    b = np.r_[(1 - ctr[:10]) * 50_000, np.full(10, 98.5)]
    clicks, new_shown = 0.0, 0
    for t in range(ROUNDS):
        mean = a / (a + b)
        if policy == "always the best guess":
            k = np.argmax(mean)
        elif policy == "2% at random":
            k = g.integers(20) if g.random() < 0.02 else np.argmax(mean)
        elif policy == "upper bound":
            k = np.argmax(mean + 1.5 * np.sqrt(mean * (1 - mean) / (a + b)))
        else:
            k = np.argmax(g.beta(a, b))
        click = g.random() < ctr[k]
        a[k] += click
        b[k] += 1 - click
        clicks += ctr[k]
        new_shown += k >= 10
    return clicks / (ROUNDS * ctr.max()), new_shown / ROUNDS

for policy in ["always the best guess", "2% at random", "upper bound",
               "Thompson sampling"]:
    r = np.array([run(policy, 900 + s) for s in range(REPEAT)])
    print(f"{policy:22s}: {r[:, 0].mean():.3f} of the possible clicks "
          f"(worst run {r[:, 0].min():.3f}), new ads shown {r[:, 1].mean():.2f}")
```

| Policy | Share of the possible clicks | Worst of 20 runs | Impressions for new ads |
|---|---|---|---|
| always the best estimate | 88.7% | 45.8% | 0% |
| 2 percent at random | 91.0% | 69.1% | 9% |
| upper confidence bound | 92.4% | 67.0% | 21% |
| Thompson sampling | 92.8% | 88.8% | 55% |

The first policy never shows a new ad, not once in 40,000 rounds. In 11 of the 20 runs this costs less than 5 percent, because one of the old ads is good. But in the worst run it loses more than half of the clicks, and nobody would have noticed, because the data contain no trace of the better ads. Exploration is an insurance against this case.

Pure chance is a bad explorer in a real market. Ads that are unsuitable for a person hurt that person, and the advertiser pays for useless impressions. So one explores only among permitted and reasonably relevant ads, in a small part of the traffic, and with a fixed budget. For each decision the probability with which the ad was chosen, its **propensity**, is stored. This number is needed to use the data without bias afterwards. The idea is simple. If an ad was shown to only 1 in 10 suitable people, each observed click stands for 10. Dividing by the probability repairs the unequal chances. If the probability was zero, nothing can be repaired. This is the weakness of all evaluations with old logs: about ads that the old system would never have shown, they say nothing.

The same loop exists for the whole system. The model decides the auctions, the auctions decide which ads are seen, the impressions create the clicks, and the clicks train the next model:

```math
\text{model}\rightarrow\text{auction}\rightarrow\text{impressions}\rightarrow\text{clicks and purchases}\rightarrow\text{training}\rightarrow\text{model}.
```

The statistical part and the economic part therefore cannot be designed separately. A system that learns only from its own choices becomes more and more certain of what it already believes.

## Measurement: attribution and incrementality

### Who gets the credit?

Ada sees a video about the lamp on Monday. On Thursday she searches for “bicycle lamp”, clicks on the shop's search ad and buys. Which ad was it?

**Attribution** is a rule that distributes the credit for a purchase among the ads that came before it. The simplest rule gives everything to the last click. Others give everything to the first contact, or equal shares to all, or more to the first and last than to those in the middle (**position-based**). Such a rule is needed. Somebody must decide which campaign is billed for a purchase, and the platform needs a label for its training data. The rule also contains the time limit from above, for example seven days after a click.

But a rule is a convention. It does not discover anything. Look at 100 people and their contacts:

| Contacts | People | Purchases | Rate |
|---|---|---|---|
| video, then search ad | 20 | 8 | 40% |
| only video | 30 | 3 | 10% |
| only search ad | 40 | 8 | 20% |
| none | 10 | 1 | 10% |

The last contact rule gives the search ad 16 of the purchases and the video 3. The first contact rule gives 8 and 11. A manager who sees only the first report closes the video campaign.

“Data-driven” rules try to do better by comparing the rates. The idea of the **Shapley value**, from game theory, is to add the channels one after the other, in every possible order, and to average the gain of each. In the order video, search: the video raises the rate from 10 to 10 percent, a gain of zero, and the search ad raises it from 10 to 40, a gain of 30 points. In the order search, video: the search ad gains 10 points and the video 20. The average is 10 points for the video and 20 for the search ad. Together they explain the 30 points that lie between a person with both contacts and a person with none.

```python
from itertools import permutations
from math import factorial

# Who gets the credit for a purchase? Journeys of 100 people, with outcomes.
journeys = [
    # (contacts in this order, people, purchases)
    (("video", "search"), 20, 8),
    (("video",), 30, 3),
    (("search",), 40, 8),
    ((), 10, 1),
]

def credit(rule):
    total = {"video": 0.0, "search": 0.0}
    for contacts, _, buys in journeys:
        for i, c in enumerate(contacts):
            if rule == "last contact":
                share = float(i == len(contacts) - 1)
            elif rule == "first contact":
                share = float(i == 0)
            else:
                share = 1 / len(contacts)
            total[c] += share * buys
    return total

# The rate of purchases for every set of channels, read from the table.
rate = {frozenset(c): buys / n for c, n, buys in journeys}

def shapley(channels):
    """Mean gain of each channel over all orders in which they can be added."""
    gain = {c: 0.0 for c in channels}
    for order in permutations(channels):
        present = frozenset()
        for c in order:
            gain[c] += rate[present | {c}] - rate[present]
            present |= {c}
    return {c: g / factorial(len(channels)) for c, g in gain.items()}

for rule in ("first contact", "last contact", "equal shares"):
    print(f"{rule:14s}", credit(rule))
per_person = shapley(("video", "search"))
print("Shapley, per person with both contacts:",
      {c: round(v, 3) for c, v in per_person.items()})
```

The program also prints equal shares, 7 for the video and 12 for the search ad. Four rules, four answers, and one purchase that belongs to nobody.

The last rule looks like a causal statement, but it is not one. People who search for a lamp want a lamp. They would perhaps have bought without the ad. The table compares people who *chose* different ways, and no arithmetic on it removes this difference.

### What did the ad cause?

The causal question compares two worlds: how many purchases with the ad, and how many without it, *for the same people*? The difference is called **incrementality** or **lift**. Nobody can observe both worlds for one person. But we can divide many people by chance into two groups and show the ad to only one of them. Chance makes the groups alike in everything else. The group without the ad is the **holdout**.

Let us do this for our shop. In one month it has paid 1,000 euros for 2,000 clicks. The attribution report shows 100 purchases with a value of 4,500 euros. The return on ad spend is 4.5. With 20 euros of profit per purchase, the shop calculates $100\cdot20-1{,}000=1{,}000$ euros of gain, and wants to double the budget.

Now a holdout test says that of the 100 purchases, 60 would have happened anyway. The people were on their way to the shop, and the ad stood at the roadside. Only 40 purchases were caused. The **incremental ROAS** is $40\cdot45/1{,}000=1.8$. The caused profit is $40\cdot20=800$ euros, for a cost of 1,000. The campaign *loses* 200 euros per month, and doubling it would make things worse.

This also changes the first calculation of the chapter. An impression was worth two cents if the ad caused every purchase after a click. If it caused 40 percent of them, the impression is worth 0.8 cents. The auction does not know this. It believes whatever value we report to it.

Such cases are not rare. In large experiments at eBay, ads on searches for the company's own name had no measurable short-term benefit, and the returns of paid search were a fraction of what methods without experiments had estimated (Blake, Nosko and Tadelis, 2015). Other campaigns do work. In a test with an online retailer by Johnson, Lewis and Nubbemeyer (2017), ads for people who had visited the shop before raised visits by 17.2 percent and purchases by 10.5 percent. One cannot know in advance. One must test.

### A campaign can get more credit while causing fewer purchases

Two campaigns are tested, each with its own group of comparable people. For each one, 1,000 people drawn by chance may see the ad, and another 1,000 are the holdout. All are observed for the same seven days. The table counts everyone who bought, whether or not an attribution rule gives credit to the ad.

| Campaign | Buyers among those who may see the ad | Buyers in the holdout | Additional buyers per 1,000 |
| --- | ---: | ---: | ---: |
| A | 90 | 85 | 5 |
| B | 60 | 40 | 20 |

Campaign A has the higher purchase rate, 9 percent against 6. A report without a holdout would prefer it. But its people buy a lot without any ad. The lift of A is $(90-85)/1000=0.5$ percentage points, that of B is $(60-40)/1000=2$ points. If each campaign costs 40 cents per person in the first group, 400 euros in total, then an additional buyer costs $400/5=80$ euros with A and $400/20=20$ euros with B.

```python
from fractions import Fraction

for eligible_purchasers, holdout_purchasers, expected in [(90, 85, 80), (60, 40, 20)]:
    incremental_purchasers = eligible_purchasers - holdout_purchasers
    assert Fraction(400, incremental_purchasers) == expected
```

How certain are these numbers? The standard error of a difference between two rates is $\sqrt{p_1(1-p_1)/n+p_2(1-p_2)/n}$. For A it is 1.3 points, so the lift is $0.5\pm2.5$ points with 95 percent confidence. It may well be zero or negative. For B the standard error is 1.0, so the lift is $2.0\pm1.9$. We may say that B probably works. We may not say that a buyer costs 20 euros. It could be 10, and it could be several hundred.

This is the hard truth of the field. Purchases are rare, and ads change them only a little. Suppose 0.5 percent of the people buy without the ad, and we want to detect an increase by a tenth, to 0.55 percent. The usual formula, with 80 percent power, needs

```math
n\approx\frac{2\thinspace p(1-p)\thinspace(1.96+0.84)^2}{\delta^2}=\frac{2\cdot0.0052\cdot7.84}{0.0005^2}\approx330{,}000
```

people *per group*. Lewis and Rao (2015) studied 25 large experiments. The median confidence interval of the return on investment was more than 100 percentage points wide.

Note also what is compared: people who *may* see the ad with people who may not. Not everybody in the first group really saw it. It would be a mistake to take only those who did, because they differ from the others: they are online more often. Keep all assigned people in the calculation. This is the principle of **intention to treat**.

One more limit. Both groups live in the same auction. If the shop does not bid for the holdout, its competitors win these places more cheaply. For one small shop this does not matter. For the largest advertiser in the market it changes the prices for everybody, and then whole regions or periods must be compared instead of people.

### Ghost ads

In a campaign, perhaps one in seven people in the first group ever sees the ad. The other six dilute the comparison. They add noise and no information. It would be ideal to compare the people who saw the ad with those in the holdout who *would have* seen it. But who are these?

The ad system knows. When a person in the holdout opens a page, the auction runs as usual, *including* the shop's bid. If the shop wins, the system writes down “here the ad would have appeared” and shows the next best ad instead. This note is a **ghost ad**. Both groups now have a marked part, chosen by the same rule, and these parts can be compared.

```python
import numpy as np

# Does the ad cause purchases? 200,000 people, half of them may see the ad.
# Eager people are online more: they meet the ad more often and buy more anyway.
ga = np.random.default_rng(8017)
N, REPEAT, EFFECT = 200_000, 200, 0.004

def experiment():
    eager = ga.random(N) < 0.3
    may_see = ga.random(N) < 0.5
    # The auction WOULD be won for these people, in both groups.
    would_win = ga.random(N) < np.where(eager, 0.35, 0.05)
    sees = may_see & would_win
    p = np.where(eager, 0.05, 0.01) + EFFECT * sees
    buys = ga.random(N) < p
    naive = buys[sees].mean() - buys[~sees].mean()
    assigned = buys[may_see].mean() - buys[~may_see].mean()
    # Assignment dilutes the effect. Divide by the share that sees the ad.
    assigned /= would_win[may_see].mean()
    ghost = buys[sees].mean() - buys[~may_see & would_win].mean()
    return naive, assigned, ghost

result = np.array([experiment() for _ in range(REPEAT)])
print(f"true effect on people who see the ad: {EFFECT}")
for name, r in zip(["seen against not seen", "all assigned, rescaled",
                    "ghost ads"], result.T):
    print(f"{name:23s}: mean {r.mean():.4f}, spread {r.std():.4f}")
ratio = (result[:, 1].std() / result[:, 2].std()) ** 2
print(f"people needed by the assigned comparison: {ratio:.1f} times as many")
```

| Comparison | Average result (truth 0.0040) | Scatter from test to test |
|---|---|---|
| people who saw the ad against all who did not | 0.0233 | 0.0018 |
| all assigned people, divided by the share who see the ad | 0.0041 | 0.0045 |
| ghost ads | 0.0039 | 0.0024 |

The first line is six times too high, and its scatter is the smallest of all. So it is wrong *and* looks precise. Eager people are online more, see the ad more often, and buy more anyway. The other two are right on average. The ghost ads need about 3.5 times fewer people for the same precision.

Can clever statistics replace the experiment? Gordon and colleagues compared common methods without experiments with the results of large randomized tests at Facebook. The methods often failed to recover the true effect (2019). So experiments remain the reference, and other models are checked against them.

### Aim at people who change their mind

A model for conversions looks for people who will buy. But a person may buy with or without the ad:

| Person | Buys with the ad | Buys without the ad | Difference |
|---|---|---|---|
| A, a loyal customer | 0.90 | 0.89 | 0.01 |
| B, a curious reader | 0.20 | 0.05 | 0.15 |

A bidder that optimizes conversions pays much more for A. The ad does fifteen times more with B. An **uplift model** predicts the difference

```math
\tau(x)=P(\text{purchase}\mid x,\text{ad})-P(\text{purchase}\mid x,\text{no ad})
```

for a person with the properties $x$. One can think of four groups: people who can be persuaded, people who buy anyway, people who never buy, and people whom the ad drives away. Only the first group is worth money. And if the bid is $20\cdot\tau(x)$ instead of 20 times the purchase probability, the shop stops paying for purchases that it would have had for free.

Why does not everybody do this? The data must come from an experiment, because we need people without the ad. The difference of two small numbers is much harder to learn than either of them. And the *level* must be right, not only the order. If a model ranks people correctly but says 0.15 where the truth is 0.03, the bids are five times too high. It must be calibrated on lift, for whole groups, since for a single person the lift can never be observed. Chapter 96 shows methods for learning such effects.

### When purchases can no longer be connected to ads

All this assumes that the platform learns which person bought. Often it does not. The purchase happens on another website or in another app, and laws, browsers and phones restrict the exchange of personal data. Then the platform receives only sums, perhaps “the campaign had 43 purchases yesterday”, and sometimes random noise is added to protect single people.

What does the noise do? Suppose a random number with a standard deviation of 14 is added to each count. If the true number is 10,000, nobody notices. If it is 4, the report is worthless. So reports with noise are useful for large campaigns and make small ones blind. The shop should ask for few, coarse numbers and not divide its 100 purchases by hour, city and device.

The rules in this area change quickly. In October 2025, Google announced that it would retire its Attribution Reporting interface for Chrome and Android, together with several other parts of its Privacy Sandbox, and that it continues to support work on a common standard. A design should therefore not depend on one particular interface. What remains in any case is the experiment with regions. If the ads run in ten cities and not in ten similar ones, one needs only the sales per city.

## Experiments in a market

### Two versions that eat from the same plate

A platform has a new click model. It gives half of the users the new model and half the old one, and compares the revenue. With other products this works. Here it can deceive.

Suppose the lamp shop has 100 euros, and the new model finds suitable people faster. By noon it has spent 70 euros in the new half, and only 30 are left for the old half. The report says: 70 against 30, a triumph. Then the new model is launched for everybody, and the shop spends 100 euros, as before. The gain was money taken from the other half. This is **interference**: what happens in one group changes the other.

A **budget-split experiment** repairs it. Each campaign is divided into two, with 50 euros for each half, and the two halves cannot take anything from each other. Now both spend 50, and the test correctly shows no gain in revenue. (It may show a gain in purchases per euro, and that is the real advantage of a better model.) Liu and colleagues proposed this design for marketplaces in 2020 and showed that it is unbiased if buyers have a defined budget. Its weakness: each half of a small budget is very small, and pacing behaves differently with small budgets.

Prices also connect the groups. If the new model changes how high the bids are, then the competitors in *both* groups see other prices. If this matters, whole markets must be compared. A **switchback** test gives the entire market the new rule for some hours, then the old one, in random order. A **geographic** experiment gives it to some regions. Both have few independent units and need long periods. Chapter 96 calculates how many, and models the bias of a simple test.

Whatever the design, all three parties must be measured: revenue for the platform, cost per purchase and delivery for the advertisers, hidden ads and return visits for the users.

### Replaying yesterday

Before a test with real money, one can replay logged auctions with a new rule. This is called **auction replay**. The bids, the predictions and the candidates of yesterday are stored. We change the minimum price from 0 to 0.90 and calculate for each auction who would have won and what would have been paid.

But the answer depends on what the replay includes. The program replays the same 50,000 auctions three times: without any budgets, with budgets for six of eight firms, and with budgets for all.

```python
import numpy as np

# Replay: what would a higher minimum price have earned yesterday?
# The answer depends on whether the replay knows the daily budgets.
rp = np.random.default_rng(8018)
AUCTIONS, FIRMS = 50_000, 8
bids = rp.lognormal(0, 0.6, (AUCTIONS, FIRMS))
bids *= rp.random((AUCTIONS, FIRMS)) < 0.5

def one_day(reserve, budgets):
    spent = np.zeros(FIRMS)
    revenue, sold = 0.0, 0
    for b in bids:
        b = np.where(spent < budgets, b, 0.0)
        winner = np.argmax(b)
        if b[winner] < max(reserve, 1e-9):
            continue
        price = max(np.partition(b, -2)[-2], reserve)
        spent[winner] += price
        revenue += price
        sold += 1
    return revenue, sold / AUCTIONS

cases = {
    "no budgets": np.full(FIRMS, np.inf),
    "six of eight firms have a budget": np.r_[np.full(6, 3000.0), np.inf, np.inf],
    "all eight firms have a budget": np.full(FIRMS, 3000.0),
}
for name, budgets in cases.items():
    print(name)
    base, _ = one_day(0.0, budgets)
    for reserve in (0.0, 0.9):
        revenue, fill = one_day(reserve, budgets)
        print(f"  minimum {reserve:.1f}: revenue {100 * (revenue / base - 1):+5.1f}%, "
              f"places sold {fill:.2f}")
```

| The replay assumes | Change of the revenue with a minimum of 0.90 | Places sold before and after |
|---|---|---|
| no budgets | +2.1% | 100% and 93% |
| six of eight firms have a budget | +27.5% | 85% and 67% |
| all eight firms have a budget | 0.0% | 70% and 36% |

Three completely different answers from the same auctions. If all firms are limited by their budgets, higher prices cannot bring more money. They only spend the same money on half as many impressions. If some firms run out of money during the day, competition in the evening is thin, and there a minimum price helps much more than on average. A replay without budgets sees none of this.

And even the best replay treats the bids as fixed. If the prices rise, advertisers will lower their bids, move their budgets elsewhere or leave. The replay contains no trace of this reaction. Shekhar and Howard make this point with logs of real-time bidding ([May 2026](https://arxiv.org/abs/2605.12840)): the best rule for minimum prices showed a gain of 47.7 percent in the replay, and the authors still recommend an online test and not a launch, because the reaction of the bidders and the interference are not in the data. So use replays to find mistakes and to discard bad ideas. Decide with an experiment.

## Serving, billing, and integrity

### Fifty milliseconds and very many ads

The page is waiting. Perhaps 50 milliseconds are allowed for everything from the request to the decision. A possible division is 5 for eligibility, 10 for retrieval and pre-ranking, 8 for reading features, 12 for the predictions, 2 for the auction and pacing, 5 for the network, and 8 in reserve.

Now the amount of work. With one million requests per second and 200 ads in the last stage, there are 200 million predictions per second. If one accelerator manages 2 million per second and we load it only to 60 percent, because traffic has peaks, we need $200/(2\cdot0.6)\approx167$ of them. Reducing the 200 ads to 100 by a better pre-ranker halves this number. In this way the quality of an early, cheap stage is paid back in machines.

The data must be moved too. Suppose each ad needs 500 bytes of features. For 200 ads and a million requests this is 100 GB per second. The history of the person has perhaps 5,000 bytes. If it were sent once per ad, it would be $200\cdot5{,}000$ bytes per request, a terabyte per second in total. Sent once per request, it is 5 GB. So the features of the person are read once and used for all candidates, and all candidates of a request are calculated as one batch. The vectors of the ads are calculated in advance. What cannot be prepared is everything that changes by the second: the remaining budget, the pacing factor, the number of times this person has seen the ad.

What happens when something fails? For each part a **degraded path** is prepared. If the large model does not answer in time, a small one does, or the average click rate of the ad is used, moved a little towards the average of its category. Such simple predictions are less sharp but must also be calibrated, since they are used for the same prices. If the calibration layer is broken, the previous version is loaded. If the state of the budgets is missing, campaigns near their limit are stopped. And if prices cannot be calculated reliably, the system shows no ad at all: the page works, only the ads are missing. (Some call this *failing open*, seen from the page.) This costs revenue for some minutes. Wrong prices cost trust, and must be paid back afterwards.

### Every cent must be explained

The training of a model forgives a few wrong rows. A bill does not. An impression that was sent is not yet an impression that counts. A widely used industry standard asks that at least half of the ad's pixels are visible for one second, or for two seconds in a video. This is called **viewability**. The same event can arrive twice, so each has an identifier, and the second one is ignored. Clicks by programs, by competitors or by a thumb that has slipped are **invalid traffic**. They are removed before the bill and before the training. If they stay in the training data, something unpleasant happens: the ad with many false clicks gets a high predicted click rate and wins more auctions. Some fraud is discovered days later, and then money is returned. Chapter 81 treats the detection of fraud.

Advertisers may ask weeks later why a click cost 67 cents. Authorities may ask too. So each auction, or a random sample of the lost ones, is stored with everything that was used: the bids, the predictions, the version of the models, the pacing factors, the minimum price, the ranking, and the price. From this record, the decision can be calculated again. This is **auditing**, and it is possible only because the prices come from a separate program with fixed rules.

Finally, some ads must not be shown at all: forbidden products, false promises, or loans aimed at people in distress. For sensitive subjects such as health, housing or credit, the law may also forbid choosing the audience by age, sex or origin. This **policy compliance** is checked before an ad goes live, by classifiers and by people for the difficult cases, and again when the advertiser changes the text.

## Marketplace dynamics

The participants of a market react. Advertisers look at their results and change bids, budgets and pictures. Whoever has bad results leaves. So an error of the model does not stay an error of the model.

Follow one example. A click model underestimates new advertisers by 30 percent, because it has never seen them. They lose auctions that they should win and pay too much per click when they win. After two weeks many give up. Now the training data contain even fewer new advertisers, the model gets worse for them, and the large ones stay among themselves. The **bias of a model has become the structure of the market**. In the revenue of the first month nothing of this can be seen.

What would be *fair* among advertisers? Not the same number of impressions for everybody. An ad that nobody wants to see has no right to be shown. Fair means that the predictions are right for each group, that the same rules hold for all, and that a new or small advertiser gets a chance to show what its ad is worth. The first point can be measured with the calibration per group, and the last is what the exploration budget pays for.

It is also worth watching how much of the revenue comes from the largest advertisers, and how often the same one wins. If one company wins nearly everything, the others lose interest, and with fewer bidders the prices fall. A rule for more diversity costs revenue today and may protect the competition of tomorrow. Like every such rule, it needs a reason that is written down.

Some participants play against the system. Bidders in first-price auctions shade their bids, which is legitimate. Others use pictures that attract clicks and deceive. And bidders can cooperate. If one agency bids for several advertisers, it has no reason to let its clients drive up each other's prices. Decarolis and colleagues (2020) analyse how this reduces the revenue and the efficiency of both GSP and VCG, and find that VCG still does better in both respects.

## Research state, 2023–2026

The basic ideas of this chapter, namely expected value, truthful prices, multipliers for limits, and randomized holdouts, are old and stable. Around them, much is moving. The following is what the abstracts or the official pages say. Gains reported by companies about their own systems are not independent measurements.

**Machines that bid.** Autobidding was first a controller with a few rules. A survey of 2024 by Aggarwal and colleagues summarizes the theory. Newer work treats a day of bidding as a sequence and lets a generative model write it. DiffBid (2024) uses a diffusion model for whole trajectories of bids and reports 2.81 percent more sales value in a test at Alibaba. OneBid (September 2026) replaces many separate bidders at Kuaishou by one model for several goals and reports 2.2 percent more advertiser value. LLM4Bid (December 2026) gives a general language model the theory, the recent results and a range of sensible values, and lets it choose the bids. The authors report the best results on the public benchmark AuctionNet and 14.92 percent more sales value in a test of 14 days at Taobao. They also find that the *theory* in the instructions was the most important part. For comparison there are now public environments: AuctionNet, with 48 different bidding agents and more than 500 million auction records, and PlatformBid (2026), which also looks at the revenue of the platform.

**Large models for retrieval and ranking.** Meta describes a large model called GEM that is not used directly for each ad. It serves as a teacher from which the production models learn. The company reports 5 percent more ad conversions on Instagram and 3 percent more in the Facebook feed for the second quarter of 2025. Its retrieval system Andromeda reduces tens of millions of ads to a few thousand. Generative retrieval, in which a model writes the identifier of a suitable ad instead of searching a list, has a problem of its own in advertising: the model may write an ad that this person is not allowed to see. GRACE (August 2026) builds the targeting rules into the writing process, and the share of generated ads that satisfy them rises from 23.55 to 40.42 percent. More than half still fail, so the check for eligibility remains necessary.

**One model for everything?** EGA-V2 (2025) proposes a single generative model for the interests, the creative, the allocation and the payments, evaluated offline. OmniPreRank (November 2026) goes the opposite way. The stages keep their separate decisions but share their computation. The authors give the reason that we saw at the beginning: bidding, filters and business rules make it expensive to replace the whole cascade.

**Ads in answers of language models.** What is sold if there is no list of places, but a text? One proposal holds an auction for each section of the answer, in which an ad is drawn with a probability that depends on its bid and its relevance (Hajiaghayi and colleagues, 2024). Another one lets the bids influence the text word by word and derives which rules of combination allow a second-price payment (Duetting and colleagues, 2023). In practice, companies have begun more simply. OpenAI started testing ads in ChatGPT in the USA on 9 February 2026. They are marked and separated from the answer, and according to the company they do not influence it. In its technical description of October 2026, a language model turns the conversation into search queries and proposes candidates, but it does *not* choose the winner and does not set the price. This is done by an auction with pacing, ranking and pricing. It is the same separation of prediction and policy as in Figure 80.1.

**Evaluation with late labels.** TWICE (July 2026) separates the final purchase rate from the distribution of the delay and learns the two from different clocks. The study by Dong was mentioned above. Both show that the delay is not solved by one formula from 2014.

Open questions remain. How should a market work in which nearly all bids come from learning machines, perhaps of the same company that runs the auction? How can lift be measured with little personal data? And is an ad inside a conversation good for the person in the long run? No short experiment can answer the last one.

## Worked design: a large-scale ads ranking system with pacing

*“Design the ranking of sponsored products for a large online shop.”* This is how such an interview begins. Before any box is drawn, say in a few sentences what you are going to separate. A good opening could sound like this: “I would separate the prediction of behaviour from the rules of the auction. For each permitted ad I estimate calibrated probabilities of a click and of a purchase. Since advertisers bid per click, per purchase or for value, I convert everything into the expected value of an impression. Then an auction engine applies bids, pacing, quality, minimum prices and frequency limits. Before I go into the models, may I ask what we optimize, and what must not get worse?”

**The goal.** We agree on the revenue over the long term. Advertisers must keep their cost per purchase near their target and get their budgets delivered. Users must not hide more ads or come back less often. There are campaigns of all kinds: per impression, per click, per purchase, and for value.

**The size.** We assume one million requests per second at the peak, ten million active campaigns, and 50 milliseconds. Each request finds a few thousand permitted ads. The pre-ranker keeps 200, and the main model evaluates these. We have calculated above that this means 200 million predictions per second and about 170 accelerators under our assumptions.

**The predictions.** One model has outputs for the click, the purchase, the amount and the negative reaction. The purchase is trained over all impressions, together with the click. The inputs are the person's last actions as a sequence, vectors for the ad and the advertiser, the words of the search, the place and the time. It is trained continuously. Late purchases enter with a method that corrects for the missing ones. Behind it stands a calibration layer per segment that is fitted every hour. The ratio of predicted to observed events is watched for each segment, on *shown* impressions, and with labels that are old enough.

**Auction and pacing.** The score is the eCPM plus the quality minus the user cost. The price is the smallest bid that would have won, with minimum prices per segment. If the market uses first prices, the platform's bidder must also shade. Campaigns with a target cost or a budget get one multiplier each. It is corrected every minute from the committed spending. The budgets are handed to the servers in portions that shrink towards the end. The limits per person are checked with reservations.

**The page.** An ad is inserted only if its total value is higher than the value of the product that it pushes away. In an online shop this deserves a second thought: the normal result may also be sold, and the shop earns from this sale. The number of ads is fixed per group of users, with distance between ads and at most one per advertiser.

**Learning and measuring.** A small budget pays for showing new ads, and the probabilities are stored. Attribution rules create bills and labels. Holdouts measure what the ads really cause. New models are tested with divided budgets, new auction rules in a switchback test.

**When something breaks.** The old calibration is loaded, the small model takes over, or no ad is shown. False clicks are removed before billing and training. Every decision can be recalculated from its record.

What would I build first? One model for clicks with a calibration layer, a second-price auction, a simple controller, and exact logging. With this one can already earn money and, more importantly, measure whether the next step is worth it.

## Diagnoses

### Decompose first

*“The revenue has fallen by 15 percent since yesterday. What do you do?”* The worst answer begins with the model. The revenue is a product, and a product can be taken apart:

```math
\text{revenue}=\text{places offered}\times\text{fill rate}\times\text{click rate}\times\text{price per click}.
```

Suppose the numbers are:

| | Places offered | Fill rate | Click rate | Price per click | Revenue |
|---|---|---|---|---|---|
| yesterday | 1,000,000 | 90% | 2.00% | 0.500 | 9,000 |
| today | 1,000,000 | 90% | 2.40% | 0.354 | 7,646 |

Traffic and fill rate have not changed. The clicks have *increased*, and the price per click has fallen by 29 percent. Now we have a precise question: why are cheaper ads shown? Perhaps a new model prefers ads that attract many clicks at low bids. Perhaps advertisers with high bids have run out of budget, or their predictions have fallen. Look at the types of campaigns, then at the versions that were released yesterday. If the fill rate had fallen instead, we would look at retrieval, at the policy filters and at the budget service.

For a single campaign, the same is done along its own funnel: auctions in which it could take part, auctions won, clicks, money spent. Find the first number in the chain that has changed.

### Some typical cases

**The click rate rises, the revenue falls.** This was the example above. The new model likes cheap clicks, or its calibration has shifted so that advertisers with high bids lose. Compare by campaign type and check the calibration per segment.

**Clicks rise, purchases fall.** The model has found pictures that attract attention and do not sell. Look at the purchase rate of the clicked traffic, and rank by expected purchases or value instead of clicks.

**The revenue rises, the users become less active.** There are more ads, or worse ones, in places that belonged to other content. The money is borrowed from the future. Check the ad load, hidden ads and return visits.

**The revenue rises, the advertisers earn less.** The platform takes a larger part of the value, or the additional impressions are poor. In the short term this looks like success. Watch whether advertisers reduce their budgets or leave, and include their return as a limit in the decision.

**The cost per purchase rises while the number of purchases stays the same.** The purchase predictions are too high for this group, so its bids win expensive auctions. Or the attribution rule has changed. Compare predicted and observed purchases with labels that are old enough.

**The budgets are gone by early afternoon.** The plan expects less traffic in the morning than there is, for example because of a sale, or the controller reacts too weakly. Compare the spending with the traffic and not with the clock.

**New campaigns do not deliver.** The first estimates are too low and there is too little exploration. Compare the estimates for new ads with their click rates after the first thousand impressions.

**Budgets are not used up in general.** The causes lie along the funnel: retrieval does not find the ads, a filter has become stricter, traffic has fallen, the predicted click rates are lower, the competitors bid more, or the pacing is too careful.

**The test was positive, but after the launch the gain disappeared.** The new version had taken budget from the old one during the test. Repeat the test with divided budgets.

## The equations and the distinctions to remember

If you have only a few minutes before an interview, these lines contain most of what is needed to reason about an ad system.

| Name | Equation | In words |
|---|---|---|
| click rate | $\mathrm{pCTR}=P(\mathrm{click}\mid\mathrm{impression})$ | denominator: impressions |
| conversion rate | $\mathrm{pCVR}=P(\mathrm{conversion}\mid\mathrm{click})$ | denominator: clicks |
| conversion per impression | $P(\mathrm{conv}\mid\mathrm{imp})=\mathrm{pCTR}\cdot\mathrm{pCVR}$ | only conversions that follow a click |
| value of a click campaign | $b_{\mathrm{CPC}}\cdot\mathrm{pCTR}$ | expected payment for one impression |
| value of a purchase campaign | $b_{\mathrm{CPA}}\cdot P(\mathrm{conv}\mid\mathrm{imp})$ | the same unit as the line above |
| price of the winner | $b_2q_2/q_1$ | the smallest bid that would have won |
| calibration | $P(Y=1\mid\hat p=p)\approx p$ | predictions are used as amounts of money |
| budget | $\max\sum_tv_tx_t$ with $\sum_tc_tx_t\le B$ | leads to one factor for all bids |
| lift | $P(\mathrm{conv}\mid\mathrm{ad})-P(\mathrm{conv}\mid\mathrm{no\ ad})$ | needs a random holdout |

The same knowledge can be said as a list of things that must not be confused. A click is not a sale. A sale after an ad is not a sale because of the ad. Being permitted to take part is not being the best. A prediction is not a decision. A good order is not a good probability. A young click without a purchase is not a click that will never lead to one. The clicks in the log are not a fair sample, because an auction chose what was shown. And the revenue of the platform is only one of three goals.

One sentence holds all this together: an ads system is a prediction system embedded in an economic mechanism. The predictions change the market, the market changes the data, and the data change the predictions. This is what makes it different from ordinary ranking.

## Implementation laboratory

### What an error in the prediction shifts

This program first compares two groups of ads with equal bids and click rates. For the second group, the predictions are 30 percent too high. Then it searches the best minimum price for one bidder by trying.

```python
# 3. Miscalibration shifts auctions: segment B's pCTR is overestimated by 30%.
n = 200_000
seg = rng.random((n, 2)) < 0.5                                # which of two candidates is from segment B
ctr = rng.beta(2, 50, (n, 2)); bid = rng.lognormal(0, 0.5, (n, 2))
pred = ctr * np.where(seg, 1.3, 1.0)
for name, p in [("calibrated", ctr), ("B overestimated", pred)]:
    winner = np.argmax(bid * p, axis=1)
    win_b = seg[np.arange(n), winner].mean()
    true_value = (bid * ctr)[np.arange(n), winner].mean()
    print(f"{name:16s}: share of auctions won by segment B {win_b:.3f}, expected value per auction {true_value:.4f}")

# 4. Myerson reserve for one bidder with values uniform on [0, 1]: revenue r(1 - r), max at 0.5.
r = np.linspace(0, 1, 101)
v = rng.random(200_000)
revenue = [np.mean(np.where(v >= x, x, 0.0)) for x in r]
print(f"best reserve {r[int(np.argmax(revenue))]:.2f}, revenue {max(revenue):.3f} (theory 0.50, 0.25)")
```

| | Auctions won by the second group | True value per auction |
|---|---|---|
| calibrated | 50.1% | 0.0632 |
| second group 30% too high | 54.1% | 0.0630 |

The total loss is tiny, 0.3 percent. But four percent of all auctions have changed hands, and with them the money, only because of an error. A dashboard with the total value would show nothing. For the minimum price, the program finds 0.50 with the revenue 0.251, as calculated.

### A whole advertising day

The last program puts the parts together: twelve advertisers, a day with peaks at noon and in the evening, an auction by eCPM with second prices, a pacing controller, clicks that are billed some minutes later, and budgets. Advertiser 0 is our lamp shop with one euro per click and 100 euros for the day. Each variant is averaged over ten simulated days.

```python
import numpy as np

# A whole advertising day: prediction, auction, pacing, billing, purchases.
MINUTES, FIRMS, LAMP = 1440, 12, 0

class Market:
    def __init__(self, seed, pacing=True, lamp_error=1.0, reserve=0.0):
        g = self.g = np.random.default_rng(seed)
        self.pacing, self.reserve = pacing, reserve
        # Euros per click, and daily budgets. Firm 0 is the lamp shop.
        self.bid = np.r_[1.0, g.uniform(0.4, 1.6, FIRMS - 1)]
        self.budget = np.r_[100.0, g.uniform(60, 500, FIRMS - 1)]
        self.error = np.r_[lamp_error, np.ones(FIRMS - 1)]
        t = np.arange(MINUTES)
        # Few people at night, many in the evening.
        self.traffic = 40 + 120 * np.exp(-((t - 1230) / 150.0) ** 2)
        self.traffic += 60 * np.exp(-((t - 780) / 200.0) ** 2)
        self.plan = np.cumsum(self.traffic) / self.traffic.sum()

    def auction(self, n, m, open_):
        """n auctions at once. Returns winner, price per click, true and
        predicted click rate of the winner."""
        true = 0.02 * np.exp(self.g.normal(0, 0.5, (n, FIRMS)))
        guess = true * self.error
        # A third of the firms, at random, fit to each request.
        fits = (self.g.random((n, FIRMS)) < 0.33) & open_
        score = self.bid * m * guess * fits
        rows = np.arange(n)
        winner = score.argmax(axis=1)
        top = score[rows, winner]
        second = np.partition(score, -2, axis=1)[:, -2]
        price = np.maximum(second, self.reserve) / guess[rows, winner]
        sold = (top > 0) & (top >= self.reserve)
        return (winner[sold], price[sold], true[rows, winner][sold],
                guess[rows, winner][sold])

    def run(self):
        g = self.g
        m, billed = np.ones(FIRMS), np.zeros(FIRMS)
        promised, total_error = np.zeros(FIRMS), np.zeros(FIRMS)
        clicks = np.zeros(FIRMS)
        # Clicks arrive later. bills[minute, firm]: euros that fall due then.
        bills = np.zeros((MINUTES + 600, FIRMS))
        end = np.full(FIRMS, MINUTES)
        for t in range(MINUTES):
            billed += bills[t]
            stop_at = promised if self.pacing else billed
            open_ = stop_at < self.budget
            end[(~open_) & (end == MINUTES)] = t
            who, price, true, guess = self.auction(
                g.poisson(self.traffic[t]), m, open_)
            np.add.at(promised, who, guess * price)
            click = g.random(len(who)) < true
            np.add.at(clicks, who[click], 1)
            wait = np.minimum(g.exponential(8, click.sum()).astype(int) + 1, 599)
            np.add.at(bills, (t + wait, who[click]), price[click])
            if self.pacing:
                error = self.plan[t] - promised / self.budget
                total_error += error
                step = 0.5 * error + 0.002 * total_error
                m = np.clip(m * np.exp(step), 0.02, 1.0)
        cost = bills.sum(axis=0)
        return dict(cost=cost, clicks=clicks, end=end, budget=self.budget)

def report(name, **options):
    days = [Market(seed, **options).run() for seed in range(10)]
    lamp = {k: np.mean([d[k][LAMP] for d in days])
            for k in ("clicks", "cost", "end")}
    # What a firm owes beyond its budget is not charged.
    paid = np.mean([np.minimum(d["cost"], d["budget"]).sum() for d in days])
    owed = np.mean([d["cost"].sum() for d in days])
    print(f"{name:18s} {lamp['clicks']:6.0f} {lamp['cost']:7.1f}"
          f" {lamp['cost'] / lamp['clicks']:8.3f} {lamp['end'] / 60:6.1f}"
          f" {paid:8.0f} {owed - paid:8.0f}")

print("                   ------- lamp shop --------   --- platform ---")
print("                   clicks    cost  €/click    end     paid  uncharged")
report("no pacing", pacing=False)
report("pacing")
report("lamps rated x 1.5", lamp_error=1.5)
report("minimum price", reserve=0.012)
```

| Variant | Clicks for the lamp shop | Its cost | Price per click | Its money lasts until | Revenue of the platform | Given away |
|---|---|---|---|---|---|---|
| without pacing | 163 | 101.7 | 0.624 | 16.2 h | 2,004 | 16 |
| with pacing | 207 | 101.1 | 0.489 | 23.7 h | 2,075 | 25 |
| with pacing, its click rate predicted 1.5 times too high | 143 | 63.0 | 0.441 | 23.1 h | 2,011 | 23 |
| with pacing and a minimum price | 186 | 98.4 | 0.528 | 23.7 h | 2,091 | 25 |

Compare the first two rows. For the same money the shop gets 27 percent more clicks, because it buys the cheaper ones and because it is still there in the evening. The platform earns more too, since more bidders are present all day.

The third row contains a surprise. One might expect that an overestimated ad gets *more* than it deserves. It does win auctions more easily, and at a lower price per click. But the controller also believes the prediction. It counts 1.5 times as many clicks as really happen, thinks that the budget is used up, and slows down. The shop spends only 63 of its 100 euros and gets fewer clicks than before. One wrong number has become three errors: a wrong ranking, a wrong price and a wrong pace. This is why the text above recommended to replace expected spending by the bills after some time.

The minimum price in the last row takes a little from the shop and gives a little to the platform. A simulation like this contains no reaction of the advertisers, so it cannot tell us whether the platform would still be better off after a month.

Try some changes. Replace the plan that follows the traffic by a straight line. Let the controller use the bills instead of the committed spending, and set the mean delay to 60 minutes. Give another advertiser the wrong prediction, and see what happens to the lamp shop.

## Interview questions with model answers

**“Why rank ads by bid times predicted click rate and not by bid?”** The bid is paid only if somebody clicks. So the expected income from an impression is the bid times the probability of a click. An ad that offers 3 euros per click and is clicked by 4 in 1,000 people is worth 12 euros per thousand impressions. One that offers 80 cents and is clicked by 30 is worth 24. Ranking by the bid would also reward annoying ads. In practice I add a term for quality and subtract one for negative reactions.

**“Why is calibration more important than AUC for ads?”** The AUC looks only at the order. If all predictions double, it does not change. But the predictions are multiplied by bids, and the result decides who wins and what is paid. If one advertiser is overestimated by 30 percent, it wins auctions at the cost of others and pays too little per click. So I watch the ratio of predicted to observed clicks, in total and by advertiser, place, device and age of the campaign.

**“How does budget pacing work?”** There is a plan for the spending that follows the expected traffic. A controller compares the real spending with it and corrects one factor for all bids of the campaign. If the campaign is too fast, the factor falls, and the campaign loses first those auctions that give the least value per euro. Behind this stands an optimization problem: the factor is one divided by the shadow price of the budget. I would pace on the expected cost of the impressions that were already shown, since bills arrive late.

**“Why can't you A/B test ad models with user-level randomization alone?”** The two groups share the budgets of the advertisers. A model that spends faster takes money from the other group and looks better than it is. When it is launched for everybody, the gain disappears. I would divide each budget between the groups. If prices also change, I would compare regions or time blocks.

**“What is the difference between attribution and incrementality?”** Attribution is a rule for distributing the credit for purchases that happened. Incrementality is the number of purchases that would not have happened without the ad. The first is needed for bills and labels. The second needs a comparison with people who did not see the ad, best by a random holdout. A campaign for loyal customers can have excellent attribution and no lift.

**“How do you handle a brand-new advertiser?”** I start with an estimate from similar advertisers, the category, and the text and picture of the ad, and I let its own data take over gradually. Since a low first estimate would never be corrected, the ad gets a small amount of deliberate exploration in suitable places. I store the probabilities of these choices. In the beginning I also spend its budget slowly, because its real cost is uncertain.

**“Why is it best to bid the truth in a second-price auction?”** Because my bid decides whether I win but not what I pay. If I bid more than my value, the only additional auctions that I win are those in which the price is above my value. If I bid less, the only auctions that I lose additionally are those in which I would have made a gain. This holds for one item and a bidder that wants value minus price. It does not hold for the generalized second price with several places, and not without changes for bidders with budgets.

**“Explain programmatic advertising: who takes part, and what happens between opening a page and seeing the ad?”** *(Reported: Twitch, PracHub, 2025, in our wording.)* The page belongs to a publisher. Its supply-side platform offers the empty place to an exchange, with a description of the page and, where permitted, of the person. The exchange asks several demand-side platforms, which bid for advertisers. Each of them checks targeting, budget and frequency, predicts a click or a purchase, calculates a value and sends a bid within a fraction of a second. The exchange chooses the winner. Today it usually charges the winner's own bid, so the bidders shade. The ad is loaded and counted when it is visible. Each company on the way keeps a part. The price depends on the competition, on the minimum price, on what is known about the person, and on these fees.

**“Which numbers would you look at every morning?”** One group for each party. For the platform: revenue, fill rate and price per click. For advertisers: cost per purchase relative to the target, and the share of budgets delivered. For users: ads per visit, hidden ads and return visits. For the model: predicted to observed clicks and purchases per segment, and normalized entropy. And the number of invalid clicks removed. If the revenue has moved, I decompose it before I look for causes.

## Hard interview questions with worked answers

**Q1 (which probability?). “A team multiplies the predicted click rate by the output of a conversion model to get the value of ads that pay per purchase. After a new version of the conversion model, the costs of these advertisers jump. What might be wrong?”** My first suspicion is the meaning of the output. The multiplication is right only if the model predicts purchases *per click*. In our example the two possible numbers are 0.05 per click and 0.001 per impression. If the *new* model is per impression, the click rate is counted twice, and the values become 50 times too small. Then the ads would disappear, and the costs would not jump. So look at the opposite case. The *old* model was per impression, all values were too small, and over the months somebody compensated for this, by a correction factor in the auction or by higher bids. The new model is per click and right, and together with the old compensation the values are far too high. That fits the jump. A second candidate is selection: a model trained only on clicked impressions is too high for the average impression, three times in our small table. A third is a calibration layer that still belongs to the old model. I would check how each model was trained and on which rows, and compare the predicted purchases per impression with the observed ones, on labels old enough to be complete. To prevent it, the name of the field must contain the meaning, for example `p_conv_given_click`, and the auction engine should refuse a model without this information.

**Q2 (the money is gone at 11). “The budget of a large retailer is used up at 11 o'clock every day during a sales week. What is happening, and how do you fix it?”** The plan probably assumes a normal day. In the sales week more people come in the morning, prices are higher, and the click rate is higher too, so the same factor spends much faster. First I check this: spending per hour, compared with traffic, win rate, price and click rate. Then I look at the controller. If its factor had already fallen to the lower limit at 9 o'clock, the limit is the problem. If it was still falling at 11, it reacts too slowly. Third, I look at the portions of the budget at the servers, which can release much money at once. The repair is a plan based on the forecast for the event, stronger reactions to large deviations, and smaller portions near the end. I test this with a replay of the logged days. And I tell the advertiser that the budget is small for this week, because no pacing can buy all good traffic with too little money.

**Q3 (second or first price?). “The management asks whether a change from second-price to first-price auctions will increase the revenue.”** Theory gives a clear answer for a simple world. If bidders are alike, independent, without budgets and rational, both formats bring the same expected revenue, because bidders reduce their bids just enough. For two bidders with values between 0 and 1 it is one third in both cases. In reality, the first weeks depend on who reduces the bids. Those who continue to bid their value pay too much, the revenue rises, and their return falls. Later they shade, or they leave. So I would not promise a lasting gain. I would test it with regions or time blocks, long enough for bidders to react, and measure the return and the retention of the advertisers in addition to the revenue. If we change, we should offer a tool for shading or do it for the advertisers. There may be other good reasons for the change, such as a price that everybody can understand.

**Q4 (a wonderful return without effect). “A campaign that optimizes conversions shows a return on ad spend of 8. A holdout test finds almost no lift. Explain.”** Both numbers can be right. The bidder looks for people with a high probability of buying. The easiest ones are those who are already on their way: loyal customers, or people who type the name of the shop. The attribution rule gives the ad the credit for their purchases. The holdout shows that these people buy without the ad too. Before I say this to the advertiser, I look at the uncertainty of the test. “Almost no lift” may mean $0\pm0.1$ or $0\pm5$ percentage points. If it is precise, I exclude recent buyers and searches for the brand, bid on the predicted *difference* instead of the predicted purchase, and report the incremental return from a permanent small holdout.

**Q5 (the winner's curse). “Our click model is calibrated on random impressions. But on shown ads the observed click rate is 20 percent below the prediction, and 40 percent below for ads younger than a week. Is the model broken?”** Not necessarily. The auction selects ads with high predictions, and among them the ones with lucky errors are over-represented. So even errors that are zero on average become positive among the winners. The effect must grow with the uncertainty of the prediction and with the number of competitors. The larger gap for new ads fits this. I would test it: group the shown ads by the number of candidates and by the amount of data behind the prediction. If the gap follows both, it is selection. The cure is to pull uncertain predictions towards an average, more strongly for young ads. Scaling everything by 0.8 would be wrong, since it punishes the old ads that were right. Since careful predictions rarely let new ads win, I combine this with a separate budget for exploration.

**Q6 (too much spent on busy days). “Advertisers who pay per click exceed their daily budget by 1 percent on normal days and by 15 percent on sale days. Why, and what do you change?”** Clicks come later than impressions. When the bills reach the budget and we stop, the clicks of the last minutes are still on their way. Their amount is about the speed of spending times the mean delay. On sale days both grow: we spend faster, and people look around longer before they click. If the speed is five times higher and the delay three times longer, the overspend is 15 times larger. So I would count the expected cost at the moment of the impression and stop on this number. The rest is then only the chance in the number of clicks. For older impressions, I replace the expectation by the bills, so that a wrong prediction cannot distort the pacing for long. And the contract should say who pays for the remainder.

**Q7 (two auctions by hand). “A search page has two places with the factors 0.10 and 0.06. A bids 3 with quality 2.0, B bids 4 with quality 1.5, C bids 5 with quality 1.0. The minimum price is 1. The chance of a click is the factor of the place times the quality. If scores are equal, the higher quality wins. Calculate allocation, prices and revenue for GSP and VCG. Can B gain by bidding less? What changes with pacing?”** *(Reported: Roblox, PracHub, 2025, in our wording.)* The scores are 6, 6 and 5, so A gets the first place, B the second.

Under GSP, A pays $6/2=3$ per click, and B pays $5/1.5=3.33$. Both are above the minimum. The click probabilities are $0.10\cdot2=0.20$ and $0.06\cdot1.5=0.09$. The revenue is $0.20\cdot3+0.09\cdot3.33=0.90$ per page. The welfare, with the bids as values, is $0.20\cdot3+0.09\cdot4=0.96$.

Under VCG, look at the others. Without A, B would be first and C second: $0.10\cdot6+0.06\cdot5=0.90$. With A, B has $0.06\cdot6=0.36$. So A pays 0.54 per page, or $0.54/0.20=2.70$ per click. Without B, A is first and C second, $0.60+0.30$, and with B, A has 0.60. So B pays 0.30, or 3.33 per click. The revenue is 0.84. As expected, only the upper place becomes cheaper.

If B lowers its bid but keeps the second place, its price does not change, because the price is made by C. Below 3.33 it loses the place. So there is no gain. With pacing the scores become $m\cdot b\cdot q$, and a campaign that brakes falls back in the order. Then even VCG is truthful only within one auction. An advertiser with a budget cares about the whole day. But against truthful prices, one common factor on true values is the best policy, and the platform can calculate this factor for the advertiser. This is the advantage of VCG here.

**Q8 (a pacing system). “Design the pacing for a streaming service with ads: one million requests per second, hundreds of thousands of campaigns, budgets on several levels. What if one campaign has most of the traffic? If a live event breaks the forecast? If an advertiser halves the budget in the middle of the day?”** *(Reported: Netflix, PracHub, 2026, in our wording.)* I divide the system into a fast and a slow part. The fast part runs in every ad server. It holds the current factor of each campaign and a portion of its budget in memory and decides without asking anybody. The slow part collects events, removes duplicates, calculates expected and billed spending, compares them with the plan and sends out new factors, every few seconds to one minute. The durable ledger is separate from both.

Nested budgets (day, campaign, group) mean that a portion is given only if every level has enough, and that all levels are reduced in one step. For a campaign with very much traffic, a single counter would be asked too often. So the budget is divided over several partial counters, and money is moved between them from time to time. Larger portions also reduce the number of questions.

If a live event brings ten times the traffic, the factor is wrong until the next correction. During this time the portions protect us: a server cannot spend more than it holds, and the coordinator also limits how much it gives out *per minute*. The controller then sees the error and lowers the factor.

When the budget is halved, the ledger is changed first. No more portions are given if the new limit is reached. The portions at the servers are the remaining risk. They carry a short expiry time, for example 30 seconds, so the largest possible excess is what was outstanding at the moment of the change. I would state this number to the interviewer: with portions of one second of spending it is negligible.

At last I would test the failures: coordinator down, message twice, events two hours late.

**Q9 (limits per person). “Design a system that enforces: at most 2 impressions per hour, 6 per day, 10 per week, per person and campaign. There are two million decisions per second, and the answer must come within one or two milliseconds.”** *(Reported: Netflix, PracHub, 2026, in our wording.)* First I ask whether the limit is a wish or a law. For most campaigns, one impression too many per thousand is harmless. This permits a much simpler system.

The data live in memory, divided by person, so all campaigns of a person lie on the same machine and one request is enough for all candidates. Exact times for each impression would be costly. For the hour I keep counts per five minutes, for the day per hour, for the week per day. A window that moves in steps can be wrong by one step. I count the oldest step completely, so the error is on the side of showing too little.

Two calls exist: “may I, and if so reserve” and “was shown”. A reservation has the number of the request, so a repetition changes nothing, and it expires after some seconds. An impression that comes late is entered in the step in which it happened. An impression that is reported twice is recognized by its number. All data expire after a week by themselves.

For a person who appears in two regions at once, I let each region count its own impressions and add the counts when they are exchanged. “The last writer wins” would be wrong, because it deletes the other region's impressions. The possible excess is what happens between two exchanges. If one limit is required by law, this limit alone goes through one strict place, and its campaigns pay the additional milliseconds. If a machine loses its data, I rebuild them from the event log, and until then I treat the person as having seen the average number.

**Q10 (will the gain last?). “A new ranking for feed ads showed more revenue per user in a two-day test. Estimate the effect over four to eight weeks and say whether to launch. A user test says +2.4 percent, and a test with regions says about 0. Whom do you trust?”** *(Reported: Meta, PracHub, 2026, in our wording.)* The question for a launch is: how much revenue do we have if *everybody* gets the new ranking, compared with nobody? The user test does not answer it, because both groups share the budgets. Two days are also too short. Budgets are often set per week or month. A faster ranking can simply spend them earlier.

The region test is closer to the question, since users, prices and local budgets move together. But it has few units, so I first look at its interval. “About 0” with $\pm4$ percent agrees with 2.4 percent and with nothing. If it is $0\pm0.5$ percent, I believe it, and the gain in the user test was shifted money. A budget-split test can decide between the two with more precision. I would look at a direct sign: do the campaigns with a binding budget cause the gain? If the gain appears only among them, it will not last.

For the size: with 200 million daily users, 28 days, and a lasting gain of 0.2 cents per user and day with an interval of 0.1 to 0.3, we get $200\cdot10^6\cdot28\cdot0.002=11.2$ million euros, between 5.6 and 16.8. I would write next to it what could reduce it: lower bids after some weeks, fewer visits, and advertisers with worse returns. My rule: launch if the lower end is positive in the unbiased design and no guardrail is violated. Extend step by step if the revenue is clearly better but the return of the advertisers is uncertain. Otherwise do not launch. In each case I keep a small group with the old ranking for some months.

**Q11 (a box of coins). “Two bidders make sealed offers for a box that pays one dollar for each head in 200 fair coin flips. The higher bid wins and pays its bid. What do you bid? And if your opponent has secretly seen 10 of the coins?”** *(Reported: Jane Street, PracHub, 2025, in our wording.)* The box is worth 100 on average. If neither of us knows more, each would outbid any offer below 100, so we both bid 100 and expect nothing.

Now the opponent has seen 10 coins with $h$ heads. For the opponent the box is worth $x=95+h$. If I bid 99.50, I win mainly when the opponent has bid less, and that is when $h$ was small. Winning is bad news. This is the winner's curse again, and this time it comes from the *knowledge* of the opponent. If I always bid the same number, the opponent simply overbids it by a little when $x$ is higher and lets me win when $x$ is lower. So a fixed bid loses money or never wins usefully. I must choose my bid at random.

What is an equilibrium? Let us treat $x$ as a continuous number with the distribution function $F$. Let the opponent with the value $x$ bid $\beta(x)$, the average of all values up to $x$, and let me draw a random $y$ from the same distribution and bid $\beta(y)$. If I bid $\beta(y)$, I win when $x< y$, and then the box is worth exactly $\beta(y)$ on average. So I expect zero, whatever $y$ is. The opponent with value $x$ who bids $\beta(y)$ wins with probability $F(y)$ and expects $xF(y)-\int_{-\infty}^yz\thinspace dF(z)$. The derivative with respect to $y$ is $(x-y)$ times the density, so $y=x$ is best. Nobody can improve. (With the real, discrete coins one must treat ties, but the picture is the same.)

So without information I expect nothing, and all the profit goes to the informed side. If the opponent had seen all 200 coins, my expectation would still be zero, but bids would spread more. The curse does not disappear with second prices, since the value is common to both. The right to look at 10 coins myself is worth the gain that it would bring me, and we can calculate it. Against an opponent who knows nothing, the informed side gains on average $\mathbb E[\max(x-z,0)]$, where $z$ is an independent copy of $x$. With the standard deviation $\sqrt{10}/2=1.58$ and an approximately normal $x$, this is $0.56\cdot1.58=0.89$ dollars. And with 1,000 dollars per head I would think about risk: the standard deviation of the box is then $1{,}000\cdot\sqrt{200}/2=7{,}071$ dollars, and I would bid somewhat less.

**Q12 (clicks within a day). “Estimate the probability that an impression is clicked within 24 hours. Only 0.7 percent are. Ad and campaign numbers have very many values. Model A has a ROC-AUC of 0.91 and a PR-AUC of 0.14, model B 0.88 and 0.22. Which one?”** *(Reported: Uber, PracHub, 2025, in our wording.)* I would begin with a logistic regression on hashed features with crosses, and compare it with boosted trees or a small network with vectors for the numbers. If I use the past click rate of an ad as a feature, it is calculated only from clicks that were known *before* the impression, with some imaginary impressions added. For validation, I train on earlier days, leave a gap of at least 24 hours so that all labels are complete, and test on later days.

The two measures disagree because clicks are rare. A false alarm rate of 1 percent looks small in the ROC curve. But with 7 clicks among 1,000 impressions it means about 10 false alarms, more than there are clicks. The precision sees this. So B is better at the very top of the list, A is better in the middle. If I select the best 1 percent of the people, I trust B and compare the precision there. If the probabilities go into an auction, neither number is sufficient. Then I compare log loss and calibration. I would avoid artificial positive examples, because they change the probabilities. If I leave out negatives to save time, I correct the odds afterwards.

For a decision with costs, the threshold follows from the calibrated probability. If a click is worth 1 euro and an impression costs 1 cent, show the ad from a probability of 1 percent.

**Q13 (prove that the ads work). “You are an advertiser. Design an experiment that shows that ads on a video platform increase purchases and revenue.”** *(Reported: TikTok, PracHub, 2025, in our wording.)* The unit is the person with an account, if the platform can recognize the same account on all devices. If purchases cannot be connected to persons, I take regions. By chance, people are divided into a group that may see the ads and a holdout. For the holdout, I prefer ghost ads, since the platform's auction decides who would have seen the ad, and only these people are compared.

The first measure is the number of additional purchases. With equal groups it is $N_1-N_0$, the purchases with ads minus those in the holdout, during a fixed window. The second is the incremental return, iROAS $=(R_1-R_0)/C$, where $R_1$ is the revenue from the group with ads, $R_0$ the revenue from the holdout, scaled to the same size, and $C$ the cost. If 0.5 percent of the people buy without ads, and we want to see an increase by a tenth, we need about 330,000 people per group who would see the ad. I would let the test run for whole weeks plus the time for late purchases.

There are several traps. The holdout may see the ads elsewhere, so the shop's other channels must not react to the test, for example by showing more search ads to one group. The additional purchases may be taken from the shop's own unpaid visits, so I count *all* purchases and not only those credited to the platform. Before the start, I run a test in which nobody sees ads, and the difference must be zero. If I report the effect for age groups or different videos, I name these groups before looking at the data and correct for their number.

**Q14 (a cheap rule for the minimum price). “A replay shows that a minimum price of 0.90 would have increased yesterday's revenue by 27 percent. Shall we switch it on?”** Not yet. I ask three questions about the replay. Does it know the budgets? If most advertisers spend their whole budget anyway, higher prices only buy fewer impressions for the same money, and the gain is zero. In a small simulation, the same auctions gave +2, +28 or 0 percent, depending only on this assumption. Does it know the reactions? Advertisers whose cost per purchase rises will bid less in the next week. And what happens in places that stay empty? The user sees something else, the publisher earns nothing. So the replay is good for excluding harmful values and for choosing two or three candidates. Then I test these in separate regions or time blocks, with fill rate, delivery and advertiser return as guardrails.

## Exercises

**Exercise 80.1.** Three advertisers bid 4, 3 and 2 per click and have predicted click rates of 0.02, 0.04 and 0.03. Rank them by eCPM. What does the winner of a single place pay per click with second prices?

*Solution.* The eCPMs are 80, 120 and 60, so advertiser 2 wins. It pays the smallest bid that would still have won: $b\cdot0.04=4\cdot0.02$, so $b=2$ per click.

**Exercise 80.2.** A model predicts a click rate of 0.05 where 0.04 is observed. The campaign bids 2 per click. Which eCPM is used, and which would be right?

*Solution.* Used is $1000\cdot2\cdot0.05=100$, right would be 80. The campaign wins auctions that it should lose. If it wins against a score of 90, it pays $0.09/0.05=1.80$ per click instead of the $0.09/0.04=2.25$ that would have been needed, which is more than its bid.

**Exercise 80.3.** An advertiser maximizes value minus cost, and the multiplier of its budget is $\lambda=0.25$. By which factor are its bids multiplied, and what does $\lambda$ say?

*Solution.* By $1/(1+\lambda)=0.8$. One more euro of budget would increase the *surplus* by about 0.25 euros, that is, it would buy 1.25 euros of value for 1 euro of cost. (For an advertiser that maximizes value without subtracting the cost, the bid would be $v/\lambda'$ with $\lambda'=1.25$, the same number.)

**Exercise 80.4.** In a test, 10 percent of the suitable people are held out. Their conversion rate is 2.0 percent, in the exposed group it is 2.3 percent. What is the lift, and which share of the purchases in the exposed group was caused by the ad?

*Solution.* The lift is 0.3 percentage points, or 15 percent of the base rate. Of the purchases in the exposed group, $`0.3/2.3\approx13\%`$ are additional.

**Exercise 80.5.** Why can a model that wins more auctions seem to raise the revenue in a test without divided budgets, although it would not do so after the launch?

*Solution.* Both groups draw on the same budgets. The new model spends more of them in its own group, and less is left for the other group. The difference between the groups is large. But the sum is limited by the budgets, and after the launch only the sum counts.

**Exercise 80.6.** The values are spread evenly between 0 and 1, and there are three bidders. What does a bidder with the value 0.6 bid in a first-price auction in equilibrium? What is the expected revenue with first and with second prices?

*Solution.* It bids $\frac{n-1}nv=\frac23\cdot0.6=0.4$. Both auctions bring $(n-1)/(n+1)=0.5$ on average.

**Exercise 80.7.** Two places have click rates of 0.2 and 0.1. Three advertisers have the values 6, 4 and 1 per click. Calculate the VCG payments and the lowest envy-free bids of the second and third advertiser under GSP.

*Solution.* For the second place, $(0.1-0)\cdot1=0.1$ per impression. For the first, $(0.2-0.1)\cdot4+0.1=0.5$. So the second advertiser bids $0.5/0.2=2.5$ and the third $0.1/0.1=1$. The GSP payments are $0.2\cdot2.5=0.5$ and $0.1\cdot1=0.1$, the same as with VCG.

**Exercise 80.8.** An automatic bidder maximizes the number of purchases in a truthful auction with a target of 20 per purchase and no binding budget. What should it bid for an impression with a purchase probability of 0.01?

*Solution.* With $v_t=q_t$ and $\lambda=0$, the bid is $(q_t+\mu\tau q_t)/\mu=q_t(\tau+1/\mu)$. This is never below $0.01\cdot20=0.20$. It may be more, since the bidder pays the competing price and not its bid, and cheap purchases create room for dearer ones. How much more depends on $\mu$, which the controller raises as the average cost comes closer to 20.

### More practice, from easy to hard

**Exercise 80.9 (easy).** A campaign has 250,000 impressions, 3,000 clicks and 90 purchases and costs 1,200 euros. Calculate the click rate, the conversion rate, the CPM, the cost per click and the cost per purchase.

*Solution.* Click rate $3{,}000/250{,}000=1.2$ percent. Conversion rate $90/3{,}000=3$ percent. CPM $1{,}200/250=4.80$ euros. Cost per click 0.40 euros. Cost per purchase 13.33 euros.

**Exercise 80.10 (easy).** A purchase brings 30 euros of profit. The click rate is 1 percent and the conversion rate 4 percent. What is the highest CPM at which the ad does not lose money?

*Solution.* A click is worth $0.04\cdot30=1.20$ euros, an impression 0.012, and a thousand impressions 12 euros.

**Exercise 80.11 (easy).** Order these offers for one place: 12 euros per thousand impressions; 0.50 per click with a click rate of 3 percent; 40 per purchase with a click rate of 1 percent and a conversion rate of 2 percent.

*Solution.* The eCPMs are 12, 15 and $1000\cdot40\cdot0.01\cdot0.02=8$. The offer per click wins.

**Exercise 80.12 (easy).** The model predicts 420 clicks for a group, and 400 are observed. Is this an alarm?

*Solution.* The ratio is 1.05. The observed number scatters by about $\sqrt{420}=20$. The difference of 20 is one such unit, so it is not unusual. With 42,000 predicted and 40,000 observed clicks, the ratio is the same, but the difference is ten units. That would be an alarm.

**Exercise 80.13 (easy).** Ten percent of the unclicked impressions were kept for training. The model says 0.20. What is the corrected probability?

*Solution.* $0.20/(0.20+0.80/0.1)=0.20/8.20=0.0244$.

**Exercise 80.14 (easy).** A campaign has a budget of 60 euros. The plan says 40 percent by noon, and it has spent 30 euros. The controller uses only $m\leftarrow m\thinspace e^{2e}$, where $e$ is the planned minus the real share. How does $m$ change?

*Solution.* The real share is 50 percent, so $e=-0.1$ and the factor is $e^{-0.2}=0.82$. The bids fall by 18 percent.

**Exercise 80.15 (easy).** Give one example each of a metric that improves for the platform while it gets worse for the advertisers, and one that improves for the advertisers while it gets worse for the users.

*Solution.* A higher minimum price can increase the revenue while the cost per purchase rises. More aggressive pictures can increase the purchases of an advertiser while more people hide the ad or leave the app.

**Exercise 80.16 (medium).** A model for a constant click rate of 1 percent predicts 1 percent for everybody. What is its log loss, and what is its normalized entropy? Another model has the log loss 0.0532 on the same data. What is its normalized entropy?

*Solution.* $-0.01\ln0.01-0.99\ln0.99=0.0461+0.0099=0.0560$. The normalized entropy is 1 by definition. The other model has $0.0532/0.0560=0.95$. It removes 5 percent of the uncertainty that the constant leaves.

**Exercise 80.17 (medium).** There are two bidders in a second-price auction with a minimum price of 5. Bidder 1 bids 8. What does it pay if bidder 2 bids 3, 6 or 9?

*Solution.* With 3 it pays the minimum, 5. With 6 it pays 6. With 9 it loses and pays nothing.

**Exercise 80.18 (medium).** The highest rival bid is spread evenly between 0 and 20. Your value is 12. What do you bid in a first-price auction, how often do you win, and what do you expect to gain? Compare with a second-price auction.

*Solution.* Maximize $(12-b)\thinspace b/20$. The derivative $12-2b$ is zero at $b=6$. You win 30 percent of the auctions and gain 6 each time, 1.80 on average. With second prices you bid 12, win 60 percent, and pay 6 on average when you win. The expected gain is $0.6\cdot6=3.60$. The seller is not revenue-equivalent here, because the rivals' bids were assumed to be the same in both auctions.

**Exercise 80.19 (medium).** Ten ads have the same true click rate, and the errors of the predictions are normal with a standard deviation of 0.3 percentage points. The true rate is 2 percent. By how much is the winner overestimated?

*Solution.* The average maximum of ten standard normal numbers is 1.54, so the winner's prediction is too high by $1.54\cdot0.3=0.46$ percentage points. The prediction is 2.46 instead of 2 percent, a ratio of 1.23.

**Exercise 80.20 (medium).** Clicks are billed on average 5 minutes after the impression. The campaign spends 2 euros per minute and has 300 euros. About how much is overspent if one stops when the bills reach the budget? How much of the overspend remains if one stops on committed spending and each click costs 1 euro?

*Solution.* $rD=2\cdot5=10$ euros, 3 percent. With committed spending, the number of clicks is around 300 with a scatter of $\sqrt{300}=17$. Here chance is larger than the delay, so the change of method brings little for this small and slow campaign. On average, however, the error is zero instead of 10 euros.

**Exercise 80.21 (medium).** A coordinator gives portions of 50 cents to 400 servers. The budget is 1,000 euros. How much money can lie unused at the servers at most? Can the budget be exceeded?

*Solution.* At most $400\cdot0.50=200$ euros, a fifth of the budget. It cannot be exceeded, because each portion is subtracted before it is given out. For the last part of the day, the portions must be smaller.

**Exercise 80.22 (medium).** A person sees an ad up to five times, with click rates of 2.5, 1.8, 1.0, 0.5 and 0.2 percent. An impression costs 0.6 cents, and a click is worth 80 cents. After how many impressions should you stop?

*Solution.* The values are 2.0, 1.44, 0.8, 0.4 and 0.16 cents. The third is still worth more than 0.6 cents, the fourth is not. So the limit is three. The average click rate of all five, 1.2 percent, is worth 0.96 cents and would wrongly justify all of them.

**Exercise 80.23 (medium).** The attribution report shows 200 purchases for a campaign that cost 3,000 euros. Each purchase brings 25 euros of profit. In a test with groups of equal size, 1.00 percent of the group with ads and 0.70 percent of the holdout buy. What do you tell the advertiser?

*Solution.* Of the purchases in the group with ads, $0.30/1.00=30$ percent are caused by the ads. If this share also holds for the attributed purchases, 60 were caused, with a profit of 1,500 euros for 3,000 euros of cost. The report suggests a gain of $200\cdot25-3{,}000=2{,}000$ euros. In fact it is a loss of about 1,500. Two warnings belong to it: the attributed purchases are not all purchases, so it is better to count the additional purchases in the test directly, and the interval of the lift must be known.

**Exercise 80.24 (medium).** Why should the bid not be a feature of the click model, although it improves the log loss on old data?

*Solution.* High bids win good places, and good places get more clicks. The model learns this connection. In the auction, a higher bid would then raise the predicted click rate, and the score would rise twice. In addition, advertisers could buy better predictions. The improvement on old data comes from the place, and it should be modelled as the effect of the place.

**Exercise 80.25 (medium).** The purchase rate after a click is 6 percent. Each click enters the training immediately as “no purchase”, and each purchase enters again as “yes”. Which rate does the model learn, and how is it corrected? What would go wrong if somebody removed duplicate rows from the training data?

*Solution.* It learns $0.06/1.06=5.66$ percent. The correction $b/(1-b)$ gives $0.0566/0.9434=6$ percent. If duplicates are removed and the first entry is kept, all purchases disappear, and the model learns a rate of zero. If the last entry is kept, the rate is 6 percent for old clicks, and then the correction must be switched off, or it gives 6.38 percent.

**Exercise 80.26 (medium).** Two groups of purchasers saw these ads: video then search (10 people, 5 purchases), only video (20 people, 4 purchases), only search (20 people, 6 purchases), nothing (50 people, 5 purchases). Calculate the Shapley values for a person with both contacts.

*Solution.* The rates are 0.5, 0.2, 0.3 and 0.1. In the order video, search, the video gains 0.1 and the search ad 0.3. In the other order, the search ad gains 0.2 and the video 0.2. So the video gets 0.15 and the search ad 0.25. The sum is $0.5-0.1=0.4$. This is a way to divide the credit, not an estimate of what the ads caused.

**Exercise 80.27 (medium, SQL).** A table `impressions(id, advertiser, p_click, shown_at)` and a table `clicks(impression_id, clicked_at)` are given. The second may contain duplicates. Write a query for yesterday's ratio of predicted to observed clicks per advertiser, only for advertisers with at least 100 expected clicks.

*Solution.* First remove duplicates, then join from the left, so that impressions without a click are kept:

```sql
SELECT i.advertiser,
       COUNT(*)                                      AS impressions,
       SUM(i.p_click)                                AS expected,
       COUNT(c.impression_id)                        AS observed,
       SUM(i.p_click) / NULLIF(COUNT(c.impression_id), 0) AS ratio
FROM impressions i
LEFT JOIN (SELECT DISTINCT impression_id FROM clicks) c
       ON c.impression_id = i.id
WHERE i.shown_at >= CURRENT_DATE - INTERVAL '1' DAY
  AND i.shown_at <  CURRENT_DATE
GROUP BY i.advertiser
HAVING SUM(i.p_click) >= 100
ORDER BY ratio DESC;
```

The time belongs to the impression and not to the click. Clicks that arrive after midnight for impressions before midnight are then counted, if the query runs late enough. An ordinary join instead of the left one would drop all impressions without a click, and the sum of the predictions would be far too small. (The query was tested with SQLite, where the date is written differently: with 5,000 impressions of 3 percent and 100 clicks that were each stored twice, it returns the ratio 1.5.)

**Exercise 80.28 (hard).** Can it be useful in a GSP auction to bid *more* than the value?

*Solution.* Not within one auction. To reach a higher place, you must pass somebody's bid, and this bid becomes your price. If your value was not sufficient to pass it, the price lies above your value, and you lose money on each click. Without passing anybody, your own price does not change at all. But it can be useful over a whole day with budgets. Suppose the advertiser above you bids 10.50, your value is 10, and you bid 10.40 instead of 10. You keep your place and your price, but the advertiser above now pays 10.40 instead of 10 per click. Its budget is used up earlier, and for the rest of the day you have the upper place. In a single auction, the useful lie is to bid *less* than the value, as in the text.

**Exercise 80.29 (hard).** Prove that the minimum price of a second-price auction with independent, equally distributed values does not depend on the number of bidders if $\varphi$ is increasing.

*Solution.* The expected revenue is the expected virtual value of the winner. For given values it is largest if the item goes to the bidder with the highest $\varphi(v_i)$ and is kept if this is negative. Since $\varphi$ is increasing and the same for all, the highest $\varphi(v_i)$ belongs to the highest value, and $\varphi(v_i)\ge0$ means $v_i\ge r$ with $\varphi(r)=0$. The number $r$ is determined by $F$ alone. The number of bidders changes only how often the minimum matters.

**Exercise 80.30 (hard).** The values of a single bidder have the density $f(v)=e^{-v}$ for $v\ge0$. Find the best minimum price and the revenue. How much of the possible welfare is lost?

*Solution.* $1-F(r)=e^{-r}$ and $f(r)=e^{-r}$, so $r=1$. The revenue is $1\cdot e^{-1}=0.368$. The possible welfare is the average value 1. The bidder buys only if $v\ge1$, and then its average value is 2 (the exponential distribution has no memory), so the welfare is $2e^{-1}=0.736$. The minimum destroys 26 percent of the welfare in order to maximize the revenue.

**Exercise 80.31 (hard).** An automatic bidder maximizes purchases with a target of 20 euros per purchase. It has these opportunities (purchases, cost): (3, 30), (2, 50), (1, 40). Which does it buy, if parts are allowed? What does the last purchase cost? What would you advise an advertiser that earns 22 euros per purchase?

*Solution.* The costs per purchase are 10, 25 and 40. After the first, there is room of $3\cdot20-30=30$ euros. The second costs $50-40=10$ more than its allowance, so it is bought completely, and 20 remain. The third costs $40-20=20$ more, so it also fits exactly. In total 6 purchases for 120 euros, 20 each. The last purchase costs 40 euros and brings 22. An advertiser that wants profit should buy only the first. Its gain is $3\cdot22-30=36$ euros. All three bring $132-120=12$. With the target set to 10 it would get this result.

**Exercise 80.32 (hard).** An advertiser uses two platforms. On platform 1 the first 100 euros bring 10 purchases and each further 100 bring 5. On platform 2 each 100 euros bring 6. It has 300 euros. (a) What is the best division? (b) It sees only the averages after spending 200 on platform 1 and 100 on platform 2. Which mistake would it make?

*Solution.* (a) The best steps are 10, then 6 and 6: 100 euros on platform 1 and 200 on platform 2, 22 purchases. (b) Platform 1 shows 15 purchases for 200 euros, 7.5 per hundred, platform 2 shows 6. The averages suggest moving money to platform 1, but its next hundred brings only 5. It should compare the last hundred and not the average.

**Exercise 80.33 (hard).** In the potential argument for online dual descent, the bound is $\lambda_1^2/(2\eta)+\eta TG^2/2$. Find the best $\eta$ and the value of the bound. What do you get for $\lambda_1=2$, $G=1$ and $T=10{,}000$?

*Solution.* The derivative $-\lambda_1^2/(2\eta^2)+TG^2/2$ is zero for $\eta=\lambda_1/(G\sqrt T)$. Both terms are then $\lambda_1G\sqrt T/2$, so the bound is $\lambda_1G\sqrt T$. With the numbers, $\eta=0.02$ and the bound is 200, that is 0.02 per auction.

**Exercise 80.34 (hard).** Someone proposes to charge the winner its VCG price but to choose the ads with a fast greedy search, because the exact search is too slow. Show with the example of the lamp, the bag, the torch and the tours that an advertiser can then gain by lying.

*Solution.* With the true values, the greedy search takes the lamp (10) and the tours (3). The torch shop with the value 8 gets nothing. Suppose the torch shop says 11. Now the greedy search takes the torch first. The lamp is excluded by the category, and the bag (9) is next. The page is torch and bag, and the others have 9. Without the torch shop, the greedy search would give them $10+3=13$. The torch shop pays 4 and has the value 8, so it gains 4 by lying. The proof for VCG used that the platform finds the best allocation. The greedy search does not.

**Exercise 80.35 (hard, open).** A news app wants to double its number of ads per page. A test of two weeks shows 60 percent more revenue and 1 percent fewer visits. How do you decide?

*Solution.* First extrapolate with care. The revenue per place has fallen, from 1 to $1.6/2=0.8$, because the additional ads are worth less and are noticed less. The loss of 1 percent of the visits after two weeks is probably the beginning of a process. If the visits fall by 1 percent every two weeks, after a year they are at $0.99^{26}=77$ percent, and the revenue is $1.6\cdot0.77=1.23$. After about 47 such periods, a little less than two years, the gain is gone, and the app has 38 percent fewer visits. If the loss stays at 1 percent, the step is clearly profitable in money. The test cannot distinguish these two. So I would let it run for months with a small group, look at whether the curve of the visits becomes flat, and test middle steps, for example only one additional ad for people who react well. In addition I would ask what the lost visits are worth apart from ads.

**Exercise 80.36 (hard, programming).** Change the program of the whole advertising day so that the controller uses the bills for impressions older than 60 minutes and the expectation for younger ones. What do you expect for the lamp shop whose click rate is overestimated by 50 percent? Sketch the change.

*Solution.* Keep a second table `young[minute, firm]` with the expected cost of each minute. At minute $t$ the estimate of the spending is `billed + young[t-60:t].sum(axis=0)`. With a mean delay of 8 minutes, practically all clicks older than an hour have been billed ($e^{-60/8}=0.0006$ are missing). But clicks that are younger than 60 minutes and already billed are now counted twice, once in the bills and once in the expectation. So one must also subtract the bills that belong to young impressions, and for this each bill must carry the minute of its impression. After the change, the error of the prediction influences only the last hour, about 4 percent of the day's budget, and the lamp shop should spend almost its whole 100 euros again. We tried it: over the ten days it spends 96.4 euros on average, buys 259 clicks and pays 0.372 euros per click. With a correct prediction, the same controller gives 195 clicks at 0.511. So the pace is repaired, and now the other error becomes visible: the shop gets a third more clicks than it deserves, too cheaply, at the cost of the others. For this, the prediction itself must be repaired.

### Check the small calculations of this chapter

The following program repeats the calculations that were done by hand in the text and in the exercises. It prints one line if all of them are right.

```python
# The small hand calculations of this chapter.
import math
import numpy as np

def near(x, y, tol=6e-3):
    return np.allclose(x, y, atol=tol, rtol=0)

ln, root = math.log, math.sqrt
# The lamp shop: rates, values, returns, score.
assert near([2000 / 1e5, 100 / 2000, 0.02 * 0.05, 0.05 * 20],
            [0.02, 0.05, 0.001, 1], 1e-9)
assert near([1080 / 54, 45 / 4, 20 - 45 / 4, 1000 * 20 * 0.02 * 0.001],
            [20, 11.25, 8.75, 0.4])
assert near([24 - 2 * 3, 20 - 2 * 0.5, 20 - 0.05 * 8, 20 - 0.4 * 8],
            [18, 19, 19.6, 16.8])
assert near([20 * 0.6 - 0.4 * 8, 1000 * 0.01 * 0.1, 24 / 30], [8.8, 1, 0.8])
# Click models: weights, log loss.
sig = lambda s: 1 / (1 + math.exp(-s))
assert near([sig(-3.9), sig(-3.2)], [0.02, 0.04], 1e-3)
entropy = lambda p: -p * ln(p) - (1 - p) * ln(1 - p)
assert near([entropy(0.02), entropy(0.01), 0.0532 / entropy(0.01)],
            [0.098, 0.056, 0.95], 1e-3)
assert near([(1 + 3) / 0.1 + 1, (2 - 0.5) / 41], [41, 0.037], 1e-3)
# Selection, late purchases, sampling, groups.
assert near([10.9 / 190, (0.1 * 10 + 0.9 * 1) / 100, 0.057 / 0.019],
            [0.057, 0.019, 3], 1e-3)
assert near([5 / 105, 0.0476 / 0.9524, 0.06 / 1.06, 0.06 / 0.94],
            [0.0476, 0.05, 0.0566, 0.0638], 1e-4)
fix = lambda q, r: q / (q + (1 - q) / r)
assert near([fix(0.17, 0.1), fix(0.2, 0.1)], [0.02, 0.0244], 1e-3)
assert near([10 / 13, 10 / 7, 0.9 * 0.001, 24 / 26, 24 / 20],
            [0.77, 1.43, 0.0009, 0.92, 1.2])
# Auctions: prices, places, externality, minimum price.
assert near([0.02 / 0.03, 0.1 * (5 - 4), 0.06 * (5 - 3)], [0.67, 0.10, 0.12])
without, with_it = 0.1 * 4 + 0.06 * 3 + 0.03, 0.06 * 4 + 0.03 * 3
assert near([without, with_it, without - with_it], [0.61, 0.33, 0.28], 1e-9)
assert near([0.03 + 3 * 0.03 + 4 * 0.04, 5 * 0.1 - (2 * 0.03 + 0.06 + 0.1)],
            [0.28, 0.28], 1e-9)
assert near([0.2 * 0.8, 0.8 * 0.2, 0.5 * 0.5, 10 * 10 / 30, 1 / 3 + 1 / 12],
            [0.16, 0.16, 0.25, 3.33, 0.417])
assert near([7.90 / 10, 15.55 / 30, (5 / 12) / (1 / 3), 0.6719 / 0.6667],
            [0.79, 0.52, 1.25, 1.008])
# The winner's curse.
assert near([0.75 * 2.5 + 0.25 * 1.5, 2.25 / 2, 1 / root(math.pi)], [2.25, 1.125, 0.56])
def posterior(s, tau=0.3, mu=ln(0.02), y=ln(0.04)):
    w = tau ** 2 / (tau ** 2 + s ** 2)
    return w, math.exp(mu + w * (y - mu) + w * s * s / 2)
assert near([*posterior(0.15), *posterior(0.6)], [0.8, 0.035, 0.2, 0.024], 5e-4)
# Average and marginal cost of automatic bidding.
assert near([95 / 6, 6 * 20 - 95, 25 / 30, (95 + 50 * 25 / 30) / (6 + 25 / 30)],
            [15.83, 25, 0.83, 20])
# Pacing: five auctions.
v, c = np.array([10, 6, 12, 8, 9]), np.array([4, 5, 3, 4, 6])
win = v / 1.8 >= c
assert c.sum() == 22 and v.sum() == 45 and c[win].sum() == 11 and v[win].sum() == 30
assert near(v / 1.8, [5.6, 3.3, 6.7, 4.4, 5], 0.06)
assert near(v / c, [2.5, 1.2, 4, 2, 1.5])
assert near([math.exp(-0.14), math.exp(-0.2), root(200) / 200, root(200_000)],
            [0.87, 0.82, 0.07, 447], 0.3)
def errors(g, e=8.0):
    out = []
    for _ in range(3):
        e *= 1 - g
        out.append(e)
    return out
assert errors(0.5) == [4, 2, 1] and near(errors(1.8), [-6.4, 5.12, -4.10])
assert near(errors(2.2), [-9.6, 11.52, -13.82]) and near(100 / 1.5, 66.7, 0.05)
assert near([15.74 / 3.33, 15 / 510 + 495 / 510], [4.72, 1.0], 0.01)
# Fatigue, smoothing, places in the feed.
assert near([3 + 2 + 1.2 + 0.6, 6.8 / 4], [6.8, 1.7])
assert near([15 / 600, 510 / 10500], [0.025, 0.0486], 1e-4)
assert near(1.5 + 1.2, 2.7) and near(root(0.015 * 0.985 / 101), 0.012, 2e-4)
# Measurement.
assert near([4500 / 1000, 40 * 45 / 1000, 40 * 20 - 1000, 0.4 * 0.02],
            [4.5, 1.8, -200, 0.008])
se = lambda p, q, n: root(p * (1 - p) / n + q * (1 - q) / n)
assert near([100 * se(0.09, 0.085, 1000), 196 * se(0.09, 0.085, 1000)],
            [1.26, 2.5], 0.04)
assert near([100 * se(0.06, 0.04, 1000), 196 * se(0.06, 0.04, 1000)], [0.97, 1.9], 0.02)
assert near(2 * 0.00525 * 0.99475 * 2.8 ** 2 / 0.0005 ** 2, 327_512, 100)
assert near([0.3 * 0.35 + 0.7 * 0.05, 0.0233 / 0.004, 0.15 / 0.01],
            [0.14, 5.8, 15], 0.03)
# Serving and the falling revenue.
budget_ms = 5 + 10 + 8 + 12 + 2 + 5 + 8
assert near([200 / 1.2, 200 * 500 / 1000, 200 * 5000 / 1e6, budget_ms],
            [166.7, 100, 1, 50], 0.05)
assert near([1e6 * 0.9 * 0.02 * 0.5, 1e6 * 0.9 * 0.024 * 0.354], [9000, 7646], 1)
assert near([1 - 7646 / 9000, 1 - 0.354 / 0.5, 207 / 163, 0.0002 / 0.0632],
            [0.15, 0.29, 1.27, 0.003])
# Interview questions.
gsp = 0.2 * 6 / 2 + 0.09 * 5 / 1.5
assert near([gsp, 0.2 * 3 + 0.09 * 4, 0.9 - 0.36, 0.54 / 0.2, 0.3 / 0.09, 0.54 + 0.3],
            [0.9, 0.96, 0.54, 2.7, 3.33, 0.84])
assert near([200e6 * 28 * 0.002 / 1e6, root(10) / 2, 1000 * root(200) / 2],
            [11.2, 1.58, 7071], 0.1)
assert near([993 * 0.01, root(10) / 2 / root(math.pi)], [10, 0.89], 0.1)
# Exercises.
assert near([0.09 / 0.05, 0.09 / 0.04, 0.3 / 2.3, 0.3 / 2, 2 / 3 * 0.6],
            [1.8, 2.25, 0.13, 0.15, 0.4])
assert near([3000 / 2500, 90 / 30, 1200 / 250, 1200 / 90], [1.2, 3, 4.8, 13.33])
assert near([500 * 0.03, 40_000 * 0.01 * 0.02, root(420), 2000 / root(42_000)],
            [15, 8, 20.5, 9.8], 0.05)
assert near([6 * 6 / 20, 0.6 * 6, 1.54 * 0.3, 2.46 / 2], [1.8, 3.6, 0.46, 1.23])
assert near([0.8 * 2.5, 0.8 * 1.8, 0.8 * 0.5, 0.8 * 6 / 5], [2, 1.44, 0.4, 0.96])
assert near([200 * 0.3 * 25, 200 * 25 - 3000, 1500 - 3000], [1500, 2000, -1500])
assert near([math.exp(-1), 2 * math.exp(-1), 1 - 2 * math.exp(-1)],
            [0.368, 0.736, 0.264], 1e-3)
assert near([(30 + 50 + 40) / 6, 3 * 22 - 30, 6 * 22 - 120], [20, 36, 12])
assert near([2 * root(10_000), 2 / root(10_000), 200 / 10_000], [200, 0.02, 0.02])
assert near([0.99 ** 26, 1.6 * 0.99 ** 26, 1.6 * 0.99 ** 47, 1 - 0.99 ** 47],
            [0.77, 1.23, 1.0, 0.38])
assert near([math.exp(-60 / 8), 1 / 24], [0.0006, 0.042], 1e-3)
print("all small calculations of this chapter: passed")
```

## Fundamentals and follow-up

### Ad budgets and pacing

**Fundamentals.** A campaign has a budget of 120 currency units for six hours. At a constant target spend rate, how much is planned per hour?

**Follow-up.** After three hours the campaign has spent 90 units. Set a new flat target for the remaining time and describe a controller for variable traffic.

### Worked solutions

**Fundamentals.** $120/6=20$ units per hour, if the plan is flat.

**Follow-up.** The plan allowed 60 units for three hours, so the campaign is 30 units ahead. There are 30 units left for three hours, and the new flat rate is 10 units per hour, half of the old one. If the traffic varies, I replace the flat plan by one that follows the forecast. If 60 percent of the remaining traffic comes in the last hour, 18 of the 30 units belong there. A controller compares the spending with the plan at short intervals and lowers or raises one factor on all bids. Independently of the controller there is a hard limit that stops the campaign, because a controller can be wrong. And I count the expected cost of the impressions that were already shown, since their clicks may still be on the way.

## Further reading

**The basic works.** William Vickrey, "Counterspeculation, auctions, and competitive sealed tenders" (Journal of Finance, 1961), for the second price. Roger Myerson, "Optimal auction design" (Mathematics of Operations Research, 1981), and Vijay Krishna, *Auction Theory* (2nd ed., 2010), for the theory of one item. Benjamin Edelman, Michael Ostrovsky and Michael Schwarz, ["Internet advertising and the generalized second-price auction"](https://doi.org/10.1257/aer.97.1.242) (American Economic Review, 2007), and Hal Varian, "Position auctions" (2007), for several places. Hal Varian and Christopher Harris, "The VCG auction in theory and practice" (2014), for the use of VCG. Aranyak Mehta, "Online matching and ad allocation" (2013), for the algorithms.

**Prediction.** H. Brendan McMahan et al., "Ad click prediction: a view from the trenches" (KDD 2013). Xinran He et al., "Practical lessons from predicting clicks on ads at Facebook" (2014). Xiao Ma et al., ["Entire space multi-task model"](https://arxiv.org/abs/1804.07931) (SIGIR 2018). Olivier Chapelle, "Modeling delayed feedback in display advertising" (KDD 2014). Sofia Ira Ktena et al., "Addressing delayed feedback for continuous training with neural networks in CTR prediction" (RecSys 2019). Feiyang Pan et al., ["Field-aware calibration"](https://arxiv.org/abs/1905.10713) (2019).

**Bidding and pacing.** Deepak Agarwal et al., "Budget pacing for targeted online advertisements at LinkedIn" (KDD 2014). Santiago Balseiro and Yonatan Gur, "Learning in repeated auctions with budgets" (Management Science, 2019). Santiago Balseiro, Haihao Lu and Vahab Mirrokni, ["The best of many worlds: dual mirror descent for online allocation problems"](https://arxiv.org/abs/2011.10124) (Operations Research, 2023). Vincent Conitzer et al., pacing equilibria for [second prices](https://arxiv.org/abs/1706.07151) and [first prices](https://arxiv.org/abs/1811.07166). Gagan Aggarwal, Ashwinkumar Badanidiyuru and Aranyak Mehta, "Autobidding with constraints" (WINE 2019), and the [survey of 2024](https://arxiv.org/abs/2408.07685). Aranyak Mehta, ["Auction design in an auto-bidding setting"](https://arxiv.org/abs/2204.10956) (WWW 2022). Christopher Liaw, Aranyak Mehta and Andres Perlroth, ["Efficiency of non-truthful auctions under auto-bidding"](https://arxiv.org/abs/2207.03630) (2022), and the [sequel with budgets](https://arxiv.org/abs/2310.09271) (2023). Yuan Deng et al., ["Multi-channel autobidding with budget and ROI constraints"](https://arxiv.org/abs/2302.01523) (ICML 2023). Tian Zhou et al., ["An efficient deep distribution network for bid shading"](https://arxiv.org/abs/2107.06650) (2021). Yuanlong Chen, ["A practical guide to budget pacing algorithms"](https://arxiv.org/abs/2503.06942) (2025), a book for engineers.

**Measurement.** Garrett Johnson, Randall Lewis and Elmar Nubbemeyer, "Ghost ads" (Journal of Marketing Research, 2017). Randall Lewis and Justin Rao, "The unfavorable economics of measuring the returns to advertising" (Quarterly Journal of Economics, 2015). Thomas Blake, Chris Nosko and Steven Tadelis, "Consumer heterogeneity and paid search effectiveness" (Econometrica, 2015). Brett Gordon et al., "A comparison of approaches to advertising measurement" (Marketing Science, 2019). Min Liu, Jialiang Mao and Kang Kang, ["Trustworthy online marketplace experimentation with budget-split design"](https://arxiv.org/abs/2012.08724) (2020). Within this book, Chapter 11 and Chapter 74 treat calibration, Chapter 31 bandits, Chapter 72 labels and delays, Chapter 78 recommendation, and Chapter 96 experiments under interference.

*Added in December 2026.* For this edition, the abstracts of all works that are linked to arXiv in this list were read, and also those of [AuctionNet](https://arxiv.org/abs/2412.10798), [DiffBid](https://arxiv.org/abs/2405.16141), [OneBid](https://arxiv.org/abs/2609.21550), [LLM4Bid](https://arxiv.org/abs/2612.29837), [PlatformBid](https://arxiv.org/abs/2607.27265), [proportional first-price auctions](https://arxiv.org/abs/2609.38698), [convergence of pacing](https://arxiv.org/abs/2611.39388), [pacing for small budgets](https://arxiv.org/abs/2509.25429), [EGA-V2](https://arxiv.org/abs/2505.17549), [OmniPreRank](https://arxiv.org/abs/2611.40289), [GRACE](https://arxiv.org/abs/2608.00938), [mechanism design for language models](https://arxiv.org/abs/2310.10826), [ad auctions with retrieval](https://arxiv.org/abs/2406.09459), [TWICE](https://arxiv.org/abs/2607.25404), [early offline evaluation](https://arxiv.org/abs/2612.13650) and [launch readiness from replay](https://arxiv.org/abs/2605.12840). In the paper on dual mirror descent, the theorem with the bound for independent requests was also read. The abstracts of the older works were read in the OpenAlex database (Edelman, Ostrovsky and Schwarz; Myerson; McMahan; He; Chapelle; Ktena; Agarwal; Balseiro and Gur; Johnson, Lewis and Nubbemeyer; Lewis and Rao; Blake, Nosko and Tadelis; Varian and Harris; Gordon; Mehta 2013; [Ostrovsky and Schwarz on reserve prices](https://doi.org/10.1145/1993574.1993585); [Decarolis, Goldmanis and Penta on collusive bidding](https://doi.org/10.1287/mnsc.2019.3457)). No abstract was found for Vickrey, for Varian (2007) and for Aggarwal, Badanidiyuru and Mehta (2019). They are named as standard references, and the statements connected with them are derived in the text. Krishna's book was not opened.

Statements about companies come from their own pages: Google on [the price of a click](https://support.google.com/google-ads/answer/6297?hl=en), [daily spending limits](https://support.google.com/google-ads/answer/10486637?hl=en), [the change of Ad Manager to first prices](https://support.google.com/admanager/answer/9197913?hl=en) and [the end of several Privacy Sandbox interfaces](https://privacysandbox.google.com/blog/update-on-plans-for-privacy-sandbox-technologies); Meta on [GEM](https://engineering.fb.com/2025/11/10/ml-applications/metas-generative-ads-model-gem-the-central-brain-accelerating-ads-recommendation/) and [Andromeda](https://engineering.fb.com/2024/12/02/production-engineering/meta-andromeda-advantage-automation/); OpenAI on [the test of ads](https://openai.com/index/testing-ads-in-chatgpt) and [its ad system](https://openai.com/index/building-chatgpt-ad-stack/). The pages of Google on daily limits and on the click price were read directly, the others as machine-made summaries. For [the change of AdSense](https://support.google.com/adsense/answer/10858748) and for the [guideline on visible impressions](https://www.iab.com/wp-content/uploads/2015/06/MRC-Viewable-Ad-Impression-Measurement-Guideline.pdf) of the Media Rating Council, only search extracts were read.

The questions marked as reported come from PracHub: [GSP and VCG with a minimum price](https://prachub.com/interview-questions/compute-gsp-vs-vcg-payments-with-reserves) (Roblox), [a pacing system](https://prachub.com/interview-questions/design-an-ad-pacing-system) and [a system for frequency limits](https://prachub.com/interview-questions/design-an-ad-frequency-capping-system-4) (Netflix), [the lasting effect of a new ranking](https://prachub.com/interview-questions/estimate-ads-ranking-revenue-impact) (Meta), [the box with 200 coin flips](https://prachub.com/interview-questions/sealed-bid-auction-for-a-box-of-200-coin-flips-and-an-informed-opponent) (Jane Street), [click prediction](https://prachub.com/interview-questions/build-and-assess-ctr-prediction) (Uber), [an incrementality test](https://prachub.com/interview-questions/design-incrementality-test-for-tiktok-ads) (TikTok) and [programmatic buying](https://prachub.com/interview-questions/explain-programmatic-ad-buying-who-the-players-are-and-how-a-real-time-auction-runs) (Twitch). Their origin was not verified, and the wording here is ours. The answers are ours too.

**Primary course material (Appendix E).** [D08: Recommendation and ranking systems papers](source:D08).
