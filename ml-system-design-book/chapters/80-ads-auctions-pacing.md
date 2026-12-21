# Ads, auctions, and budget pacing

An advertiser offers to pay for a click. Another offers to pay for a completed purchase. To compare the two offers for the same impression, you need to express them in the same units. You also need to ask whether a purchase was caused by the ad or merely happened after the shopper saw it.

These are two different calculations. The first helps choose and price an ad under the auction rules. The second helps estimate the value of showing it. We will work through both alongside the limits imposed by budgets, the shape of the page and the experience of the person using it.

## Stakeholders and objectives

An ad system serves three parties. **Users** want relevant, non-intrusive ads and a good experience of the surrounding product. **Advertisers** want outcomes (impressions, clicks, conversions, revenue) at an acceptable cost and a predictable delivery of their budgets. The **platform** wants revenue in the long term, which depends on keeping both users and advertisers. A system that maximizes short-term revenue by showing more and worse ads degrades user experience, reduces engagement, and eventually reduces revenue; a system that charges advertisers more than ads are worth to them loses advertisers. The objective is therefore a combination of expected advertiser value, platform revenue, and user experience, with guardrails on each.

Advertisers buy on different terms. A **CPM** campaign pays per thousand impressions, a **CPC** campaign per click, a **CPA** campaign per conversion (a purchase, an install, a sign-up), and a **value-optimization** campaign aims to maximize conversion value within a budget or a return-on-ad-spend target. To compare them in one auction, each bid is converted to **expected value per impression**:

```math
\text{eCPM}=1000\times\begin{cases}b_{\text{CPM}}/1000 & \text{CPM bid}\\ b_{\text{CPC}}\cdot\hat p_{\text{click}} & \text{CPC bid}\\ b_{\text{CPA}}\cdot\hat p_{\text{click}}\cdot\hat p_{\text{conv}\mid\text{click}} & \text{CPA bid}\end{cases}
```

where $\hat p_{\text{conv}\mid\text{click}}$ must be the conversion probability conditional on a click if it is multiplied by the click probability; if a model predicts conversion per impression, it is used directly. Mixing up these definitions is a classic error. The ranking score usually adds a user-experience term,

```math
\text{score}=\text{eCPM}+\alpha\cdot\text{quality}-\beta\cdot\text{user cost},
```

where quality reflects predicted positive engagement (relevance, landing-page quality) and user cost reflects predicted negative feedback (hiding the ad, leaving the session). Ranking by bid alone shows irrelevant ads from high bidders, which earns little (they are not clicked) and harms users; ranking by click probability alone ignores advertisers' valuations. The expected-value product is the economically principled combination, and it requires calibrated probabilities, because the product of a bid and a probability is a price.

## Architecture

Figure 80.1 shows the serving path. A request (a feed slot, a search results page, a content page) arrives with the user and context. **Eligibility and targeting** select campaigns whose targeting (location, demographics, interests, keywords, audiences) matches the request and whose budgets, schedules and frequency caps allow serving; targeting is evaluated against inverted indexes from attributes to campaigns. **Ad retrieval** adds learned candidates (two-tower models over users and ads) beyond explicit targeting, since advertisers increasingly delegate targeting to the platform. A **pre-ranker** reduces thousands of candidates to hundreds. **Prediction models** estimate click, conversion and value probabilities and negative feedback. The **auction** ranks candidates by score, applies reserve prices, determines winners and prices, subject to **pacing** multipliers that adjust each campaign's effective bid. **Allocation** places ads among organic content subject to ad load and spacing rules. Impressions, clicks and conversions are logged, deduplicated, filtered for invalid traffic, attributed to ads, billed, and used for training.

![Figure 80.1. An ad-serving system. Prediction estimates value; the auction and pacing decide allocation and price; billing and attribution turn events into money and labels. Prediction, policy, pricing and budget state are separate components.](../diagrams/sd-ads-architecture.pdf)

Keeping **prediction separate from policy and pricing** is a recurring principle. Models estimate probabilities; the auction mechanism, reserve prices, pacing and business rules live in a deterministic auction engine. Pricing logic inside a model would make prices opaque, untestable and unstable, and would couple model releases to market rules.

## Prediction

**Click models** are the classic large-scale sparse learning problem: billions of training examples per day, extremely high-cardinality features (user, ad, advertiser, campaign, creative, placement, query, context, and their crosses), and positive rates of a few percent or less. Logistic regression with hashed feature crosses trained online (as in Google's FTRL-Proximal system, McMahan et al., 2013) dominated for years; factorization machines, Wide and Deep, DeepFM, DCN and DLRM-style models with large embedding tables followed (Chapter 54); current systems use sequence models over user behaviour and very large sparse embeddings, trained continuously (Chapter 75).

**Conversion models** face **selection bias**: conversions are observed only after clicks, so a model of $P(\text{conv}\mid\text{click})$ trained on clicked impressions is applied at serving to all impressions, a population it never saw. The entire-space multi-task model (ESMM) trains $P(\text{click})$ and $P(\text{click}\wedge\text{conv})$ over all impressions and obtains the conditional as their ratio (Chapter 72). Conversions are also **delayed** by hours to weeks, so recent training examples have immature labels, handled by maturity windows or delayed-feedback likelihoods (Chapter 72). **Conversion value** (purchase amount) is modelled separately for value-optimizing campaigns, typically with heavy-tailed regression.

**Calibration** matters more than ranking quality in ads. If predicted CTRs are 20% too high for one advertiser segment, its eCPMs are inflated, it wins auctions it should lose, and it pays prices computed from inflated competitor values. AUC is invariant to such errors, so ads systems monitor the **ratio of predicted to observed** clicks and conversions overall and by segment (advertiser, campaign type, placement, country, device), and apply calibration layers (Platt scaling, isotonic regression, or per-segment correction factors) retrained frequently. Calibration drifts with traffic mix, seasonality, new placements, and changes in negative-sampling rates; the prior correction after negative downsampling (Chapter 72) must use the actual sampling rate recorded with the data. Log loss, which is sensitive to calibration, is the primary offline metric; normalized entropy (log loss divided by the entropy of the base rate) makes it comparable across segments.

**Features to avoid.** Features computed from the auction outcome (the price paid, the position won) leak the future into prediction; the bid itself as a feature creates a feedback in which the model learns that high bidders have high CTR because they win better positions. Position is handled as in Chapter 72, with a position-dependent component removed at serving.

### Practice finding a calibration error hidden by totals

Two equally sized groups of 100 impressions have 10 and 30 observed clicks. The model predicts 20 clicks in each group. Total predicted and observed clicks both equal 40, so the ratio of the two totals is one. But the model overpredicts in the first group and underpredicts in the second. If bids differ between the groups, the ranking and revenue effects need not cancel. Compare predicted and observed counts at similar score levels and by placement, advertiser type or another relevant segment. Report sample sizes, since a small group can show a large discrepancy due to chance.

Now suppose clicks occur on 10% of impressions and 5% of clicked impressions convert. The chance of a click followed by conversion is $0.10\cdot0.05=0.005$. This is a probability for a specific pair of events. If the business measure includes conversions after an impression without a click, add the other branch $P(\text{no click})P(\text{conversion}\mid\text{no click})$. Neither branch identifies incremental conversions caused by the ad without an appropriate comparison group.

## Auction mechanisms

The auction decides which ads are shown and what advertisers pay. Its design shapes advertisers' incentives, and therefore their bids, and therefore the data the models see.

**Second-price auction (single slot).** The highest bidder wins and pays the second-highest bid. Bidding one's true value is a dominant strategy: overbidding risks paying more than the value, underbidding risks losing an auction that would have been profitable, and the price does not depend on one's own bid. With quality-weighted scores, the winner pays the minimum bid that would still have won: if advertiser 1 wins with score $s_1=b_1q_1$ against the runner-up's $s_2=b_2q_2$, the price is $b_2q_2/q_1$, where $q$ is the predicted click probability (or a quality score).

**Generalized second price (GSP)** extends this to several slots with different click rates. Ads are ranked by $b_iq_i$; the advertiser in position $i$ pays per click the minimum bid needed to keep that position,

```math
p_i=\frac{b_{i+1}\thinspace q_{i+1}}{q_i}.
```

GSP was used for sponsored search for many years. It is not truthful: an advertiser can sometimes gain by bidding below value to take a lower, cheaper position with almost as many clicks (Edelman, Ostrovsky and Schwarz, 2007). **VCG** (Vickrey–Clarke–Groves) charges each winner the externality it imposes on others: the total value the others would have obtained without it minus what they obtain with it. VCG is truthful but harder to explain and yields different revenue. The laboratory compares GSP and VCG prices and shows the deviation incentive under GSP.

**Reserve prices** set minimum prices. They raise revenue when competition is thin and protect user experience by excluding low-value ads. For a single bidder whose value has distribution $F$ with density $f$, the revenue-maximizing reserve (Myerson) solves $r=(1-F(r))/f(r)$; for values uniform on $[0,1]$ it is $0.5$. In practice, reserves are tuned per segment by experiments and bid-landscape models. Too high a reserve loses fill (ads not shown); **fill rate** and advertiser delivery are guardrails.

**First-price auctions and bid shading.** Display advertising moved largely to first-price auctions around 2019, where winners pay their own bids; bidders then **shade** bids below value, estimating the minimum winning price from the bid landscape. **Autobidding** now dominates: advertisers state goals (maximize conversions subject to a budget, or a target cost per acquisition, or a return on ad spend), and the platform's bidding agent sets per-auction bids. Under autobidding, the auction's properties interact with the bidding algorithm; for a value-maximizing agent with a target CPA constraint, the optimal bid in a truthful auction is proportional to predicted conversion value, $b=\lambda\cdot\hat v$, with the multiplier $\lambda$ adjusted to meet the constraint, which makes the agent's problem a pacing problem.

### Single-item auction theory: Myerson's lemma, revenue equivalence and reserves

The informal argument for the second-price auction generalizes into a characterization of every truthful auction, and that characterization answers most follow-up questions about auctions. Consider a single-parameter setting: bidder $i$ has a private value $v_i$ per unit of allocation, the auction maps bids $b$ to an allocation $x_i(b)\in[0,1]$ (the probability of winning, or the click rate of the slot won) and a payment $p_i(b)$, and the bidder's utility is $v_ix_i-p_i$. **Myerson's lemma** states that the auction is truthful (bidding $b_i=v_i$ is a dominant strategy) if and only if each $x_i$ is non-decreasing in $b_i$ and the payment is

```math
p_i(b_i,b_{-i})=b_i\thinspace x_i(b_i,b_{-i})-\int_0^{b_i}x_i(z,b_{-i})\thinspace dz
```

(normalizing a zero bid to pay nothing). The proof takes two values $z< y$ and writes the two incentive constraints, that a bidder with value $z$ does not gain by bidding $y$ and vice versa: $z\big(x(y)-x(z)\big)\le p(y)-p(z)\le y\big(x(y)-x(z)\big)$. The outer inequality forces $x(y)\ge x(z)$, monotonicity; dividing by $y-z$ and letting $y\to z$ gives $p'(z)=z\thinspace x'(z)$, and integrating by parts gives the formula. For a single item awarded to the highest bid, $x_i$ jumps from 0 to 1 at the highest competing bid, and the formula says the winner pays exactly that threshold: the second-price auction is the special case, and the quality-weighted price $b_2q_2/q_1$ of this chapter is the threshold bid for a score $b\thinspace q$.

Applied to expected allocations in a Bayes–Nash equilibrium, the same identity gives **revenue equivalence**: with independent values from a common distribution, any auction that gives the item to the highest value and charges nothing to a bidder of value zero raises the same expected revenue, because each bidder's expected payment is determined by the allocation rule alone. With values uniform on $[0,1]$ that revenue is the expected second-highest of $n$ values, $(n-1)/(n+1)$, whether it is collected by a second-price auction or by a first-price auction in which bidders shade to the equilibrium bid $b(v)=\frac{n-1}{n}v$ (the expected highest competing value given that it is below $v$). Revenue can differ only by changing the allocation, and Myerson (1981) showed how. Writing expected revenue as the expected **virtual value** of the winner, $\mathbb E\big[\sum_i\varphi(v_i)x_i\big]$ with $\varphi(v)=v-\frac{1-F(v)}{f(v)}$, revenue is maximized by awarding the item to the bidder with the highest non-negative virtual value. When $\varphi$ is increasing (the "regular" case), this is a second-price auction with reserve $r=\varphi^{-1}(0)$, which for uniform values is $r=1/2$, the formula quoted above.

The laboratory checks each statement by simulation. With two bidders, second-price and equilibrium first-price auctions raise 0.3327 and 0.3334 against the theoretical 0.3333; with five bidders, 0.6665 and 0.6662 against 0.6667. A reserve of 0.5 raises two-bidder revenue to 0.4171 (virtual-value formula 0.4167), a 25% gain, but five-bidder revenue only to 0.6714 (formula 0.6719): reserves matter where competition is thin, which is why they are set per segment. A bidder with value 0.8 facing four equilibrium opponents in a first-price auction earns an expected utility of 0.0416, 0.0576, 0.0656, 0.0524 and 0 when bidding 0.6, 0.7, 0.8, 0.9 and 1.0 times its value, best at the equilibrium factor $4/5$. Revenue equivalence fails exactly where advertising markets depart from its assumptions: bidders with budgets, asymmetric value distributions, risk aversion, and autobidders that maximize value under constraints rather than utility. That is why moving from second- to first-price auctions changed revenue and bid behaviour in practice, and why Q3 below answers with experiments rather than with the theorem.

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

### Equilibria of position auctions: why GSP and VCG raise the same minimum revenue

With $K$ slots of click rates $\alpha_1>\alpha_2>\dots>\alpha_K$ (and $\alpha_{K+1}=0$) and advertisers sorted by per-click value $v_1>v_2>\dots$, the efficient allocation gives slot $i$ to advertiser $i$. **VCG** charges each winner the loss its presence imposes on the others: removing advertiser $i$ moves each advertiser below it up one slot, so

```math
P_i^{\mathrm{VCG}}=\sum_{j\ge i}\big(\alpha_j-\alpha_{j+1}\big)\thinspace v_{j+1}
```

per impression. **GSP** charges the advertiser in slot $i$ the next bid, $b_{i+1}$, per click, and is not truthful, but its equilibria can be described. Edelman, Ostrovsky and Schwarz (2007) and Varian (2007) study **locally envy-free** equilibria, in which no advertiser would rather have the slot just above at the price its current holder pays: $\alpha_i(v_i-b_{i+1})\ge\alpha_{i-1}(v_i-b_i)$. Taking each condition with equality gives the lowest such equilibrium, and solving the equalities from the bottom slot upward gives the recursion $\alpha_ib_{i+1}=(\alpha_i-\alpha_{i+1})v_{i+1}+\alpha_{i+1}b_{i+2}$, whose solution is exactly $\alpha_ib_{i+1}=P_i^{\mathrm{VCG}}$. In the lowest envy-free equilibrium of GSP every advertiser pays its VCG price, and in every other envy-free equilibrium it pays more. This is why GSP's lack of truthfulness did not cost search engines revenue: bidders who learn to bid in equilibrium end up at VCG prices or above, while the auction remains simple to explain.

The laboratory computes both for four slots with click rates 0.30, 0.18, 0.10 and 0.04 and five advertisers with values 10, 8, 7, 4 and 3. The VCG payments per impression are 1.88, 0.92, 0.36 and 0.12 (total 3.28). The equilibrium GSP bids are 6.2667, 5.1111, 3.6 and 3 for the advertisers in slots two to five (the top advertiser's bid only needs to exceed 6.2667), the resulting GSP payments are the same 1.88, 0.92, 0.36 and 0.12, every lower advertiser's envy for the slot above is exactly zero, and no advertiser can gain by moving to any other slot (the best deviation loses 0.08). If everyone bid truthfully under GSP, revenue would be 4.18, but truthful bidding is not an equilibrium: the top advertiser gains by shading, as the existing laboratory shows.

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

### The winner's curse: calibrated predictions are biased among winners

A model can be calibrated on a broad sample of impressions and still overpredict click rates on the impressions its auction selects. Consider a simplified auction with equal bids and equal underlying click rates, and suppose every estimate has independent Gaussian noise with mean zero and standard deviation $s$. The selected impression has the largest of the noisy estimates. Its expected error is therefore $s\mathbb E[\max_i Z_i]$, where the $Z_i$ are independent standard-normal variables. With more than one candidate and $s>0$, this is positive. For example, the maximum of two real numbers is their average plus half their absolute difference. The average error has expectation zero, while the mean absolute difference is positive. With heterogeneous true rates or bids the size and direction of a conditional calibration gap must be checked under the actual selection rule.

Let $\mathcal D$ be all information used by the auction to select a winner, including submitted bids if the rule uses them. If candidate $i$ has score $\widetilde p_i=\mathbb E[p_i\mid\mathcal D]$ and $J$ is the selected index determined by $\mathcal D$, then

```math
\mathbb E[p_J\mid\mathcal D]=\sum_i\mathbf1[J=i]\,\mathbb E[p_i\mid\mathcal D]=\widetilde p_J.
```

The selection indicators can leave the conditional expectation because they are known from $\mathcal D$. This result allows selection to depend on those scores and bids. A score based only on candidate $i$'s private features has the same guarantee if the other auction information adds nothing about $p_i$ after conditioning on those features. For example, independent priors with separate likelihoods can justify it in a toy model. Conditional independence of measurements given rates alone is insufficient if the rates themselves share an unknown market effect.

For a simple shrinkage calculation, model $u=\log p$ by a normal prior with mean $\mu$ and variance $\tau^2$, and observe $y=u+s\varepsilon$ for standard-normal noise $\varepsilon$. The negative log posterior is proportional, up to additive constants, to $(u-\mu)^2/(2\tau^2)+(u-y)^2/(2s^2)$. Collecting the quadratic and linear terms gives posterior variance $v=(1/\tau^2+1/s^2)^{-1}$ and posterior mean $m=v(\mu/\tau^2+y/s^2)$. Write $w=\tau^2/(\tau^2+s^2)$. Then $m=\mu+w(y-\mu)$ and $v=ws^2$. The mean on the original scale is $\mathbb E[e^u\mid y]=\exp(m+v/2)$ from the normal exponential moment. A noisier estimate has a smaller weight $w$ in the log-scale mean. The log-normal model is a toy approximation for a small rate because it assigns some mass above one. A probability model on $[0,1]$ is appropriate when that upper bound matters.

The laboratory has half of the ads established (log-scale error 0.15) and half new (error 0.6), with predictions calibrated over all ads (the predicted-to-true ratio over all ads is 1.000). Among winners, the ratio is 1.163 with two competitors, 1.380 with five, 1.867 with twenty and 2.777 with a hundred, and new ads win 96% of hundred-way auctions although they are no better on average. With posterior-mean scores the ratio among winners is 0.998 to 1.001 at every competition level, new ads win 2% of hundred-way auctions, and the true rate of the winner rises from 0.02873 to 0.03721. Three consequences matter in practice. Calibration must be monitored on **served** impressions, where a well-calibrated model shows exactly this over-prediction, and the correction should come from better shrinkage rather than from scaling everything down, which would also penalize the ads that were right. Prices inherit the bias, since an inflated $\hat p$ for the winner lowers its quality-weighted price $b_2q_2/q_1$ and an inflated competitor raises it. And shrinkage starves uncertain ads of impressions, which is the point of an explicit, logged exploration budget (see "Exploration and cold start"): uncertainty should earn impressions deliberately and measurably, not through an estimation artefact.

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

### Autobidding: why one multiplier is the whole policy, and what it costs the market

An autobidder maximizes an advertiser's value subject to constraints, not utility. Against a truthful auction, where winning auction $t$ costs the highest competing bid $c_t$ whatever one bids above it, the advertiser's problem with a budget $B$ and a target cost per acquisition $\tau$ (spend at most $\tau$ per expected conversion) is the linear program, after relaxing $x_t\in\lbrace0,1\rbrace$ to $[0,1]$,

```math
\max_x\sum_tv_tx_t\quad\text{subject to}\quad\sum_tc_tx_t\le B,\qquad\sum_tc_tx_t\le\tau\sum_tq_tx_t,
```

where $q_t$ is the predicted conversion probability and $v_t$ the value (for a conversion-maximizing advertiser, $v_t=q_t$). With multipliers $\lambda\ge0$ for the budget and $\mu\ge0$ for the target, the Lagrangian separates over auctions, and the optimal decision is to win auction $t$ exactly when $v_t+\mu\tau q_t\ge(\lambda+\mu)c_t$. In a truthful auction that decision is implemented by the bid

```math
b_t=\frac{v_t+\mu\tau q_t}{\lambda+\mu},
```

which for a conversion maximizer is a **uniform scaling** of the predicted value, $b_t=\kappa\thinspace q_t$ with a single $\kappa$. The whole autobidding policy reduces to estimating one or two dual variables, which is what the pacing controllers below do. This optimality of uniform bidding holds for truthful auctions (Aggarwal, Badanidiyuru and Mehta, 2019); in first-price auctions the bidder must also shade, and uniform scaling is no longer exactly optimal.

When every advertiser uses such a bidder, the market's efficiency is measured by **liquid welfare**, the total value advertisers would be willing to pay given their constraints, and the question is how far equilibria fall below the best allocation (the **price of anarchy**, PoA). The results are recent, and the following are taken from the papers' abstracts. Under VCG the PoA for value maximizers with return-on-spend constraints is 2, tight even with two bidders; Mehta (2022) gives a prior-free randomized truthful auction with PoA about 1.896 for two bidders and proves that no anonymous truthful auction can beat 2 as the number of bidders per query grows. Liaw, Mehta and Perlroth (2022) show that the first-price auction also has PoA exactly 2 and that a randomized non-truthful auction reaches 1.8 for two bidders; with budgets as well (2023), first-price has PoA up to $n$ without further assumptions and at most 2 when no single query's value exceeds a bidder's budget. Deng et al. (2023) study an advertiser buying through several platforms' autobidders and show that setting per-channel budgets can reach the global optimum while setting only per-channel return targets can be arbitrarily worse. Generative recommenders of the kind described in Chapter 78 are also being applied to ad retrieval (Xue et al., 2026). The practical reading is that automating bids does not make an auction efficient by itself: a factor of up to two in welfare is at stake in the mechanism design, and the constraint interface offered to advertisers matters.

### Practice with a price threshold and slate constraints

Three advertisers bid 4, 5 and 3 currency units per click. Their fixed quality scores are 0.5, 0.2 and 0.3. Their ranking scores are 2, 1 and 0.9. With no reserve, the threshold for the first advertiser to match the next score is $1/0.5=2$ units per click. This bid wins a tie only if the priority rule favors that advertiser. With discrete bids and an unfavorable tie rule, the winner must clear the threshold by one bid increment. A reserve can also raise the price. This example prices an unconstrained quality-weighted auction. [Edelman, Ostrovsky and Schwarz, Internet Advertising and the Generalized Second-Price Auction](https://doi.org/10.1257/aer.97.1.242).

Now suppose the two highest scores belong to different campaigns from the same advertiser. A policy allows at most one campaign per advertiser on the page. Keeping the top candidate and taking the highest eligible candidate from another advertiser gives a feasible two-ad slate for this example. If there are also category constraints, a greedy pass can miss the best feasible slate. For example, let the three scores be 10, 9 and 8. The first conflicts with the second by advertiser and with the third by category, while the second and third are compatible. Taking 10 first yields a total of 10, and choosing 9 and 8 yields 17. Decide how to price and evaluate the constrained allocation before carrying over the threshold formula from the first example.

## Budget pacing

Advertisers set daily or lifetime budgets and expect them to be spent smoothly over the period, not exhausted in the first hours (which loses evening traffic and often wastes money in lower-value early auctions) and not underspent. **Pacing** controls the rate of spend.

**Throttling** makes the campaign participate in only a fraction of eligible auctions, adjusting the fraction to track a target spend curve. **Bid modification** multiplies the campaign's bids by a pacing multiplier $m\in(0,1]$, so it wins fewer and cheaper auctions. Bid modification is generally more efficient, because it drops the auctions where the advertiser's value relative to price is lowest rather than random ones.

The target spend curve follows expected traffic (more spend at peak hours), not a uniform rate. A controller compares actual cumulative spend with the target and adjusts $m$. A **PID controller** uses the error $e_t$ (target minus actual spend), its integral and its derivative:

```math
m_{t+1}=m_t\cdot\exp\negthinspace\big(k_pe_t+k_i\textstyle\sum_{\tau\le t}e_\tau+k_d(e_t-e_{t-1})\big),
```

with gains tuned for stability. The laboratory compares unpaced and paced delivery.

**Pacing as optimization.** The advertiser's problem is to maximize total value $\sum_tv_tx_t$ over auctions $t$ (with $x_t=1$ if won) subject to total cost $\sum_tc_tx_t\le B$. Its Lagrangian relaxation with multiplier $\lambda\ge0$ decomposes into per-auction decisions: win auction $t$ if $v_t-(1+\lambda)c_t>0$, which in a second-price auction is achieved by bidding $v_t/(1+\lambda)$. The pacing multiplier is $1/(1+\lambda)$, the **dual variable** of the budget constraint: the shadow price of a unit of budget. Online primal–dual algorithms update $\lambda$ from observed spend, and this view connects pacing, autobidding with constraints, and constrained bandits.

**Distributed budget state.** Spend happens across thousands of servers and many regions, and must not exceed the budget by more than a small tolerance. A central counter updated per impression would be a bottleneck and a latency problem. Common designs distinguish the **budget ledger**, an accurate, durable record of spend computed from billing events (eventually consistent, minutes behind), from the **pacing estimator**, a fast approximate view used by servers; servers receive **budget tokens** (spend allowances) from a coordinator hierarchy and request more when exhausted, which bounds overspend to the outstanding tokens. Near the end of a budget, allowances shrink. Some overspend is usually tolerated and not billed (the platform absorbs it), which makes the tolerance a cost the platform pays for latency.

### Practice preserving the budget when the allocator is offline

A campaign has a budget of €1,000. The allocator durably grants €100 to each of four regions and reserves those funds in the central ledger. The €400 in grants is the amount committed to regions. It is not necessarily overspend, because the ledger has already charged it against the campaign's available quota. If the allocator becomes unavailable, a region can keep authorizing spends within its unused grant. It cannot safely decide that other regions' unspent money is available to it.

Assign each grant a durable identity and apply a repeated grant message only once. If a region restarts, recover its remaining grant before serving. Only reclaim a grant after it can no longer be spent and its final usage has been reconciled. For delayed billing, include authorization still outstanding for previously served impressions. Test a lost acknowledgement by applying the same grant twice in a replay, then verify that settled spend plus unsettled reservations never exceeds the budget. A separate policy may permit bounded temporary excess, but that bound must be stated and tested instead of being inferred from the size of the grants.

### Pacing algorithms compared, and overspend from delayed billing

The Lagrangian view says what pacing should converge to; three algorithms differ in how they get there. **Throttling** bids the full value in a random fraction $\theta$ of auctions, chosen to spend the budget; since participation is random, it buys a random sample of the affordable auctions. **Bid modification** bids $v_t/\lambda$ in every auction; it wins precisely the auctions with value-to-cost ratio $v_t/c_t\ge\lambda$, which is the greedy solution of the fractional knapsack problem and therefore optimal for the relaxed problem once $\lambda$ is the right multiplier. **Online dual descent** learns $\lambda$ from observed spend: with target spend per auction $\rho=B/T$, it updates

```math
\lambda_{t+1}=\max\big(0,\thinspace\lambda_t-\eta\thinspace(\rho-c_tx_t)\big),
```

lowering the multiplier (bidding more) when spend falls behind the target and raising it when spend runs ahead. Balseiro, Lu and Mirrokni (2020) show that this family (dual mirror descent, of which the update above is the subgradient case) is asymptotically optimal when auctions are independent and identically distributed and keeps a fixed competitive ratio against adversarial input (abstract); for i.i.d. input the shortfall against the best fixed multiplier grows like $\sqrt T$, so the loss per auction vanishes. The PID controller earlier in this section is a heuristic relative of the same update, acting on cumulative rather than instantaneous error.

The laboratory runs 200,000 auctions with correlated log-normal values and competing costs and a budget of 5% of the cost of winning everything. The offline optimum of the relaxed problem is 30,154 units of value. Uniform bidding with the best multiplier ($\lambda=2.124$) reaches 0.9999 of it; throttling at the rate that spends the budget reaches only 0.5715, because it spends half the budget on auctions with poor value per cost. Dual descent from $\lambda=1$ reaches 0.9667 with step 0.02, where the multiplier oscillates (2.95, 2.09 and 2.65 after each 50,000 auctions), 0.9956 with step 0.002 (2.18, 2.01, 2.22), and 0.9890 with step 0.0002, where it moves slowly away from the poor starting value and overspends early. The step size trades noise against adaptation speed, as in any stochastic approximation, and in production it is tuned against the traffic's daily pattern.

**Delayed billing** creates overspend that no controller sees in time. A cost-per-click campaign is billed when clicks arrive, after a delay, so when billed spend reaches the budget and serving stops, the clicks on impressions already served are still arriving. If spend accrues at rate $r$ and click delays are exponential with mean $D$, the expected spend in flight after serving for a time $t$ is $rD(1-e^{-t/D})$, close to $rD$ once $t\gg D$. The laboratory's campaign spends 50 per minute against a budget of 5,000: mean delays of 1, 10 and 60 minutes produce overspends of 49.3, 499.5 and 2,772, against predictions of 50, 500 and 2,776 (the last with the finite-time correction). The remedy is to pace and stop on **committed** spend, the expected cost $\hat p_{\text{click}}\times\text{CPC}$ of impressions already served, which is known at serving time, and to treat billed spend as the ledger that later reconciles it; the residual overspend is then the variance of clicks, not their delay, and the contract with advertisers states who absorbs it.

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

## Frequency, ad load, and user experience

**Frequency caps** limit how often a user sees an ad or campaign (for example, three times per day), because repetition yields diminishing returns and annoys users. Enforcing caps requires per-user, per-campaign counters read during the auction, with consistency issues similar to budgets; small violations are usually acceptable. Beyond hard caps, **fatigue** features (how many times the user has seen this ad, and how recently) enter the prediction models, which learn the declining response.

**Ad load**, the share of slots given to ads, trades revenue against user experience and long-term engagement. It is set by policy and experiments, often personalized (users who respond badly to ads see fewer), with rules for **spacing** (no two ads adjacent) and diversity (not the same advertiser repeatedly). The auction for a feed slot competes against the organic content the slot would otherwise show: an ad should be inserted only if its total value exceeds the **opportunity cost** of the organic item it displaces, including its predicted effect on the user's continued engagement.

## Exploration and cold start

New ads and advertisers have no history, so their predicted CTRs come from priors: the advertiser's other ads, the campaign's category, the creative's content features, and smoothed early observations (Chapter 73). Without exploration, a new ad whose prior is pessimistic never wins enough auctions to correct it. Exploration in ads is **expensive**, since an exploratory impression displaces a higher-expected-value ad and costs real revenue, so it is targeted: upper-confidence bonuses or Thompson sampling on uncertain CTR estimates for new ads, bounded by a small exploration budget, with **propensities logged** for unbiased learning. Pure exploration can hurt advertisers (spending their budget on poor placements) and users (showing irrelevant ads), so it is constrained to eligible, relevant contexts.

## Measurement: attribution and incrementality

A conversion after an ad click does not prove that the ad caused it: the user might have bought anyway. **Attribution** assigns conversions to ads by rules (last click, last touch, multi-touch with position-based or data-driven weights), which is necessary for billing and reporting but is not causal. **Incrementality** is the causal effect of showing the ad: the difference in conversion rate between users who saw it and comparable users who did not. It is measured by **randomized holdouts**: a random fraction of eligible users is withheld from the campaign, and the difference in conversion rates estimates the lift. **Ghost ads** (Johnson, Lewis and Nubbemeyer, 2017) improve precision by recording, in the control group, the impressions that would have been shown (the ad would have won the auction) and comparing users who would have seen the ad in both groups. **Uplift models** predict the incremental effect per user, and bidding on predicted uplift rather than predicted conversion avoids spending on users who would convert anyway, which conversion-optimized bidding systematically favours.

### A campaign can get more credit while causing fewer purchases

Two campaigns are evaluated on separate, comparable populations. For each campaign, randomly assign 1,000 users to be eligible for the ad and 1,000 to holdout. Each user has the same seven-day observation window. The numbers below count purchasers, regardless of which event an attribution system credits.

| Campaign | Purchasers with ad eligibility | Purchasers in holdout | Extra purchasers per 1,000 assigned |
| --- | ---: | ---: | ---: |
| A | 90 | 85 | 5 |
| B | 60 | 40 | 20 |

Campaign A has the higher purchase rate in its eligible group, $`90/1000=9\%`$. It also has a high baseline purchase rate. Subtracting the holdout gives $(90-85)/1000=0.5$ percentage points of measured lift. The same calculation gives $(60-40)/1000=2$ points for B. At 40 cents per assigned eligible user, each campaign costs 400 dollars in this exercise. Dividing by the estimated extra purchasers gives 80 dollars for A and 20 dollars for B. These are sample estimates. Report the uncertainty in lift before using the cost ratio, especially if plausible lift values include zero.

The difference measures assignment to ad eligibility. If only some assigned users receive an impression, the exposed users may differ from the unexposed users. Keep the assigned denominator for the policy comparison. In a shared auction, leaving one group out can also change the prices or ads seen by other groups. Decide whether the experiment can ignore that interaction, or whether the randomization unit needs to be a market or a time block.

```python
from fractions import Fraction

for eligible_purchasers, holdout_purchasers, expected in [(90, 85, 80), (60, 40, 20)]:
    incremental_purchasers = eligible_purchasers - holdout_purchasers
    assert Fraction(400, incremental_purchasers) == expected
```

## Experiments in a market

Ad experiments face interference through shared budgets and auctions. If a new model in the treatment arm makes a campaign win more auctions, it spends the campaign's budget faster, leaving less for the control arm; the treatment then looks better partly because it took budget from control, an effect that would disappear at full rollout. **Budget-split experiments** give each arm its own copy of every campaign's budget (split proportionally), so arms do not compete for the same budget. Auction-level effects (prices that depend on competitors' bids, which differ by arm) also interfere. **Switchback experiments** alternate the whole market between treatment and control over time intervals; **geographic experiments** assign whole markets. **Advertiser-side metrics** (cost per conversion, return on ad spend, delivery) and **user-side metrics** (engagement, ad hides) are measured alongside revenue. Offline, **auction replay** simulators re-run logged auctions with a new model or rule to estimate effects on prices and winners, with the caveat that advertisers' responses (rebidding) are not captured.

## Serving, billing, and integrity

The auction runs within a strict latency budget, tens of milliseconds within the page request. Prediction is batched over candidates; user features are fetched once per request and shared; ad-side computations are precomputed where possible (two-tower ad embeddings) though dynamic features (budget state, recent performance) prevent full precomputation. A **degraded path** exists for every dependency: if the main model fails, a simpler model or cached predictions with conservative calibration serve; if budget state is unavailable, the system serves cautiously (stops campaigns near their limits). Failing **open** for ads means serving no ads (losing revenue but not harming advertisers), which is often preferred to serving with broken pricing.

**Billing** must be exact. An impression is not necessarily a billable event (viewability standards, click validity), events are deduplicated by identifiers, invalid traffic (bots, click fraud, accidental clicks) is filtered before billing and before training, and refunds follow fraud detection after the fact (Chapter 81). Auction decisions are logged with all inputs and prices for **auditing** and **reproducibility**, since advertisers and regulators may ask why a price was charged. **Policy compliance** of ads (prohibited products, misleading claims, targeting restrictions for sensitive categories) is enforced by review pipelines that combine classifiers and human reviewers before ads go live.

## Marketplace dynamics

The ad system is a market whose participants respond to it. Advertisers adjust bids, budgets and creatives based on their results; model errors that consistently favour some advertisers change who participates; reserve prices change the bidder population. **Model bias can become market structure**: if a model underestimates CTR for new advertisers, they get poor results, leave, and the market concentrates. **Fairness among advertisers** does not mean equal exposure; it means accurate, calibrated predictions for each, consistent rules, and no systematic disadvantage to small or new advertisers beyond what their ads' quality warrants. Strategic behaviour includes bid shading, gaming of quality signals (clickbait creatives that inflate CTR), and collusion; monitoring and auction design must anticipate it.

## Worked design: a large-scale ads ranking system with pacing

*Framing.* Ads in a social feed, with CPM, CPC, CPA and value-optimizing campaigns. Objectives: long-term platform revenue with advertiser value (cost per conversion relative to targets, delivery) and user experience (ad hides, session continuation) as constraints.

*Scale.* One million feed ad-slot requests per second at peak; ten million active campaigns; each request evaluates a few thousand eligible candidates, pre-ranks to 200, and scores 200 with the main model; auction latency budget 50 ms.

*Prediction.* A multi-task model predicts click, conversion (entire-space formulation), conversion value and negative feedback, with user behaviour sequences, ad and advertiser embeddings, and context; trained continuously on impression logs with delayed-conversion handling; calibrated per segment by a calibration layer retrained hourly; monitored by predicted-to-actual ratios.

*Auction and pacing.* Scores combine eCPM with quality and user-cost terms; a second-price auction with quality-weighted pricing (or first-price with platform bidding agents, depending on the market); per-segment reserve prices; autobidding agents for CPA and value campaigns with dual-variable pacing updated every minute from a fast spend estimator, with hierarchical budget tokens bounding overspend; frequency caps and fatigue features.

*Allocation.* Ad load set per user cohort; ads inserted where total value exceeds the organic opportunity cost; spacing and diversity rules.

*Learning and measurement.* Exploration budget for new ads with logged propensities; attribution for billing and incrementality holdouts for measuring lift; budget-split A/B tests for model changes, switchbacks for auction rule changes.

*Failures.* Calibration fallback to the previous calibration layer; degraded model path; no-ads fallback; invalid-traffic filtering before billing and training; audit logs of every auction.

## Diagnoses

**CTR rose, revenue fell.** The new model ranks clickable but low-value ads higher (cheap clicks, low conversion), or its calibration shifted so that high-CPC advertisers lose auctions. Decompose revenue into impressions, eCPM and price per click by campaign type; check calibration by segment.

**Advertisers report rising cost per conversion with stable conversions.** Conversion predictions are overconfident for their segment, so their bids win expensive auctions, or attribution changed. Check predicted-to-actual conversion ratios with matured labels.

**Budgets exhaust by early afternoon.** The pacing controller underestimates later traffic (a seasonal change, a new placement) or reacts too slowly; the target curve and gains need updating, and spend should be compared with forecasted traffic.

**Under-delivery for new campaigns.** Cold-start predictions are too pessimistic and exploration too small; inspect priors and exploration allocation.

**Revenue rose in an A/B test but fell after launch.** Interference: the treatment took budget from control during the test. Use budget-split designs.

## Implementation laboratory

The laboratory compares GSP and VCG prices and incentives, simulates pacing, measures how miscalibration shifts auctions, and checks Myerson's reserve price.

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

The auction block shows that under GSP the top two advertisers pay more per impression than under VCG for the same allocation (0.40 against 0.28 for the top slot), and that the top advertiser raises its utility from 0.100 to 0.120 by bidding 3.5 instead of its value of 5 and taking the second slot, which is why GSP is not truthful. The pacing simulation shows an unpaced campaign exhausting its budget at minute 79, in the middle of the night, and missing all daytime and evening traffic, while the paced campaign spends the same budget across the whole day and obtains 4.7 times as much value per unit of spend, because the multiplier drops the auctions with the lowest value relative to price. Overestimating one segment's CTR by 30% raises its share of auctions won from 50% to 54% and slightly lowers the true expected value of the winning ads: the efficiency loss is small, but the transfer of wins and spend between advertisers is created entirely by miscalibration. The reserve-price simulation recovers Myerson's optimum.

## Interview questions with model answers

**"Why rank ads by bid times predicted CTR and not by bid?"** Because a high bid on an ad nobody clicks yields no revenue and harms users; expected revenue per impression is bid times click probability, and adding quality and user-cost terms protects long-term value.

**"Why is calibration more important than AUC for ads?"** Predictions are multiplied by bids to set ranks and prices, so their absolute values transfer money; AUC is blind to scale errors. Monitor predicted-to-actual ratios by segment.

**"How does budget pacing work?"** A controller adjusts a bid multiplier (or participation rate) so cumulative spend tracks a target curve that follows expected traffic; the multiplier is the dual variable of the budget constraint, and bid modification drops the least valuable auctions first.

**"Why can't you A/B test ad models with user-level randomization alone?"** Arms compete for the same budgets and auctions, so a treatment that spends faster takes budget from control; use budget-split, switchback or geographic designs.

**"What is the difference between attribution and incrementality?"** Attribution assigns observed conversions to ads by rule; incrementality is the causal lift, measured with randomized holdouts or ghost ads. Conversion-optimized bidding can spend on users who would convert anyway.

**"How do you handle a brand-new advertiser?"** Priors from creative content, category and similar advertisers, smoothed early estimates, and a bounded exploration budget with logged propensities.

## Hard interview questions with worked answers

**Q1 (pCVR definition). "A team multiplies predicted CTR by a conversion model's output to compute eCPM for CPA campaigns, and CPA advertisers' costs jump after a conversion-model release. What might be wrong?"** The new conversion model may predict conversion per impression rather than per click (for example, trained over all impressions with an ESMM-style head), so multiplying by pCTR counts the click probability twice and underestimates value, or, if the previous model was per impression and the new one per click, overestimates it. Check the definition of each head and the population it was trained on, verify calibration of the product against observed conversions per impression, and encode the semantics in the model's interface (a named field `p_conv_given_click`) so that the auction cannot combine incompatible quantities.

**Q2 (pacing failure). "A large retailer's budget runs out at 11:00 every day during a sales event. What is happening, and how do you fix it?"** The target curve assumes normal traffic, but during the event early-morning traffic and competition are unusually high, so spend runs ahead and the controller's multiplier does not fall fast enough, or the budget tokens distributed to servers allow large bursts. Fix: forecast the event's traffic shape for the target curve, raise the controller's responsiveness when spend deviates sharply, shrink token allowances when the remaining budget is small, and alert advertisers proactively with recommendations. Evaluate with replay of the event's logged auctions.

**Q3 (auction change). "Leadership asks whether moving from second-price to first-price auctions will raise revenue."** Revenue equivalence suggests that, with rational bidders and symmetric independent values, expected revenue is the same; in practice, outcomes depend on how bidders shade. With sophisticated autobidders, first-price auctions transfer the burden of estimating competitors' bids to bidders and can increase price volatility; with naive bidders who do not shade enough, revenue rises short-term and advertiser ROI falls, which drives advertisers away. Evaluate with switchback experiments across markets, measure advertiser ROI and retention as well as revenue, and provide bid-shading tools if adopting first price.

**Q4 (incrementality). "An e-commerce advertiser's conversion-optimized campaign shows a return on ad spend of 8, but a holdout test shows almost no lift. Explain."** Conversion-optimized bidding targets users most likely to convert, many of whom would convert without the ad (loyal customers, users already searching for the brand). Attributed conversions are high, but the incremental ones are few. Move bidding toward predicted uplift (the difference in conversion probability with and without the ad), measured with ongoing randomized holdouts, and report incremental return on ad spend to the advertiser.

**Q5 (winner's curse). "Our CTR model is calibrated on a random holdout, yet on served ads the observed CTR is 20% below prediction, and 40% below for ads less than a week old. Is the model broken?"** Not necessarily; this is the pattern selection produces. The auction serves the ads whose predictions are highest, which are disproportionately the ones whose errors are positive, so unbiased predictions are biased upward among winners, more so for noisy (new) ads and in auctions with more competitors. Check by comparing predicted-to-observed ratios on served impressions by competition level and by prediction uncertainty: the bias should grow with both. The fix is to score with posterior means, shrinking each prediction toward a prior in proportion to its uncertainty (by ad age, impression count or an ensemble's spread), which makes predictions calibrated after selection; do not scale all predictions down, which would penalize the established ads that were right. Then give new ads impressions through an explicit exploration budget with logged propensities, because shrinkage alone stops them from winning.

**Q6 (overspend). "CPC advertisers overspend their daily budgets by 15% on sale days but by 1% on ordinary days. Why, and what do you change?"** Clicks are billed when they arrive, after the impression. When billed spend reaches the budget and serving stops, clicks on already-served impressions keep arriving, and the expected spend in flight is the spend rate times the mean click delay. On sale days both rise, the rate because competition and traffic are higher and the delay because users browse longer before clicking, so the in-flight spend is a larger fraction of the budget. Pace and stop on committed spend (the predicted cost of impressions already served), slow down as the remaining budget approaches the expected in-flight amount, and reconcile against the billed ledger afterwards; report the residual overspend distribution, which should then reflect the randomness of clicks rather than their delay.

## Exercises

**Exercise 80.1.** Three advertisers bid per click 4, 3 and 2 with predicted CTRs 0.02, 0.04 and 0.03. Rank them by eCPM and compute the single-slot second-price payment per click of the winner.

*Solution.* eCPMs: 80, 120, 60, so advertiser 2 wins. It pays the minimum bid that keeps it first: $b\times0.04=4\times0.02=0.08$, so $b=2$ per click.

**Exercise 80.2.** A campaign's model predicts CTR 0.05 on traffic where the observed CTR is 0.04. With a CPC bid of 2, what eCPM is used, and what should it be?

*Solution.* $2\times0.05\times1000=100$ used; $2\times0.04\times1000=80$ correct. The campaign wins auctions it should lose and pays prices that reflect inflated scores.

**Exercise 80.3.** In the Lagrangian pacing formulation, the dual variable is $\lambda=0.25$. What multiplier is applied to bids, and what does $\lambda$ mean?

*Solution.* $1/(1+\lambda)=0.8$. $\lambda$ is the marginal value of one more unit of budget: relaxing the budget by one unit would increase the advertiser's attainable value by about 0.25 units.

**Exercise 80.4.** A holdout of 10% of eligible users shows a conversion rate of 2.0% against 2.3% in the exposed group. What is the incremental lift, and what fraction of the exposed group's conversions are incremental?

*Solution.* Lift is 0.3 percentage points, 15% relative; $`0.3/2.3\approx13\%`$ of the exposed group's conversions are incremental.

**Exercise 80.5.** Why does a treatment model that raises a campaign's win rate appear to raise revenue in a non-budget-split A/B test even if it would not at full rollout?

*Solution.* Both arms draw on the same budget. The treatment spends more of it on its traffic, and the platform's revenue in the treatment arm rises partly because control spends less; at full rollout, the budget limits total spend and the apparent gain disappears.

**Exercise 80.6.** Values are uniform on $[0,1]$ and there are three bidders. What is the equilibrium bid of a bidder with value 0.6 in a first-price auction, and what is the expected revenue of first- and second-price auctions?

*Solution.* $b(v)=\frac{n-1}{n}v=0.4$. Both auctions raise the expected second-highest value, $(n-1)/(n+1)=0.5$.

**Exercise 80.7.** Two slots have click rates 0.2 and 0.1; three advertisers have per-click values 6, 4 and 1. Compute the VCG payments and the lowest envy-free GSP bids of the second and third advertisers.

*Solution.* Slot 2: $(0.1-0)\times1=0.1$ per impression. Slot 1: $(0.2-0.1)\times4+0.1\times1=0.5$. In the lowest envy-free GSP equilibrium the second advertiser bids $0.5/0.2=2.5$ per click and the third bids $0.1/0.1=1$, so GSP payments are $0.2\times2.5=0.5$ and $0.1\times1=0.1$, equal to VCG.

**Exercise 80.8.** A conversion-maximizing autobidder faces a truthful auction and a target cost per acquisition of 20, with no binding budget. What bid should it place for an impression with predicted conversion probability 0.01?

*Solution.* With $v_t=q_t$ and only the target binding ($\lambda=0$), the bid is $(q_t+\mu\tau q_t)/\mu=q_t(\tau+1/\mu)$, a uniform scaling of $q_t$ that is never below $\tau q_t=0.2$. Bidding above 0.2 is consistent with the target because in a second-price auction the bidder pays the competing bid, often less than its own; the multiplier $\mu$ sets how far above, and the controller raises $\mu$ (bids less aggressively) as the realized cost per acquisition approaches 20.

## Supplementary cases from the first-edition handbook

The first-edition handbook's chapter "Ads, CTR/CVR Prediction, Auctions, and Marketplace Ranking" contained 38 further points, follow-up questions and failure cases whose key terms do not occur together elsewhere in this book. They are kept here in the handbook's wording, converted from its source by `tools/build_handbook_supplements.py`, as compact notes and drills; some restate ideas developed above in other words. Figures are illustrative assumptions, as everywhere in Parts XII to XVI.

**Selection Bias in CVR Models.** Suppose CVR model trains only on clicked ads. Then training distribution is $P(x\mid \mathrm{click}=1)$, not: P(x) over all impressions. But at serving time, we may want conversion probability for all candidate ads. This creates sample-selection bias. The model learns: $P(\mathrm{conversion}\mid \mathrm{click},x)$ only on the subset selected by both the old ranking system and user click behavior. This can make generalization difficult.

**Deep Funnel Modeling.** In commerce ads, you might model: P(click), P(add to cart), P(purchase), P(return).
Then final expected value might include all of them. For example:

```math
U_i = p_{\mathrm{purchase},i} \cdot \mathrm{value}_i - \lambda p_{\mathrm{return},i} \cdot \mathrm{cost}_i
```

This is more aligned than optimizing CTR alone. But every deeper label becomes sparser and more delayed. This is the classic trade-off:

```math
\text{deeper business signal} \leftrightarrow \text{sparser, delayed supervision}.
```

**User-Ad Interaction Features.** CTR often depends on cross features. Examples: user category affinity × ad category or query similarity to ad text. Simple independent user and ad embeddings may not capture all of this. A ranking-stage MLP or cross network can model richer interactions once candidate count is small.

**Auction Basics.** Suppose multiple advertisers compete for one slot. Advertiser i has value per click: $v_i$. They submit bid: $b_i$. Platform predicts $`q_i=\mathrm{pCTR}_i`$. A quality-adjusted rank score might be $r_i=b_iq_i$. The winner is $`i^*=\arg\max_i r_i`$. Pricing rule then determines how much the winner pays. The exact auction design varies by platform and objective.

**Why Calibration Affects Auction Fairness.** Suppose model overpredicts CTR for advertiser A by 2×. Then $b_A\hat p_A$ is inflated. A wins auctions it should not. Other advertisers lose traffic. User experience may degrade. Platform revenue may also decline if expected clicks do not materialize. Thus calibration errors create marketplace distortions.

**Slate-Level Utility.** For ad slate S:

```math
U(S) = \sum_{i\in S}u_i - \lambda \mathrm{redundancy}(S) - \gamma \text{user-harm}(S)
```

Selecting top K independent scores may not maximize this. A reranker can optimize slate-level constraints after individual scoring. This mirrors recommendation diversification.

**Conditional CVR Pitfall.** If CVR is $P(\mathrm{conversion}\mid \mathrm{click})$, and pCTR is calibrated on impressions, then $\mathrm{pCTR}\times \mathrm{pCVR}$ can estimate conversion per impression. But only if definitions, attribution windows, and conditioning are consistent. Mixing models trained under incompatible samples creates bias. This is a common conceptual trap.

**Pacing and Ranking Coupling.** Suppose high-quality campaign is ahead of budget pace. Its multiplier: $\alpha<1$. Effective score: $\mathrm{score} = \alpha b \mathrm{pCTR}$. Another campaign behind pace may have $\alpha>1$. Now ranking reflects both immediate impression value and future budget-delivery objectives. This coupling makes the online system dynamic.

**Metrics by Stakeholder.** Platform metrics: revenue, profit, latency. Advertiser metrics: ROI, conversion, budget delivery. User metrics: engagement, complaints, retention, ad load. Marketplace metrics: concentration, coverage, competition. A strong ads design monitors all four perspectives.

**Revenue per Mille.** Revenue per thousand impressions:

```math
\mathrm{RPM} = \frac{\mathrm{Revenue}}{\mathrm{Impressions}}\times1000
```

This is a useful aggregate monetization metric. But an RPM increase can hide user harm or advertiser degradation. No single monetization metric should define the whole system.

**Mixing CPC and CPA Campaigns.** Suppose one advertiser bids per click, another per conversion. To compare them, transform each into expected value per impression. CPC campaign: $`\mathrm{EV}_i = \mathrm{pCTR}_i b_i^{\mathrm{CPC}}`$. CPA campaign: $`\mathrm{EV}_j = \mathrm{pConv}_j b_j^{\mathrm{CPA}}`$. Then rank by comparable expected utility after adjustments. This is an elegant example of ML probabilities enabling heterogeneous economic mechanisms.

**Uncertainty in Rare Campaigns.** A new campaign may have uncertain CTR. Point estimate $\hat p=0.03$ but confidence interval is wide. Should it be ranked exactly like a mature campaign with same point estimate? For pure exploitation, yes. For learning, maybe not. Bandit-style uncertainty can encourage exploration. This is where Bayesian or uncertainty-aware modeling enters.

**Auction Manipulation.** Advertisers may alter creatives, bids, landing pages, or targeting to exploit model weaknesses. For example, clickbait creatives can raise CTR but harm conversion. That is why deeper-funnel quality and user-experience metrics matter. An ads system should be robust against optimizing the proxy. This is Goodhart's law in practice: when a measure becomes a target, it can cease to be a good measure. 

**Budget Exhaustion as Distribution Shift.** At 8 PM, many high-quality campaigns may have spent their budgets. Candidate distribution changes relative to morning. The ranking model must operate under varying campaign pools. A static offline test may not capture this. Time-of-day segmentation is important.

**Why Pure Bandit Exploration Can Be Dangerous.** Randomly exploring expensive or low-quality ads can hurt users and revenue. Exploration should be constrained to safe candidate pools. Use uncertainty-aware exploration, small traffic slices, or advertiser-specific exploration budgets. Production exploration is rarely unconstrained epsilon-greedy.

**Auction and Learning Coupling.** The auction determines exposure. Exposure determines training data. Training data updates CTR/CVR estimates. Those estimates change future auction allocation. So the loop is:

```math
\text{model} \rightarrow \text{auction} \rightarrow \text{exposure} \rightarrow \text{click/conversion} \rightarrow \text{training} \rightarrow \text{model}
```

This is a self-referential system. The statistical and economic layers cannot be designed independently.

**Uplift Modeling.** Uplift models estimate treatment effect heterogeneity. Some users are persuadable. Some will buy regardless. Some will never buy. Some may react negatively. Ads should ideally target users where $\tau(x)>0$. This can improve efficiency and reduce unnecessary ads. But training requires treatment/control data.

**Why CVR Can Waste Spend.** Suppose user A has $P(\mathrm{purchase}\mid \mathrm{ad})=0.9$ but: $`P(\mathrm{purchase}\mid \mathrm{no}~\mathrm{ad})=0.89`$. Incremental effect: 0.01. User B: 0.20 with ad and 0.05 without. Lift: 0.15. A pure CVR model prefers A. An incrementality model prefers B. This is a profound difference between predictive and causal targeting.

**Offline Forecast Model Versus Online Ranker.** The online ranker optimizes per-impression decision. Offline forecasting estimates aggregate future delivery. These are related but not identical tasks. Using one model for both may be convenient but can be suboptimal. A strong architecture separates decision-time and planning-time models when objectives differ.

**Reserve and Floor Optimization.** Platform may optimize reserve price. Higher reserve can increase price conditional on showing an ad but reduce fill rate. Expected revenue:

```math
\mathrm{Revenue}(r) = P(\text{auction clears}\mid r) \times E[\text{price}\mid \mathrm{clear},r]
```

There may be an interior optimum. This is a mechanism-design/control problem, not only ML prediction.

**Auction Winner Diversity.** If one advertiser wins nearly every impression, marketplace competition may weaken. This can happen if bids are high, model is biased, or budget constraints differ. Monitor advertiser concentration. However, enforcing diversity can reduce immediate expected value. Again, constraints must be justified by marketplace objectives.

**Why a Separate Auction Engine Helps.** The ML service can output predictions: pCTR,pCVR,quality. The auction engine applies bids, pacing, reserve prices, slot constraints, and pricing. This separation makes economic-policy changes possible without retraining the model. It also improves auditability. This is an excellent system-boundary decision.

**Advertiser Leakage Across Split.** Suppose evaluation randomly splits impressions. Same ad appears in train and test. That measures generalization to future impressions of known ads. If you care about new-ad cold start, create advertiser/ad-held-out evaluation too. As always:

**split design must match deployment question.**

**Auction-System Failure Scenario.** Suppose revenue drops 15%. Diagnostic decomposition:

```math
\mathrm{Revenue} = \mathrm{Impressions} \times \mathrm{FillRate} \times \mathrm{ExpectedRevenuePerFilledImpression}
```

Then decompose:

```math
\mathrm{ExpectedRevenue} \approx \mathrm{pCTR} \times \mathrm{CPC}
```

or deeper conversion value. Check whether traffic volume changed, fill rate changed, bids changed, pCTR calibration drifted, pacing suppressed campaigns, budget service failed, or auction pricing logic changed. Do not immediately blame model accuracy. This decomposition is a strong interview technique.

**Revenue Up, User Engagement Down.** Perhaps ad load increased or lower-quality ads displaced organic content. This may hurt long-term retention. Check user guardrails. A system optimizing only revenue can overfit short-term monetization.

**Revenue Up, Advertiser ROI Down.** The platform may be extracting more spend but delivering poorer conversions. Advertisers may eventually reduce budgets. This can be unsustainable. Marketplace health must be monitored.

**Budget Delivery Down.** Could be caused by lower predicted CTR, overly conservative pacing, candidate-retrieval failure, stricter policy, traffic decline, or higher competition. A good diagnostic framework traces:

```math
\mathrm{eligible}~\mathrm{opportunities} \rightarrow \mathrm{wins} \rightarrow \mathrm{clicks} \rightarrow \mathrm{spend}
```

Every funnel stage can fail.

**A Strong Amazon-Style Opening.** Suppose the interviewer asks: “Design a sponsored product ranking system.” A strong answer would sound approximately like: “I would separate behavioral prediction from auction policy. For each eligible ad I would estimate calibrated click and, where useful, conversion probabilities from user, query, product, advertiser, and context features. Because advertisers may bid under different objectives, I would convert those predictions into expected impression value, then let an auction/pacing layer apply bids, remaining budget, quality constraints, reserve rules, and frequency caps.” Then: “I would not train CVR naively only on recent clicked traffic without considering sample-selection bias and delayed labels. CTR and conversion heads can share representation, with conversion examples restricted to matured attribution windows. Because probabilities directly affect allocation and economics, I would monitor log loss and calibration by advertiser, placement, device, and campaign age in addition to AUC.” Then: “At serving time, candidate targeting should reduce the ad universe before expensive inference. Stable creative embeddings can be precomputed, while budget and pacing state must be fresh. The model service should batch candidate scoring, and auction logic should remain separately versioned so economic-policy changes do not require model retraining.” That is a strong system-design answer.

**Follow-Up: “Why Not Optimize Revenue Directly?”.** You can optimize revenue-related objectives, but direct historical revenue is confounded by old auction policy, bids, exposure, and budget constraints. Separating reusable behavior estimates such as pCTR/pCVR from the decision policy improves modularity and makes policy changes easier. If you train an end-to-end policy, you need stronger counterfactual/online-learning machinery. This is a nuanced answer.

**Follow-Up: “Why Not Use a Giant Transformer?”.** Because the ad auction is high-QPS and latency-sensitive. Most signal may come from structured categorical/history features. A large Transformer might be useful for creative text/image encoding or user-sequence representation, but these can often be precomputed or distilled. I would only put a large model directly on the critical path if measured quality gain justifies fleet cost and latency.

**Follow-Up: “A New Ad Has No CTR History.”.** Use content and advertiser/category features plus a smoothed prior. Give controlled exploration traffic to collect evidence. As impressions accumulate, posterior/empirical estimate becomes more ad-specific. This solves both statistical cold start and exploration.

**Follow-Up: “Predicted CTR Is Good Globally but One Advertiser Complains.”.** Check calibration and delivery by advertiser. Global errors may cancel. Inspect: $\frac{\mathrm{observed}}{\mathrm{predicted}}$ for that advertiser, its campaigns, placements, devices, and traffic mix. Check whether campaign is new or distribution shifted. Do not conclude the model is correct merely because global AUC and calibration look healthy.

**Follow-Up: “Campaign Spends Budget Too Early.”.** This is a pacing problem, not necessarily a ranking-model problem. Estimate expected future traffic and adjust pacing multiplier. Check whether pCTR or win-rate forecasts are miscalibrated. If they are correct, tune pacing controller. Separate prediction and control.

**Follow-Up: “Budget Service Is Down.”.** First decide contractual semantics. If overspend is unacceptable, fail closed or use conservative cached quotas. If bounded temporary overspend is acceptable, use stale local budget state with hard safety margin. The answer depends on consistency requirements, not ML. This is exactly the systems reasoning an interviewer wants.

**Follow-Up: “CTR Improves but Conversions Drop.”.** The model likely optimized click attractiveness rather than downstream value. Inspect: pCVR conditional on clicked traffic and conversion funnel. Use multi-task or expected conversion-value ranking. Check for clickbait creatives. Reconsider objective.

**Follow-Up: “Advertiser ROI Drops but Platform Revenue Rises.”.** That may be a short-term win but a long-term marketplace problem. Check advertiser retention, budget growth, and conversion efficiency. Potentially include advertiser value as constraint or long-term objective. The answer should acknowledge multi-sided marketplace effects.

**The Core Ads Equations to Remember.** CTR:

```math
\mathrm{pCTR}=P(\mathrm{click}\mid \mathrm{impression})
```

CVR:

```math
\mathrm{pCVR}=P(\mathrm{conversion}\mid \mathrm{click})
```

Conversion per impression:

```math
P(\mathrm{conv}\mid \mathrm{imp}) = \mathrm{pCTR}\times \mathrm{pCVR}
```

Expected CPC revenue:

```math
\mathrm{EV}=b_{\mathrm{CPC}}\times \mathrm{pCTR}
```

Expected CPA value:

```math
\mathrm{EV}=b_{\mathrm{CPA}}\times P(\mathrm{conv}\mid \mathrm{imp})
```

Calibration:

```math
P(Y=1\mid \hat p=p)\approx p
```

Budget-constrained decision:

```math
\max \sum_t \mathrm{value}(a_t) \quad \text{s.t.} \quad \sum_t \mathrm{cost}(a_t)\leq B
```

These few equations capture a large fraction of ads-system reasoning.

**The Most Important Conceptual Distinctions.** You should not confuse CTR with value. You should not confuse CVR with incrementality. You should not confuse prediction with policy. You should not confuse auction ranking with candidate targeting. You should not assume AUC is enough when probabilities drive money. You should not treat recent unconverted clicks as mature negatives. You should not ignore budget dynamics. You should not assume logged clicks are unbiased labels. You should not assume one-sided platform revenue is the only relevant objective. And above all:

**an ads system is an ML prediction system embedded inside an economic mechanism.**

That is what makes it different from ordinary ranking.

## Fundamentals and follow-up

### Ad budgets and pacing

**Fundamentals.** A campaign has a budget of 120 currency units for six hours. At a constant target spend rate, how much is planned per hour?

**Follow-up.** After three hours the campaign has spent 90 units. Set a new flat target for the remaining time and describe a controller for variable traffic.

### Worked solutions

**Fundamentals.** The planned spend rate is $120/6=20$ units per hour. This assumes a flat schedule.

**Follow-up.** Remaining budget is 30 units and remaining time is three hours, so the new flat rate is 10 units per hour. A pacing controller compares cumulative spend with the target curve and reduces eligibility or effective bids when spending runs ahead. With time-varying demand, revise the curve using forecast opportunities and keep a hard budget cap.

## Further reading

Benjamin Edelman, Michael Ostrovsky and Michael Schwarz, "Internet advertising and the generalized second-price auction" (American Economic Review, 2007), and Hal Varian, "Position auctions" (2007). Roger Myerson, "Optimal auction design" (1981). H. Brendan McMahan et al., "Ad click prediction: a view from the trenches" (KDD 2013), and Xinran He et al., "Practical lessons from predicting clicks on ads at Facebook" (2014). Xiao Ma et al., "Entire space multi-task model" (SIGIR 2018). Deepak Agarwal et al., "Budget pacing for targeted online advertisements at LinkedIn" (KDD 2014), and Santiago Balseiro and Yonatan Gur, "Learning in repeated auctions with budgets" (Management Science, 2019). Garrett Johnson, Randall Lewis and Elmar Nubbemeyer, "Ghost ads" (Journal of Marketing Research, 2017). Aranyak Mehta, "Online matching and ad allocation" (2013). Chapter 11 develops calibration, Chapter 31 bandits, and Chapter 96 experiments under interference. Roger Myerson, "Optimal auction design" (Mathematics of Operations Research, 1981), and Vijay Krishna, *Auction Theory* (2nd ed., 2010), for the single-item theory. Gagan Aggarwal, Ashwinkumar Badanidiyuru and Aranyak Mehta, "Autobidding with constraints" (WINE 2019); Aranyak Mehta, "Auction design in an auto-bidding setting: randomization improves efficiency beyond VCG" (WWW 2022); Christopher Liaw, Aranyak Mehta and Andres Perlroth, "Efficiency of non-truthful auctions under auto-bidding" (2022, and the 2023 budget-constrained sequel); Yuan Deng et al., "Multi-channel autobidding with budget and ROI constraints" (ICML 2023). Santiago Balseiro, Haihao Lu and Vahab Mirrokni, "The best of many worlds: dual mirror descent for online allocation problems" (Operations Research, 2023).

**Primary course material (Appendix E).** [D08: Recommendation and ranking systems papers](source:D08).
