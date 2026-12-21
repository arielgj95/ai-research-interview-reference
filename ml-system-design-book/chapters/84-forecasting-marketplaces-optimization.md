# Forecasting, ETA, pricing, marketplaces, and machine learning with optimization

A warehouse has to place an order before it knows how much customers will buy. The forecast is a description of possible demand. The order also depends on what happens if stock runs out, what unsold units cost, and whether the supplier can deliver more in time.

The same distinction appears in delivery promises, dispatch and pricing. Start with the choice the product makes. Then ask what uncertainty the model needs to describe and what the business pays when the choice is wrong.

## Forecast and decision are different problems

A forecast answers a statistical question: what is the distribution of demand for this product in this warehouse next week? A decision answers an operational one: how many units should be moved there today? They are not equivalent, because decisions have asymmetric costs. The connection is cleanest in the single-period **newsvendor** problem. A retailer orders $q$ units before observing demand $D$ with distribution $F$. Each unit of unmet demand costs $C_u$ (lost margin, lost customer), each unsold unit costs $C_o$ (holding, markdown, disposal). The expected cost is

```math
\mathbb E[\text{cost}(q)]=C_u\thinspace\mathbb E[(D-q)^+]+C_o\thinspace\mathbb E[(q-D)^+].
```

Its derivative with respect to $q$ is $-C_u\thinspace P(D>q)+C_o\thinspace P(D\le q)$, which is zero when

```math
F(q^\star)=\frac{C_u}{C_u+C_o},
```

the **critical fractile**. If a stockout costs four times as much as an excess unit, the optimal order is the 80th percentile of demand, not the mean or median. The model must therefore supply quantiles or a full predictive distribution, and a forecast that improves mean error while worsening the upper tail can make decisions worse. The laboratory measures the cost of ordering at the median instead of the critical fractile.

The general architecture has four layers: **data and state reconstruction** (what was known at each past decision time, including inventory, prices, exposure and promotions), **probabilistic forecasting**, **optimization** under constraints (capacity, budgets, transport, service levels), and **execution feedback** (what actually happened, which becomes the next training data). Keeping the layers separate allows business costs and constraints to change without retraining models, and allows each layer to be tested and versioned.

## Demand forecasting

### Defining the target

"Demand" must be defined precisely: units ordered (not shipped, not delivered), per product (or per variant), per location (warehouse, region, store), per time bucket (hour, day, week), for which horizon (tomorrow for replenishment, months for capacity planning). Returns, cancellations and fraudulent orders are excluded or modelled separately. Each decision needs forecasts at its own granularity and horizon: daily per warehouse per product for replenishment, weekly per region per category for labour planning, monthly per country for capacity.

### Censoring by stockouts

**Observed sales are censored demand.** When a product is out of stock, sales stop while demand continues, so naive training on sales teaches the model that demand drops when inventory runs out, and the next forecast orders less, which causes more stockouts: a vicious feedback loop. The data must record availability (in stock or not, by hour and location) so that censored periods are known. Approaches include excluding censored periods from training (simple, loses data and biases toward products that rarely stock out), **imputing** lost demand from the demand rate during in-stock hours, from search and page-view traffic (which continues during stockouts), or from substitution behaviour, and **censored likelihoods**: for a period in which sales $s$ hit the available inventory, the observation says only that demand was at least $s$, so it contributes $P(D\ge s)$ to the likelihood rather than $P(D=s)$, as in Tobit models and survival analysis. The laboratory shows that a censored likelihood recovers the true demand rate while the naive average of sales underestimates it. Imputed labels should be marked so that evaluation can segment them. Ranking and search exposure censor demand in a similar way: a product the search ranker stopped showing sells less, which is not a fall in interest.

### Probabilistic and intermittent demand

Demand forecasts should be distributions. **Quantile forecasts** are trained with the pinball loss for each required quantile (Chapter 74); separately trained quantiles can **cross** (a predicted 90th percentile below the 80th), which is fixed by monotone reparameterizations or post-hoc sorting. **Parametric distributions** fit the data's nature: Poisson or negative binomial for counts (the negative binomial allows variance above the mean, typical of demand), with the network predicting the parameters (as in DeepAR). Many products have **intermittent demand**: most days zero, occasional sales. Zero-inflated models and **Croston's method**, which forecasts the size of non-zero demands and the interval between them separately, handle this; aggregating to coarser time buckets also helps. Evaluation must use proper scoring rules for distributions (the continuous ranked probability score) or pinball losses at the quantiles that decisions use, plus coverage of prediction intervals.

### Hierarchies and coherence

Demand forms hierarchies: products within categories, warehouses within regions, days within weeks. Independently forecast levels are **incoherent**: item forecasts do not sum to the category forecast. Since decisions are made at several levels (item-level replenishment, category-level labour planning), forecasts should be reconciled. **Bottom-up** sums the lowest level, which is noisy for sparse items; **top-down** splits an aggregate by historical proportions, which misses item-level dynamics; **optimal reconciliation** (MinT, Wickramasuriya, Athanasopoulos and Hyndman, 2019) projects all base forecasts onto the coherent subspace with weights from the forecast error covariance, and typically improves accuracy at all levels. Temporal hierarchies (hours within days within weeks) are reconciled the same way.

### Global models

Classical forecasting fit one model per series (exponential smoothing, ARIMA). Retail catalogues have millions of series, most short and sparse, so modern systems train **global models** across all series: gradient-boosted trees on lagged features and covariates (which dominated the M5 forecasting competition), and neural sequence models (DeepAR, temporal fusion transformers, and pretrained time-series foundation models) that learn shared patterns and share statistical strength across products through embeddings and covariates. Global models handle new and sparse products far better than per-series models, at the cost of one large model whose errors are correlated across products.

### Covariates

Demand depends on **price** and **promotions** (planned in advance, so they are **known-future covariates** available for the forecast horizon), **holidays and events** (encoded as event-relative time: days before and after Black Friday), **weather** (forecasts are available as covariates; observed weather is not available for the future), **marketing**, **product lifecycle** (launch, maturity, decline), **substitution and cannibalization** (a promotion on one product reduces demand for its substitutes), and **leading indicators** such as search queries and page views. Two leakage traps are common: using a promotion's realized effect (its uplift) rather than its planned existence, and using covariates whose future values are not known at forecast time (realized weather, realized traffic). Every covariate must be classified as known in advance or observed only historically.

### Cold start

New products have no history. Forecasts come from similar products (by attributes, category, price band, and content embeddings), from **hierarchical priors** (shrinking toward the category's launch curve), and from early signals such as pre-orders, wish-list additions and page views, updated quickly as sales arrive. Launch forecasts carry wide uncertainty, which the inventory decision must respect.

### Metrics

**MAPE** (mean absolute percentage error) is undefined for zero demand and explodes for small values, so it is a poor metric for intermittent demand. **WAPE** (the sum of absolute errors divided by the sum of actual demand) is robust to zeros and weights items by volume, which suits operational planning, but hides errors on small items. **Bias** (the signed sum of errors) matters separately, since systematic over- or under-forecasting drives systematic overstock or stockouts. **Pinball loss** at decision quantiles, **interval coverage** (does the 90% interval contain the outcome 90% of the time?) and **sharpness** (narrow intervals given coverage) evaluate probabilistic forecasts. The most important metric is **decision-level cost**: run the inventory policy on the forecasts in a backtest and measure stockouts, holding cost and transfers. **Forecast value added** compares each component (a model, a human override) against a simple benchmark, which often reveals that manual adjustments add no value.

Backtesting must be temporal, reconstructing exactly what was known at each historical decision time (point-in-time covariates and inventory states, Chapter 72), with rolling origins across seasons.

## Inventory decisions

A **lead time** is the delay from placing an order to receiving it. For a fixed lead time of $L$ days, let $D_j$ be demand on day $j$ and let $D^{(L)}=\sum_{j=1}^L D_j$ be total demand before the delivery. Suppose the daily mean is $\mu$ and the daily variance is $\sigma^2$. Adding the means gives $\mathbb E[D^{(L)}]=L\mu$. The variance is

```math
\mathop{\mathrm{Var}}\nolimits (D^{(L)})=L\sigma^2+
2\sum_{1\le i< j\le L}\mathop{\mathrm{Cov}}\nolimits (D_i,D_j).
```

The second term comes from the two copies of each pairwise cross-product when the centered sum is squared. Independent demand makes these covariances zero, giving standard deviation $\sigma\sqrt L$. Choose a reorder level of $L\mu+z\sigma\sqrt L$, where $z=\Phi^{-1}(u)$ sets the target probability $u$ that demand fits in the available stock. Here $\Phi$ is the standard normal cumulative distribution function. The probability equals $u$ in the normal model with continuous stock and no other constraints. For a discrete inventory or nonnormal demand, estimate the appropriate demand quantile and account for rounding.

For a random integer lead time $L$ independent of independent, identically distributed daily demand, first condition on $L$. The conditional demand variance is $L\sigma^2$ and its conditional mean is $L\mu$. The law of total variance gives $\sigma^2\mathbb E[L]+\mu^2\mathop{\mathrm{Var}}\nolimits (L)$. If the same disruption increases both demand and delivery time, the independence assumption fails. Estimate their joint behavior before using that expression. Multi-echelon networks store goods at several levels. Their pooling benefit depends on how much the demands from distinct locations move together.

**Placement** decides how much of each product to hold in each warehouse to meet regional demand at low shipping cost and high delivery speed, subject to warehouse capacity, inbound and transfer capacity, and product handling constraints. It is a large linear or mixed-integer program whose inputs are demand distributions per region; scenario-based formulations sample demand scenarios from the forecast and optimize expected cost, and risk-averse formulations optimize a tail measure such as **conditional value at risk** to protect against bad scenarios. Service levels are differentiated: critical items (medical supplies, replacement parts) get higher targets than discretionary ones. Perishables and fashion items add obsolescence costs that shorten effective horizons.

### Risk pooling and what a service level means

Two results of inventory theory are asked about constantly. The first is **risk pooling** (Eppen, 1979). If $n$ locations each face demand with standard deviation $\sigma$ and pairwise correlation $\rho$, holding separate safety stocks for a cycle service level with normal quantile $z$ needs $nz\sigma$ in total, while one pooled stock (a central warehouse, or transshipment between locations) needs $z$ times the standard deviation of total demand,

```math
z\sigma\sqrt{n\big(1+(n-1)\rho\big)},
```

which is $z\sigma\sqrt n$ for independent demand (the "square-root law") and $nz\sigma$ when demand is perfectly correlated. The laboratory checks the formula by simulation: with $\sigma=30$ and a 95% target, pooling four independent locations needs 98.7 units instead of 197.4 (half), sixteen need 197.4 instead of 789.5 (a quarter); with correlation 0.3 the ratios are 0.69 and 0.59, and with correlation one pooling saves nothing; in every case the simulated service level of the pooled stock is 0.949 to 0.951. Pooling therefore pays most for products whose regional demands move independently (long-tail items, local tastes) and least for products driven by national events, which is why fulfilment networks centralize slow movers and distribute fast movers whose demand is large and predictable everywhere; the saving must be weighed against the longer delivery from a central location.

The second is the difference between service measures. The **cycle service level** is the probability of no stockout in a replenishment cycle, $P(D\le S)$ for an order-up-to level $S$; the **fill rate** is the fraction of demand served from stock, $1-\mathbb E[(D-S)^+]/\mathbb E[D]$, where $\mathbb E[(D-S)^+]=\sigma\big(\varphi(k)-k(1-\Phi(k))\big)$ with $k=(S-\mu)/\sigma$ for normal demand (the standard normal loss function). For demand with mean 100 and standard deviation 30, cycle service levels of 0.80, 0.95 and 0.99 correspond to fill rates of 0.9665, 0.9937 and 0.9990, because most stockouts are small. A target written as "95% in stock" must say which of the two it means, since they lead to very different stock levels, and the critical fractile of the newsvendor (which weighs the cost of each unit short) corresponds to neither exactly.

```python
import numpy as np
from scipy.stats import norm
# Risk pooling. n locations each face normal demand with sd 30 per period and pairwise correlation rho.
# Safety stock for a 95% cycle service level: separate stocks need n * z * sigma, a pooled stock
# z * sigma * sqrt(n (1 + (n - 1) rho)). Simulation checks the pooled stock's service level.
rp_rng = np.random.default_rng(8401)
z, sig = norm.ppf(0.95), 30.0
for rho in [0.0, 0.3, 1.0]:
    for n in [4, 16]:
        sep = n * z * sig; pooled = z * sig * np.sqrt(n * (1 + (n - 1) * rho))
        F = rp_rng.standard_normal((100_000, 1)); e = rp_rng.standard_normal((100_000, n))
        D = (sig * (np.sqrt(rho) * F + np.sqrt(1 - rho) * e)).sum(1)          # one-factor correlated demand
        print(f"rho={rho:.1f}, n={n:2d}: safety stock separate {sep:6.1f}, pooled {pooled:6.1f} "
              f"({pooled / sep:.2f} of separate); simulated pooled cycle service {np.mean(D <= pooled):.3f}")
# Cycle service level versus fill rate for one location with mean demand 100 and sd 30.
mu = 100.0
for csl in [0.80, 0.95, 0.99]:
    S_ = mu + norm.ppf(csl) * sig
    k = (S_ - mu) / sig; short = sig * (norm.pdf(k) - k * norm.sf(k))      # E[(D - S)^+], normal loss function
    print(f"cycle service {csl:.2f}: order-up-to {S_:.1f}, expected shortage {short:.2f} units, fill rate {1 - short / mu:.4f}")
```

### Practice with correlated demand and a stockout

Daily demand has standard deviation 15 units. The delivery takes four days and the target cycle service level is 97.5%. Independent normal daily demands give a standard deviation of $15\sqrt4=30$ units over those four days. The normal quantile is about 1.96, so the safety stock is 58.8 units before rounding. Now assume the four days instead have a joint normal distribution with correlation 0.5 for each pair. The six pairs each contribute covariance $0.5\cdot15^2$. The variance becomes $4\cdot15^2+2\cdot6\cdot0.5\cdot15^2=2250$. Safety stock rises to $1.96\sqrt{2250}\approx93$ units. The change comes entirely from simultaneous high or low demand across days.

On Monday the store sells its entire opening inventory of 12 units and records a stockout in the afternoon. Sales show that at least 12 units were demanded, but they do not reveal how many customers would have bought after the stockout. On Tuesday the store sells 12 and remains in stock. The same sales count carries different information. Retain the availability timeline, prices and promotions, any substitution signals, and the time when each observation became known. If a forecasting pipeline imputes Monday's demand, store the imputed value alongside the observed sales and the method version. Validate the method on comparable in-stock periods by hiding demand after a simulated stockout and comparing its estimates with the actual sales.

### Choose one more unit when demand is discrete

A shop sells either zero, one or two units tomorrow, with probabilities 0.2, 0.4 and 0.4. One unsold unit costs 2 dollars, and missing a sale costs 3 dollars. Assume no later restocking and no other costs. How many units should the shop order?

Start at zero. Ordering the first unit avoids a 3-dollar shortage cost when demand is at least one, an event with probability 0.8. If no one buys, it costs 2 dollars, which happens with probability 0.2. The expected change in loss is $2(0.2)-3(0.8)=-2$ dollars. Now consider the second unit. It sells only when demand is two. The change is $2(0.6)-3(0.4)=0$. Both one and two units minimize the expected loss. A third unit would always go unsold.

In general let $F(q)$ be the chance demand is at most the $q$ units already ordered. The change in loss from ordering one more is $c_oF(q)-c_u[1-F(q)]$, where $c_o$ is the cost of one surplus and $c_u$ is the cost of one missed sale. Add a unit while the change is negative, or equivalently while $F(q)< c_u/(c_o+c_u)$. Equality means the two adjacent orders tie. This is how the critical ratio gives an order in a discrete forecast. A service-level target such as “never stock out more than 5% of the time” adds a separate constraint.

```python
from fractions import Fraction

probs = [Fraction(1, 5), Fraction(2, 5), Fraction(2, 5)]
def expected_loss(order):
    return sum(prob * (2 * max(order - demand, 0) + 3 * max(demand - order, 0))
               for demand, prob in enumerate(probs))

assert [expected_loss(q) for q in range(4)] == [Fraction(18, 5), Fraction(8, 5),
                                               Fraction(8, 5), Fraction(18, 5)]
```

## Delivery-time prediction and promises

An online store shows a delivery promise ("arrives Thursday") on search results, product pages and checkout. The promise is a commitment that must be kept with high probability, and it affects conversion: faster promises sell more, broken promises cost refunds and trust. The relevant prediction is therefore a **distribution** of delivery time, and the promise is a quantile chosen by policy: promise the date by which delivery happens with, say, 95% probability. The key metric is **on-time rate**, $P(\text{actual}\le\text{promised})$, which should match the target across segments, together with promise speed (how fast the promises are), which trades against it.

**Decomposition** improves accuracy and debuggability. Delivery time is the sum of stages: order processing until the warehouse's cutoff, picking and packing (which depends on warehouse load), linehaul transport, sortation, and last-mile delivery (which depends on the carrier, the address type, weather and day of week). Each stage can be modelled with features specific to it (warehouse queue lengths and labour, carrier network status, regional disruptions), and their distributions combined (by simulation or convolution, accounting for correlations, since a storm delays several stages). **Cutoff times** create discontinuities: an order placed one minute after the warehouse's last pick wave ships a day later. **Queueing nonlinearities** make processing time explode near capacity, as in Chapter 69.

**Search-time versus checkout-time estimates.** Search results need a promise for hundreds of products per query within milliseconds, so they use coarse precomputed estimates by product, warehouse and delivery zone, cached and refreshed frequently. Checkout computes an authoritative promise for the specific order, choosing the fulfilment centre and shipping method, possibly reserving inventory and capacity. Inconsistency between the two (promising Thursday in search and Saturday at checkout) hurts trust and is tracked as a metric.

**Choosing the fulfilment centre** is an optimization, not a nearest-warehouse rule: the nearest centre may be congested or out of stock, and splitting a multi-item order across centres adds cost. A solver over the inventory graph chooses sources and routes that meet the promise at minimum cost, with machine learning supplying stage-time distributions. Language or neural models should not choose routes directly: the problem has hard constraints and an explicit cost structure that solvers handle exactly.

**Feedback and capacity.** Promises influence demand: promising one-day delivery raises orders, which raises warehouse load, which lengthens processing time, which breaks promises. **Capacity-aware promises** include the predicted load in the estimate and, when a warehouse approaches capacity, either lengthen promises or route orders elsewhere; the **shadow price** of capacity from the planning optimization quantifies the trade-off. Changes must be damped to avoid oscillation, where promises shorten when load is low, load rises, promises lengthen, load falls.

**Censoring and data.** Packages still in transit at training time have censored delivery times; survival models (Chapter 72) use them correctly, while training only on delivered packages biases estimates toward fast deliveries. Tail events (storms, carrier outages, peak season) are rare and important, so they are up-weighted or modelled with explicit disruption features, and **incident overrides** (manually lengthening promises in a region during a storm) are allowed through audited, expiring configuration rather than permanent code changes.

## Ride-hailing: ETA, dispatch, and dynamic pricing

Ride-hailing combines prediction and optimization in real time. **ETA prediction** estimates the time for a driver to reach a pickup and for a trip to complete. A routing engine computes shortest paths on a road graph with segment travel times from current and historical speeds; a machine-learned model then predicts the residual error of the routing estimate from features (time, location, traffic, events, the route's composition), which combines the physics of the road network with learned corrections (as in Uber's DeepETA). ETAs must be fast (millions of estimates per minute for dispatch candidates), so the model is small and the routing engine heavily optimized.

**Dispatch** matches riders to drivers. Greedy matching (each request gets the nearest available driver) is simple and suboptimal: matching the next request may need the driver just assigned. Systems **batch** requests over a short window (a few seconds) and solve an assignment problem (minimum-cost bipartite matching on predicted pickup ETAs, plus acceptance probabilities), which reduces total pickup time at the cost of a small delay. Matching also considers future supply: moving drivers toward areas of predicted demand.

**Dynamic pricing** (surge) balances supply and demand when requests exceed available drivers. Raising the price reduces demand (some riders wait or choose alternatives) and increases supply (drivers move to high-price areas and come online), restoring short ETAs. Its inputs are short-term forecasts of demand and supply per area, elasticities of riders and drivers, and constraints (caps, fairness, regulation). Pricing changes the data it learns from, so experiments use **switchbacks** (alternating treatment and control over time windows in a city) because user-level randomization interferes through the shared driver pool (Chapter 96).

### Dispatch: why batching beats greedy, and the wild-goose chase

Matching riders to drivers is an online bipartite matching problem in space, and the two simulations below make its trade-offs quantitative. Greedy dispatch assigns each request to the nearest free driver at once. It is myopic: the driver it takes may have been the only nearby one for the next request, and when few drivers are free, the nearest one is far. **Batching** waits a short window, accumulates requests, and solves a minimum-cost assignment (the Hungarian algorithm or an auction algorithm) between waiting riders and free drivers, which gives each match the benefit of choice on both sides at the cost of the waiting window. The laboratory simulates a 10 km city with 60 drivers at 0.5 km per minute and trips of 15 minutes on average. At 2.5 requests per minute, greedy dispatch gives a mean pickup time of 6.74 minutes and a mean rider wait (queueing plus pickup) of 9.28 minutes; batching every minute gives 3.62 and 4.31. At 3.5 requests per minute the difference becomes qualitative: greedy dispatch completes only 2.44 trips per minute with a mean pickup of 9.87 minutes and waits that grow without bound (108 minutes on average over the simulated ten hours), while batching every half minute completes 3.38 trips per minute with a 2.33-minute pickup.

The collapse of greedy dispatch is the **wild-goose chase** analysed by Castillo, Knoepfle and Weyl (2017). When idle drivers are scarce, each request is matched to a distant driver; the long pickup keeps that driver busy without carrying a passenger, which makes idle drivers scarcer still. A fluid model captures it. With $N$ drivers of whom $I$ are idle and spread over the city, the nearest idle driver is about $c/\sqrt I$ minutes away, so a trip occupies a driver for $c/\sqrt I+T$ minutes and the completion rate is

```math
Q(I)=\frac{N-I}{c/\sqrt I+T},
```

which is zero at both ends and peaks in between: too many idle drivers waste supply, too few waste it on pickups. With $N=60$, $c=10$ and $T=15$ the maximum is 2.83 trips per minute at 5.8 idle drivers (pickup 4.13 minutes); with one idle driver, pickup takes 10 minutes and throughput is 2.36 per minute, close to what the greedy simulation settled at. If demand $\lambda$ exceeds the maximum, no equilibrium exists: dispatch drains idle drivers and the system sits at long pickups. If demand is below it, there are two equilibria, and since idle drivers change at rate $Q(I)-\lambda$, the one with many idle drivers is stable and the one with few is unstable, a threshold below which the system falls into the chase. With demand $3.5\thinspace e^{-1.5(p-1)}$ per minute at price multiplier $p$, prices of 1.0 and 1.1 leave no equilibrium, the lowest multiplier with one is 1.142, and at 1.2 the stable equilibrium has 14.2 idle drivers and 2.65-minute pickups. This is the efficiency argument for surge pricing that is independent of revenue: raising the price when idle supply is scarce keeps the system out of the regime in which it completes fewer trips than it could, and capping pickup distance (refusing far matches) is the operational complement.

```python
import numpy as np
from scipy.optimize import linear_sum_assignment
# Dispatch: greedy versus batched matching. Riders appear uniformly in a 10 km x 10 km city; 60 drivers
# move at 0.5 km/min; a trip occupies the driver for its pickup time plus a trip time with mean 15 minutes,
# after which the driver is free at a uniform random point. Time advances in 3-second ticks. Greedy assigns
# each waiting rider, oldest first, to the nearest free driver at every tick; batching assigns every w
# minutes by a minimum-total-distance matching between waiting riders and free drivers.
dm_rng = np.random.default_rng(8403)
def dm_run(rate, w, T=600.0, n_drv=60, speed=0.5, dt=0.05):
    drv = dm_rng.uniform(0, 10, (n_drv, 2)); free_at = np.zeros(n_drv)
    t_arr = np.cumsum(dm_rng.exponential(1 / rate, int(rate * T * 1.3))); t_arr = t_arr[t_arr < T]
    pos = dm_rng.uniform(0, 10, (len(t_arr), 2)); waiting, pick, wait, nxt = [], [], [], 0
    every = max(1, int(round(w / dt)))
    for k in range(int(T / dt)):
        t = k * dt
        while nxt < len(t_arr) and t_arr[nxt] <= t: waiting.append(nxt); nxt += 1
        if k % every: continue
        free = np.flatnonzero(free_at <= t)
        if not waiting or not len(free): continue
        d = np.linalg.norm(pos[waiting][:, None] - drv[free][None], axis=2)
        if w > 0: pairs = list(zip(*linear_sum_assignment(d)))
        else:
            pairs, used = [], set()
            for i in range(len(waiting)):
                cand = [j for j in np.argsort(d[i]) if j not in used]
                if not cand: break
                pairs.append((i, cand[0])); used.add(cand[0])
        for i, j in pairs:
            rid, dr = waiting[i], free[j]; p = d[i, j] / speed
            pick.append(p); wait.append(t - t_arr[rid] + p)
            free_at[dr] = t + p + dm_rng.exponential(15.0); drv[dr] = dm_rng.uniform(0, 10, 2)
        served = {waiting[i] for i, _ in pairs}; waiting = [r for r in waiting if r not in served]
    return np.mean(pick), np.mean(wait), len(pick) / T
for rate in [2.5, 3.5]:
    for w in [0.0, 0.5, 1.0, 2.0]:
        p, wt, thr = dm_run(rate, w)
        print(f"{rate} riders/min, {'greedy' if w == 0 else f'batch {w:.1f} min':13s}: mean pickup {p:5.2f} min, "
              f"mean rider wait (queue + pickup) {wt:6.2f} min, trips per minute {thr:.2f}")
```

```python
import numpy as np
from scipy.optimize import brentq
# Fluid model of surge pricing (in the spirit of Castillo, Knoepfle and Weyl). N drivers; with I of them
# idle and spread over the city, the nearest one is about c / sqrt(I) minutes away; a trip occupies a driver
# for pickup plus T minutes. Trips completed per minute with I idle drivers: Q(I) = (N - I) / (c/sqrt(I) + T).
# Demand at price multiplier p: lam(p) = 3.5 * exp(-1.5 (p - 1)) riders per minute. Idle drivers change as
# dI/dt = Q(I) - lam: below the lower root idle drivers drain away; the upper root is stable.
sp_N, sp_c, sp_T = 60.0, 10.0, 15.0
Q = lambda I: (sp_N - I) / (sp_c / np.sqrt(I) + sp_T)
grid = np.linspace(0.01, sp_N - 0.01, 20_000); q = Q(grid); i_star = grid[np.argmax(q)]
print(f"maximum throughput {q.max():.2f} trips/min at {i_star:.1f} idle drivers (pickup {sp_c / np.sqrt(i_star):.2f} min)")
for I in [0.5, 2, 5, 10, 20, 40]:
    print(f"  idle drivers {I:4.1f}: pickup {sp_c / np.sqrt(I):5.2f} min, throughput {Q(I):.2f} trips/min")
lam = lambda p: 3.5 * np.exp(-1.5 * (p - 1))
for p in [1.0, 1.1, 1.2, 1.4]:
    L = lam(p)
    if L > q.max():
        print(f"price x{p:.1f}: demand {L:.2f}/min exceeds the maximum; idle drivers drain away and pickups lengthen")
    else:
        lo = brentq(lambda I: Q(I) - L, 0.01, i_star); hi = brentq(lambda I: Q(I) - L, i_star, sp_N - 0.01)
        print(f"price x{p:.1f}: demand {L:.2f}/min; unstable equilibrium at {lo:4.1f} idle (pickup {sp_c / np.sqrt(lo):5.2f} min), "
              f"stable at {hi:4.1f} idle (pickup {sp_c / np.sqrt(hi):4.2f} min)")
print(f"lowest price multiplier with an equilibrium: {1 + np.log(3.5 / q.max()) / 1.5:.3f}")
```

## Pricing and the elasticity problem

Price optimization needs the **demand curve**: how quantity responds to price. With linear demand $q(p)=a-bp$ and unit cost $c$, profit $(p-c)(a-bp)$ is maximized at

```math
p^\star=\frac{a+bc}{2b};
```

with constant elasticity $\varepsilon$ ($q\propto p^{-\varepsilon}$, $\varepsilon>1$), the optimal markup over cost is $p^\star=c\thinspace\varepsilon/(\varepsilon-1)$. Estimating $b$ or $\varepsilon$ is the hard part, because **price is endogenous** in observational data: prices are raised when demand is high (holidays, popular products) and lowered when it is low (clearance), so a regression of quantity on price finds that high prices coincide with high sales and estimates elasticity with the wrong sign or magnitude. Valid estimation uses **randomized price experiments** (where legal and acceptable), natural experiments, instrumental variables (cost shocks that move prices without affecting demand), or careful controls; the laboratory shows naive regression reversing the sign of the price effect. Pricing systems also face constraints from regulation (price discrimination rules), fairness and customer perception, competitor responses, and the long-term effects of discounting on reference prices.

### Identifying elasticity: instruments and experiments

Endogeneity has a precise form. Write demand as $\log q=a-\varepsilon\log p+u$, where $u$ collects everything else that moves demand (season, a competitor's stockout, a viral review). If the seller sets prices partly in response to $u$, then $\log p$ and $u$ are correlated, and least squares estimates $\varepsilon-\mathrm{Cov}(\log p,u)/\mathrm{Var}(\log p)$ instead of $\varepsilon$: raising prices when demand is strong makes demand look less sensitive to price than it is. An **instrumental variable** $c$ is a source of price variation that affects demand only through the price (the exclusion restriction) and is uncorrelated with $u$, such as a supplier-cost shock, a tax change or a currency movement for an imported good. Two-stage least squares regresses $\log p$ on $c$, then $\log q$ on the fitted prices, using only the variation the instrument causes; with one instrument the estimate is $\mathrm{Cov}(\log q,c)/\mathrm{Cov}(\log p,c)$. The laboratory sets $\varepsilon=2$ and lets prices respond to demand: least squares estimates 1.12, two-stage least squares 2.03 with a strong instrument (first-stage $F$ statistic 4,867). When the instrument moves prices twenty times less ($F=4.3$), the two-stage estimate is 3.13, a reminder that a weak instrument trades bias for noise and that first-stage strength must be reported (a common rule of thumb asks for $F$ above 10). The cleanest instrument is the platform's own **randomized price test**, which makes the price exogenous by construction; its limits are ethical and legal constraints on charging different customers different prices, interference when customers see each other's prices, and the short horizon over which an experiment measures a response that may grow as customers learn.

```python
import numpy as np
# Price elasticity by instrumental variables. log q = a - eps * log p + u, with eps = 2. The seller raises
# prices when unobserved demand u is high (endogeneity); prices also move with a supplier-cost shock c
# that affects demand only through the price (the instrument). OLS of log q on log p is biased; two-stage
# least squares uses only the price variation driven by c.
iv_rng = np.random.default_rng(8404)
iv_n, eps = 5_000, 2.0
u = 0.3 * iv_rng.standard_normal(iv_n); c = 0.2 * iv_rng.standard_normal(iv_n)
logp = 0.5 * u + 0.8 * c + 0.05 * iv_rng.standard_normal(iv_n)
logq = 3.0 - eps * logp + u + 0.1 * iv_rng.standard_normal(iv_n)
X = np.c_[np.ones(iv_n), logp]
ols = np.linalg.lstsq(X, logq, rcond=None)[0]
Z = np.c_[np.ones(iv_n), c]
p_hat = Z @ np.linalg.lstsq(Z, logp, rcond=None)[0]                 # first stage
tsls = np.linalg.lstsq(np.c_[np.ones(iv_n), p_hat], logq, rcond=None)[0]
first_F = (np.corrcoef(c, logp)[0, 1]**2) * (iv_n - 2) / (1 - np.corrcoef(c, logp)[0, 1]**2)
print(f"true elasticity {eps:.2f}; OLS estimate {-ols[1]:.2f}; 2SLS estimate {-tsls[1]:.2f}; first-stage F {first_F:,.0f}")
# A weak instrument: the cost shock moves prices 20 times less.
logp_w = 0.5 * u + 0.04 * c + 0.05 * iv_rng.standard_normal(iv_n)
logq_w = 3.0 - eps * logp_w + u + 0.1 * iv_rng.standard_normal(iv_n)
p_hat_w = Z @ np.linalg.lstsq(Z, logp_w, rcond=None)[0]
tsls_w = np.linalg.lstsq(np.c_[np.ones(iv_n), p_hat_w], logq_w, rcond=None)[0]
r = np.corrcoef(c, logp_w)[0, 1]
print(f"weak instrument: 2SLS estimate {-tsls_w[1]:.2f}; first-stage F {r**2 * (iv_n - 2) / (1 - r**2):,.1f}")
```

## Machine learning with optimization

The pattern **predict, then optimize** runs through this chapter: models produce distributions or point estimates, and an optimizer makes decisions subject to constraints. Several design principles recur. **Feed the optimizer what it needs**: quantiles for service-level decisions, scenarios for stochastic programs, expected values only when costs are linear and symmetric. **Evaluate the whole chain**: a forecast is better only if the decisions made from it are better in a backtest of the optimizer. **Decision-focused learning** trains models with a loss that reflects downstream decision cost (by differentiating through the optimizer or using surrogate losses), which can improve decisions when model capacity is limited, at the cost of complexity. **Keep constraints in the optimizer**, not in the model: capacity, budgets and service rules are exact and change independently. **Version snapshots together**: the forecast, the optimizer configuration and the constraints used for each decision, so decisions can be reproduced and audited. **Plan for staleness**: if the forecast job is late, use the previous forecast with an explicit age limit; if real-time state is missing, decide in advance whether stale state is safe. **Solver latency** matters for online decisions; large programs are solved offline, and online decisions use their dual prices (shadow prices) or precomputed policies.

**Nowcasting and shocks.** Short-horizon decisions benefit from fast signals (live orders, search traffic, social trends) that update the forecast within hours. A **shock detector** compares recent actuals with the forecast's intervals and flags sustained deviations (a viral product, a supply disruption), triggering faster re-forecasting or human review, with the open question of whether the shock persists, which determines how much the long-horizon forecast should move.

### Predict, then optimize: when forecast accuracy and decision quality part ways

Whether a better forecast gives a better decision depends on how the decision uses it. If the cost of a decision is linear in the uncertain quantity, as when revenue is price times demand with no capacity limit, then the expected cost depends on the forecast distribution only through its mean, and the best point forecast under squared error is exactly what the decision needs. When the cost is nonlinear, as with the newsvendor's asymmetric penalty, a capacity constraint or a service-level promise, the decision depends on a quantile or on the whole distribution, and forecasts with the same mean squared error can lead to different costs. The laboratory makes this concrete with three forecasts of the mean demand that all have mean squared error 100: unbiased with noise of standard deviation 10, biased by $+10$, and biased by $-10$. A newsvendor with underage cost 4 and overage cost 1 who orders the forecast plus $z\sigma$ incurs expected costs of 31.376, 30.947 and 31.909 respectively (27.949 with a perfect mean): the forecast that errs toward the cheaper mistake is best, although the accuracy metric cannot tell them apart. Ordering with the total uncertainty $\sqrt{\sigma^2+10^2}$ instead of $\sigma$ lowers the unbiased forecaster's cost to 31.256, which shows the other half of the lesson: the decision must use the forecast's uncertainty, not just the demand's.

These observations motivate **decision-focused learning**. Elmachtoub and Grigas (2017, 2022) define the "smart predict-then-optimize" loss of a forecast as the excess cost of the decision it induces over the decision a perfect forecast would induce, for optimization problems with a linear objective, and derive a convex surrogate (SPO+) that can be trained by gradient methods; they show it is consistent with the decision loss under conditions they state. In practice the simpler steps come first: evaluate forecasts with the decision's own cost on a backtest (the "evaluate the whole chain" principle above), supply quantiles or scenarios rather than means where costs are asymmetric, and check that the forecast's uncertainty is calibrated, since an overconfident distribution is a biased input to every quantile decision.

```python
import numpy as np
from scipy.stats import norm
# Equal forecast error, unequal decision cost. Demand D = mu + sigma * eps with sigma = 20; the newsvendor
# orders q = forecast + z * sigma with z for the critical fractile 0.8 (C_u = 4, C_o = 1). Three point
# forecasts with the same mean squared error 100: unbiased with noise sd 10; biased +10; biased -10.
# Last row: the unbiased forecaster, ordering with the total uncertainty sqrt(sigma^2 + 10^2) in place of sigma.
po_rng = np.random.default_rng(8402)
po_n, po_sig, Cu, Co = 400_000, 20.0, 4.0, 1.0
mu = po_rng.uniform(80, 120, po_n); D = mu + po_sig * po_rng.standard_normal(po_n)
z = norm.ppf(Cu / (Cu + Co))
f_noisy = mu + 10 * po_rng.standard_normal(po_n)
for name, f, s in [("unbiased, noise sd 10", f_noisy, po_sig), ("bias +10", mu + 10.0, po_sig),
                   ("bias -10", mu - 10.0, po_sig), ("perfect mean", mu, po_sig),
                   ("unbiased, total sd", f_noisy, np.hypot(po_sig, 10.0))]:
    q = f + z * s
    cost = Cu * np.maximum(D - q, 0) + Co * np.maximum(q - D, 0)
    print(f"{name:22s}: MSE of the mean forecast {np.mean((f - mu)**2):6.1f}; newsvendor cost {cost.mean():6.3f}")
```

### Research state, 2023–2026

Two developments matter here; the claims are taken from the papers' abstracts (checked 17 November 2026). **Time-series foundation models** pretrained on large corpora of series forecast new series without training: Das et al. (2023, TimesFM) report zero-shot accuracy close to supervised models trained on each public data set, and Ansari et al. (2026, Chronos-2) extend the Chronos family to multivariate series and heterogeneous covariates, inferring relationships among series and external drivers from context. For a retailer these are strongest where history is short (cold-start products, new regions) and as baselines; the reasons to keep a global model trained on the platform's own data are known-future covariates (planned prices and promotions), censoring by stockouts, which a generic model does not know about, and the need for calibrated quantiles at the decision's critical fractile, which must be checked on the platform's backtests rather than assumed from benchmarks. In **ETA**, Hu et al. (2022, DeeprETA) describe Uber's system in which a deep residual network corrects the routing engine's estimate, the routing-plus-residual design described above, and report lower mean and median absolute errors offline and online than the naive routing estimate and competing regression models.

## Worked design: demand forecasting and inventory placement

*Framing.* Place inventory for millions of products across a national network of fulfilment centres to minimize expected stockout costs, holding costs and transfer costs, subject to capacity, with differentiated service levels.

*Forecasting.* A global gradient-boosted model and a neural sequence model forecast daily demand per product and region over a 1–8-week horizon, as quantiles (10th to 99th percentile) or negative-binomial parameters, with known-future covariates (planned prices, promotions, holidays) and observed history (sales with censoring flags, page views, search queries). Stockout periods are treated with a censored likelihood and imputation from traffic. Cold-start products use content embeddings and category launch curves. Forecasts are reconciled across product, category and region hierarchies. Evaluation uses rolling-origin backtests with pinball loss and coverage per quantile and, crucially, inventory-cost backtests through the placement optimizer.

*Optimization.* A daily scenario-based linear program allocates inbound inventory and transfers across centres, using demand scenarios sampled from the forecast distributions, warehouse capacity constraints, transport costs and lead-time distributions, with service-level targets differentiated by product class. Shadow prices of capacity inform promises and procurement.

*Feedback.* Sales, stockouts, transfers and promise outcomes are logged with the forecast and decision versions; forecast bias and coverage are monitored by region and category; a shock detector triggers re-forecasts for products whose demand deviates from the intervals.

## Worked design: delivery promises

*Framing.* Show a delivery date in search, product pages and checkout that is met 95% of the time overall and in every major segment, while being as fast as possible.

*Architecture.* Stage models (processing time given warehouse load and cutoffs, linehaul, sortation, last mile by carrier and zone) predict distributions, combined by simulation with correlated disruption factors. A search-time service serves precomputed promises by product, centre and zone from a cache refreshed every few minutes; checkout calls the fulfilment solver, which chooses sources and methods and returns an authoritative promise, reserving capacity. Promises are quantiles chosen by policy per segment, tuned to the on-time target.

*Learning and monitoring.* Survival models trained on delivered and in-transit packages; quantile coverage and on-time rates monitored by region, carrier and product type; search-versus-checkout consistency tracked; incident overrides with expiry and audit; capacity-aware adjustments damped to avoid oscillation.

## Implementation laboratory

The laboratory checks the newsvendor quantile, recovers demand under stockout censoring, trains quantile models for delivery times, and shows the endogeneity bias in price elasticity.

```python
import numpy as np
from scipy import stats, optimize
rng = np.random.default_rng(16)

# 1. Newsvendor: order at the critical fractile Cu / (Cu + Co) vs at the median.
Cu, Co = 8.0, 2.0                                    # underage cost 4x overage cost
demand = rng.negative_binomial(5, 5 / (5 + 40), 200_000)   # mean 40, overdispersed
def cost(q):
    return np.mean(Cu * np.maximum(demand - q, 0) + Co * np.maximum(q - demand, 0))
q_star = np.quantile(demand, Cu / (Cu + Co)); q_med = np.median(demand)
grid = np.arange(0, 150); best = grid[np.argmin([cost(q) for q in grid])]
print(f"critical fractile {Cu / (Cu + Co):.2f}: order {q_star:.0f}, cost {cost(q_star):.2f}; "
      f"median order {q_med:.0f}, cost {cost(q_med):.2f}; brute-force optimum {best}")
assert abs(best - q_star) <= 1
```

```python
# 2. Stockout censoring: daily Poisson demand with rate 20; inventory sometimes runs out.
true_rate, days = 20.0, 2_000
demand = rng.poisson(true_rate, days)
stock = rng.integers(10, 35, days)
sales = np.minimum(demand, stock); censored = demand >= stock      # sold out: demand >= sales
naive = sales.mean()
def neg_loglik(log_rate):
    lam = np.exp(log_rate)
    ll = stats.poisson.logpmf(sales[~censored], lam).sum() + stats.poisson.logsf(sales[censored] - 1, lam).sum()
    return -ll
mle = np.exp(optimize.minimize_scalar(neg_loglik, bounds=(0, 5), method="bounded").x)
print(f"true demand rate {true_rate}; naive mean of sales {naive:.2f}; censored MLE {mle:.2f}; "
      f"days sold out {censored.mean():.0%}")
```

```python
# 3. Delivery-time quantiles: gradient boosting with pinball loss; coverage of the 95th percentile.
from sklearn.ensemble import GradientBoostingRegressor
n = 12_000
load = rng.uniform(0, 1, n); distance = rng.uniform(1, 1000, n); after_cutoff = rng.random(n) < 0.3
base = 1 + distance / 400 + 1.0 * after_cutoff + 2.0 * np.maximum(load - 0.8, 0) / 0.2
days = base + rng.gamma(2, 0.3 + 0.5 * load, n)                   # right-skewed, wider when loaded
X = np.column_stack([load, distance, after_cutoff])
tr, te = slice(0, 9_000), slice(9_000, None)
q95 = GradientBoostingRegressor(loss="quantile", alpha=0.95, n_estimators=300, max_depth=3).fit(X[tr], days[tr])
mean = GradientBoostingRegressor(loss="squared_error", n_estimators=300, max_depth=3).fit(X[tr], days[tr])
for name, m in [("95th-percentile model", q95), ("mean model", mean)]:
    on_time = np.mean(days[te] <= m.predict(X[te]))
    print(f"promise = {name:22s}: on-time rate {on_time:.3f}, mean promised days {m.predict(X[te]).mean():.2f}")
high = load[te] > 0.8
print(f"on-time rate of the quantile model under high load {np.mean(days[te][high] <= q95.predict(X[te][high])):.3f}")
```

```python
# 4. Price elasticity: prices are set higher when demand is high (endogeneity).
n = 5_000
demand_shock = rng.normal(0, 0.5, n)                       # seasonality the analyst does not observe
log_price = 3.0 + 0.6 * demand_shock + rng.normal(0, 0.1, n)   # pricing team raises prices in high-demand periods
true_elasticity = -2.0
log_q = 6.0 + true_elasticity * (log_price - 3.0) + 1.5 * demand_shock + rng.normal(0, 0.2, n)
naive = np.polyfit(log_price, log_q, 1)[0]
# Randomized experiment: prices perturbed at random, independent of demand.
log_price_rct = 3.0 + rng.normal(0, 0.1, n)
log_q_rct = 6.0 + true_elasticity * (log_price_rct - 3.0) + 1.5 * demand_shock + rng.normal(0, 0.2, n)
rct = np.polyfit(log_price_rct, log_q_rct, 1)[0]
print(f"true elasticity {true_elasticity}; naive observational estimate {naive:.2f}; randomized estimate {rct:.2f}")
for eps in [abs(rct), 2.0]:
    print(f"optimal markup over cost with elasticity {eps:.2f}: {eps / (eps - 1):.2f}x")
```

The newsvendor block confirms that the brute-force optimal order (55 units) equals the 80th percentile of demand, and that ordering at the median (37) raises the expected cost by 42% when stockouts are four times as costly as excess. The censoring block shows the naive average of sales (17.3) underestimating the true demand rate of 20 because 45% of days sold out, while the censored likelihood recovers it (19.95). The 95th-percentile model is met 94.5% of the time overall and 93.3% under high load, close to target, while promising the predicted mean would be met only 60% of the time (more than half, because the delivery-time distribution is right-skewed, so its mean exceeds its median). The pricing block shows endogeneity reversing the sign of the estimated elasticity (+0.24 instead of −2), which would lead a naive optimizer to raise prices indefinitely, while randomized prices recover the true value (−1.95) and a sensible markup.

## Interview questions with model answers

**"Why predict quantiles instead of the mean for inventory?"** Because costs are asymmetric; the newsvendor solution orders at the quantile $C_u/(C_u+C_o)$ of demand, which can be far from the mean.

**"Why can't you train a demand model on sales?"** Sales are censored by stockouts and by exposure; training on them teaches the model that unavailability means low demand, which causes more stockouts. Record availability and use censored likelihoods or imputation.

**"Why is MAPE a bad forecast metric for retail?"** It is undefined or explosive for zero and small demands, which dominate retail catalogues; use WAPE, bias, pinball loss and decision cost.

**"How do you choose the delivery date to show a customer?"** Predict the delivery-time distribution, decomposed by stages, and promise the quantile that meets the on-time target; validate coverage by segment and keep search-time and checkout-time promises consistent.

**"How do you estimate price elasticity?"** With randomized price variation or valid instruments; observational regressions are biased because prices respond to demand.

**"Why batch rider requests before matching?"** A short batching window allows global assignment that reduces total pickup time compared with greedy nearest-driver matching.

## Hard interview questions with worked answers

**Q1 (feedback loop). "Each time a product stocks out, next week's forecast drops, and the product stocks out again. Explain and fix."** The forecast trains on sales, which are capped by inventory during stockouts, so it learns lower demand; the replenishment system orders less; the product stocks out sooner. Record hourly availability; exclude or properly censor stockout periods; impute lost demand from traffic and in-stock rates; monitor forecast bias specifically on items with recent stockouts. Evaluate with inventory-cost backtests that include the feedback.

**Q2 (promises). "On-time delivery fell from 96% to 89% during peak season although the ETA model's mean absolute error barely changed. Why?"** Mean error is dominated by typical deliveries; on-time rate depends on the tail. During peak, variance grows (warehouse congestion, carrier delays) while the model's quantiles, trained mostly on normal periods, did not widen enough, and capacity-aware adjustments may have been absent. Monitor quantile coverage by period and load, train with load and peak features and up-weighted peak data, add capacity-aware promise lengthening, and use audited overrides during disruptions.

**Q3 (hierarchy). "Store-level forecasts summed to the regional level disagree with the regional forecast by 15%. Which do you trust?"** Neither by default. Aggregated forecasts are usually more accurate at their own level, while bottom-up sums accumulate store-level bias and noise. Reconcile with an optimal reconciliation method that uses error covariances, which typically improves both levels, then check bias at each level in backtests; a persistent 15% gap usually indicates a systematic bias in store forecasts (for example, censoring not handled at store level).

**Q4 (pricing). "A pricing model recommends raising prices across a category because historical data show higher prices with higher sales. Respond."** That correlation is driven by endogeneity: prices were raised in peak periods when demand was high anyway. Estimate elasticity with randomized price tests on a subset of products and regions (within legal and fairness constraints), or with instruments such as supplier cost changes, then optimize. Monitor long-term effects on customer trust and competitor response, which short tests miss.

**Q5 (surge). "During a concert, pickup times rose to fifteen minutes and completed trips fell, although more drivers were online than on a normal evening. Leadership asks whether surge pricing would only raise revenue."** The symptoms are those of the wild-goose chase: demand exceeded what the fleet could serve, idle drivers ran out, each request was matched to a distant driver, and long pickups consumed driver time without carrying passengers, which lowered completed trips. In the fluid model of this chapter, completed trips per minute are $(N-I)/(c/\sqrt I+T)$, which falls when idle drivers $I$ become scarce, and below a threshold the system cannot recover by itself. A price that brings demand under the fleet's maximum throughput moves it to the stable equilibrium with short pickups, so surge raises the number of completed trips, not only revenue; the alternatives (capping the pickup distance, batching matches, queueing requests with honest wait estimates) attack the same mechanism without a price. Measure it directly: completed trips per online driver-hour and the share of driver time spent on pickups, before and after.

**Q6 (forecast metric). "A new demand model improves forecast RMSE by 5%, but stockouts rose after launch. How can both be true?"** The decision uses a high quantile of demand, not the mean, so what matters is the error in the upper tail and the calibration of the forecast's uncertainty. A model can reduce squared error by shrinking toward the mean (for example, by smoothing spikes) while becoming overconfident or biased low in exactly the high-demand cases that cause stockouts; in this chapter's laboratory, forecasts with identical mean squared error had newsvendor costs differing by 3% depending only on the sign of their errors. Evaluate forecasts with the decision's own cost on a backtest, check coverage of the quantile used for ordering by segment, and train or post-process for that quantile (pinball loss or a conformal correction) rather than for RMSE.

## Exercises

**Exercise 84.1.** Underage cost is 12 and overage cost 3. Which quantile of demand should be ordered? If demand is normal with mean 100 and standard deviation 20, what order?

*Solution.* $12/15=0.8$; $q^\star=100+0.8416\times20\approx117$.

**Exercise 84.2.** Daily demand has mean 50 and standard deviation 15; the lead time is 4 days. What safety stock gives a 97.5% service level?

*Solution.* $z=1.96$, $\sigma\sqrt L=30$, safety stock $\approx59$ units above the expected lead-time demand of 200.

**Exercise 84.3.** Demand has constant elasticity 3 and unit cost 10. What is the profit-maximizing price?

*Solution.* $p^\star=c\thinspace\varepsilon/(\varepsilon-1)=10\times3/2=15$.

**Exercise 84.4.** On 30% of days a product sells out, and on those days sales equal inventory. Why does averaging daily sales underestimate demand, and in which direction would a forecast trained on it bias inventory decisions?

*Solution.* On sold-out days demand exceeded sales, so the average is too low. The forecast is biased downward, so orders are too small, increasing stockouts further.

**Exercise 84.5.** Two warehouses each face independent daily demand with standard deviation 30. How much safety stock (for $z=2$) is needed if they hold separate stocks versus a pooled stock serving both?

*Solution.* Separate: $2\times2\times30=120$. Pooled: $2\times30\sqrt2\approx85$, a 29% reduction.

**Exercise 84.6.** Nine stores face independent daily demand with standard deviation 40 each. How much safety stock does a 97.5% cycle service level need for separate stocks and for one pooled stock, and how much if store demands have correlation 0.5?

*Solution.* $z=1.96$. Separate: $9\times1.96\times40=705.6$. Pooled, independent: $1.96\times40\times\sqrt9=235.2$. Pooled, $\rho=0.5$: $1.96\times40\times\sqrt{9(1+8\times0.5)}=1.96\times40\times\sqrt{45}\approx525.9$.

**Exercise 84.7.** In the fluid dispatch model with $N=100$ drivers, $c=10$ minutes and $T=20$ minutes, compare completed trips per minute with 4 and with 25 idle drivers.

*Solution.* $Q(4)=96/(10/2+20)=3.84$; $Q(25)=75/(10/5+20)\approx3.41$. Four idle drivers give more throughput here; with one idle driver, $Q(1)=99/30=3.3$, lower than both, because pickups then take ten minutes.

## Fundamentals and follow-up

### ETA decisions and asymmetric cost

**Fundamentals.** A delay forecast predicts 15 minutes and the actual delay is 20. What is the absolute error?

**Follow-up.** A promise that is too short costs three units per minute and one that is too long costs one. Which conditional quantile is optimal for continuous delay?

### Worked solutions

**Fundamentals.** The magnitude of $20-15$ is 5 minutes. This score gives the same cost to a forecast that is five minutes too high.

**Follow-up.** At promise $q$ and outcome $Y$, small increases in $q$ add cost 1 per unit when $Y< q$ and save cost 3 when $Y>q$. With continuous conditional distribution, the expected derivative is $P(Y< q)-3P(Y>q)$. Setting it to zero gives $P(Y\le q)=3/4$, so the 75th conditional percentile balances the two sides.

## Further reading

Rob Hyndman and George Athanasopoulos, *Forecasting: Principles and Practice* (third edition, 2021, free online). David Salinas et al., "DeepAR: probabilistic forecasting with autoregressive recurrent networks" (2020); Bryan Lim et al., "Temporal fusion transformers" (2021); Spyros Makridakis et al., "The M5 competition" (International Journal of Forecasting, 2022). Shanika Wickramasuriya, George Athanasopoulos and Rob Hyndman, "Optimal forecast reconciliation" (JASA 2019). J. D. Croston, "Forecasting and stock control for intermittent demands" (1972). Edward Silver, David Pyke and Douglas Thomas, *Inventory and Production Management in Supply Chains* (2016). Xinyu Hu et al., "DeepETA" (Uber engineering, 2022). Adam Elmachtoub and Paul Grigas, "Smart 'predict, then optimize'" (Management Science, 2022). Chapter 53 develops forecasting models and Chapter 96 experiments in marketplaces. Gary Eppen, "Effects of centralization on expected costs in a multi-location newsboy problem" (Management Science, 1979). Juan Camilo Castillo, Dan Knoepfle and Glen Weyl, "Surge pricing solves the wild goose chase" (EC 2017). Joshua Angrist and Jörn-Steffen Pischke, *Mostly Harmless Econometrics* (2009), for instrumental variables. Adam Elmachtoub and Paul Grigas, "Smart 'predict, then optimize'" (Management Science, 2022). Abhimanyu Das et al., "A decoder-only foundation model for time-series forecasting" (ICML 2024); Abdul Fatir Ansari et al., "Chronos" (2024) and "Chronos-2" (2026); Xinyu Hu et al., "DeeprETA" (2022).

**Primary course material (Appendix E).** [D01: Machine Learning Systems, Volume I: Introduction to Machine Learning Systems](source:D01).
