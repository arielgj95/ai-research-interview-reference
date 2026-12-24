# Forecasting, ETA, pricing, marketplaces, and machine learning with optimization

A supermarket in a city sells food over the internet. It has one large warehouse outside the city and four small shops inside it. Couriers on bicycles bring the orders from the shops to the customers. Every evening somebody must decide how many fresh salads each shop gets for the next day. At that moment nobody knows how many salads the customers will want.

If there are too few, customers go away without a salad, and some are annoyed. If there are too many, the rest is thrown away in the evening. And the salads are only one of several decisions of this kind. The website must say when an order will arrive, before anybody has packed it. An order must be given to one of the couriers, although a better one may be free in a minute. A price must be chosen, although nobody knows how many customers will accept it.

All these decisions have the same form. Something in the future is unknown, a model can say something about it, and then somebody must act and pays for mistakes. This chapter follows the supermarket through all of them. The first part explains forecasts: what a time series is, which simple methods exist, how to learn from thousands of products at once, and how to judge a forecast. The second part turns forecasts into decisions: stock, delivery promises, the assignment of couriers, and prices. The numbers of the supermarket are invented.

One sentence can guide you through every interview on this subject. **Start with the choice that the product makes, ask what the model must say about the unknown, and ask what a wrong choice costs.** Whoever starts with the model usually predicts the wrong thing.

## Forecast and decision are different problems

### Tomorrow's salads

A **forecast** is a statement about something that is not known yet. “Tomorrow we will sell 40 salads” is a **point forecast**, a single number. “Tomorrow we will sell between 25 and 60 salads with a probability of 80 percent” says more. The best form is a **probabilistic forecast**, a whole distribution: a probability for every possible number of salads.

A **decision** is an action: tonight we send 50 salads to the shop. The two are not the same thing, and the number 50 is not wrong when only 40 are sold. It may still have been the best choice. To see why, we need the costs.

A salad costs the supermarket 2 euros and is sold for 6. An unsold salad is thrown away. So each salad too many costs $C_o=2$ euros. This is the **overage cost**. Each salad too few loses the profit of 4 euros. In addition we count 4 euros for the annoyance, because some of these customers will buy elsewhere next time. This second number is an estimate, and somebody in the business must take responsibility for it. Together, a missing salad costs $C_u=8$ euros, the **underage cost**.

Suppose that the forecast for tomorrow is this table.

| Demand $D$ | 20 | 30 | 40 | 50 | 60 |
|---|---|---|---|---|---|
| Probability | 0.1 | 0.2 | 0.4 | 0.2 | 0.1 |
| Probability of at most this demand, $F$ | 0.1 | 0.3 | 0.7 | 0.9 | 1.0 |

The mean is 40. Let us order 40 and calculate what we expect to pay. With probability 0.2 ten salads are missing, and with probability 0.1 twenty. This makes $0.2\cdot10+0.1\cdot20=4$ missing salads on average. In the same way, 4 are left over on average. The expected cost is $8\cdot4+2\cdot4=40$ euros per day.

Now order 50. On average $0.1\cdot10=1$ salad is missing, and $0.1\cdot30+0.2\cdot20+0.4\cdot10=11$ are left over. The cost is $8\cdot1+2\cdot11=30$ euros. This is a quarter less, although we now throw away almost three times as many salads. The forecast was the same in both cases. Only the decision has changed.

### Newsvendor: how much to order

This problem has the name **newsvendor**, after a person who buys newspapers in the morning and cannot sell the rest in the evening. Let $q$ be the number that we order and $D$ the unknown demand. The notation $(x)^+$ means $x$ if it is positive and zero otherwise. Then $(D-q)^+$ salads are missing and $(q-D)^+$ are left over, and the expected cost is

```math
\mathbb E[\text{cost}(q)]=C_u\thinspace\mathbb E[(D-q)^+]+C_o\thinspace\mathbb E[(q-D)^+].
```

Which $q$ is best? Think about one tiny additional amount $\varepsilon$. If the demand is larger than $q$, this amount will be sold, and we save $C_u\varepsilon$. This happens with probability $P(D>q)=1-F(q)$, where $F(q)=P(D\le q)$ is the probability of a demand of at most $q$. If the demand is not larger, the additional amount is left over and costs $C_o\varepsilon$. This happens with probability $F(q)$. So the expected cost changes per unit by

```math
-C_u\thinspace P(D>q)+C_o\thinspace P(D\le q)=-C_u+(C_u+C_o)\thinspace F(q).
```

As long as this is negative, order more. It grows with $q$, because $F$ grows. So the best point is where it becomes zero:

```math
F(q^\star)=\frac{C_u}{C_u+C_o}.
```

This ratio is the **critical fractile**, or critical ratio. In the example it is $8/10=0.8$. The best order is the smallest number for which $F$ reaches 0.8, and in the table this is 50. In other words, the best order is the 80 percent **quantile** of the demand, the number that is not exceeded with a probability of 80 percent. It is neither the mean nor the **median**, the 50 percent quantile. The mean would be right if, for example, both mistakes cost the same and the distribution were symmetric.

Two consequences follow. First, the model must supply quantiles or a whole distribution, because the mean does not contain the answer. Secondly, a forecast can improve on average and make the decisions worse, if it becomes worse exactly in the upper part, where the order is chosen.

The program orders for 200,000 invented days with a wide distribution. It compares the critical fractile with the median, and it also tries every possible order.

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

Compare the two costs. The order at the 80 percent quantile is 55, and trying all numbers finds the same. Ordering the median, 37, costs 82.97 euros per day instead of 58.38, which is 42 percent more.

### Choose one more unit when demand is discrete

Salads come in whole numbers, so there may be no $q$ with $F(q)$ exactly equal to the critical ratio. The idea of “one more” still works, and it even becomes easier.

A shop sells zero, one or two cakes tomorrow, with probabilities 0.2, 0.4 and 0.4. An unsold cake costs 2 euros, and a missed sale costs 3. Nobody can bring more cakes later. How many should the shop order?

Start at zero and think about the first cake. If at least one customer comes, which has a probability of 0.8, the cake prevents a loss of 3 euros. If nobody comes, with probability 0.2, it costs 2 euros. The expected loss changes by $2\cdot0.2-3\cdot0.8=-2$ euros, so the first cake is worth ordering. The second cake is sold only if two customers come. The change is $2\cdot0.6-3\cdot0.4=0$. So one and two cakes are equally good. A third would always be thrown away.

In general, let $F(q)$ be the probability that the demand is at most the $q$ units that are already ordered. One more unit changes the expected loss by $C_oF(q)-C_u[1-F(q)]$. Add a unit as long as this is negative, so as long as $F(q)< C_u/(C_u+C_o)$. If it is exactly zero, both orders are equally good. The program checks the example with exact fractions.

```python
from fractions import Fraction

probs = [Fraction(1, 5), Fraction(2, 5), Fraction(2, 5)]
def expected_loss(order):
    return sum(prob * (2 * max(order - demand, 0) + 3 * max(demand - order, 0))
               for demand, prob in enumerate(probs))

assert [expected_loss(q) for q in range(4)] == [Fraction(18, 5), Fraction(8, 5),
                                               Fraction(8, 5), Fraction(18, 5)]
```

A target such as “never be sold out on more than 5 percent of the days” is a different thing. It is a rule that somebody has set, not the result of costs. One then orders at least the 95 percent quantile, whatever the calculation says. If you know the costs, you can turn such a rule around: a target of 95 percent means that a missing unit is treated as if it cost $0.95/0.05=19$ times as much as one too many. It is worth asking whether somebody really believes this.

### Four layers of the system

A system for such decisions has four layers. Keep them apart, in the design and in the interview.

The first layer is **data and state reconstruction**. For every past decision, it stores what was known *at that time*: the stock, the prices, the planned promotions, and what the customers were shown. The second layer is **probabilistic forecasting**: a distribution for every quantity that a decision needs. The third is **optimization**: a program chooses the actions, for example the orders, so that the expected cost is small and all limits are respected, such as the space in the warehouse, the budget and the service promise. The fourth is **execution feedback**: what really happened becomes the data of tomorrow.

Why not train one large model that directly says “send 50”? Because the parts change for different reasons. If the price of throwing away food doubles, only the third layer changes, and no model must be trained. If the forecast becomes better, the limits stay as they are. Each layer can be tested alone, and each decision can be explained later. We will see at the end that direct models exist and are used, and when they are worth it.

## Time series from the beginning

### Level, trend, season, and the rest

A **time series** is a list of numbers in the order of time, one per day, per hour or per week: $y_1,y_2,\dots,y_T$. The sales of salads per day are a time series. What makes it special is that the order matters. Neighbouring days resemble each other, and Mondays resemble Mondays.

Three regular parts are usually distinguished. The **level** is the height around which the series moves at the moment. The **trend** is a slow increase or decrease of the level. The **season** is a pattern that repeats with a fixed period, for example every seven days or every year. What remains is **noise**: everything that the past does not explain.

Here is a tiny example. A shop is open on three days per week.

| | Monday | Wednesday | Friday | Mean of the week |
|---|---|---|---|---|
| Week 1 | 80 | 100 | 120 | 100 |
| Week 2 | 84 | 105 | 126 | 105 |
| Week 3 | 88 | 110 | 132 | 110 |

The weekly means show the level and a trend of 5 per week. Divide each day by the mean of its week, and you find 0.8, 1.0 and 1.2 every time. These are the seasonal factors. The forecast for week 4 continues the trend to 115 and multiplies: 92, 115 and 138. Here the season **multiplies** the level: if the shop grows, the difference between Monday and Friday grows too. If the difference stayed the same number of salads, the season would be **additive**. For sales, the multiplying form is usually closer to the truth. Taking logarithms turns it into the additive form.

How strongly does a day depend on earlier days? This is measured by the **autocorrelation**. For a distance of $k$ days it is the correlation between $y_t$ and $y_{t-k}$. A large value for $k=7$ says that there is a weekly pattern. Chapter 53 of the first volume develops the theory of time series, with stationarity, estimation and tests. Here we need only what a forecasting system uses every day, and we build it step by step.

### The simplest forecasts, which must be beaten

Before anybody trains a network, one needs a **baseline**: a simple method that everybody understands. For daily sales, there are three good ones. The **naive** forecast says “as yesterday”. The **seasonal naive** forecast says “as on the same day of last week”. The third takes the mean of the same weekday over the last four weeks.

These methods are not a joke. In the M5 competition of 2020, 5,507 teams forecasted the sales of products in Walmart shops, and there were prizes. According to the report of the organizers, less than half of the teams, 48.4 percent, were better than the naive forecast, 35.8 percent were better than the seasonal naive one, and only 7.5 percent were better than the best of the 24 baselines, which was exponential smoothing. So whoever shows a new model without a baseline has shown nothing.

How should the mean of four weeks be chosen, and not of two or of twenty? A mean of $n$ values has less noise, by the factor $1/\sqrt n$, but it is older. On average its values are in the middle of the window. If the level moves, the mean of twenty weeks answers for a time ten weeks ago. Every method below is a different way to balance noise and age.

### Exponential smoothing

The mean of the last four values treats the oldest of them like the newest, and forgets the fifth completely. It seems more natural to let the past fade slowly. This is **simple exponential smoothing**. It keeps one number, the level $\ell_t$, and after each new value it moves the level a part $\alpha$ of the way towards it:

```math
\ell_t=\ell_{t-1}+\alpha\thinspace(y_t-\ell_{t-1})=\alpha y_t+(1-\alpha)\thinspace\ell_{t-1}.
```

The bracket is the forecast error, because the level of yesterday was the forecast for today. The forecast for all future days is the present level. For example, let the level be 100 and $\alpha=0.3$. Today we sell 120. The new level is $100+0.3\cdot20=106$. Tomorrow we sell 90, and it becomes $106-0.3\cdot16=101.2$.

Which weights do old values get? Put the formula into itself: $\ell_t=\alpha y_t+(1-\alpha)[\alpha y_{t-1}+(1-\alpha)\ell_{t-2}]$, and so on. The value from $k$ days ago has the weight

```math
\alpha\thinspace(1-\alpha)^k.
```

With $\alpha=0.3$ the weights are 0.3, 0.21, 0.147 and so on. Their sum is 1, because $\sum_k(1-\alpha)^k=1/\alpha$. The average age of the data is $\sum_kk\thinspace\alpha(1-\alpha)^k=(1-\alpha)/\alpha$ days, here 2.3. A mean over $N$ days has the average age $(N-1)/2$. Setting both equal gives $\alpha=2/(N+1)$, a useful translation: $\alpha=0.25$ behaves like a mean over about 7 days. One chooses $\alpha$ by trying several values and comparing the errors on past forecasts.

**Trend.** Holt's method keeps a second number, the slope $b_t$:

```math
\ell_t=\alpha y_t+(1-\alpha)(\ell_{t-1}+b_{t-1}),\qquad b_t=\beta(\ell_t-\ell_{t-1})+(1-\beta)\thinspace b_{t-1},
```

and the forecast for $h$ days ahead is $\ell_t+hb_t$. Let the level be 100, the slope 2, and $\alpha=\beta=0.5$. We expected 102 and sell 110. The new level is $0.5\cdot110+0.5\cdot102=106$. It rose by 6, so the new slope is $0.5\cdot6+0.5\cdot2=4$. The next forecasts are 110, 114, 118. A straight line for ever is a dangerous claim. So one often **damps** the trend: each further step gets a smaller part of the slope, $\phi b_t$, then $\phi^2b_t$ and so on. With $\phi=0.8$ the forecasts are 109.2, 111.8 and 113.8, and they never rise above $106+4\cdot0.8/0.2=122$.

**Season.** The method of Holt and Winters keeps in addition one factor for each day of the week. Before updating the level, it divides the new value by the factor of this day. Then it corrects the factor a little. For example, let the factor of Friday be 1.2 and the level 100 without a trend. We sell 126 on a Friday. Without the season, this corresponds to $126/1.2=105$. With $\alpha=0.5$ the new level is 102.5. The factor moves a tenth of the way towards $126/102.5=1.229$, so it becomes 1.203.

In the literature these methods have the short name **ETS**, for error, trend and season. All of them need only a handful of numbers per product. A computer updates millions of products in seconds, and this is why they are still in use everywhere.

### ARIMA in one page

The second classical family describes the series by a **regression on its own past**. The simplest member is the autoregressive model of order one, AR(1):

```math
y_t-\mu=\phi\thinspace(y_{t-1}-\mu)+\varepsilon_t .
```

Here $\mu$ is the long-term mean, $\phi$ a number between $-1$ and 1, and $\varepsilon_t$ a new random error with mean zero and variance $\sigma^2$. The model says that a deviation from the mean disappears slowly. Let $\mu=100$ and $\phi=0.6$, and today's value 130. The forecasts are $100+0.6\cdot30=118$, then $100+0.6\cdot18=110.8$, then 106.5. After $h$ steps, $\phi^h$ of the deviation is left.

An **MA** model (moving average) contains the *errors* of earlier days instead of the values: $y_t=\mu+\varepsilon_t+\theta\varepsilon_{t-1}$. The name is unlucky, because nothing is averaged. It describes a shock that still has an effect tomorrow and is then forgotten.

Both need a series whose mean and scatter do not change with time. This property is called **stationarity**. Sales usually do not have it. The remedy is to look at **differences**: $y_t-y_{t-1}$, or for weekly patterns $y_t-y_{t-7}$. The model for the differences is trained, and its forecasts are added up again. The letter I in ARIMA stands for this adding up (“integrated”). An ARIMA model is described by three numbers $(p,d,q)$: it uses $p$ earlier values, takes $d$ differences, and uses $q$ earlier errors. A seasonal version has the same three numbers once more for the distance of a week or a year.

The two families are related. Take ARIMA(0,1,1): $y_t=y_{t-1}+\varepsilon_t-\theta\varepsilon_{t-1}$. The best forecast for tomorrow sets the new error to zero: $f_{t+1}=y_t-\theta\varepsilon_t$. Today's error is $\varepsilon_t=y_t-f_t$. Put this in:

```math
f_{t+1}=y_t-\theta(y_t-f_t)=f_t+(1-\theta)(y_t-f_t).
```

This is simple exponential smoothing with $\alpha=1-\theta$. So smoothing is not only a rule of thumb. It is the best forecast for a series whose level wanders randomly and is seen through noise.

### Season as a regression

For the year there is a practical problem. With daily data, a yearly pattern would need 365 factors, and each of them would have been seen only two or three times. A smooth curve needs fewer numbers. Take the waves $\sin(2\pi kt/365)$ and $\cos(2\pi kt/365)$ for $k=1,2,3$. The first pair goes up and down once per year, the second twice, the third three times. A weighted sum of these six columns can draw any calm yearly course, with six weights instead of 365. Such **Fourier features** are ordinary columns for a linear regression, next to the trend, the day of the week and a column for each holiday. The well-known program Prophet works in this way. It is comfortable for a single series with holidays. But it is a regression on the calendar. It does not look at yesterday's error, so it reacts slowly if the level has just changed. Compare it with the seasonal naive forecast like everything else.

### A first comparison

The program below creates two years of daily sales, with a wandering level, a weekly pattern, a small trend and noise. It stands at 51 different days, looks only backwards, and forecasts the next 14 days. This procedure is called a **rolling origin**. The day from which one looks into the future is the **origin**, and the number of days ahead is the **horizon**. The error is given as WAPE: the sum of all absolute errors, divided by the sum of all sales. Compare each line with the last one, which knows the true level of the origin day and the true week.

```python
import numpy as np
# One shop, one product: daily demand for two years. Compare simple forecasts.
ts_rng = np.random.default_rng(8411)
ts_T = 730
ts_day = np.arange(ts_T)
ts_week = np.array([0.80, 0.85, 0.90, 1.00, 1.25, 1.30, 0.90])
# The level is a slow random walk; on top come the week, a small trend, and noise.
ts_level = 100 + 0.05 * ts_day + np.cumsum(ts_rng.normal(0, 0.8, ts_T))
ts_y = ts_level * ts_week[ts_day % 7] * ts_rng.normal(1, 0.10, ts_T)

def smooth(y, alpha):
    """Simple exponential smoothing: the last level is the forecast."""
    level = y[:7].mean()
    for value in y:
        level = level + alpha * (value - level)
    return level

def holt_winters(y, h, alpha=0.15, beta=0.01, gamma=0.10, m=7):
    """Level and trend add up, the season multiplies."""
    level, trend = y[:2 * m].mean(), 0.0
    season = list((y[:m] + y[m:2 * m]) / 2 / level)
    for t, value in enumerate(y):
        s = season[t % m]
        new_level = alpha * value / s + (1 - alpha) * (level + trend)
        trend = beta * (new_level - level) + (1 - beta) * trend
        season[t % m] = gamma * value / new_level + (1 - gamma) * s
        level = new_level
    steps = np.arange(1, h + 1)
    ahead = np.array([season[(len(y) + k) % m] for k in range(h)])
    return (level + steps * trend) * ahead

def seasonal_ar(y, h, m=7, lags=(1, 2, 7, 14)):
    """Difference against last week, then regress on earlier differences."""
    d = y[m:] - y[:-m]
    top = max(lags)
    past = np.c_[[d[top - k:len(d) - k] for k in lags]].T
    phi = np.linalg.lstsq(past, d[top:], rcond=None)[0]
    d, full = list(d), list(y)
    for _ in range(h):
        d.append(phi @ [d[-k] for k in lags])
        full.append(full[-m] + d[-1])
    return np.array(full[-h:])

def last_weeks(y, h, weeks=4, m=7):
    """Mean of the same weekday in the last four weeks."""
    table = y[-weeks * m:].reshape(weeks, m).mean(0)
    return np.array([table[k % m] for k in range(h)])

H = 14
methods = {
    "yesterday": lambda y: np.full(H, y[-1]),
    "same day last week": lambda y: last_weeks(y, H, 1),
    "mean of 4 same days": lambda y: last_weeks(y, H, 4),
    "simple smoothing": lambda y: np.full(H, smooth(y, 0.15)),
    "Holt-Winters": lambda y: holt_winters(y, H),
    "AR of weekly differences": lambda y: seasonal_ar(y, H),
}
# Rolling origin: stand at many different days, look only backwards, forecast 14 days.
origins = range(365, ts_T - H + 1, 7)
truth = np.array([ts_y[o:o + H] for o in origins])
print(f"{len(origins)} origins; WAPE for day 1-7 and day 8-14")
for name, f in methods.items():
    pred = np.array([f(ts_y[:o]) for o in origins])
    err = np.abs(pred - truth)
    first = err[:, :7].sum() / truth[:, :7].sum()
    second = err[:, 7:].sum() / truth[:, 7:].sum()
    print(f"{name:25s} {first:6.1%} {second:6.1%}")
best = np.array([ts_level[o - 1] * ts_week[(o + np.arange(H)) % 7] for o in origins])
err = np.abs(best - truth)
print(f"{'true level and week':25s} {err[:, :7].sum() / truth[:, :7].sum():6.1%} "
      f"{err[:, 7:].sum() / truth[:, 7:].sum():6.1%}")
```

| Method | Error, days 1–7 | Error, days 8–14 |
|---|---|---|
| Yesterday | 22.0 % | 22.3 % |
| Same day of last week | 10.9 % | 11.2 % |
| Mean of the last four same days | 8.5 % | 8.7 % |
| Simple smoothing, without a season | 16.6 % | 16.6 % |
| Holt–Winters | 8.3 % | 8.6 % |
| Regression on weekly differences | 8.8 % | 9.1 % |
| The true level and week | 7.7 % | 8.0 % |

The largest step comes from understanding the week. After that, all sensible methods are close together, and close to what is possible at all. This is typical for one clean series. The last line is important in an interview. Even with perfect knowledge of the present, 7.7 percent of error remains, because the sales of a day contain chance. If somebody promises half of this, something is wrong with the test. Improvement comes from new *information*, such as promotions, and from learning across many products. Both follow below.

### Why the far future is less certain

Every forecast should say how sure it is, and it is less sure for later days. How much less? Take the model behind simple smoothing. The sales are $y_t=\ell_{t-1}+\varepsilon_t$, and the level moves with $\ell_t=\ell_{t-1}+\alpha\varepsilon_t$. Today is day $T$. The day $T+h$ contains its own error and all level movements before it:

```math
y_{T+h}=\ell_T+\alpha\thinspace(\varepsilon_{T+1}+\dots+\varepsilon_{T+h-1})+\varepsilon_{T+h}.
```

The errors are independent, so their variances add up:

```math
\mathrm{Var}(y_{T+h}-\ell_T)=\sigma^2\left(1+(h-1)\thinspace\alpha^2\right).
```

With $\sigma=10$ and $\alpha=0.3$, the standard deviation is 10 for tomorrow and $10\sqrt{1+13\cdot0.09}=14.7$ for the day in two weeks. If the level hardly moves, $\alpha$ is small and the uncertainty hardly grows. The same calculation will come back when we order for several days at once, and there it causes a surprise.

One more pair of words. To forecast seven days ahead one can train a model for *one* day and apply it seven times, each time using its own forecast as if it were real. This is the **recursive** strategy. Or one trains a model that predicts day seven directly from today, the **direct** strategy. The recursive one needs only one model, but its errors feed on themselves. The direct one learns exactly what is asked, but needs a model for each horizon, or the horizon as an additional input. A third kind predicts all horizons at once, as many neural networks do. With trees, the direct strategy is common, and mixtures of both do well.

## Demand forecasting

### Defining the target

“Forecast the demand” is not yet a task. In an interview, begin by saying exactly which number is meant. The supermarket chooses this: units *ordered* by customers, per product, per shop, per day, for each of the next 14 days. Every word is a choice. If we counted units *delivered*, a day with too few couriers would look like a day with little demand. If we ignored returns and fraudulent orders, we would order for customers who never existed. So these are removed or predicted separately.

The level of detail follows from the decision. To refill the shops each night, we need days, products and shops. To plan how many people work next month, we need weeks and whole groups of products. To decide whether to build a second warehouse, we need the city as a whole for the next years. One should not use one forecast for all of this without thinking. The far horizon needs trends and plans, and the near one needs this morning's orders and the weather. A common structure is a slow model that runs every night or every week, plus a quick correction during the day.

### Censoring by stockouts

Now comes the most frequent mistake in this field. We have stored what was *sold*. We want to know what was *wanted*. If a shop had 50 salads and sold 50, the demand was perhaps 50 and perhaps 80. When a product is sold out, the sales stop and the demand goes on. This situation is called a **stockout**. In statistics, one says that the data are **censored**: for some days we know only that the number was *at least* so large. **Observed sales are censored demand.** With $D$ for the demand and $I$ for the stock, the sales are $\min(D,I)$.

What happens if one trains with the sales anyway? The model learns that the demand was 50. It orders for 50. The next strong day is cut off too, and the model learns a little less than the truth again. Fewer salads, more sold-out days, lower forecasts: it is a circle that feeds itself.

So first of all, the data must contain the **availability**: for every hour and shop, whether the product could be bought. Without this column nothing can be repaired later. Then there are three ways to use it.

**Leaving out the sold-out days.** This looks clean and is the worst of the three, as we will see. The days that are left out are not random days. They are the days with the *largest* demand.

**Filling in**, also called **imputing**, means to replace the lost part by an estimate. If the salads were sold out at 15 o'clock and usually 70 percent of the day's customers have come by then, 50 sales suggest a demand of $50/0.7=71$. Other signs help too. People still look at the page of a product that is sold out, so the number of views times the usual share of buyers gives an estimate. Some customers buy a **substitute** instead, for example the other salad. Then the sales of the substitute contain demand that does not belong to it. Filled-in values must be marked in the data, together with the method and its version. Otherwise somebody will later measure the quality of a model against numbers that another model has invented.

**Saying only what we know.** The cleanest way changes the training objective. A normal model is trained by maximum likelihood: it chooses the parameters that make the observed data most probable. For a day with goods left, the observation is “the demand was exactly $s$”, with the probability $P(D=s)$. For a sold-out day it is “the demand was at least $s$”, with the probability $P(D\ge s)$. So we multiply exactly these probabilities. This is a **censored likelihood**. For normally distributed quantities it is known as the **Tobit model**, and survival analysis uses the same idea for lifetimes.

A small example shows the effect, and it can be solved by hand. Suppose for simplicity that the demand has an exponential distribution with mean $m$. Then the density at $s$ is $\frac1me^{-s/m}$, and the probability of at least $s$ is $e^{-s/m}$. We observe four days with the sales 30, 50, 40 and 20, and the last two were sold out. The product of the four terms is

```math
\frac1me^{-30/m}\cdot\frac1me^{-50/m}\cdot e^{-40/m}\cdot e^{-20/m}=\frac1{m^2}\thinspace e^{-140/m}.
```

Its logarithm is $-2\ln m-140/m$, with the derivative $-2/m+140/m^2$. This is zero for $m=140/2=70$. In general, the estimate is *all* sales divided by the number of days that were *not* sold out. The mean of the sales would be 35, and the mean of the two complete days 40. The jump to 70 may surprise you. But two of four days ended with empty shelves, so the demand must often be far above what we saw.

The original laboratory program does this for a Poisson distribution, the simplest distribution for counts, which we explain in the next section. The true demand is 20 per day, and the stock changes from day to day between 10 and 34. The function `logsf(s - 1)` is the logarithm of $P(D\ge s)$.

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

On 45 percent of the days the product was sold out. The mean of the sales is 17.3, much too low. The censored likelihood finds 19.95.

Must one assume a distribution? No. The **Kaplan–Meier** estimate needs none. Sort the days by their sales. Let there be five: 20, 30 (sold out), 35, 40 (sold out), 50. Go through the days that were *not* sold out. At 20, five days are still “alive”, meaning that their demand was at least 20, and one of them ends here. So the share with a demand above 20 is $4/5$. At 35, three days are still alive, and one ends. The share above 35 is $\frac45\cdot\frac23=0.53$. The sold-out day with 30 has helped as long as it could, and then it has silently left the group. A count of the sales would say that only two of five days, 40 percent, were above 35. The method has a limit that one should mention: above the largest stock that was ever in the shop, it knows nothing. Nobody can. If the demand above 50 is important, the shop must sometimes be given *more* than 50. Kumar and Mouchtaki (2026) analyse this for the newsvendor. According to their abstract, a small amount of such deliberate exploration with high stocks improves the guarantees substantially.

There is a second form of censoring that is easy to overlook. A product that the search page shows on place 40 sells less. This is no fall in interest. It is a consequence of our own ranking. So store also how often a product was shown, and on which place.

### The spiral, simulated

How bad is the circle in practice? The program lets 400 products be ordered every evening for 120 days. The true demand never changes: 20 per day on average, with a standard deviation of 10. The shop orders the 80 percent quantile that belongs to its present estimate, and it updates the estimate by smoothing with $\alpha=0.1$. Three rules treat the sold-out days differently. The third replaces a sold-out day by the mean demand *given that it was at least the stock*, calculated with the present estimate. Repeating “fill in, estimate again” is known as the **EM algorithm**, and it finds the solution of the censored likelihood. In our small table of the first section, a day that was sold out at 50 would get $(0.2\cdot50+0.1\cdot60)/0.3=53.3$.

```python
import numpy as np
from scipy.stats import nbinom
# The spiral: each evening we order for tomorrow, using only what we have SOLD so far.
sp_rng = np.random.default_rng(8412)
sp_items, sp_days, sp_rate = 400, 120, 20.0
sp_level, sp_alpha = 0.8, 0.10
# Demand scatters widely: mean 20, standard deviation 10 (negative binomial).
sp_r = 5
sp_k = np.arange(400)

def expected_if_at_least(q, rate):
    """E[D | D >= q]: the mean of the tail, by summing over all counts."""
    pmf = nbinom.pmf(sp_k[:, None], sp_r, sp_r / (sp_r + rate))
    tail = np.where(sp_k[:, None] >= q, pmf, 0)
    return (sp_k[:, None] * tail).sum(0) / tail.sum(0)

def run_shop(rule):
    estimate = np.full(sp_items, sp_rate)
    history = []
    for _ in range(sp_days):
        order = np.maximum(nbinom.ppf(sp_level, sp_r, sp_r / (sp_r + estimate)), 1)
        demand = sp_rng.negative_binomial(sp_r, sp_r / (sp_r + sp_rate), sp_items)
        sales = np.minimum(demand, order)
        sold_out = demand >= order
        if rule == "sales are demand":
            target, use = sales, np.ones(sp_items, bool)
        elif rule == "drop sold-out days":
            target, use = sales, ~sold_out
        else:
            # A sold-out day says "at least q": put in the mean of what is possible.
            target = np.where(sold_out, expected_if_at_least(order, estimate), sales)
            use = np.ones(sp_items, bool)
        estimate = np.where(use, estimate + sp_alpha * (target - estimate), estimate)
        lost = np.maximum(demand - order, 0)
        history.append([estimate.mean(), order.mean(), sold_out.mean(),
                        lost.sum() / demand.sum()])
    return np.array(history)

for rule in ["sales are demand", "drop sold-out days", "sold out = at least"]:
    h = run_shop(rule)
    print(rule)
    for day in [1, 30, 60, 120]:
        e, o, s, l = h[max(0, day - 10):day].mean(0)
        print(f"  around day {day:3d}: estimate {e:5.1f}, order {o:5.1f}, "
              f"days sold out {s:4.0%}, demand lost {l:5.1%}")
```

| Rule | Estimate after 120 days (truth 20) | Sold out | Demand lost |
|---|---|---|---|
| Sales are demand | 17.5 | 31 % | 12.5 % |
| Drop the sold-out days | 10.5 | 68 % | 34.0 % |
| A sold-out day means “at least” | 19.9 | 23 % | 8.8 % |

The second rule, which sounds careful, halves the estimate and still falls. It throws away all strong days, so it always believes that demand is weak. The first rule settles at a level that is too low. The third stays at the truth. Even it loses 8.8 percent of the demand. This is not a mistake but the result of the costs: at a critical ratio of 0.8, being sold out on about one day in five is the best choice.

### Probabilistic and intermittent demand

**Poisson.** Think of very many people in the city, each of whom buys a salad today with a tiny probability, independently of the others. Then the number of salads has a **Poisson distribution**. It has one parameter, the mean $\mu$, and the probability of $k$ is $e^{-\mu}\mu^k/k!$. Its variance is equal to its mean. With $\mu=40$, the standard deviation is $\sqrt{40}=6.3$.

**Negative binomial.** Real sales scatter much more, because the mean itself is different every day: the weather, a football match, a queue in the shop next door. Let the mean of the day be random, $\Lambda$, with average $\mu$ and variance $\mu^2/r$, and let the sales be Poisson around it. The rule of total variance says that the variance is the average variance inside a day plus the variance of the daily means:

```math
\mathrm{Var}(D)=\mathbb E[\Lambda]+\mathrm{Var}(\Lambda)=\mu+\frac{\mu^2}{r}.
```

If $\Lambda$ has a gamma distribution, the result is the **negative binomial distribution** with the shape $r$. For $\mu=40$ and $r=5$ the variance is $40+320=360$, a standard deviation of 19 instead of 6.3. This changes the order completely. When the variance of counts is larger than the mean, one speaks of **overdispersion**. A model with this distribution predicts both numbers, $\mu$ and $r$, from the features and is trained by its likelihood. Such **parametric distributions** give every quantile at once, but only as good as the assumed form.

**Quantile forecasts** make no such assumption. One trains the model directly for the 80 percent quantile with the **pinball loss**. It charges 0.8 for each unit that the forecast is too low and 0.2 for each unit that it is too high. Up to a common factor these are exactly the costs of our newsvendor, 8 and 2, and so the same calculation shows that its best answer is the quantile. (Chapter 74 derives it for delivery times.) For several quantiles one trains several models or one model with several outputs. They can contradict each other: the 90 percent quantile may come out below the 80 percent one. This is called **crossing**. Two cures are common. Sort the predicted quantiles of each case. Or let the network predict the lowest quantile and then only *positive steps* upwards, for example with a softplus function, so that crossing is impossible.

**Slow sellers.** Most products in a supermarket are not salads. Think of a special spice. It sells nothing on most days, then two pieces, then nothing for a week. This is **intermittent demand**. The mean is a strange summary here. Suppose that somebody buys on 20 percent of the days, and then always 5 pieces. The mean demand is 1 per day, a number that never occurs. What should be ordered with a critical ratio of 0.8? The probability of a demand of at most zero is already 0.8. So the answer is: nothing at all. With a ratio of 0.9 it is 5. For slow sellers, small differences in the costs decide between nothing and a full package.

A distribution for such products has two parts. A **hurdle model** predicts the probability $p$ that anything is sold, and separately the distribution of the amount if something is sold. **Zero-inflated models** are similar: with some probability the day gives a certain zero, and otherwise a usual count, which can also be zero.

**Croston's method** (1972) is the classical one. It smooths two series separately: the *size* $z$ of a sale, and the *interval* $q$ between two days with sales. Both are updated only when something is sold, and the forecast per day is $z/q$. Let $z=5$ and $q=5$, so the forecast is 1 per day. Then ten days pass, and 3 pieces are sold. With $\alpha=0.1$ we get $z=5-0.1\cdot2=4.8$ and $q=5+0.1\cdot5=5.5$. The forecast falls to 0.87.

This method has two weaknesses. First, it is too high on average. The mean of $1/q$ is larger than 1 divided by the mean of $q$, because short intervals give very large values of $1/q$. An extreme case shows this. Let the chance of a sale be 0.2 per day and use only the last interval, so $\alpha=1$. The interval is 1 with probability 0.2, 2 with probability 0.16, and so on. The mean of $1/q$ is $-\frac{0.2\ln0.2}{0.8}=0.40$ instead of 0.2. For small $\alpha$ the error is approximately the factor $1+\alpha/2$. So the method of Syntetos and Boylan (**SBA**) multiplies the forecast by $1-\alpha/2$. Secondly, the method learns nothing while nothing is sold. A product that nobody wants any more keeps its old forecast for ever. The method of Teunter, Syntetos and Babai (**TSB**) therefore smooths the *probability* of a sale every day, also on empty days.

The program compares them for 3,000 products. After day 300, a third of the products is not wanted any more.

```python
import numpy as np
# Slow sellers: four ways to forecast the mean demand per day.
im_rng = np.random.default_rng(8413)
im_items, im_days, im_a = 3000, 400, 0.1
im_p = im_rng.uniform(0.05, 0.4, im_items)          # chance of any demand on a day
im_size = im_rng.uniform(1.5, 6.0, im_items)        # mean size when there is demand
occurs = im_rng.random((im_days, im_items)) < im_p
sizes = 1 + im_rng.poisson(im_size - 1, (im_days, im_items))
im_y = np.where(occurs, sizes, 0)
# From day 300 on, a third of the products is not wanted any more.
dead = np.arange(im_items) % 3 == 0
im_y[300:, dead] = 0

level = im_p * im_size
z, gap, since = im_size.copy(), 1 / im_p, np.ones(im_items)
prob, z2 = im_p.copy(), im_size.copy()
out = {k: [] for k in ["smoothing", "Croston", "SBA", "TSB"]}
for y in im_y:
    # Forecasts are made before today's demand is seen.
    out["smoothing"].append(level.copy())
    out["Croston"].append(z / gap)
    out["SBA"].append((1 - im_a / 2) * z / gap)
    out["TSB"].append(prob * z2)
    hit = y > 0
    level = level + im_a * (y - level)
    z = np.where(hit, z + im_a * (y - z), z)
    gap = np.where(hit, gap + im_a * (since - gap), gap)
    since = np.where(hit, 1, since + 1)
    prob = prob + im_a * (hit - prob)
    z2 = np.where(hit, z2 + im_a * (y - z2), z2)
mean = im_p * im_size
print("method      bias before   bias right after a sale   "
      "forecast of dead products, day 400")
for name, f in out.items():
    f = np.array(f)
    calm = f[100:300].sum() / (200 * mean.sum()) - 1
    after = im_y[99:299] > 0
    m = np.broadcast_to(mean, after.shape)
    sale = f[100:300][after].sum() / m[after].sum() - 1
    gone = f[-1, dead].sum() / mean[dead].sum()
    print(f"{name:10s} {calm:+10.1%} {sale:+18.1%} {gone:22.0%} of the old level")
```

| Method | Error on average | Error on the day after a sale | Forecast for dead products after 100 days |
|---|---|---|---|
| Simple smoothing | −0.4 % | +26.4 % | 0 % of the old level |
| Croston | +3.7 % | +3.3 % | 104 % |
| SBA | −1.5 % | −1.9 % | 99 % |
| TSB | −0.5 % | +26.3 % | 0 % |

No method wins everywhere. The third column matters more than it seems. For slow products one orders again mostly *after a sale*, because this is when the shelf has a gap. Simple smoothing and TSB have just been pushed upwards at this moment, so exactly then they are too high. Croston does not jump, but it never notices that a product has died. In a real system one uses SBA with a separate rule for the end of a product, or TSB with a smaller $\alpha$. Or one makes the time steps longer: per week, most of the zeros disappear.

### Hierarchies and coherence

The supermarket forecasts the salads for the city with one model and for the two districts North and South with others. The city model says 100. The district models say 60 and 50, together 110. Which number is right? The kitchen cooks for the city, and the drivers load for the districts. If each uses its own number, ten salads are missing every day.

Forecasts at different levels are called **coherent** if the parts add up to the whole, and **incoherent** if they do not. Products form categories, shops form cities, days form weeks. There are three simple ways to repair the sum. **Bottom-up** adds the lowest level: the city gets 110. It keeps the knowledge of the details, but also collects their noise. **Top-down** divides the forecast of the whole by old shares. If North had 55 percent of the sales in the past, it gets 55 and South 45. This is calm, but a change *between* the districts is noticed only when the shares are updated. **Middle-out** starts from a middle level and goes in both directions.

The fourth way uses everything. Move all three numbers a little until they fit, and move the uncertain ones more. Let the errors of the three forecasts have the variances $v_T$ for the total, $v_N$ and $v_S$. We raise the total by $t$ and lower the districts by $a$ and $b$. The gap is $g=60+50-100=10$, and so $t+a+b=g$. Among all possible choices take the one with the smallest

```math
\frac{t^2}{v_T}+\frac{a^2}{v_N}+\frac{b^2}{v_S}.
```

A change is judged here relative to how large the usual error of this forecast is. At the best point, moving a small piece of the gap from $t$ to $a$ must bring no gain. So the derivatives $2t/v_T$, $2a/v_N$ and $2b/v_S$ must be equal. Therefore $t$, $a$ and $b$ are proportional to the variances:

```math
t=g\thinspace\frac{v_T}{v_T+v_N+v_S},\qquad a=g\thinspace\frac{v_N}{v_T+v_N+v_S},\qquad b=g\thinspace\frac{v_S}{v_T+v_N+v_S}.
```

The gap is divided in proportion to the uncertainty. Let the variances be 25, 100 and 25. Then the total goes up by $10\cdot25/150=1.7$, North goes down by 6.7 and South by 1.7. The result is $101.7=53.3+48.3$ (rounded).

For large hierarchies one writes this with matrices. Let $\hat y$ be the list of all separate forecasts, first the total and then the parts. The matrix $S$ has one row for each level and says how it is built from the lowest level. Here its rows are $(1,1)$, $(1,0)$ and $(0,1)$. Let $W$ be the covariance matrix of the forecast errors. Finding the coherent list that is closest to $\hat y$, measured with $W^{-1}$, is a weighted least-squares problem. Its solution is

```math
\tilde y=S\thinspace(S^\top W^{-1}S)^{-1}S^\top W^{-1}\thinspace\hat y .
```

This is **optimal reconciliation**, or **MinT** (“minimum trace”). Wickramasuriya, Athanasopoulos and Hyndman (2019) showed that, among all linear ways that keep unbiased forecasts unbiased, it has the smallest sum of error variances. (Chapter 53 of the first volume gives the condition and the steps.) Two warnings belong to it. If a forecast is systematically too high, reconciliation spreads this mistake to the others and does not remove it. And $W$ is unknown and must be estimated from past errors, which is noisy for many series. One therefore pulls it towards its diagonal.

In the program, customers move between four districts from day to day, while the city as a whole changes slowly. So the total is easy to predict and the parts are noisy.

```python
import numpy as np
# Four districts and their total. Make the forecasts add up.
hi_rng = np.random.default_rng(8414)
hi_T, hi_share = 800, np.array([0.55, 0.25, 0.15, 0.05])
# The city as a whole moves slowly but clearly. Between the districts, customers
# change from day to day: what one district gains, another one loses.
common = 200 + np.cumsum(hi_rng.normal(0, 3.0, hi_T))
moves = hi_rng.normal(0, 1, (hi_T, 4)) * np.array([12, 9, 6, 3])
moves = moves - moves.sum(1, keepdims=True) * hi_share
bottom = common[:, None] * hi_share + moves + hi_rng.normal(0, 1.5, (hi_T, 4))
S = np.vstack([np.ones(4), np.eye(4)])               # total first, then the districts
y = bottom @ S.T

def smooth_all(y, alpha):
    level, preds = y[0].copy(), []
    for row in y:
        preds.append(level.copy())
        level = level + alpha * (row - level)
    return np.array(preds)

# Each series chooses its own smoothing constant on the first half.
half, grid = hi_T // 2, [0.05, 0.1, 0.2, 0.3, 0.5]
runs = np.array([smooth_all(y, a) for a in grid])
score = np.abs(runs - y)[:, 50:half].mean(1)
base = np.stack([runs[score[:, j].argmin(), :, j] for j in range(5)], axis=1)
E = (y - base)[50:half]
W = np.cov(E.T)
shrunk = 0.8 * W + 0.2 * np.diag(np.diag(W))

def reconcile(W):
    Wi = np.linalg.inv(W)
    G = np.linalg.solve(S.T @ Wi @ S, S.T @ Wi)
    return base @ (S @ G).T

old_share = bottom[:half].sum(0) / bottom[:half].sum()
results = {
    "separate forecasts": base,
    "bottom-up": base[:, 1:] @ S.T,
    "top-down": np.outer(base[:, 0], old_share) @ S.T,
    "weights by variance": reconcile(np.diag(np.diag(W))),
    "full covariance (MinT)": reconcile(shrunk),
}
gap = np.abs(base[half:, 0] - base[half:, 1:].sum(1)).mean()
print(f"mean gap between the total and the sum of the parts: {gap:.1f}")
print("root mean squared error      total     big   2nd   3rd  small")
for name, f in results.items():
    r = np.sqrt(((f - y)[half:] ** 2).mean(0))
    print(f"{name:26s} {r[0]:7.2f} {r[1]:7.2f} {r[2]:5.2f} {r[3]:5.2f} {r[4]:5.2f}")
```

| Root mean squared error | Total | Largest | Second | Third | Smallest |
|---|---|---|---|---|---|
| Separate forecasts | 4.77 | 9.35 | 8.43 | 6.23 | 3.46 |
| Bottom-up | 7.58 | 9.35 | 8.43 | 6.23 | 3.46 |
| Top-down | 4.77 | 8.88 | 7.82 | 6.06 | 3.38 |
| Weights by variance | 4.86 | 9.09 | 8.06 | 6.19 | 3.44 |
| Full covariance (MinT) | 4.82 | 9.08 | 8.07 | 6.19 | 3.44 |

The separate forecasts disagree by 4.3 on average. Adding up the parts makes the total much worse. Top-down is best here, because in this invented city the true shares never change. If they drifted, it would lose. The combined methods are almost as good for the total as the direct forecast and better for every part, and one need not know in advance which level deserves trust. This is their real advantage.

A detail that good interviewers like: *quantiles do not add up*. The 80 percent quantile of the city is not the sum of the 80 percent quantiles of the districts, because not all districts have a strong day at once. To get coherent distributions, one draws samples for the parts and adds them up sample by sample. **Temporal hierarchies**, hours within days within weeks, are treated in the same way.

### Global models

Exponential smoothing and ARIMA learn from one series at a time. Such models are called **local**. A supermarket has 20,000 products, and most have a short or thin history. The spice with three sales says nothing about Christmas. But all spices together say a lot. A **global model** is one model that is trained on the series of all products together. It learns what is common, for example what a promotion does, and applies it to a product that has never had one.

In practice this becomes an ordinary table. Each row is one product on one day. The columns are things that were known at the origin: the sales 7 and 14 days earlier (**lags**), means over the last 7 and 28 days, the day of the week, the kind of product, the planned price and promotion. The target is the sales of the day. **Gradient-boosted trees** are a natural choice for such tables (Chapter 74 explains them). In the M5 competition they dominated: the winner built 220 models with LightGBM, a library for boosted trees, and averaged six of them for each series. According to the report, essentially all of the best 50 teams learned across products. The winner's error was 22.4 percent smaller than that of the best baseline.

One trap is almost always asked about. A tree divides the data at limits and answers with a mean of training values. So it can never predict anything larger than what it has seen. If the sales double after a success, the tree stays at the old maximum. The cure is **scaling**: divide the target and the lags by the recent level of the product, let the model predict the *ratio*, and multiply again. Then a product that sells 2,000 pieces teaches the same lesson as one that sells 20. The weights in the training must be chosen consciously, because after the division small products would count as much as large ones.

The program creates 400 products with four kinds of weeks and promotions, and it forecasts one week ahead. From day 115 on, the scatter of the demand grows. This will matter for the quantiles in the last part of the output.

```python
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
# 400 products, 200 days. One model for all of them, one week ahead.
gl_rng = np.random.default_rng(8415)
gl_n, gl_T, gl_h = 400, 200, 7
gl_kind = gl_rng.integers(0, 4, gl_n)                 # four kinds of products
gl_weeks = gl_rng.dirichlet(np.full(7, 12.0), 4) * 7  # each kind has its own week
gl_base = np.exp(gl_rng.normal(2.5, 1.0, gl_n))
gl_level = gl_base * np.exp(np.cumsum(gl_rng.normal(0, 0.02, (gl_T, gl_n)), 0))
gl_promo = (gl_rng.random((gl_T // 5, gl_n)) < 0.12).repeat(5, 0)   # planned, 5 days
gl_lift = np.array([1.3, 1.6, 2.0, 2.6])[gl_kind]
gl_mean = gl_level * gl_weeks[gl_kind][:, np.arange(gl_T) % 7].T
gl_mean = gl_mean * np.where(gl_promo, gl_lift, 1.0)
# From day 115 on, customers become less regular: the scatter grows, not the mean.
gl_r = np.where(np.arange(gl_T) < 115, 8.0, 2.5)[:, None]
gl_y = gl_rng.negative_binomial(gl_r, gl_r / (gl_r + gl_mean)).astype(float)

def features(t):
    """What is known at the end of day t - 7 about day t."""
    past = gl_y[t - gl_h - 27:t - gl_h + 1]           # 28 days, last known day included
    clean = np.where(gl_promo[t - gl_h - 27:t - gl_h + 1], np.nan, past)
    level28 = np.nanmean(np.vstack([clean, past.mean(0)]), 0) + 0.5
    level7 = past[-7:].mean(0) + 0.5
    same_day = past[::-1][0::7][:4].mean(0)
    return np.c_[level28, level7, same_day, np.full(gl_n, t % 7), gl_kind,
                 gl_promo[t], np.log(level28)]

def rows(days):
    X = np.vstack([features(t) for t in days])
    return X, np.concatenate([gl_y[t] for t in days])

Xtr, ytr = rows(range(35, 150))
Xte, yte = rows(range(157, 200))                      # a gap of 7 days: no overlap
scale_tr, scale_te = Xtr[:, 0], Xte[:, 0]

def ratios(X):
    """The same columns, but the levels are divided by the product's own level."""
    return np.c_[X[:, 1] / X[:, 0], X[:, 2] / X[:, 0], X[:, 3:]]

def trees(X, y, Xnew, w=None, **kw):
    m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05,
                                      min_samples_leaf=60, random_state=0, **kw)
    return m.fit(X, y, sample_weight=w).predict(Xnew)

plain = trees(Xtr, ytr, Xte)
scaled = scale_te * trees(ratios(Xtr), ytr / scale_tr, ratios(Xte), scale_tr)
blind = scale_te * trees(ratios(Xtr)[:, [0, 1, 2, 3, 5]], ytr / scale_tr,
                         ratios(Xte)[:, [0, 1, 2, 3, 5]], scale_tr)
truth = np.concatenate([gl_mean[t] for t in range(157, 200)])
promo = Xte[:, 5] == 1
print("WAPE                       all days   promotion days")
for name, f in [("mean of 4 same days", Xte[:, 2]), ("trees, raw units", plain),
                ("trees, scaled units", scaled), ("scaled, no promotion plan", blind),
                ("true mean (best possible)", truth)]:
    e = np.abs(f - yte)
    special = e[promo].sum() / yte[promo].sum()
    print(f"{name:26s} {e.sum() / yte.sum():8.1%} {special:12.1%}")

# Now ask the same models for the sum of all products, as if it were one more product.
day = 199
one = features(day)
total = one[:, :3].sum(0)
row = np.r_[total, day % 7, 1, 0, np.log(total[0])][None]
raw = trees(Xtr, ytr, row)[0]
sc = row[0, 0] * trees(ratios(Xtr), ytr / scale_tr, ratios(row), scale_tr)[0]
print(f"total of all products on day {day}: real {gl_y[day].sum():.0f}, "
      f"raw trees {raw:.0f}, scaled trees {sc:.0f}")

# The 80 percent quantile, for ordering. Correct it with the newest weeks.
cal = np.concatenate([np.full(gl_n, t) for t in range(35, 150)]) >= 120
fit, new = ~cal, ratios(Xte)
q_model = HistGradientBoostingRegressor(loss="quantile", quantile=0.8, max_iter=200,
                                        learning_rate=0.05, min_samples_leaf=60,
                                        random_state=0)
q_model.fit(ratios(Xtr)[fit], (ytr / scale_tr)[fit], sample_weight=scale_tr[fit])
miss = (ytr / scale_tr)[cal] - q_model.predict(ratios(Xtr)[cal])
shift = np.quantile(miss, 0.8)
q_raw = scale_te * q_model.predict(new)
q_fix = scale_te * (q_model.predict(new) + shift)
def order_cost(q):
    q = np.ceil(np.maximum(q, 0))
    return np.mean(8 * np.maximum(yte - q, 0) + 2 * np.maximum(q - yte, 0))
print(f"shift from the newest weeks: {shift:+.3f} of the product's level")
for name, q in [("order the predicted mean", scaled), ("order the 80% quantile", q_raw),
                ("quantile, corrected", q_fix)]:
    slow = truth < 5
    print(f"{name:26s} covered {np.mean(yte <= np.ceil(q)):.1%} (slow sellers "
          f"{np.mean(yte[slow] <= np.ceil(q[slow])):.1%}), cost {order_cost(q):.2f}")
```

| Forecast, one week ahead | WAPE, all days | WAPE, promotion days |
|---|---|---|
| Mean of the last four same days | 61.0 % | 58.5 % |
| Trees, raw units | 55.0 % | 54.1 % |
| Trees, scaled units | 54.1 % | 53.6 % |
| Scaled, without the promotion plan | 56.1 % | 55.8 % |
| The true mean, the best that is possible | 51.3 % | 51.8 % |

The numbers look terrible, and yet the best model is less than three points away from perfection. Look at this distance to the last line, because only this part can be avoided. Without the promotion plan it is 4.8 instead of 2.8 points. With such noisy products, more than 50 percent of error is unavoidable. So never judge a WAPE alone. Compare it with a baseline below and, if possible, with an estimate of the noise.

Now look at the line about the total. We asked the same models for the sum of all products, as if it were one more product. The real sum was 9,089. The model in raw units says 295, because it had never seen a product of this size. The scaled model says 8,726. Islam and Mohammed (2026) describe this collapse in a production system and in public data. In their production system, the total was predicted 30 to 50 times too low, and scaling each series prevented it.

The last lines treat the order quantity. The quantile model was trained on the older data. On the newer, more scattered days it covers 78.4 percent of the cases instead of 80 or more. (Because salads are whole numbers and we round up, a good answer lies a little *above* 80.) The cure is simple. Take the most recent weeks, which the model has not seen, and measure how much must be added so that 80 percent of them are covered. This is a **conformal correction**: the errors on fresh data become the safety margin (Romano, Patterson and Candès, 2019, combine this idea with quantile regression). Here one adds 13.7 percent of the product's level, and the coverage becomes 82.3 percent and the cost falls from 54.62 to 53.93. Ordering the predicted *mean* would cost 62.93.

**Neural networks** take the same step further. **DeepAR** (Salinas et al., 2017) reads the past day by day with a recurrent network. It outputs the parameters of a distribution for the next day, for example $\mu$ and $r$ of a negative binomial. For several days ahead, one draws a value, feeds it back, draws the next, and repeats this for many paths. The paths are samples of the future and can be added up for any period. **MQ-RNN** (Wen et al., 2017) predicts several quantiles for all horizons directly, without feeding anything back. The **temporal fusion transformer** (Lim et al., 2019) has separate entrances for fixed properties, known future inputs and inputs that are known only for the past, and it combines recurrent layers with attention. Such models can represent a product by a learned vector, an **embedding**, so that similar products share what they have learned.

Are they better than trees? Sometimes. Zeng and colleagues (2022) reported that a single linear layer was better than the transformer models that existed then, on nine data sets with long horizons. A network pays off with very many series, rich inputs, or if one needs joint paths of the future. A global model also has a risk of its own: all products share its mistakes. If it is wrong about Easter, it is wrong for 20,000 products at the same time, and the errors do not average out.

A word on the training loss for counts. The squared error is dominated by the few large products, and the logarithm fails at zero. Many teams in the M5 competition used the **Tweedie loss**. It belongs to a distribution with many zeros and positive amounts, whose variance grows with a power of the mean, $\mu^p$ with $p$ between 1 and 2. Its derivative with respect to the forecast $\mu$ is $(\mu-y)/\mu^p$. So the best answer is still the mean, but an error of 10 counts much less for a product that sells 1,000 than for one that sells 20.

### Covariates

A **covariate** is any additional information besides the past sales. **Price** and **promotions** are the strongest. **Holidays and events** come next. It is best to describe them by the distance in days: two days before Christmas, one day after. Demand rises before a holiday and falls after it, and the model can see this only if it knows the distance. Then follow the **weather**, **marketing**, and the **product lifecycle**, which means launch, maturity and end. Products also influence each other. When one salad is on promotion, the others sell less. This is **substitution**, and if it happens between one's own products, **cannibalization**. Other products are bought *together*, such as pasta and sauce. Finally there are **leading indicators**, for example searches and page views, which rise before the sales do. Be careful with the last ones: the number of views also depends on where we show the product.

For every covariate, ask one question: *will we know it when the forecast is made?* **Known-future covariates** are the calendar, planned prices and planned promotions. Others are only **observed historically**: the real weather, the real number of visitors, the prices of competitors. For the weather there is a third case. On Monday we do not know Friday's rain, but we do know Monday's *weather forecast* for Friday.

From this follow two typical errors that make a test too good. The first is to use the *effect* of a promotion, for example the additional sales it brought, instead of the fact that it is planned. The second is to train with the real weather of the target day. In the test this looks excellent, and in service the column is missing or contains only a forecast. So the history must contain the weather *forecasts* as they were at that time. The general name for this is **leakage**, information from the future (Chapter 72).

Finally, distinguish two questions. “How much will we sell, given that the promotion is planned?” is a prediction, and past data can answer it. “Shall we make this promotion?” asks for an *effect*. Products for promotions were chosen by people, often because a success was expected. So the past does not answer this directly. We come back to this with prices.

### Cold start

A new dressing goes on sale tomorrow. It has no history. This is the **cold start**. Three sources help. The first is similar products: the same category, brand, price, a similar description or picture. The second is the usual course of a launch in the category, the **launch curve**. The third is early signals: reservations, entries on wish lists, page views.

As soon as the first sales arrive, a new question appears. How much should we believe in three days of data, and how much in the category? There is an exact answer in a simple model, and it gives the right feeling for all others. Suppose that the daily rates of the products in the category scatter around a mean $m$ with the variance $v$, in the form of a gamma distribution. The sales of a product with the rate $\lambda$ are Poisson. After $n$ days with $s$ sales altogether, Bayes' rule gives a gamma distribution again, and its mean is

```math
\hat\lambda=\frac{bm+s}{b+n},\qquad b=\frac mv .
```

To see why, multiply the two parts that contain $\lambda$. The gamma density with the mean $m=a/b$ is proportional to $\lambda^{a-1}e^{-b\lambda}$. The Poisson probability of $s$ sales in $n$ days is proportional to $\lambda^se^{-n\lambda}$. The product is $\lambda^{a+s-1}e^{-(b+n)\lambda}$, a gamma density with $a+s$ and $b+n$. Its mean is $(a+s)/(b+n)$, and $a=bm$. The variance of a gamma distribution is $a/b^2=m/b$, therefore $b=m/v$.

Read it like this: the category counts like $b$ additional days with the mean sales $m$. Let the category have the mean 10 and the variance 25, so $b=0.4$. After one day with 3 sales, the estimate is $(4+3)/1.4=5$. After ten days with 30 sales, it is $34/10.4=3.3$. The more the products of a category differ, the less the category says, and the faster we believe the product itself. This pull towards the mean of the group is called **shrinkage**, and the category plays the role of a **hierarchical prior**.

```python
import numpy as np
# New products: how much do we trust the first days, how much the category?
cs_rng = np.random.default_rng(8416)
cs_n, cs_days = 5000, 28
# Old products of the same category: their daily rates scatter around 10.
cs_old = cs_rng.gamma(4.0, 2.5, 300)
m, v = cs_old.mean(), cs_old.var(ddof=1)
b = m / v                                             # weight of the category, in days
a = m * b
true = cs_rng.gamma(4.0, 2.5, cs_n)
sales = cs_rng.poisson(true, (cs_days, cs_n))
print(f"category: mean {m:.2f}, variance {v:.1f}, "
      f"so the prior counts like {b:.2f} days")
print("root mean squared error")
print("days of sales    own mean   category mean   combined")
for d in [0, 1, 2, 4, 7, 14, 28]:
    own = sales[:d].mean(0) if d else np.full(cs_n, np.nan)
    both = (a + sales[:d].sum(0)) / (b + d)
    r = lambda f: np.sqrt(np.mean((f - true) ** 2))
    print(f"{d:8d} {r(own):15.2f} {r(m):13.2f} {r(both):11.2f}")
```

| Days of sales | Own mean | Category mean | Both together |
|---|---|---|---|
| 0 | – | 5.03 | 5.03 |
| 1 | 3.15 | 5.03 | 2.67 |
| 4 | 1.58 | 5.03 | 1.51 |
| 14 | 0.84 | 5.03 | 0.83 |

(Root mean squared error of the estimated daily rate.) The combination is never worse than either source. The gain is largest on the first days, which are the days when a new product is decided. In a large system the category is replaced by the prediction of the global model for this product, and the principle remains. Also the *distribution* of a new product must be wide. A single number would hide that we know almost nothing. What follows for the first order depends on the costs: with a high critical ratio a wide distribution means more stock, and with a low one less.

### Pretrained time series models

Since 2023 there has been a new kind of forecaster. A large network is trained once on a huge collection of time series from many fields. Then it forecasts a series that it has never seen, without any training on it. This is called **zero-shot** forecasting, and such networks are called **time-series foundation models**.

How can one network read salads and electricity? Two steps make it possible. First, each series is **scaled**, for example divided by the mean of its past, so that all series have a similar size. Secondly, it is cut into **tokens**, small units that a transformer can read, as a language model reads words. **Chronos** (Ansari et al., 2024) divides the scaled values into a fixed number of ranges, and each range is a “word”. The network then predicts the probabilities of the next word, so it gives a whole distribution. **TimesFM** (Das et al., 2023) uses short pieces of the series, **patches**, as tokens. Many newer models are trained with quantile losses and give several quantiles directly.

The first models saw only the past of one series. For a shop this is a serious gap, since the planned promotion is the most important information. **Chronos-2** (Ansari et al., 2025) accepts groups of related series and covariates. According to its abstract it leads on three collections of tests, and by a wide margin where covariates exist. **TimesFM-3**, presented by Google in August 2026, also reads known future covariates and predicts nine quantiles from 10 to 90 percent for the whole horizon at once. Its description reports the first place among pretrained models on three benchmarks, but this is the authors' own report. The open model $`t_0`$ (Meyer et al., 2026) reports that known future inputs raised its score by 6.3 points on 30 tasks.

Should the supermarket use one? Three comparisons by other authors give a sober picture. Olivares and colleagues (2025) took care that no test data had been seen in the pretraining. They found that statistical models and their combinations were *better* than the foundation models in their comparison, on 15 public competition data sets. Iyer and Dabbeeru (2026) compared trees, foundation models, a transformer and a “world model” on four retail data sets. The mean of their tuned world model and LightGBM was best in 22 of 27 cases. LightGBM was strong for products with many promotions and long histories, and much weaker for products that were not in the training. And Soni and colleagues (2026) showed a simple rule that looks at the history of a series and sends it to the expensive or the cheap model. On one data set this was slightly more accurate than always using the foundation model, with less than a third of the series sent to it.

From this follows practical advice. Use a pretrained model as an additional baseline, which costs a day of work and no training. It is most attractive for new products, new regions and small teams. It does not know that a sale of 50 was a sold-out shelf. It does not know your costs. And its quantiles must be checked on your own past like all others. In particular, many of these models stop at the 90 percent quantile, and a product with the critical ratio 0.95 needs a number beyond this.

## Judging a forecast

### Metrics

Which forecast is the best one? This sounds like a question about models, but it is first a question about the measure. Take three products.

| Product | Real sales $y$ | Forecast $f$ | Absolute error | Error relative to the sales |
|---|---|---|---|---|
| Milk | 100 | 90 | 10 | 10 % |
| Spice | 2 | 5 | 3 | 150 % |
| Dressing | 0 | 1 | 1 | not defined |

**MAPE**, the mean absolute percentage error, is the mean of the last column. It is popular, because everybody understands percent. It has three defects. For zero sales it does not exist. For small sales it explodes: the unimportant spice determines the result. And it is unfair to high forecasts. If we forecast too low, the error can never be more than 100 percent. If we forecast too high, it has no limit. The consequence is not obvious. Suppose that the demand is 2 or 10, each with probability one half. The forecast 6 has an expected percentage error of $(200+40)/2=120$ percent. The forecast 2 has $(0+80)/2=40$ percent. So a model that is trained or selected by MAPE learns to forecast much too low, and shops with such a model are empty.

**WAPE**, the weighted absolute percentage error, avoids this. It adds up all absolute errors and divides by the sum of all sales, here $14/102=13.7$ percent. Zeros do no harm, and each product counts according to its volume. For the planning of trucks and people this is right. But the large products hide the small ones: the error of the spice hardly matters. So report WAPE also separately for groups, for example for the slowest half of the products.

**Bias** keeps the sign. The sum of the forecasts is 96, and the sum of the sales 102, so we are $-5.9$ percent too low on average. Bias deserves its own line on every dashboard. Random errors cancel out in the warehouse over a week, but a bias fills or empties it systematically. (Some people define the sign the other way round, so always say it.)

**MAE and RMSE.** The mean absolute error (MAE) has the median as its best answer, and the root mean squared error (RMSE) has the mean. For skewed sales these two numbers are far apart. So one forecast cannot be best for both measures, and it makes no sense to train for one and to be judged by the other.

**MASE** divides the MAE of a product by the MAE that the naive forecast had on its past. A value below 1 means better than the naive method. It has no unit, so different products and even different data sets can be averaged. Many public comparisons use it, or a squared version, as M5 did.

For distributions we need other measures. **Coverage** asks: how often was the real value inside the interval? If the 90 percent interval contains the truth in 70 percent of the cases, it is too narrow, and we will order too little. But coverage alone can be satisfied by nonsense: an interval from zero to infinity always contains the truth. So **sharpness** is the second question: how narrow are the intervals, *provided* that the coverage is right?

The **pinball loss** measures one quantile and combines both questions. For the 80 percent quantile, each missing unit costs 0.8 and each surplus unit 0.2. If you take the average of twice this loss over all quantiles from 0 to 1, you get the **CRPS**, the continuous ranked probability score, a measure for the whole distribution. It can also be calculated from samples. Let $X$ and $X'$ be two independent draws from the forecast and $y$ the real value. Then

```math
\mathrm{CRPS}=\mathbb E\vert X-y\vert-\tfrac12\thinspace\mathbb E\vert X-X'\vert .
```

The first term punishes distance from the truth. The second gives something back for honest uncertainty. For example, the forecast says 30 or 50 with equal probability, and the truth is 40. The first term is 10. Two draws differ by 20 in half of the cases, so the second is $\frac12\cdot10=5$. The CRPS is 5. For a forecast without uncertainty the second term is zero, and the CRPS is simply the absolute error. The unit is salads, as for the MAE. Measures of this kind are called **proper scoring rules**: on average nobody can improve his score by reporting something else than what he believes. (Chapter 53 of the first volume proves this and derives the formula.)

The program judges five forecasts for 500 products by six measures. The last column is the real cost with 8 euros per missing and 2 euros per surplus unit. Look for the winner of each column.

```python
import numpy as np
# One set of products, five forecasts. Which one is "best" depends on the measure.
me_rng = np.random.default_rng(8417)
me_n, me_T = 500, 200
me_rate = np.exp(me_rng.normal(1.2, 1.2, me_n))
me_y = me_rng.negative_binomial(2, 2 / (2 + me_rate), (me_T, me_n)).astype(float)
past, y = me_y[:100], me_y[100:]
mean = past.mean(0)
candidates = {
    "mean": mean,
    "median": np.median(past, 0),
    "zero": np.zeros(me_n),
    "80% quantile": np.quantile(past, 0.8, axis=0),
    "0.7 x mean": 0.7 * mean,
}
scale = np.abs(np.diff(past, axis=0)).mean(0)         # error of "same as yesterday"
print("forecast        RMSE   WAPE   MAPE*   MASE    bias   cost")
for name, f in candidates.items():
    e = y - f
    nonzero = y > 0
    rmse = np.sqrt(np.mean(e ** 2))
    wape = np.abs(e).sum() / y.sum()
    ratio = np.abs(e) / np.where(nonzero, y, 1)
    mape = ratio[nonzero].mean()
    mase = np.mean(np.abs(e).mean(0)[scale > 0] / scale[scale > 0])
    q = np.ceil(f)
    cost = np.mean(8 * np.maximum(y - q, 0) + 2 * np.maximum(q - y, 0))
    print(f"{name:13s} {rmse:6.2f} {wape:6.1%} {mape:6.1%} {mase:6.2f} "
          f"{-e.sum() / y.sum():+7.1%} {cost:6.2f}")
print(f"* only on the {np.mean(y > 0):.0%} of the days with any demand")
```

| Forecast | RMSE | WAPE | MAPE (days with sales) | MASE | Bias | Cost |
|---|---|---|---|---|---|---|
| Mean | **10.85** | 59.9 % | 91.8 % | 0.76 | −1.2 % | 22.92 |
| Median | 11.17 | **58.4 %** | 78.2 % | **0.72** | −19.1 % | 27.21 |
| Zero | 18.34 | 100.0 % | 100.0 % | 1.07 | −100 % | 62.75 |
| 80 percent quantile | 13.11 | 82.2 % | 156.5 % | 1.02 | +53.0 % | **19.77** |
| 0.7 times the mean | 11.76 | 59.4 % | **69.8 %** | 0.74 | −30.8 % | 28.99 |

Every column has another winner. The forecast with the best MAPE is an artificially reduced one, and it causes almost the highest cost. The forecast with the lowest cost looks bad in every other column, because it is deliberately too high. This is why the most important measure is the **decision-level cost**: let the ordering rule work with the forecast on past days, and count the euros for missing and surplus units, transport and storage.

One more idea belongs here. **Forecast value added** compares each step of the process with a simple method *before* it. Does the large model beat the seasonal naive forecast? Do the corrections that planners make by hand beat the model? Such a comparison is sometimes unpleasant, because it can show that a respected step makes the numbers worse. Record both numbers, before and after the correction, and then the question answers itself.

### Backtesting

A test must repeat the situation of the real service. Stand at a day in the past, use only what was known at that time, forecast, move on, and repeat. This is the rolling origin that we have already used. A random division of the days into training and test data is wrong. The model would know Tuesday and Thursday when it is asked for Wednesday.

Five details separate a good **backtest** from a bad one.

First, leave a gap. If we forecast seven days ahead, the last training target must lie before the origin, and the newest feature must be seven days older than the target. In the global-model program above, the function `features` therefore stops at $t-7$.

Secondly, reconstruct the past as it *looked then*. Corrected sales, later prices and the final stock numbers were not known. Chapter 72 calls this point-in-time correctness.

Thirdly, choose origins from a whole year if possible. A model that was tested only in May knows nothing about Christmas. And report each horizon separately.

Fourthly, errors of neighbouring days are related. Twenty products on one rainy day are not twenty independent proofs. So compare two models *per origin* and look at the scatter of these differences.

Fifthly, separate choosing from judging. If you select among thirty models on the same weeks, the winner looks better than it is. Keep the last weeks untouched for one final test.

For orders there is an additional difficulty. We want to replay the past with a *different* order. If we would have ordered less than was really in the shop, we can calculate what would have happened. If we would have ordered more and the shop was sold out, we do not know how much more would have been sold. The backtest is censored too. One can estimate the missing part, use only days with enough stock, or test in the real world.

## Inventory decisions

### Orders that take several days

Salads arrive the next morning. Coffee does not. The supplier needs four days, and this delay from order to arrival is the **lead time** $L$. During these days customers go on buying. So the order must take into account the demand until it arrives.

Let $D_j$ be the demand on day $j$, with the mean $\mu$ and the variance $\sigma^2$ each day, and let $D^{(L)}=\sum_{j=1}^LD_j$ be the sum. The mean of the sum is simply $L\mu$. For the variance, subtract the mean of each day and square the sum. The square contains each day with itself and each pair of days twice:

```math
\mathop{\mathrm{Var}}\nolimits (D^{(L)})=L\sigma^2+
2\sum_{1\le i< j\le L}\mathop{\mathrm{Cov}}\nolimits (D_i,D_j).
```

If the days are independent, all covariances are zero, and the standard deviation of the sum is $\sigma\sqrt L$. It grows more slowly than the mean, because strong and weak days partly compensate each other.

Now the shop can define a level. When the stock falls to this **reorder level**, it orders:

```math
L\mu+z\sigma\sqrt L .
```

The first part covers the expected demand. The second is the **safety stock**, protection against bad luck. The number $z$ comes from the normal distribution: $z=\Phi^{-1}(u)$, where $u$ is the wanted probability that the stock is enough, and $\Phi$ is the cumulative distribution function of the standard normal distribution. For $u=0.975$ it is 1.96. If the shop sells 50 packages of coffee per day with a standard deviation of 15, and $L=4$, it orders at $200+1.96\cdot15\cdot2=259$. This holds in the normal model with stock in any amount. For slow sellers and whole packages, take the quantile of the real distribution instead and round up.

In most textbooks the story ends here. In practice there are two traps, and both make the safety stock too small.

**The first trap: which days must be covered?** Suppose that the shop looks at its stock once per week, every $R=7$ days, and the order needs $L=4$ days. An order of this Monday arrives on Friday. The next chance to order is next Monday, and *that* order arrives on the Friday after. So today's order must last until then, for $R+L=11$ days. This is the **protection interval**. With daily checks it is $1+4=5$ days and not 4. The program simulates each case for 200,000 days. The stock *on the way* must be counted too when one orders. Otherwise one orders the same coffee again every day until the first delivery arrives. The stock on the shelf plus the stock on the way is called the **inventory position**.

```python
import numpy as np
from scipy.stats import norm
# Stock is checked every R days, and an order arrives L days later.
# Which days must it cover?
iv_sim = np.random.default_rng(8418)
def simulate(R, L, cover, z, days=200_000, mu=50.0, sd=15.0, lead_sd=0):
    """Order up to `cover` days of demand plus safety. Unmet demand is lost."""
    level = cover * mu + z * sd * np.sqrt(cover)
    shelf, coming = level, {}
    lost = total = 0.0
    out_days = 0
    demand = np.maximum(iv_sim.normal(mu, sd, days), 0)
    for t in range(days):
        shelf += coming.pop(t, 0.0)
        if t % R == 0:
            order = level - shelf - sum(coming.values())
            if order > 0:
                # Arrives in the morning of day t + L.
                coming[t + L] = coming.get(t + L, 0.0) + order
        d = demand[t]
        lost += max(d - shelf, 0)
        out_days += d > shelf
        shelf = max(shelf - d, 0)
        total += d
    return out_days / days, 1 - lost / total

z = norm.ppf(0.975)
print("check every  arrives after  covers   safety stock   days short   demand served")
for R, L, cover in [(1, 4, 4), (1, 4, 5), (7, 4, 4), (7, 4, 11)]:
    out, fill = simulate(R, L, cover, z)
    print(f"{R:6d} days {L:9d} days {cover:7d} {z * 15 * np.sqrt(cover):12.1f} "
          f"{out:14.1%} {fill:12.1%}")
```

| Check every | Arrives after | Days covered | Safety stock | Days with a shortage | Demand served |
|---|---|---|---|---|---|
| 1 day | 4 days | 4 (wrong) | 58.8 | 22.5 % | 93.9 % |
| 1 day | 4 days | 5 | 65.7 | 1.8 % | 99.6 % |
| 7 days | 4 days | 4 (wrong) | 58.8 | 48.7 % | 57.8 % |
| 7 days | 4 days | 11 | 97.5 | 0.4 % | 99.9 % |

Forgetting one single day changes the shortages from 2 to 22 percent of the days.

**The second trap: the days are not independent for the forecaster.** The formula $\sigma\sqrt L$ needs independent errors. But suppose that our forecast of the *level* is too low. Then it is too low for all four days at once, and nothing compensates. The model of simple smoothing shows how much this matters. In the section on horizons we wrote the future day as $y_{T+j}=\ell_T+\alpha(\varepsilon_{T+1}+\dots+\varepsilon_{T+j-1})+\varepsilon_{T+j}$. Now add up the days $j=1$ to $L$ and ask how often each error appears. The last one, $\varepsilon_{T+L}$, appears once. The one before appears once by itself and once more, with the factor $\alpha$, in the following day. The first appears with $1+\alpha(L-1)$. So

```math
\mathrm{Var}\Big(\sum_{j=1}^Ly_{T+j}\Big)=\sigma^2\sum_{i=0}^{L-1}(1+i\alpha)^2 .
```

For $\alpha=0.3$ and $L=4$ the sum is $1+1.69+2.56+3.61=8.86$ instead of 4. The standard deviation is almost 50 percent larger than $\sigma\sqrt L$. In practice nobody needs this formula. One measures the errors of past forecasts *for the whole interval*: for each origin, the real sum of the next five days minus the predicted sum. The quantile of these errors is the safety stock, and all dependence is already inside.

**The lead time itself can be uncertain.** Let it be a random whole number of days, independent of the daily demands. If we knew $L$, the variance would be $L\sigma^2$ and the mean $L\mu$. The rule of total variance adds the mean of the variances and the variance of the means:

```math
\mathop{\mathrm{Var}}\nolimits (D^{(L)})=\sigma^2\thinspace\mathbb E[L]+\mu^2\mathop{\mathrm{Var}}\nolimits (L).
```

With a mean of 4 days and a standard deviation of only one day, this is $225\cdot4+2500\cdot1=3400$. The standard deviation rises from 30 to 58. The supplier's one day of uncertainty matters more than all the customers together, because it is multiplied by the *mean* demand. So a more reliable supplier can be worth more than a better forecast. If a storm delays the trucks and at the same time makes people buy more, the two are not independent, and the formula gives too little. Then one must look at both together.

### How often should we order?

If every order costs a fixed amount, for the truck and the unloading, one should not order every day. But large, rare orders lie long in the shop. Let the demand be $d$ units per day without uncertainty, the fixed cost $K$ per order, and the storage cost $h$ per unit and day. With orders of size $Q$ there are $d/Q$ orders per day, and the stock is $Q/2$ on average, because it falls evenly from $Q$ to zero. The daily cost is

```math
\frac{Kd}{Q}+\frac{hQ}{2},\qquad\text{smallest for}\quad Q=\sqrt{\frac{2Kd}{h}} .
```

The derivative $-Kd/Q^2+h/2$ is zero there. This is the **economic order quantity**, EOQ. With 40 euros per truck, 50 packages per day and 0.10 euros of storage per package and day, $Q=\sqrt{2\cdot40\cdot50/0.1}=200$. So a truck comes every four days. Both parts of the cost are then equal, 10 euros per day each. The curve is flat near its lowest point: with $Q=250$ the cost is only 20.5 instead of 20 euros. So a round number of pallets does no harm. With uncertain demand, one combines both ideas: when the inventory position falls below a level $s$, order up to a level $S$. This is an **$`(s,S)`$ policy**. The safety stock is in $s$, and the EOQ is approximately $S-s$.

### What uncertainty costs

How much money is a better forecast worth? For normally distributed demand this has a beautiful answer. Order $q=\mu+z\sigma$. First we need the expected shortage. Write $D=\mu+\sigma X$ with a standard normal $X$, whose density is $\varphi$. Then the shortage is $\sigma(X-z)^+$, and

```math
\mathbb E[(X-z)^+]=\int_z^\infty(x-z)\thinspace\varphi(x)\thinspace dx=\varphi(z)-z\thinspace(1-\Phi(z)).
```

For the first part we used that $x\varphi(x)$ is the derivative of $-\varphi(x)$. The expected surplus follows from $(z-X)^+=(X-z)^++z-X$, whose mean is $\varphi(z)-z(1-\Phi(z))+z=\varphi(z)+z\Phi(z)$. Now multiply by the costs and add:

```math
\text{cost}=\sigma\thinspace\big[(C_u+C_o)\thinspace\varphi(z)+z\thinspace\big((C_u+C_o)\Phi(z)-C_u\big)\big].
```

At the best order $\Phi(z)=C_u/(C_u+C_o)$, so the last bracket is zero, and what remains is

```math
\text{smallest cost}=(C_u+C_o)\thinspace\varphi(z)\thinspace\sigma .
```

The cost is proportional to the standard deviation of the forecast error. With 8 and 2 euros, $z=0.84$ and $\varphi(z)=0.28$, it is $2.8\sigma$. For the salads with $\sigma=10$, uncertainty costs 28 euros per shop and day, even if we do everything right. A model that reduces $\sigma$ by one salad saves 2.80 euros per day. Multiply by shops, products and days, and you know how much the project may cost. This is an excellent sentence for an interview: *first the value of accuracy, then the model*.

### Risk pooling and what a service level means

The four shops could each keep their own safety stock of coffee. Or one keeps it for all in the warehouse outside the city. The second way needs less, and this is called **risk pooling** (Eppen, 1979). It is unlikely that all shops have a strong day at once.

Let $n$ shops each have a demand with the standard deviation $\sigma$, and let the correlation between any two of them be $\rho$. Separate safety stocks need $z\sigma$ each, together $nz\sigma$. For a common stock we need the standard deviation of the sum. Its variance contains $n$ single variances and $n(n-1)$ ordered pairs with the covariance $\rho\sigma^2$ each, so $n\sigma^2+n(n-1)\rho\sigma^2$. The common safety stock is therefore

```math
z\sigma\sqrt{n\big(1+(n-1)\rho\big)}.
```

For independent demands this is $z\sigma\sqrt n$, the “square-root law”: four shops need half of the separate stock, sixteen a quarter. For $\rho=1$, when all shops always move together, it is $nz\sigma$, and nothing is saved. The program checks the formula with random demands. Its second part belongs to the question after it.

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

| Correlation | Shops | Separate | Common | Share |
|---|---|---|---|---|
| 0 | 4 | 197.4 | 98.7 | 0.50 |
| 0 | 16 | 789.5 | 197.4 | 0.25 |
| 0.3 | 4 | 197.4 | 136.0 | 0.69 |
| 0.3 | 16 | 789.5 | 462.9 | 0.59 |
| 1 | 4 or 16 | | | 1.00 |

In each case the simulated common stock is enough in 94.9 to 95.1 percent of the periods, as intended. Already a correlation of 0.3 destroys a large part of the gain. So pooling pays most for products whose demand is different in each place, such as slow sellers and local tastes. It pays least for products that everybody buys on the same day, such as ice cream in a heat wave. This is why large networks keep slow sellers in a few central places and put fast ones near the customers. The price of pooling is the longer way to the customer.

The second classical question is what somebody means by “95 percent in stock”. There are two measures. The **cycle service level** is the probability that nothing runs out until the next delivery: $P(D\le S)$, where $S$ is the stock after a delivery. The **fill rate** is the share of the demand that is served from stock:

```math
1-\frac{\mathbb E[(D-S)^+]}{\mathbb E[D]},\qquad\mathbb E[(D-S)^+]=\sigma\big(\varphi(k)-k(1-\Phi(k))\big),\quad k=\frac{S-\mu}\sigma .
```

The formula for the shortage is the one that we have just derived. The program prints both for a mean of 100 and a standard deviation of 30.

| Cycle service level | Stock $S$ | Expected shortage | Fill rate |
|---|---|---|---|
| 0.80 | 125.2 | 3.35 | 96.65 % |
| 0.95 | 149.3 | 0.63 | 99.37 % |
| 0.99 | 169.8 | 0.10 | 99.90 % |

The fill rate is much higher, because usually only a few units are missing when something runs out. If a manager wants 95 percent and does not say which one, the two answers differ by a large amount of money. And the critical ratio of the newsvendor is a third thing. It follows from costs and says which cycle service level is *worth it*.

### Practice with correlated demand and a stockout

The demand per day has a standard deviation of 15 units. The delivery takes four days, and the wanted cycle service level is 97.5 percent. (To isolate one effect, we ignore the day of the next check here.) If the days are independent, the sum has the standard deviation $15\sqrt4=30$, and the safety stock is $1.96\cdot30=58.8$ units. Now let each pair of days have the correlation 0.5. There are six pairs, and each contributes the covariance $0.5\cdot15^2$ twice. The variance is $4\cdot15^2+2\cdot6\cdot0.5\cdot15^2=2250$, and the safety stock rises to $1.96\sqrt{2250}=93$ units. No single day has become more uncertain. The increase comes only from strong days that follow strong days.

On Monday the shop opens with 12 units and sells the last one in the afternoon. On Tuesday it also sells 12 and still has some left. The two numbers are equal and mean different things. Tuesday says “12”. Monday says “at least 12”. So store for each day the hours of availability, the price, promotions, signs of substitution, and when each value became known. If a program fills in Monday's demand, keep the original value next to it. How can one test such a filling method, if the truth is unknown? Take days on which the product did *not* run out, hide the sales after an invented hour, let the method fill them in, and compare.

### From one shop to a network

So far each product and shop was alone. In reality they compete. The shop has a limited number of shelves, the truck a limited space, and the kitchen made only 140 salads. If all individual orders together are too much, who gets less? This question is called **placement**, and one solves it with an **optimization program**.

Such a program has three parts. The **variables** are what we decide: $x_{ij}$, the amount of product $i$ for shop $j$. The **constraints** are what must not be violated: the sum over the shops is at most the supply, and the boxes in each shop are at most its room. The **objective** is what should be small: the cost. If everything is linear in the variables, it is a **linear program**, and solvers handle millions of variables. If some variables must be whole numbers, for example “does the truck drive or not”, it is a mixed-integer program, which is harder.

How does the uncertain demand get in? With **scenarios**. Draw 200 possible weeks from the forecast distribution, *with* the dependence between products and shops: when it rains, it rains for all. For each scenario $s$, two helper variables measure the shortage $u$ and the surplus $o$. They are connected by $x+u-o=D_s$ with $u,o\ge0$. The objective is the average cost over all scenarios plus the transport. The solver will never make $u$ and $o$ positive at the same time, because this would only cost money. So a problem with a kink, $(D-x)^+$, has become a linear one. For one product without limits the solution is again the critical quantile of the scenarios.

Sometimes the average is not enough. A pharmacy fears the one terrible week. A common measure for this is the **conditional value at risk**, CVaR. At 95 percent it is the mean cost of the worst 5 percent of the scenarios. It fits into a linear program through a small trick of Rockafellar and Uryasev:

```math
\mathrm{CVaR}_{0.95}=\min_t\left(t+\frac1{0.05}\thinspace\mathbb E\big[(\text{cost}-t)^+\big]\right).
```

To see why, look at the derivative with respect to $t$. It is $1-P(\text{cost}>t)/0.05$, and it is zero if exactly 5 percent of the costs lie above $t$. So the best $t$ is the 95 percent quantile. The second term then adds the mean excess of the worst 5 percent, which gives their mean. Here too, $(\cdot)^+$ becomes a helper variable. By adding the CVaR with a weight to the objective, one buys safety against bad weeks with a slightly higher average.

The program places three products in three shops. All three want more room than there is.

```python
import numpy as np
from scipy.optimize import linprog
# 3 products, 3 shops, 200 possible weeks. Decide how much of each product goes where.
lp_rng = np.random.default_rng(8419)
lp_mean = np.array([[60., 40., 20.], [30., 30., 30.], [10., 20., 5.]])
lp_supply = np.array([140., 95., 45.])                 # units that we have
lp_room = np.array([110., 105., 60.])                    # boxes that fit into each shop
lp_box = np.array([1.0, 1.0, 1.5])                     # boxes per unit
lp_short, lp_over = np.array([8., 3., 30.]), np.array([2., 1., 3.])
lp_carry = np.array([0.2, 0.3, 0.6])                   # transport per box and shop

def draw(K):
    # The weather of a shop is shared by all its products.
    weather = lp_rng.gamma(12, 1 / 12, (K, 1, 3))
    return lp_rng.poisson(lp_mean * weather * lp_rng.gamma(8, 1 / 8, (K, 3, 3)))

def solve(D, tail=0.0, beta=0.95, room=lp_room):
    """min average cost + tail * CVaR. Variables: x, shortage u, surplus o, t, w."""
    K = len(D)
    nx, nk = 9, 9 * K
    size = nx + 2 * nk + 1 + K
    su, so = np.repeat(lp_short, 3), np.repeat(lp_over, 3)
    trans = np.outer(lp_box, lp_carry).ravel()
    c = np.zeros(size)
    c[:nx] = trans
    c[nx:nx + nk], c[nx + nk:nx + 2 * nk] = np.tile(su, K) / K, np.tile(so, K) / K
    c[nx + 2 * nk], c[nx + 2 * nk + 1:] = tail, tail / ((1 - beta) * K)
    # Balance in every scenario: x + u - o = demand.
    eq = np.zeros((nk, size))
    eq[:, :nx] = np.tile(np.eye(9), (K, 1))
    eq[np.arange(nk), nx + np.arange(nk)] = 1
    eq[np.arange(nk), nx + nk + np.arange(nk)] = -1
    le = np.zeros((6 + K, size))
    for i in range(3):
        le[i, 3 * i:3 * i + 3] = 1                     # supply of product i
        le[3 + i, i:9:3] = lp_box                      # room in shop i
    for k in range(K):                                 # w_k >= cost_k - t
        le[6 + k, nx + 9 * k:nx + 9 * k + 9] = su
        le[6 + k, nx + nk + 9 * k:nx + nk + 9 * k + 9] = so
        le[6 + k, nx + 2 * nk], le[6 + k, nx + 2 * nk + 1 + k] = -1, -1
    right = np.r_[lp_supply, room, np.zeros(K)]
    bounds = [(0, None)] * (nx + 2 * nk) + [(None, None)] + [(0, None)] * K
    r = linprog(c, le, right, eq, D.reshape(K, 9).ravel(), bounds, method="highs")
    return r.x[:9].reshape(3, 3), r.fun, -r.ineqlin.marginals[:6]

def judge(x, D):
    cost = (lp_short[:, None] * np.maximum(D - x, 0)
            + lp_over[:, None] * np.maximum(x - D, 0)).sum((1, 2))
    cost = cost + (lp_box[:, None] * lp_carry * x).sum()
    worst = np.sort(cost)[-len(cost) // 20:].mean()
    return cost.mean(), worst

train, test = draw(200), draw(20_000)
x, value, shadow = solve(train)
# Plain rule: every shop orders its own quantile, then everything is cut to fit.
want = np.array([[np.quantile(train[:, i, j], lp_short[i] / (lp_short[i] + lp_over[i]))
                  for j in range(3)] for i in range(3)])
cut = want * np.minimum(1, lp_supply / want.sum(1))[:, None]
cut = cut * np.minimum(1, lp_room / (lp_box @ cut))
mean_x = solve(train.mean(0, keepdims=True))[0]
careful = solve(train, tail=1.0)[0]
print("the quantile rule needs the room", np.round(lp_box @ want), "of", lp_room)
for name, plan in [("quantiles, cut to fit", cut),
                   ("program with the mean only", mean_x),
                   ("program with 200 weeks", x),
                   ("same, careful about bad weeks", careful)]:
    m, w = judge(plan, test)
    print(f"{name:30s} mean cost {m:6.1f}, mean of the worst 5% {w:6.1f}")
print("plan of the program (rows products, columns shops):")
print(np.round(x).astype(int))
# With the shadow prices, each shop can decide alone: a quantile at a reduced ratio.
charge = lp_box[:, None] * (lp_carry + shadow[3:]) + shadow[:3, None]
ratio = (lp_short[:, None] - charge) / (lp_short + lp_over)[:, None]
alone = [[np.quantile(train[:, i, j], ratio[i, j], method="inverted_cdf")
          for j in range(3)] for i in range(3)]
print("the same plan from single decisions with these prices:")
print(np.array(alone).astype(int))
print("shadow price of supply", np.round(shadow[:3], 2),
      "and of room", np.round(shadow[3:], 2))
for j in range(3):
    more = solve(train, room=lp_room + np.eye(3)[j])[1]
    print(f"  one more box of room in shop {j + 1}: cost {more - value:+.2f}")
```

| Plan | Mean cost | Mean of the worst 5 % |
|---|---|---|
| Each shop its own quantile, then all cut in the same proportion | 570.6 | 1,522.9 |
| Optimization with the mean demand only | 638.8 | 1,678.5 |
| Optimization with 200 scenarios | 546.1 | 1,437.8 |
| The same, with weight on the bad weeks | 550.9 | 1,412.4 |

The costs are measured on 20,000 new weeks. The worst plan comes from an exact solver that knows only the *mean* of the demand. It sees no reason for any safety. Even the crude rule with quantiles is better. The scenarios bring the rest: they give the room to the third product, which is expensive when missing, and take it from the second, which is not. A good solver with a poor description of the uncertainty is not a good system.

The last lines show the **shadow prices**. For every constraint, the solver also says how much the cost would fall if it were loosened by one unit. One more box of room in shop 1 is worth 1.18, and solving again with one more box confirms this approximately (1.14; the price is exact only for a small change). One more unit of the third product would save 2.88. More of the first two would save nothing, because of the missing room. Such prices are worth more than the plan itself for some decisions: they tell where to rent room, and they can be used elsewhere as the “price” of a scarce resource. The bid multiplier for a budget in Chapter 80 is the same idea.

Large networks have several levels: supplier, central warehouse, regional ones, shops. This is called a **multi-echelon** network. Goods in the centre can still go everywhere (pooling). Goods in the shop are fast. If one shop is empty and another is full, a transfer between them, a **transshipment**, may be cheaper than a missing sale, and the program gets additional variables for it. The best division depends on how much the demands of the places move together. Service levels are **differentiated**: baby food gets a higher target than scented candles. For goods that spoil or go out of fashion, the overage cost includes the loss of value, so the critical ratio and the stock are lower.

Long chains have one more disease. Suppose that a shop orders every day up to the level “forecast times 5 days”, with $\alpha=0.3$. One day it sells 10 more than usual. It must replace these 10. In addition its forecast rises by 3, so its level rises by $5\cdot3=15$. It orders 25 more. The regional warehouse sees a jump of 25 and does the same with its own forecast. A small wave at the customers becomes a large one at the supplier. This is the **bullwhip effect**. The cure is information: every level should see the sales to the real customers, and not only the orders of the level below.

## Delivery-time prediction and promises

### A promise is a decision

The website shows “arrives today before 18:20”. This sentence does two things. It attracts customers, since a quick delivery sells more. And it is a **commitment**: whoever waits in vain asks for his money back and trusts us less. So the promise is not simply the prediction. The model gives a **distribution** of the delivery time, and the promise is a point of it that the business chooses. This is the newsvendor again. If one minute too late costs $C_u$ and one minute too long in the promise costs $C_o$ in lost sales, the best promise is the quantile $C_u/(C_u+C_o)$. With a ratio of 19 to 1 it is the 95 percent quantile.

Often the business says directly: 95 percent of the orders must arrive in time. Then the main number is the **on-time rate**, $P(\text{actual}\le\text{promised})$. It must be right not only on average but in every important group. If it is 99 percent in the centre and 80 at the edge of the city, the mean looks fine and the edge is angry. The second number is the length of the promise. Anybody can be always on time by promising next week. Always report the two together.

The third original laboratory program compares two promises on invented parcels. The time depends on the distance, the load of the warehouse and the closing time of the truck. One model learns the 95 percent quantile with the pinball loss, the other the mean.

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

The promise from the quantile model is kept in about 95 percent of the cases, with 5.4 promised days on average. The mean would promise 3.9 days and be kept only in 60 percent. (More than one half, because a few very late parcels pull the mean above the median.) Under high load the quantile model reaches a little less than the target, 94 percent. (This program does not fix the seed of the trees, so the third digit changes from run to run.) This is typical. Extreme quantiles are learned from few cases, and in unusual situations there are even fewer.

### The steps of a delivery

A delivery consists of steps: the order waits until somebody picks the goods, they are packed, a courier must become free, and he rides. For parcels there are also the long truck ride and the sorting centre. It is useful to model each step separately. This is called **decomposition**. Each step has its own causes. The picking depends on the number of open orders and workers, the ride on the distance, the weather and the kind of building. If something goes wrong, one sees *where*. And if the shop buys a faster packing machine, only one part changes.

Two properties of the steps must be known. **Cutoff times** make jumps. If the last truck leaves at 17:00, an order at 16:59 arrives tomorrow, and one at 17:01 the day after. A smooth model draws a slope where there is a step, so give it the time *until the next cutoff* as a feature. And **waiting grows without limit near full capacity**. In a simple queue with load $\rho$, the time in the system is the working time divided by $1-\rho$ (Chapter 69). At a load of 80 percent it is five times the working time, at 90 percent ten times. A forecast that was trained at 80 percent does not see this coming.

How do we get the distribution of the *sum* from the steps? There are two tempting mistakes. One adds the 95 percent quantiles of the steps. This is too much, because all steps are rarely slow at once. The other draws each step independently and adds. This is too little, because a storm slows down all of them at the same time. The right way draws the common causes first, and then the steps given these causes.

```python
import numpy as np
# A delivery in three steps, in minutes. Storms and rush hours hit all steps at once.
st_rng = np.random.default_rng(8420)
st_n = 400_000
storm = st_rng.random(st_n) < 0.10
def steps(shared):
    """Times for picking, waiting for a courier, riding."""
    bad = storm if shared else None
    out = []
    for mean, extra in [(8.0, 6.0), (6.0, 10.0), (14.0, 9.0)]:
        hit = bad if shared else st_rng.random(st_n) < 0.10
        usual = st_rng.gamma(6, mean / 6, st_n)
        out.append(usual + hit * st_rng.gamma(4, extra / 4, st_n))
    return np.array(out)

for name, shared in [("storm hits all steps", True), ("steps independent", False)]:
    t = steps(shared)
    total = t.sum(0)
    right = np.quantile(total, 0.95)
    summed = np.quantile(t, 0.95, axis=1).sum()
    print(f"{name}: mean {total.mean():.1f}, sum of the three 95% quantiles "
          f"{summed:.1f}, 95% quantile of the sum {right:.1f}")
    if shared:
        print(f"  promise by adding the quantiles: kept {np.mean(total <= summed):.1%}")
        mixed = sum(st_rng.permutation(row) for row in t)
        naive = np.quantile(mixed, 0.95)
        print(f"  if the dependence is ignored: promise {naive:.1f}, kept "
              f"{np.mean(total <= naive):.1%}; in storms "
              f"{np.mean(total[storm] <= naive):.1%}")
        calm, wild = [np.quantile(total[s], 0.95) for s in (~storm, storm)]
        two = np.where(storm, wild, calm)
        print(f"  if the storm is known: promise {calm:.1f} or {wild:.1f}, "
              f"kept {np.mean(total <= two):.1%}, average promise {two.mean():.1f}")

# Why training only on finished deliveries is wrong: parcels ordered over 10 days.
days = 1 + st_rng.gamma(2.0, 1.0, st_n)
ordered = st_rng.uniform(0, 10, st_n)
age = 10 - ordered                                     # today is day 10
done = days <= age
print(f"true mean {days.mean():.2f} days, "
      f"finished parcels only {days[done].mean():.2f}")
grid = np.arange(0.25, 8.01, 0.25)
seen, alive, km = np.minimum(days, age), 1.0, []
for u in grid:                                         # Kaplan-Meier in quarter days
    at_risk = np.sum(seen >= u - 0.25)
    ended = np.sum(done & (seen >= u - 0.25) & (seen < u))
    alive *= 1 - ended / at_risk
    km.append(1 - alive)
for q in [2.0, 3.0, 5.0]:
    i = int(q / 0.25) - 1
    print(f"arrived within {q:.0f} days: true {np.mean(days < q):.1%}, finished only "
          f"{np.mean(days[done] < q):.1%}, Kaplan-Meier {km[i]:.1%}")
```

| Promise, in minutes | Value | Kept |
|---|---|---|
| Sum of the three 95 percent quantiles | 58.5 | 97.2 % |
| Independent steps | 46.3 | 91.5 % (in a storm 26.7 %) |
| Correct quantile of the sum | 52.8 | 95 % |
| Different promise with and without a storm | 40.5 or 70.8 (mean 43.5) | 95.0 % |

Look at the last line. If we *know* whether there is a storm, we keep 95 percent in both situations, and on average the promise is even nine minutes shorter. Information makes the promises better, not only safer.

### Late parcels that nobody has seen yet

The last part of the program shows a trap in the training data. Today we take all parcels that were ordered in the last ten days and have *arrived*, and calculate the mean time: 2.71 days. The truth is 3.00. A parcel ordered yesterday can only be in the data if it was quick. The slow ones are still on the road. These are again censored data: for a parcel that is on the road for two days, we know that it takes *more* than two. It is the same problem as with the sold-out salads, and the same tools help. The Kaplan–Meier estimate finds 58.8 percent within three days, where the truth is 59.4 and the naive count 67.1. The other simple solution is to train only with orders that are old enough. Then all have arrived, but the newest week is missing.

Rare events such as storms, strikes and Christmas are few in the data and decide about the trust of the customers. One gives them more weight in training, or models them through an explicit feature. In addition people need a switch. An **incident override** lengthens all promises in a region at once. It must have an owner, a reason and an end time. Otherwise the storm of January is still in the promises of May.

### Search time and checkout time

A list of search results shows a promise for fifty products, and everything must be ready within some tens of milliseconds. So here the system reads **precomputed** values from a memory: for each product, warehouse and part of the city, renewed every few minutes. At the checkout only one order is left, and there is time for a careful answer: which shop has all goods, which courier is realistic, is there still room in the van? The checkout may also **reserve** goods and capacity for a few minutes.

The two answers can disagree, and customers hate this: “today” in the list and “tomorrow” at the checkout. So measure how often the promise gets worse between the two. The usual reasons are old values in the memory, stock that has just been sold, and combinations of goods that no single shop has.

**Which shop shall send the order?** The nearest one is not always right. It may be overloaded, or it may lack one of the goods, and two packages cost two rides. This choice has hard rules and clear costs, so it belongs to an optimization program and not to a network or a language model. The models deliver the times of the steps. The solver finds the cheapest combination that keeps the promise.

### Promises change the demand

A short promise brings more orders. More orders fill the shop. A full shop is slower, and the promises break. So the prediction changes the world that it predicts. Good systems therefore calculate with the *expected* load, including the orders that the promise itself will bring. When a shop gets close to its limit, the promises become longer, or orders are sent to another shop. The **shadow price** of the capacity says how much a place in the shop is worth at the moment, and an order that uses it must bring at least this much.

Such a loop can swing. Little load, so short promises. Many orders come, the load rises, the promises become long, the orders disappear, and so on. The cure is **damping**: change the promises only in small steps, use the mean load of the last minutes, and use the load that will exist when the order is *packed*, not that of now. We will see the same effect with prices, there with a program.

## Ride-hailing: ETA, dispatch, and dynamic pricing

The supermarket's couriers and the drivers of a taxi app have the same three questions: how long will it take, who takes which order, and what happens if there are more orders than drivers? The literature mostly speaks about **ride-hailing**, that is, ordering a ride with an app. We use its words, rider and driver. For groceries, read “order” and “courier”.

### How long will it take?

**ETA** means estimated time of arrival. The first part of the answer comes from the map. A **routing engine** knows the streets as a network. Each piece of street has an estimated travel time, from the present speeds of other vehicles and from the usual speeds at this hour. The fastest way is a shortest path (Chapter 116 explains the algorithms), and its time is the sum of the pieces.

This sum is systematically wrong in ways that repeat. It does not know that parking takes three minutes at the station, that drivers choose another way than the map, or that the traffic will change during the ride. So a second model learns the **residual**, the difference between the real time and the time of the engine:

```math
\text{ETA}=\text{time of the route}+g(\text{origin, destination, hour, weather, traffic, type of trip}).
```

Why not learn the whole time with one model? Because the map already knows most of it. If a bridge is closed, the engine reacts immediately, and a model would need days of data. The network has to learn only small corrections, and if it fails, the engine still gives a usable answer. Uber describes this design in an article and a paper (Hu et al., 2022). The network, DeepETA, treats every feature as a token and lets them attend to each other. It must answer within a few milliseconds. According to the article, it was the model with the highest number of requests at Uber. Google Maps goes another way and lets a graph network learn on the network of streets itself (Derrow-Pinion et al., 2021). The paper reports over 40 percent fewer bad ETAs in cities such as Sydney, compared with the earlier system.

Which error is worse, too early or too late? For a rider who waits at the station, five minutes too late are worse than five minutes too early. Uber's article describes a loss with two adjustable parts. One makes it robust: large errors count linearly and not squared. The other makes it **asymmetric**: being late may cost more than being early. For matching drivers one prefers an unbiased number instead. So one model often has several outputs, for the display, the price and the dispatch.

Three details show experience. First, before a driver is assigned, *who* will come is unknown. The features must not contain anything about the driver who came in the end, since this is leakage. Secondly, we know the times only of rides that took place. Riders who saw a long ETA cancelled. So the hard cases are missing in the data. Thirdly, an ETA that is shown changes behaviour: a wrong “2 minutes” makes somebody run.

Newer systems predict the uncertainty too. DoorDash describes in a preprint of 2026 a model with probabilistic outputs, and separately from it a decision layer that chooses the time window that the customer sees (Zhang et al., 2026). Compared with an older system of trees, the authors report 34.6 percent less mean absolute error for the deployed model. This separation is exactly the one of our first section.

### Who takes which order?

The assignment of orders to drivers is called **dispatch** or matching. The obvious rule is **greedy**: each new order gets the nearest free driver at once. A tiny example shows the problem. The numbers are minutes to the pickup.

| | Driver A | Driver B |
|---|---|---|
| Order 1, arrives first | 2 | 3 |
| Order 2, ten seconds later | 2 | 9 |

Greedy gives A to order 1, and order 2 must wait 9 minutes for B. The sum is 11. If we wait ten seconds and decide for both together, order 1 gets B and order 2 gets A. The sum is 5. This is **batching**: collect the orders for a short time and solve one **assignment problem**, a matching with the smallest total cost.

How does one solve it without trying everything? With 100 orders there are $100!$ possibilities. The key idea is that the best assignment does not change if one subtracts the same number from a whole row, because each row is used exactly once. The same holds for columns. Subtract 2 from both rows: $(0,1)$ and $(0,7)$. Subtract 1 from the second column: $(0,0)$ and $(0,6)$. Now look for an assignment that uses only zeros: order 1 with B, order 2 with A. All numbers are at least zero, so nothing can be better. The sum of what was subtracted, $2+2+1=5$, is the cost. The **Hungarian algorithm** does this systematically in a time that grows with the third power of the size. The subtracted numbers are again shadow prices: the column number of a driver says how scarce he is.

The program simulates a city of 10 by 10 kilometres with 60 drivers, who ride half a kilometre per minute. A trip takes 15 minutes on average.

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

| Orders per minute | Rule | Mean pickup | Mean wait of the rider | Trips per minute |
|---|---|---|---|---|
| 2.5 | greedy | 6.74 min | 9.28 min | 2.44 |
| 2.5 | batch of 0.5 min | 4.39 min | 5.33 min | 2.48 |
| 2.5 | batch of 1 min | 3.62 min | 4.31 min | 2.53 |
| 2.5 | batch of 2 min | 3.58 min | 4.65 min | 2.52 |
| 3.5 | greedy | 9.87 min | 107.92 min | 2.44 |
| 3.5 | batch of 0.5 min | 2.33 min | 12.79 min | 3.38 |

With 2.5 orders per minute, collecting for one minute halves the pickup. A longer collection brings nothing more, and the waiting itself begins to cost. With 3.5 orders, something new happens. The greedy rule completes *no more* trips than before, although there are more orders, and the queue grows without end. With batches, almost all orders are served by the same 60 drivers. (Almost: even there the arrival is slightly faster than the service, so the queue grows slowly.) What has happened to the greedy city?

### Dispatch: why batching beats greedy, and the wild-goose chase

Imagine that only one driver is free in the whole city. The next order is probably far from him. So he rides ten minutes through the city without a passenger. During this time he is not available, which makes free drivers even rarer, and the next pickup even longer. Castillo, Knoepfle and Weyl call this a **wild-goose chase**. (Their paper appeared first in 2017 and in its final form in 2025.) All drivers are busy, all are riding, and few carry anybody.

A small model makes it exact. First we need the distance to the nearest free driver. Let $I$ free drivers be spread at random over an area $A$. In a circle of radius $r$ there are on average $I\pi r^2/A$ of them, and the probability that there is none is $e^{-I\pi r^2/A}$. This is the probability that the nearest one is farther than $r$. The mean of a positive quantity is the integral of these probabilities, and the bell curve gives

```math
\int_0^\infty e^{-I\pi r^2/A}\thinspace dr=\frac12\sqrt{\frac AI}.
```

With $A=100$ square kilometres this is $5/\sqrt I$ kilometres, and at half a kilometre per minute it takes $10/\sqrt I$ minutes. So we write the pickup time as $c/\sqrt I$ with $c=10$. Four times as many free drivers halve it.

Now count the trips. There are $N$ drivers, and $N-I$ of them are busy. Each trip keeps a driver busy for the pickup and the ride $T$. So the number of completed trips per minute is

```math
Q(I)=\frac{N-I}{c/\sqrt I+T}.
```

For $N=60$ and $T=15$, one free driver gives $59/25=2.36$. With 5.8 free drivers it is 2.83, the maximum, with a pickup of 4.13 minutes. With 20 it is only 2.32, because too many stand around. The curve rises, reaches a top and falls.

Now let $\lambda$ orders come per minute. When an order arrives, a free driver becomes busy, and when a trip ends, one becomes free. So the number of free drivers changes by $Q(I)-\lambda$ per minute. If $\lambda$ is larger than the maximum of $Q$, it falls and falls, until the city sits at the left end, with long pickups and few trips. The greedy simulation did this: its 2.44 trips per minute are close to the value for one free driver.

If $\lambda$ is smaller than the maximum, there are *two* points where $Q(I)=\lambda$. Take the right one, with many free drivers. If a few more orders come by chance, $I$ falls, $Q$ rises above $\lambda$, and drivers become free again. The system returns, so this point is **stable**. At the left point it is the opposite. If $I$ falls a little, $Q$ falls below $\lambda$, and $I$ falls further. This point is **unstable**. It is an edge: a city that is pushed below it, for example by the end of a concert, does not come back by itself, even if the demand is normal again.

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

| Price multiplier | Orders per minute | Balance |
|---|---|---|
| 1.0 | 3.50 | none, the chase begins |
| 1.1 | 3.01 | none |
| 1.2 | 2.59 | stable with 14.2 free drivers, pickup 2.65 minutes; the edge is at 1.8 |
| 1.4 | 1.92 | stable with 27.5 free drivers, pickup 1.91 minutes |

The table assumes that a higher price reduces the orders by $\lambda=3.5\thinspace e^{-1.5(p-1)}$. The lowest price with a balance is 1.142. This is an argument for higher prices that has nothing to do with greed. When free drivers are scarce, a higher price keeps the city out of a state in which it completes *fewer* trips than it could, with the same drivers.

There are other ways out. One can refuse pickups that are too far, so that a driver does not ride through the whole city. One can batch, as above. One can put orders into a visible queue with an honest waiting time. In the analysis of Castillo and his colleagues, higher prices at peak times work better than changing the matching.

### Where will the driver be afterwards?

A matching with the shortest pickup looks only at the present. But a trip also moves the driver. If a ride ends in an empty suburb, he waits there or rides back. So a good rule also asks what the driver is *worth* at the place where he will arrive.

This idea comes from reinforcement learning (Chapter 27). Define the **value** $V(x)$ of a place $x$ as the expected future earnings of a driver who becomes free there, where earlier money counts a little more: each minute of delay multiplies by $\gamma< 1$. The gain of a match is then

```math
\text{fare}-\text{cost of the ride}+\gamma^{\text{duration}}\thinspace V(\text{destination})-\gamma\thinspace V(\text{present place}).
```

The last term is what the driver gives up by not waiting one more minute here. The value is learned from experience. After each trip, one moves $V(\text{present place})$ a small step towards what was really earned plus the discounted value of the new place. This is **temporal-difference learning**.

Let us calculate one decision. A driver stands in the busy centre, $V=45$. At the edge $V=41$, and $\gamma=0.985$. Offer 1 is a ride within the centre, 10 euros, 13 minutes with the pickup, 1.30 euros of cost. Offer 2 goes to the edge, 18 euros, 23 minutes, 2.30 euros of cost. By the money of now, offer 2 is better: 15.70 against 8.70. With the future, offer 1 is worth $8.70+0.985^{13}\cdot45-0.985\cdot45=8.70+36.97-44.33=1.35$, and offer 2 $15.70+0.985^{23}\cdot41-44.33=15.70+28.96-44.33=0.34$. The short ride wins, because the driver is back in the centre ten minutes earlier.

The program has two zones. It first learns the values while the simple rule is running, then freezes them and uses them.

```python
import numpy as np
from scipy.optimize import linear_sum_assignment
# Where will the driver be afterwards? Two zones: the busy centre (0) and the edge (1).
va_rng = np.random.default_rng(8421)
va_T, va_gamma = 6000, 0.985
va_rate = np.array([3.2, 0.4])                         # new riders per minute
va_to = np.array([[0.6, 0.4], [0.7, 0.3]])             # chance of the destination
va_trip = np.array([[10, 20], [20, 10]])               # minutes between zones
va_fare = np.array([[10., 18.], [18., 10.]])

def run(va_drivers, known=None, learn=0.02):
    """known: values of the zones from an earlier run, or None for the simple rule."""
    zone = va_rng.integers(0, 2, va_drivers)
    free_at = np.zeros(va_drivers)
    V, earned, riders, lost, served = np.zeros(2), 0.0, [], 0, 0
    for t in range(va_T):
        for o in (0, 1):
            for _ in range(va_rng.poisson(va_rate[o])):
                riders.append((t, o, int(va_rng.random() < va_to[o, 1])))
        lost += sum(t - r[0] > 5 for r in riders)      # riders leave after 5 minutes
        riders = [r for r in riders if t - r[0] <= 5]
        free = np.flatnonzero(free_at <= t)
        taken = np.zeros(va_drivers, bool)
        if len(free) and riders:
            gain = np.zeros((len(free), len(riders)))
            for j, (_, o, d) in enumerate(riders):
                time = va_trip[o, d] + np.where(zone[free] == o, 3, 15)
                now = va_fare[o, d] - 0.1 * time
                if known is not None:
                    # Arriving there later, instead of still being here in a minute.
                    here = va_gamma * known[zone[free]]
                    now = now + va_gamma ** time * known[d] - here
                gain[:, j] = now
            keep = np.maximum(gain, 0)                 # a negative match is not made
            for i, j in zip(*linear_sum_assignment(-keep)):
                if gain[i, j] <= 0:
                    continue
                k, (_, o, d) = free[i], riders[j]
                time = va_trip[o, d] + (3 if zone[k] == o else 15)
                reward = va_fare[o, d] - 0.1 * time
                V[zone[k]] += learn * (reward + va_gamma ** time * V[d] - V[zone[k]])
                earned += va_fare[o, d] * (t >= 1000)
                served += t >= 1000
                zone[k], free_at[k], taken[k] = d, t + time, True
                riders[j] = None
            riders = [r for r in riders if r is not None]
        for k in free[~taken[free]]:                   # waiting is an experience too
            V[zone[k]] += learn * (va_gamma * V[zone[k]] - V[zone[k]])
    return earned / (va_T - 1000), served / (va_T - 1000), V

print("drivers   rule                          euros/min   trips/min   "
      "value centre, edge")
for fleet in (25, 40, 60):
    simple = run(fleet)
    for name, (e, s, V) in [("fare minus pickup only", simple),
                            ("plus value of the next place", run(fleet, simple[2]))]:
        print(f"{fleet:7d}   {name:28s} {e:9.2f} {s:11.2f} {V[0]:14.1f}, {V[1]:.1f}")
```

| Drivers | Rule | Euros per minute | Trips per minute |
|---|---|---|---|
| 25 | fare minus pickup | 15.95 | 0.89 |
| 25 | with the value of the next place | 19.13 | 1.83 |
| 40 | fare minus pickup | 24.24 | 1.39 |
| 40 | with the value of the next place | 27.78 | 2.39 |
| 60 | fare minus pickup | 36.81 | 2.42 |
| 60 | with the value of the next place | 29.74 | 2.52 |

With few drivers, the income rises by 15 to 20 percent, and the number of trips almost doubles. With 60 drivers it *falls* by a fifth. The most likely reason, which the program does not test separately, is this. The values were learned in a city where all drivers followed the old rule. When all change their behaviour at once, the city changes, and the learned values are wrong for it. Theory promises an improvement for one driver in an unchanged city. It promises nothing for a fleet. So such a system must keep learning while it runs, and it needs an experiment in the real city. Lyft reports both (Azagirre et al., 2023): a rule that estimates the future earnings of drivers in real time and learns while running, tested for weeks with switchbacks. The authors estimate more than 30 million dollars of additional revenue per year.

Two further tools belong to this subject. **Repositioning** sends free drivers to areas where orders will come, using the short-term forecast. And for groceries one courier can carry two orders. The question is then how many minutes the second order *adds*. If the ride with order 1 takes 20 minutes, and with both 26, the second costs 6 minutes and not 15. But customer 1 waits longer, and his promise is a constraint.

### Dynamic pricing in operation

**Dynamic pricing**, also called **surge**, raises the price where and when there are more orders than drivers. It acts on both sides. Some riders wait or take the bus: demand falls within a minute. Some drivers come to the area or start working: supply rises, but only after ten or twenty minutes. The system needs a short forecast of orders and drivers for each area, the reaction of both sides to the price, and limits.

The reaction speeds make this a control problem. Suppose that the system looks at the shortage of this moment and sets the price directly from it. The orders fall, the shortage disappears, the price falls, and the orders come back. Prices that jump every two minutes are called **flapping**. The program compares this fast rule with a calm one, which uses the mean shortage of the last ten minutes, goes only 30 percent of the way to its target, and moves at most 0.1 per step.

```python
import numpy as np
# A surge multiplier for one district, set every 2 minutes. Fast or calm?
su_rng = np.random.default_rng(8422)
su_T, su_step = 600, 2
su_calls = np.full(su_T, 2.2)
su_calls[200:320] = 3.6                                # a concert ends

def district(rule):
    """Fluid city with noise: idle and busy drivers; price acts after a delay."""
    idle, busy, waiting, p = 20.0, 40.0, 0.0, 1.0
    prices, seen, waits, trips, turns = [], [], [], 0.0, 0
    for t in range(su_T):
        # Riders react to the price of now, drivers to the price of 10 minutes ago.
        lam = su_calls[t] * np.exp(-1.5 * (p - 1))
        waiting += su_rng.poisson(lam)
        old = prices[-10] if len(prices) >= 10 else 1.0
        fleet = 60 * (1 + 0.25 * (old - 1))
        pickup = 10 / np.sqrt(max(idle, 1.0))
        matched = min(waiting, max(idle - 1, 0.0))
        waiting, idle, busy = waiting - matched, idle - matched, busy + matched
        ended = busy / (pickup + 15)
        idle, busy = idle + ended, busy - ended
        idle = max(idle + 0.2 * (fleet - idle - busy), 0.0)
        waiting *= 0.8                                 # some riders give up
        trips += matched
        waits.append(pickup)
        prices.append(p)
        seen.append(waiting + lam - 0.18 * idle)       # shortage as the system sees it
        if t % su_step == 0:
            new = rule(p, seen)
            turns += abs(new - p) > 0.15
            p = float(np.clip(new, 1.0, 2.5))
    prices, waits = np.array(prices), np.array(waits)
    show = slice(200, 320)
    return trips, prices[show].mean(), prices[show].std(), waits[show].mean(), turns

def fast(p, seen):
    return 1 + 0.6 * seen[-1]

def calm(p, seen):
    target = 1 + 0.6 * np.mean(seen[-10:])
    return p + np.clip(0.3 * (target - p), -0.1, 0.1)

print("rule         trips   mean price   scatter of price   pickup   jumps > 0.15")
for name, rule in [("no surge", lambda p, s: 1.0), ("fast", fast), ("calm", calm)]:
    r = np.mean([district(rule) for _ in range(40)], 0)
    print(f"{name:10s} {r[0]:7.0f} {r[1]:10.2f} {r[2]:15.2f} "
          f"{r[3]:13.1f} min {r[4]:9.0f}")
```

| Rule | Trips | Mean price in the rush | Scatter of the price | Mean pickup in the rush | Jumps above 0.15 |
|---|---|---|---|---|---|
| No surge | 1,428 | 1.00 | 0.00 | 4.4 min | 0 |
| Fast | 1,410 | 1.20 | 0.30 | 2.5 min | 289 |
| Calm | 1,403 | 1.15 | 0.13 | 2.6 min | 0 |

The calm rule reaches the same short pickup with a lower mean price and without a single large jump. Note also the first line. In this city without surge there were slightly *more* trips, with much longer pickups. So here surge buys shorter waiting, not more trips. The chase of the last section has not begun yet. One must know in which of the two situations a city is before claiming that surge helps everybody.

Around the control stand rules that are not learned: a highest multiplier, no surge in an emergency, the legal limits of the city, neighbouring areas with similar prices, and a price that is guaranteed once the rider has seen it. If the forecast fails, the price goes back to 1 slowly and not at once.

How would one test it? If half of the riders see higher prices, all riders still share the same drivers, and the riders with normal prices also profit from the shorter pickups. The two groups are not independent, and the comparison is wrong. The usual solution is a **switchback**: the whole city uses rule A for an hour or two, then rule B, in random order. Chapter 96 explains this design, its traps and its calculation.

## Pricing and the elasticity problem

### Which price earns most?

Now to the price itself. The salad costs 2 euros. At a low price many people buy and each brings little. At a high price each brings much and few buy. The connection between price and demanded quantity is the **demand curve**.

The simplest one is a straight line, $q(p)=a-bp$. Let $a=200$ and $b=20$. At a price of 6 euros, 80 people buy. The profit is the margin times the quantity, $(p-c)(a-bp)$, with the unit cost $c$. Its derivative with respect to the price is $a-2bp+bc$. Setting it to zero gives

```math
p^\star=\frac{a+bc}{2b}.
```

In the example this is $(200+40)/40=6$ euros, with a profit of $4\cdot80=320$. At 5 euros it is $3\cdot100=300$, and at 7 euros $5\cdot60=300$.

How sensitive are the customers? One measures it in percent, because this does not depend on the units. The **elasticity** $\varepsilon$ says by how many percent the quantity falls if the price rises by one percent. On the line above, at 6 euros, one percent is 0.06 euros. The quantity falls by $20\cdot0.06=1.2$, and this is 1.5 percent of 80. So $\varepsilon=1.5$.

Another common curve has the *same* elasticity everywhere: $q=kp^{-\varepsilon}$. The profit is $k(p^{1-\varepsilon}-cp^{-\varepsilon})$, with the derivative $k\left((1-\varepsilon)p^{-\varepsilon}+\varepsilon cp^{-\varepsilon-1}\right)$. It is zero at

```math
p^\star=\frac{c\thinspace\varepsilon}{\varepsilon-1},\qquad\varepsilon>1 .
```

With $\varepsilon=1.5$ and $c=2$ we find 6 euros again. With $\varepsilon=2$ it would be 4. If the elasticity is below 1, the formula has no solution. Each increase of the price then raises the income, because the customers hardly react. In reality this cannot be true for all prices, so it means only that the present price is too low, or that the estimate is wrong. (Economists use the sign differently: many write $-1.5$. Say which convention you use.)

The formulas are easy. The hard part is $b$ or $\varepsilon$.

### Why old sales mislead

Take all past days, plot the sales against the price, and fit a line. It often *rises*: at higher prices more was sold! The reason is that people chose the prices. Before Christmas the demand is high, and the shop raises the price. In a quiet week there is a sale. So the price and the hidden demand move together. One says that the **price is endogenous**: it is caused partly by the same thing that we want to explain.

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

The true elasticity is written as $-2$ here. The simple regression finds $+0.24$, with the wrong sign. An optimizer that believes this raises the price without end. With randomly chosen prices the estimate is $-1.95$. From it follows a price of 2.06 times the cost, close to the correct factor of 2.

### Identifying elasticity: instruments and experiments

How large is the mistake? Write the demand as $\log q=a-\varepsilon\log p+u$. Here $u$ contains everything else that moves the demand: the season, a competitor without goods, an article in the newspaper. With logarithms, a change of 0.01 is about one percent, so $\varepsilon$ is the elasticity. The slope of a regression line is the covariance of both variables divided by the variance of $\log p$. Insert the formula for $\log q$:

```math
\frac{\mathrm{Cov}(\log q,\log p)}{\mathrm{Var}(\log p)}=-\varepsilon+\frac{\mathrm{Cov}(u,\log p)}{\mathrm{Var}(\log p)} .
```

If the shop raises prices when the hidden demand $u$ is high, the second term is positive. The regression then sees a weaker reaction than the true one. Only if the price has nothing to do with $u$ does the term disappear.

There are three ways out.

**An experiment.** The platform changes prices at random for a while. Then the price has nothing to do with $u$, by construction. This is the cleanest way, and it has limits. Different prices for different people can be illegal in some places and are felt as unfair in others. Customers compare. So one rather varies prices between products, regions or weeks. And a test over two weeks shows the reaction of two weeks. People who learn to wait for the next sale appear later.

**An instrument.** Sometimes the price moves for a reason that the customers do not notice. The supplier's costs rise, or a currency falls. Such a variable $c$ is called an **instrumental variable**. It must fulfil two conditions. It must really move the price. And it must influence the sales *only* through the price, which is called the exclusion restriction. The first can be checked in the data, the second must be argued. Now take the covariance of the demand equation with $c$. The term $\mathrm{Cov}(u,c)$ is zero by assumption, and $\mathrm{Cov}(\log q,c)=-\varepsilon\thinspace\mathrm{Cov}(\log p,c)$. So

```math
-\varepsilon=\frac{\mathrm{Cov}(\log q,c)}{\mathrm{Cov}(\log p,c)}.
```

In words: a cost shock raises the price by 10 percent, and in the same weeks the sales fall by 20 percent. Then the elasticity is 2. The common name of the method is **two-stage least squares**. The first stage predicts the price from the instrument. The second stage regresses the sales on this *predicted* price, which contains only the harmless part of the price movement. With one instrument it gives exactly the ratio above.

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

The true value is 2. The simple regression says 1.12, and the instrument 2.03. If the instrument moves the prices twenty times less, the estimate is 3.13, far away. The denominator of the ratio is then almost zero, and noise in it is blown up. The strength is measured by the **$F$ statistic** of the first stage, which is 4,867 in the first case and 4.3 in the second. A common rule of thumb wants more than 10. So always report the strength of the instrument. For the first case we can check the simple regression by hand. The variance of $\log p$ is $0.25\cdot0.09+0.64\cdot0.04+0.0025=0.0506$ and the covariance with $u$ is $0.5\cdot0.09=0.045$. The estimate should be $2-0.045/0.0506=1.11$.

**Careful control.** One adds everything that could move both price and demand: the day, the holiday, the region, the stock, the prices of competitors. This is always possible and never certain, because something may be missing.

Even with a perfect elasticity, the best price of one product is not the whole answer. A cheaper salad takes customers from the other salads. The **reference price** in the heads of the customers moves: after ten sales, the normal price seems expensive. The competitor reacts. And there are rules about discrimination and transparency. So a price system proposes, within limits that people have set, and it changes a price in small steps.

### Selling the rest of the day

A special case combines prices and stock. It is 14 o'clock, and 40 salads are left until closing time at 22 o'clock. In the evening they are worth nothing. Which price now, and which one later? This is called a **markdown** problem.

Think backwards. In the last hour the question is easy: for each stock $s$, try all prices and take the one with the highest expected income. Call this income $V_1(s)$. With two hours left, the income of this hour is added to the value of what remains for the last one. In general, with $t$ hours left and $K$ customers in the next hour,

```math
V_t(s)=\max_p\ \mathbb E\big[p\cdot\min(K_p,s)+V_{t-1}(s-\min(K_p,s))\big].
```

The number of buyers $K_p$ is random and depends on the price. This way of calculating from the end to the beginning is **dynamic programming**. The equation is called the Bellman equation.

```python
import numpy as np
from scipy.stats import poisson
# Salads must be gone by closing time. What price each hour, for each stock left?
md_hours, md_stock = 8, 40
md_prices = np.array([2.0, 3.0, 4.0, 5.0, 6.0])
def md_rate(p):
    return 6.0 * np.exp(-0.45 * (p - 4.0))             # customers per hour who buy

# At night nothing is worth anything.
V = np.zeros((md_hours + 1, md_stock + 1))
best = np.zeros((md_hours, md_stock + 1), int)
for t in range(md_hours - 1, -1, -1):
    for s in range(1, md_stock + 1):
        value = []
        for p in md_prices:
            k = np.arange(s)
            prob = poisson.pmf(k, md_rate(p))
            sold_all = 1 - prob.sum()
            value.append(prob @ (p * k + V[t + 1, s - k]) + sold_all * p * s)
        best[t, s], V[t, s] = int(np.argmax(value)), max(value)
print("best price (euros) by hours left and stock")
print("stock:       " + "".join(f"{s:6d}" for s in [2, 5, 10, 20, 30, 40]))
for t in [0, 4, 6, 7]:
    print(f"{md_hours - t} hours left " +
          "".join(f"{md_prices[best[t, s]]:6.0f}" for s in [2, 5, 10, 20, 30, 40]))

md_rng = np.random.default_rng(8423)
def day(rule, start=40, n=20_000):
    stock, money = np.full(n, start), np.zeros(n)
    for t in range(md_hours):
        p = md_prices[rule(t, stock)]
        sold = np.minimum(md_rng.poisson(md_rate(p)), stock)
        stock, money = stock - sold, money + p * sold
    return money.mean(), stock.mean()

for name, rule in [(f"always {p:.0f} euros", lambda t, s, i=i: np.full(len(s), i))
                   for i, p in enumerate(md_prices)] + [
        ("half price in the last 2 hours",
         lambda t, s: np.full(len(s), 0 if t >= 6 else 2)),
        ("table", lambda t, s: best[t, s])]:
    m, left = day(rule)
    print(f"{name:32s} income {m:6.1f}, thrown away {left:4.1f}")
print(f"value by the table {V[0, 40]:.1f}; one more salad at the start is worth "
      f"{V[0, 40] - V[0, 39]:.2f}, the 10th one {V[0, 10] - V[0, 9]:.2f}")
```

| Rule | Income of the day | Salads thrown away |
|---|---|---|
| Always 4 euros, the best fixed price | 158.5 | 0.4 |
| Always 6 euros | 117.1 | 20.5 |
| 4 euros, half price in the last two hours | 150.2 | 0.0 |
| The table from dynamic programming | 168.5 | 1.0 |

The well-known sticker “half price in the evening” is worse here than a good fixed price. It is given even when almost nothing is left. The table reacts to the stock: with ten salads and four hours left it keeps the high price, and with forty it goes down to 3 euros. The program also prints the value of one more salad. The tenth is worth 5.97 euros, almost the full price. The fortieth is worth 2.23, just above its cost of 2. So the same calculation also tells the morning how many salads to make, and pricing and ordering become one problem. Airlines and hotels do this on a large scale under the name **revenue management**.

## Machine learning with optimization

### Predict, and then optimize

The pattern of this chapter has the name **predict, then optimize**. A model describes the unknown, and a program chooses the action. Some principles return in every such system.

**Feed the optimizer what it needs.** A decision by a service level needs a quantile. A program with many dependent quantities needs scenarios. The mean is enough only in a special case that we treat below. **Evaluate the whole chain.** A forecast is better if the decisions made with it are cheaper in a backtest. **Keep constraints in the optimizer.** The van has 60 places. A network that has learned this “approximately” will sometimes load 61. **Version snapshots together.** For each decision store the forecast, the settings of the optimizer and the constraints. Otherwise nobody can explain in March why 400 salads were ordered in January.

**Plan for staleness.** What happens if the forecast is not ready at 22 o'clock? Decide this before. Usually one takes the forecast of yesterday, up to a fixed age, and after that a simple rule. If the current stock is missing, it is different: ordering without knowing the stock can be worse than not ordering. **Solver latency** means the time that the optimizer needs. A large plan can take an hour in the night. A decision for a waiting customer has only milliseconds. So one solves the large problem in the night and gives the online system its *shadow prices*.

How the last step works is worth seeing. Let a place in the shop have the price $\nu$ per box, and let one unit need $w$ boxes. Then an additional unit costs $\nu w$ in any case. Look again at the condition for the best order. The last unit saves $C_u$ with the probability $1-F(q)$ and costs $C_o$ with the probability $F(q)$. Setting $C_u(1-F)-C_oF=\nu w$ gives

```math
F(q)=\frac{C_u-\nu w}{C_u+C_o}.
```

A scarce resource simply lowers the critical ratio. With 8 and 2 euros and a box price of 1, the salad gets the 70 percent quantile instead of 80. Each product can now be decided *alone*, and all together respect the space. The placement program in the section on networks has checked this: nine separate decisions with these prices, including the price of the scarce third product, give exactly the plan of the solver. If the space is still exceeded, raise the price a little. If it stays empty, lower it. In this way, problems with millions of products are divided into millions of tiny ones. The method is called **Lagrangian decomposition**.

### Predict, then optimize: when forecast accuracy and decision quality part ways

Does a better forecast always give a better decision? It depends on how the cost depends on the unknown quantity.

If the cost is *linear* in the unknown $Y$, the mean is enough. Suppose we choose among routes, and the cost is the sum of the travel times of the chosen streets. The expected cost of a route is then the sum of the *expected* travel times. Nothing else about the distribution matters. A model trained with the squared error, whose best answer is the mean, delivers exactly what is needed.

If the cost is not linear, as with missing and surplus salads, limits or promises, the decision needs a quantile or everything. Then two forecasts with the same squared error can lead to different costs. The program compares three forecasts of the mean demand. All have the mean squared error 100. One scatters around the truth with a standard deviation of 10, one is always 10 too high, and one always 10 too low. The shop orders the forecast plus $z\sigma$, with the costs 4 and 1.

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

| Forecast | Squared error | Cost |
|---|---|---|
| Right on average, scatter 10 | 100 | 31.376 |
| Always 10 too high | 100 | 30.947 |
| Always 10 too low | 100 | 31.909 |
| Perfect mean | 0 | 27.949 |
| Scatter 10, ordered with the total uncertainty | 100 | 31.256 |

The usual measure cannot distinguish the first three, but the costs differ by three percent. The one that errs to the cheap side is best. Our formula from the section on the costs of uncertainty explains the numbers. With a perfect mean the cost is $5\cdot0.28\cdot20=28.0$. A forecast that is 10 too high orders at $z=0.84+0.5=1.34$ instead of 0.84. Put this into the general formula, and it gives 31.0.

The last line contains the second lesson. If the forecast itself scatters with 10, the real uncertainty is $\sqrt{20^2+10^2}=22.4$ and not 20. The order must use this *total* uncertainty, and the formula gives $5\cdot0.28\cdot22.4=31.3$. Many systems forget the error of the model and use only the scatter of the demand.

### Training for the decision

If the decision is what counts, why not train for it directly? This is **decision-focused learning**. (Mandi et al., 2023, give a survey with a comparison of eleven methods on seven problems.)

Take the case that the cost is linear and there are constraints, such as choosing a route. There are two streets to a customer. The real times are 10 minutes through the town and 13 on the ring. Forecast A says 12 and 11. It is wrong by only 2 minutes each time, but it chooses the ring, and we lose 3 minutes. Forecast B says 20 and 21. It is badly wrong and chooses correctly. The loss that matters is the additional cost of the decision. Elmachtoub and Grigas (2017, published 2022) call it the **SPO loss**, for “smart predict, then optimize”. Let $c$ be the vector of true costs, $\hat c$ the forecast, and $x^\ast(c)$ the best decision for the costs $c$. Then

```math
\mathrm{SPO}(\hat c,c)=c^\top x^\ast(\hat c)-c^\top x^\ast(c).
```

For A it is 3, for B it is 0. Unfortunately one cannot train with it by gradients. If $\hat c$ changes a little, the decision usually stays the same, so the derivative is zero, and at some points it jumps. The authors therefore use a larger, convex function, SPO+. We can find it in three lines. Write $\hat x=x^\ast(\hat c)$ and split the true cost:

```math
c^\top\hat x=(c-2\hat c)^\top\hat x+2\hat c^\top\hat x\ \le\ \max_x\thinspace(c-2\hat c)^\top x+2\hat c^\top x^\ast(c).
```

The first part is at most the maximum over all allowed decisions $x$. For the second part, $\hat x$ is the best decision for $\hat c$, so $\hat c^\top\hat x\le\hat c^\top x^\ast(c)$. Subtract the best possible cost on both sides:

```math
\mathrm{SPO}(\hat c,c)\le\mathrm{SPO}^{+}(\hat c,c)=\max_x\thinspace(c-2\hat c)^\top x+2\hat c^\top x^\ast(c)-c^\top x^\ast(c).
```

The right side is a maximum of linear functions of $\hat c$ plus a linear one, so it is convex. Its slope is $2\left(x^\ast(c)-x^\ast(2\hat c-c)\right)$, because the maximum of $(c-2\hat c)^\top x$ is reached where $(2\hat c-c)^\top x$ is smallest. For forecast A, $c-2\hat c=(-14,-9)$. The maximum is $-9$, and SPO+ is $-9+2\cdot12-10=5$. This is indeed larger than 3. For B it is $-29+40-10=1$. Each step of the training calls the optimizer once.

The program trains straight lines for two streets. The town road is fast and suddenly jams when the traffic is above about 0.8. A straight line cannot describe this.

```python
import numpy as np
# Two roads to a customer. The travel times depend on the traffic x, but our model is
# too simple: a straight line for each road. Two ways to train the same lines.
de_rng = np.random.default_rng(8424)
def roads(n):
    x = de_rng.uniform(0, 1, n)
    town = 10 + 12 * x ** 6                            # fast, but it jams suddenly
    ring = 13 + 0 * x
    c = np.c_[town, ring] + de_rng.normal(0, 1.0, (n, 2))
    return np.c_[np.ones(n), x], c

def choose(c):
    """The decision: take the road with the smaller predicted time."""
    return np.eye(2)[c.argmin(1)]

def regret(B, X, c):
    """Extra minutes compared with someone who knew the real times."""
    return ((choose(X @ B) - choose(c)) * c).sum(1).mean()

X, c = roads(2000)
Xt, ct = roads(100_000)
B_mse = np.linalg.lstsq(X, c, rcond=None)[0]
# SPO+: gradient 2 * (best road for the truth - best road for 2 * forecast - truth).
B = B_mse.copy()
average = np.zeros_like(B)
for step in range(4000):
    pred = X @ B
    grad = 2 * X.T @ (choose(c) - choose(2 * pred - c)) / len(X)
    B = B - 1.0 / np.sqrt(step + 1) * grad
    average += B / 4000
for name, M in [("lines by squared error", B_mse), ("lines by SPO+", average)]:
    mse = np.mean((Xt @ M - ct) ** 2)
    switch = (M[0, 1] - M[0, 0]) / (M[1, 0] - M[1, 1])
    print(f"{name:24s} squared error {mse:6.2f}, leaves the town road at traffic "
          f"{switch:.2f}, extra minutes {regret(M, Xt, ct):.3f}")
print(f"the times really cross at traffic {(3 / 12) ** (1 / 6):.2f}")
```

| Training | Squared error | Leaves the town road at traffic | Lost minutes per trip |
|---|---|---|---|
| Squared error | 2.59 | 0.68 | 0.173 |
| SPO+ | 3.96 | 0.75 | 0.074 |

The true crossing is at 0.79. The line trained for the decision describes the times *worse* and loses less than half as many minutes. It uses its limited ability where the decision changes. Notice also when this advantage disappears: if the model could describe the jam exactly, both ways would find the same border. So decision-focused training helps with models that are too simple, and it costs effort: each training step needs a solver, the model is tied to one set of costs, and a changed price means a new training. The simple steps come first. Judge the forecasts by the cost of the decision, supply quantiles or scenarios, and correct the calibration.

### Learning the policy directly

One can go even further and learn the *action*: a network reads sales, forecasts, stock and goods on the way, and says how much to order. For orders with random lead times, lost sales and dependent demand, the exact optimum is too hard to calculate, so this is attractive. One needs a **simulator** that replays past demand against new orders. In a simulator of stock everything can be differentiated: a unit more today changes the stock and the cost of all later days in a known way. So one can train the network by gradients through the whole simulated year. Madeka and colleagues at Amazon (2022) did this and reported that it was better than newsvendor rules and general reinforcement learning, in simulations and in real use.

Two newer reports show the same direction, with more structure. **DeepStock** (Xie et al., 2026) forces the network to stay close to classical rules, such as ordering up to a level. It reports a full deployment on Alibaba's platform Tmall. A system described by Zhao et al. (2025) first imitates the solutions of an optimization program and then improves with reinforcement learning. Its authors report 2.29 percent higher availability and 29.95 percent lower holding costs in a field test. All these numbers come from the companies themselves.

When is this worth the trouble? If the classical rules fit badly (long and uncertain lead times, complicated discounts), if the simulator is trustworthy, and if somebody can explain the decisions afterwards. Remember the censoring: replaying larger orders requires a demand that nobody has observed. For a first version, a quantile forecast with a clean ordering rule is easier to test, to explain and to repair.

### Nowcasting and shocks

It is noon. The forecast for today was 100 salads, and usually 40 percent are sold by noon. But we have already sold 60. What now? Estimating the present day from its first hours is called **nowcasting**.

Two extreme answers are possible. “The forecast stays” means 60 more in the afternoon. “Today is 50 percent stronger” means 90 more. The truth lies between, and the formula from the cold start tells where. Suppose that the ratio of real to predicted sales usually scatters around 1 with a standard deviation of 0.2, a variance of 0.04. Then the prior counts like $1/0.04=25$ expected sales. We have seen 60 where 40 were expected. The estimate of today's factor is

```math
\frac{25+60}{25+40}=1.31 .
```

So expect $60\cdot1.31=78$ in the afternoon, and send something before the shelves are empty. The earlier the hour and the calmer the product, the more the forecast counts.

A **shock detector** watches whether the real values leave the predicted intervals again and again. One day above the 90 percent quantile is nothing special: with 20,000 products it happens 2,000 times every day. Five days in a row are a sign. (Chapter 81 explains CUSUM, a sum that collects such deviations.) Then comes the difficult question: *does it last?* A viral video about a salad is over in a week. A new school next door stays for years. The near forecast should react quickly in both cases. The far one should move only a little until the reason is known, because goods that we order overseas today arrive only in some months. So show such cases to a person, who can find the reason with one telephone call.

### Research state, 2023–2026

We name the main lines and repeat what we have seen above. The statements are taken from the abstracts, unless something else is said.

Pretrained forecasters are now a normal baseline. TimesFM (2023) came close to models trained on each data set. Chronos-2 (2025), TimesFM-3 (2026) and $`t_0`$ (2026) read known future inputs, which matter most for shops. The size alone does not decide: Moirai 2.0 (Liu et al., 2025) is thirty times smaller than its largest predecessor and more accurate, and its authors report that the quality stops growing with the number of parameters. The tests have improved too. fev-bench (Shchur et al., 2025) contains 100 tasks, 46 of them with covariates, and it gives intervals for the comparisons. The strongest warnings are leakage between the pretraining and the test, and weak baselines.

For censored demand, there are now exact results. Besides the work of Kumar and Mouchtaki, Mukherjee and colleagues (2026) use a pretrained forecaster as a generator that *completes* the hidden part of the demand and then orders as if the completed data were real. Han and colleagues (2026) learn prices and stocks together from censored sales. For ETAs, the direction is from one number to distributions with a separate decision layer. For stock, it is learned policies with a classical skeleton.

What is open? A forecast that is best on public benchmarks need not be best for the costs of one company, and few public data sets contain the stock and the costs. Combining a prediction with the effect of our own actions, such as prices and promotions, remains difficult, because the data were made by earlier decisions. These two gaps are also good topics for the question “what would you work on?”.

## Testing in a marketplace

A supermarket with couriers, a taxi app and a site for used things have one property in common: the customers influence each other, because they share something. They share drivers, stock, space in the van. This breaks the usual experiment, in which half of the users get the new version and the two halves are compared.

An example with numbers. A new forecast model shall be tested. Half of the products are ordered with the new model, half with the old one. The new model orders more. But all products travel in the same van, and it is full. So the new model takes ten boxes away from the old group. The sales of the new group rise by 10 and those of the old group fall by 10. The experiment reports a difference of 20. If the new model is used for *all* products, the van is as full as before, and the total effect is zero. The test has measured a shift and called it a gain.

The rule for the design is: *put everything that competes into the same group*. For stock, one randomizes whole shops or whole regions, or categories that have their own space. For drivers and prices, one switches the whole city between two versions over time, the switchback. Few shops and few weeks mean few independent units, so such tests are less precise and take longer. Chapter 96 derives how much. It also shows a market in which randomizing the customers doubles the true effect, and another one in which randomizing the offers does.

For forecasts there is one more trap. Orders have delays. A shop that switches to the new model today still sells the stock of the old model for several days. So leave out the first days, at least one protection interval, before counting. For slow products one cannot wait for enough stockouts. Then the backtest carries the main weight, and the experiment only checks that nothing breaks.

## Running the system

### One night

At 21:30 the shops close their accounts. The sales, the stock and the hours without goods are written and checked. At 22:00 the features are calculated, and the global model forecasts 20,000 products in four shops for 14 days, with five quantiles each. These are 5.6 million numbers, a matter of minutes on one machine. At 22:30 the forecasts are reconciled. At 23:00 the optimizer allocates space and goods. At 23:30 the orders go to the suppliers, and after this moment nothing can be changed.

This timetable is the real specification. A model that needs three hours more is useless, however accurate it is. For every step there is a plan for failures. If the features of one shop are missing, use its forecasts of yesterday, shifted by one day. If the optimizer finds no solution in time, take the best one so far, or the quantiles cut to the space. If the stock of a shop is unknown, order the usual quantity and call a person. Each replacement leaves a mark in the data, so that later nobody takes it for a normal night.

### What must be watched

Look at three layers separately. The *inputs*: missing days, prices of zero, a shop with no sales since 10 o'clock. The *forecasts*: bias and coverage per group and per horizon, compared with the seasonal naive forecast on the same days. The *decisions*: missing units, waste, emergency deliveries, and how often people have changed an order by hand. A sudden bias in one region is more often a missing holiday or a broken price field than a reason for a new model. Search there first.

People change orders for good reasons (a local festival) and for bad ones (the fear of empty shelves). Give them a field for the reason. After some months, compare the changed orders with what would have happened without the change. Fildes and colleagues (2009) did this for more than 60,000 forecasts of four companies. According to their abstract, the larger corrections improved the forecasts more on average, and the small ones often made them worse. Corrections upwards helped less often than corrections downwards, a sign of too much optimism.

Safeguards belong around the automatic orders. No order may be more than, for example, three times the usual quantity without a person looking at it. A wrong unit, boxes instead of pieces, can fill a warehouse in one night.

## Worked design: demand forecasting and inventory placement

*The task.* “Design a system that forecasts demand for millions of products and places them in a national network of fulfilment centres.” We answer as in an interview. All sizes are assumptions that we say aloud.

*Framing.* What decision is made? Every night we choose how much of each product goes from the central stock to each of 50 centres. The cost has four parts: missing units, storage, waste, and transport. The limits are the supply, the room and the trucks. Products belong to classes with different service levels. What is **not** decided here: the purchase from suppliers weeks ahead. It needs its own forecast with a longer horizon.

*Size.* Two million products and 50 centres would be 100 million pairs. Most products are in few centres, so suppose 20 million active pairs. For 14 days and five quantiles of 4 bytes each, this is $2\cdot10^7\cdot14\cdot5\cdot4=5.6$ gigabytes per night, which is small. If one machine predicts 200,000 rows per second (an assumption that must be measured), 280 million rows take 1,400 seconds, 23 minutes, and with ten machines two or three.

*Forecasting.* The baseline is the mean of the last four same days, with the quantiles of its past errors. The main model is a global model with boosted trees on scaled sales. It predicts quantiles for each horizon from lags, calendar, planned prices and promotions, kind of product and page views. Sold-out hours are marked, and the lost demand is filled in with the censored method. New products start from the category and from similar products. A pretrained model runs next to it as a second opinion, and for products with a short history. A neural model with sample paths is the next step if we need the joint distribution over days. The forecasts are reconciled between products, categories and regions.

*Optimization.* We solve a program with scenarios. For 20 million pairs it is too large for one piece. So we give each centre a price for its room and each product a price for its supply, solve each product alone, and correct the prices until all limits hold. The prices of yesterday are a good start. The shadow prices go to the promise service and to the people who rent space.

*Evaluation.* A backtest with a rolling origin over one year reports pinball loss, coverage and bias per class, and above all the euros after the optimizer. Then the system runs for some weeks in the shadow: it makes plans that nobody carries out, and we compare. Then it takes over in some regions, compared with similar regions, and not product by product, because products share the room.

*Feedback.* We store for each order the versions of forecast, constraints and optimizer. We watch the bias of recently sold-out products separately, because the spiral would begin there. The shock detector sends products that leave their intervals for several days to a quick new forecast and to a person.

*Objections to expect.* “Why not one model that outputs the quantity?” Because costs and limits change more often than customers, and because we must be able to explain an order. “Why quantiles and not a normal distribution?” Because most products sell only few pieces, and the distribution is skewed. “What do you build first?” The censoring mark, the baseline and the ordering rule. In the programs of this chapter, these steps changed the cost much more than a better model did.

## Worked design: delivery promises

*The task.* “Show a delivery time in the search, on the product page and at the checkout. It must be kept in 95 percent of the cases, in every large group, and be as short as possible.”

*Framing.* The two goals pull in opposite directions, so we fix one, the on-time rate, and minimize the other. The groups are the parts of the city, the shops, the hours, the size of the order. We also ask what happens after a broken promise, because this gives the cost of being late.

*Models.* One model per step: waiting until picking starts, picking, waiting for a courier, riding. The features are the open orders per worker, the number of goods, the free couriers, the distance, the weather, and the time until the next cutoff. Each model gives a distribution. They are combined by drawing samples, with common factors for the day and the weather. At the end, a correction on the newest orders makes the 95 percent true for each group, as with the salad quantiles.

*Architecture.* A job calculates the promise for each shop, part of the city and class of goods every few minutes and stores it. The search reads only this table. At the checkout, a program chooses the shop and the time window for this one order, reserves the goods and the place on the courier's list for ten minutes, and returns the binding promise.

*Learning.* Training uses only orders that are old enough or treats the open ones as censored. Cancelled orders are marked. Features must be those of the moment of the promise: the number of open orders *then*, not at the time of delivery.

*Operation.* We watch the on-time rate per group, the length of the promises, the share of orders whose promise got worse between search and checkout, and the coverage in the hours with the highest load. Overrides for storms have an owner and an end. Promises react to the load with damping, so that they do not swing.

*Test.* All customers share the couriers. So a new promise policy is tested with switchbacks over the whole city, and the result counts orders, on-time rate, refunds and the return of customers within the following weeks.

## A complete interview: a price that follows demand

*(Based on reported questions of Lyft and OpenAI, PracHub, 2025, in our wording. The answers are ours.)*

**Interviewer:** “You run a ride-hailing service. Design a system that sets the surge multiplier of each region every few minutes.”

**First minutes: the goal.** “I would like to know what surge is for. I assume: pickups shall stay short and as many trips as possible shall be completed, and the income is a result and not the goal. I would write the objective as completed trips, minus a penalty for long waits and one for price changes, under limits: a highest multiplier, no surge in emergencies, legal rules. Is this right?” The question matters. A system that maximizes the short-term income would behave differently.

**The parts.** “I separate three things. Prediction: how many requests and free drivers will this area have in the next 5 to 15 minutes, at the *present* price? Reaction: how do riders and drivers answer to a price? Control: which multiplier do we choose? The predictions are ordinary supervised learning with trees on the last minutes, the same hour of past weeks, weather and events. The reaction needs experiments. The control is a small optimization with rules.”

**The formula.** “The number of trips per minute is $(N-I)/(c/\sqrt I+T)$ with $I$ free drivers. It has a maximum. I choose the lowest price for which the expected demand stays below it with some safety. For 60 drivers, a pickup constant of 10 and trips of 15 minutes, the maximum is 2.83 per minute. If 3.5 are expected and the demand falls like $e^{-1.5(p-1)}$, I need $p=1+\ln(3.5/2.83)/1.5=1.14$.”

**Interviewer:** “Your price jumps between 1.0 and 1.8 every two minutes. Why?” “The price reacts to a shortage that it has just removed. The demand answers in a minute, the drivers in ten. I would use the mean of the last ten minutes, move only a part of the way, limit the step, and use different limits for going up and down. Neighbouring areas get similar prices, or else riders walk across the street and drivers run after the price.”

**Interviewer:** “How do you learn the elasticity?” “Not from old data. The price was high when the demand was high, so the regression can even have the wrong sign. I need random variation: small random changes of the multiplier in random time blocks, or the rounding of the multiplier, where two almost identical situations got 1.2 and 1.3. The second is a comparison at a threshold, and it only says something about situations near it.”

**Interviewer:** “How do you test the new rule?” “With switchbacks. Riders share drivers, so two groups in the same city influence each other. The blocks must be longer than the time in which drivers move away, and I leave out the first part of each block. I report completed trips per hour of driver time, pickup times, cancellations and earnings of the drivers.”

**Interviewer:** “Fraud and failures?” “Drivers could switch off their apps together to create a shortage. So the supply is calculated with drivers who were recently in the area, and sudden common departures raise an alarm and not the price. If the data stop, the multiplier returns to 1 in steps. Every price is stored with its inputs, so that support can explain it.”

**What the answer has shown.** It started with the goal, separated prediction, effect and control, used one formula with numbers, and named the dangers before being asked. A weaker answer would have started with reinforcement learning.

## Implementation laboratory

The four small programs of the original laboratory now stand where their subjects are explained: the critical fractile, the censored likelihood, the delivery quantile and the elasticity. Here we connect the parts. The program runs a shop with 300 products for 120 days as a *closed circle*. Each evening a policy orders for the next day. It sees only its own sales. What it did not have on the shelf it will never know was wanted. It trains again every week on these data. All policies meet exactly the same customers.

There are four policies. The first orders as much as was sold on the same day of last week. The second orders the predicted mean of a global model with trees. The third orders the predicted 80 percent quantile. The fourth does the same and fills in the sold-out days with the mean of the possible demands. The last line shows a shop that knows the true distribution of each day. Before the program starts, the shelves were full for 60 days, so all begin with clean data.

```python
import numpy as np
from scipy.stats import nbinom
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
# The whole chain. Every evening each policy orders for tomorrow, sees only its own
# sales, and learns from them. All policies meet the same customers.
wl_rng = np.random.default_rng(8425)
wl_n, wl_T, wl_start = 300, 180, 60
wl_kind = wl_rng.integers(0, 3, wl_n)
wl_week = wl_rng.dirichlet(np.full(7, 14.0), 3) * 7
wl_lift = np.array([1.4, 1.9, 2.4])[wl_kind]
wl_promo = (wl_rng.random((wl_T // 4, wl_n)) < 0.12).repeat(4, 0)
wl_level = np.exp(wl_rng.normal(2.2, 0.8, wl_n)
                  + np.cumsum(wl_rng.normal(0, 0.02, (wl_T, wl_n)), 0))
wl_mean = wl_level * wl_week[wl_kind][:, np.arange(wl_T) % 7].T
wl_mean = wl_mean * np.where(wl_promo, wl_lift, 1.0)
wl_D = wl_rng.negative_binomial(5, 5 / (5 + wl_mean)).astype(float)
wl_cu, wl_co = 8.0, 2.0
wl_ratio = wl_cu / (wl_cu + wl_co)

def table(t, seen):
    """Features for day t from the 28 days before it, and the scale of each product."""
    past, promo = seen[t - 28:t], wl_promo[t - 28:t]
    calm = np.where(promo, np.nan, past)
    scale = np.nanmean(np.vstack([calm, past.mean(0)]), 0) + 0.5
    X = np.c_[past[-7:].mean(0) / scale, past[-7] / scale, past[-14] / scale,
              np.full(wl_n, t % 7), wl_kind, wl_promo[t], np.log(scale)]
    return X, scale

def fit(t, seen, loss):
    """Learn from the last 45 days, weighting products by their size."""
    parts = [(*table(d, seen), seen[d]) for d in range(max(28, t - 45), t)]
    X = np.vstack([p[0] for p in parts])
    s = np.concatenate([p[1] for p in parts])
    y = np.concatenate([p[2] for p in parts])
    model = HistGradientBoostingRegressor(max_iter=60, learning_rate=0.1,
                                          max_leaf_nodes=15, random_state=0, **loss)
    return model.fit(X, y / s, sample_weight=s)

def fill_in(sales, order, mean):
    """A sold-out day says 'at least this much': use the mean of what is possible."""
    k = np.arange(1, 400)[:, None]
    ratio = (k + 4) / k * mean / (mean + 5)            # P(k) / P(k - 1), shape 5
    logp = np.vstack([np.zeros(wl_n), np.cumsum(np.log(ratio), 0)])
    logp = logp + 5 * np.log(5 / (5 + mean))
    k = np.arange(400)[:, None]
    tail = np.where(k >= order, np.exp(logp), 0)
    mean_tail = (k * tail).sum(0) / np.maximum(tail.sum(0), 1e-300)
    return np.where(sales >= order, mean_tail, sales)

def run_policy(kind):
    # In the first 60 days there was plenty of stock, so sales were demand.
    seen = wl_D.copy()
    cost = short = over = 0.0
    for t in range(wl_start, wl_T):
        if kind != "last week" and (t - wl_start) % 7 == 0:
            m_mean = fit(t, seen, {"loss": "squared_error"})
            if kind in ("quantile", "quantile + censoring"):
                m_q = fit(t, seen, {"loss": "quantile", "quantile": wl_ratio})
        X, scale = table(t, seen)
        if kind == "last week":
            order = seen[t - 7]
        elif kind == "mean":
            order = scale * m_mean.predict(X)
        else:
            order = scale * m_q.predict(X)
        order = np.maximum(np.ceil(order), 1)
        demand = wl_D[t]
        sales = np.minimum(demand, order)
        cost += (wl_cu * (demand - sales) + wl_co * (order - sales)).sum()
        short += (demand - sales).sum()
        over += (order - sales).sum()
        if kind == "quantile + censoring":
            guess = np.maximum(scale * m_mean.predict(X), 0.1)
            seen[t] = fill_in(sales, order, guess)
        else:
            seen[t] = sales
    total, n = wl_D[wl_start:].sum(), (wl_T - wl_start) * wl_n
    return cost / n, short / total, over / total

print("policy                   cost per product and day   demand lost   thrown away")
wl_limit = threadpool_limits(4)                        # few threads are enough here
for kind in ["last week", "mean", "quantile", "quantile + censoring"]:
    c, s, o = run_policy(kind)
    print(f"{kind:24s} {c:15.2f} {s:20.1%} {o:13.1%}")
wl_limit.restore_original_limits()
# A policy that knows the true mean and the true shape: nobody can do better.
q = nbinom.ppf(wl_ratio, 5, 5 / (5 + wl_mean[wl_start:]))
D = wl_D[wl_start:]
print(f"{'knows the distribution':24s} "
      f"{np.mean(wl_cu * np.maximum(D - q, 0) + wl_co * np.maximum(q - D, 0)):15.2f} "
      f"{np.maximum(D - q, 0).sum() / D.sum():20.1%} "
      f"{np.maximum(q - D, 0).sum() / D.sum():13.1%}")
```

| Policy | Cost per product and day | Demand lost | Thrown away |
|---|---|---|---|
| As on the same day of last week | 73.23 | 62.6 % | 4.4 % |
| Predicted mean | 61.52 | 52.1 % | 5.8 % |
| Predicted 80 percent quantile | 27.12 | 14.3 % | 37.2 % |
| Quantile, sold-out days filled in | 25.08 | 8.2 % | 54.3 % |
| Knows the true distribution | 22.70 | 7.8 % | 47.7 % |

(The last two columns are shares of the total demand.) The first two policies *destroy* the shop. An order can never be larger than what was sold a week before, and each random weak day lowers it for ever. This is the spiral in its purest form. The second policy has a good model with promotions, and it loses half of the demand all the same. An ordinary test against the sales would hardly show this, because the sales are what the model itself has caused. Only the marked sold-out days reveal it.

Ordering the quantile helps twice: it fits the costs, and the larger stock lets the shop see more of the real demand. Filling in brings the last large step. The difference to the perfect shop is now 2.38, about a tenth. Half of the demand thrown away looks terrible, but at 8 to 2 euros and with products that sell only few pieces, even perfect knowledge throws away 48 percent. If this is not acceptable, the numbers 8 and 2 are wrong, and this is a discussion about values and not about models.

Two experiments are worth your time. Set the start of the closed circle to a later day and look how quickly each policy loses its way. And give each product one additional unit on ten percent of the days, to see how much a little exploration helps the third policy.

## Interview questions with model answers

The questions marked as reported were found on a page that collects them from candidates. We give them in our own words. The answers are ours.

**“Why predict quantiles instead of the mean for inventory?”** Because the two mistakes cost different amounts. If a missing unit costs 8 and a surplus unit 2, the best order is the point that the demand does not exceed with probability $8/(8+2)$, the 80 percent quantile. The mean contains no information about it. Two products with the same mean and different scatter need different orders. The mean is enough only if the cost is linear in the demand.

**“Why can't you train a demand model on sales?”** Sales are the smaller of demand and stock. On a sold-out day I know only that the demand was at least what I sold. If I train with it anyway, the forecast becomes too low, the next order too small, and more days are sold out. I store the availability per hour and use a censored likelihood or fill in the lost part, marked as an estimate. I do not simply drop these days, because they are the strongest ones. In a simulation in this chapter, dropping was worse than doing nothing.

**“Why is MAPE a bad forecast metric for retail?”** It does not exist for days with zero sales, and it explodes for small ones. In addition it rewards low forecasts: too low costs at most 100 percent, too high has no limit. I report WAPE and bias, divided by groups of volume, the pinball loss at the quantile that I order, and the cost of the orders in a backtest.

**“How do you choose the delivery date to show a customer?”** I predict the distribution of the time, from the steps of the delivery with their common causes, and promise the quantile that belongs to the wanted on-time rate. I check the rate for each region and load, not only on average. The search shows a precomputed value and the checkout calculates the binding one, and I measure how often they differ.

**“How do you estimate price elasticity?”** Best with randomly varied prices, where this is allowed. Otherwise with an instrument, for example a supplier's cost shock, which moves the price and influences the demand only through it. I check that the first stage is strong. A simple regression on old data is biased, because prices were raised when the demand was high.

**“Why batch rider requests before matching?”** The nearest driver for the first request may be the only good one for the second. If I collect requests for some seconds or up to a minute, I can minimize the sum of all pickups with an assignment algorithm. When drivers are scarce, the difference is not gradual. Greedy matching creates long pickups, these bind drivers, and the city completes fewer trips.

**“Your first sentences, please: a demand forecasting system for a large shop.”** “First I ask which decision uses the forecast, because this sets the horizon, the level of detail and the quantile. Let me assume nightly orders per product and shop with a lead time of a few days. Then I need the distribution of the demand over the lead time plus the time until the next order. I repair the sold-out days, start with a seasonal baseline, and then train one global model over all products with planned prices and promotions. A separate optimizer turns the quantiles into orders within the limits. I judge the whole by the cost in a rolling backtest.” In less than a minute this names the decision, the data trap, the model and the test.

**“Structure a case: forecast how much food a canteen or shop should stock, when waste and empty shelves both cost money.”** *(Reported: C3 AI, PracHub, 2026, in our wording.)* I ask for the two costs per unit, the shelf life, the time between orders, and whether customers take something else if a dish is gone. From the costs I get the critical ratio. The data are sales with the hour at which something ran out, so I treat these days as “at least”. I start with the same weekday of the last four weeks and its error distribution. Then I add weather, holidays and events. I test on later weeks only and count waste and missing portions in euros. The rollout begins with a proposal that the cook may change with a reason, in some places and not in others.

**“Design replenishment ranges for perishable groceries.”** *(Reported: C3 AI, PracHub, 2026, in our wording.)* A range means a lowest and a highest sensible order instead of one number. Its ends come from two critical ratios, for example with an optimistic and a careful estimate of what a missing unit costs. If the goods last three days, yesterday's surplus is still stock, so I follow the stock by age and assume that customers do or do not take the oldest first. The surplus cost applies only to units that will probably not be sold before they spoil. Then come package sizes, minimum orders and space. In the field test, whole shops are assigned.

**“Predict the arrival times when a rider requests a trip, before a driver is assigned.”** *(Reported: Uber, PracHub, 2025, in our wording.)* The pickup and the ride are two targets. For the ride I take the time of the routing engine and learn the residual. For the pickup the driver is unknown, so I use the number and the distances of the free drivers nearby and the present shortage, not the driver who came later. I predict the 50 and the 90 percent interval with quantile models, and correct them on the newest data. I look at the errors by city, hour and weather. If the model fails, the time of the engine is shown.

**“Build a model for the delivery time from the order to the door. What are the leaks, and which loss do you choose?”** *(Reported: DoorDash, PracHub, 2025, in our wording.)* Everything after the creation of the order is forbidden: the assigned courier, the real preparation time, the number of open orders at a later moment, and means that include the same day. The split is by time. For the display I train the median and the 90 percent quantile with the pinball loss, because lateness has a price. For the dispatch I use the mean, because there the times are added up. I check that 90 percent of the orders arrive before the 90 percent quantile, also per region, and I translate the errors into late refunds and waiting couriers.

**“Waiting times rose by 20 percent in a month. Would dynamic pricing help?”** *(Reported: Lyft, PracHub, 2025, in our wording.)* First I look for the reason. Did requests rise, did drivers leave, or has the matching or the map changed? I split by city and hour. If the increase is everywhere, also at quiet times, it is hardly a shortage, and I look for a technical change. If it is in the evenings in the centre, demand exceeds supply. Then I look for the sign of the wild-goose chase: longer pickups *and* fewer completed trips per driver hour. In that case higher prices at these hours can increase the number of trips. I test with switchbacks and watch the earnings of the drivers, cancellations and complaints.

**“Trees or a neural network for demand?”** Trees first. They are quick, handle mixed columns, and won the M5 competition. I scale each series, since trees cannot predict beyond the training range. A network pays off with very many series, with text and pictures of new products, or if I need joint sample paths over several days. A pretrained forecaster is a cheap third candidate. What decides is the cost in the backtest.

**“The forecast is 100. The real value was 130. Was the forecast bad?”** One case cannot say it. I ask for the predicted distribution. If the 90 percent quantile was 140, a value of 130 is nothing special. I judge the coverage over many products and days. If 130 lies above the 99 percent quantile, and this happens often, the distribution is too narrow.

**“What does ‘95 percent in stock’ mean?”** It can mean that nothing runs out in 95 percent of the order cycles, or that 95 percent of the demand is served. For a normal demand with mean 100 and standard deviation 30, the first needs a stock of 149. The second needs much less. So I ask first. If the costs are known, I would derive the level from them.

**“What is the most important idea in this field?”** That the forecast is a means. The loop is: distribution, decision, consequence, data. The costs choose which part of the distribution matters, and the decision chooses which data we will see tomorrow.

## Hard interview questions with worked answers

**Q1 (feedback loop). “Each time a product stocks out, next week's forecast drops, and the product stocks out again. Explain and fix.”** The model learns from sales, and on sold-out days the sales are cut off by the stock. So it learns a demand that is too low, orders less, and the next stockout comes earlier. In the closed simulation of this chapter, a mean forecast lost half of the demand within four months in this way. The repair has four parts. Record the availability by hour. Treat sold-out days as “at least” in the likelihood, or fill them in from the hours with stock and from page views. Order the quantile that fits the costs and not the mean, because this also makes the demand visible more often. And watch the bias separately for products that were sold out recently. A normal backtest does not show the loop, because it compares with sales. So I simulate it: generate a demand, let the policy see only its sales, and look where it goes.

**Q2 (promises). “On-time delivery fell from 96% to 89% during peak season although the ETA model's mean absolute error barely changed. Why?”** The mean error describes the typical order. The on-time rate depends on the upper end of the distribution. In the peak season the scatter grows: queues form in the warehouse, and a small additional load gives much longer waits. The median may be almost unchanged. The model learned its quantiles mostly from quiet months, so its 96 percent quantile is now an 89 percent quantile. I would first look at the on-time rate by load and region. For a quick repair, I add a margin that is measured on the last few days, separately for high load. For a lasting one, the load at the time of packing becomes a feature, past peak seasons get more weight in training, and the promise takes the capacity into account. I also check whether the orders were promised too short in the *search*, because this brings additional load.

**Q3 (hierarchy). “Store-level forecasts summed to the regional level disagree with the regional forecast by 15%. Which do you trust?”** Neither without looking. Compare both with the real regional sales of the last months. A random disagreement should change its sign from week to week. A gap of 15 percent in the same direction means a bias. Typical reasons are sold-out days that lower the shop forecasts, a model that was trained on medians, whose sum is too small when the sales are skewed, new shops that exist only in the regional data, or a tree model that was asked for sums outside its range. Repair the reason first. Then reconcile, with weights from the error covariances. Reconciliation without the repair only distributes the bias over all levels.

**Q4 (pricing). “A pricing model recommends raising prices across a category because historical data show higher prices with higher sales. Respond.”** The data show that prices were high *when* the demand was high, for example before holidays. In the formula $\hat\varepsilon=\varepsilon-\mathrm{Cov}(\log p,u)/\mathrm{Var}(\log p)$, the second term can be so large that the sign changes. In this chapter's example, a true elasticity of $-2$ appeared as $+0.24$. I would stop the recommendation and ask for a source of price variation that has nothing to do with the demand: a random test on some products and regions, or cost shocks of suppliers. As a plausibility check, no model may propose a price with a positive reaction. Then I optimize with limits on the size of the steps, and I look at the whole category, because customers change between products. In the long run I watch whether customers come back.

**Q5 (surge). “During a concert, pickup times rose to fifteen minutes and completed trips fell, although more drivers were online than on a normal evening. Leadership asks whether surge pricing would only raise revenue.”** These are the signs of the wild-goose chase. The demand exceeded what the fleet can do. Free drivers became rare, so each request got a driver from far away. The long pickups kept drivers busy without passengers. The number of trips per minute is $(N-I)/(c/\sqrt I+T)$, and it falls when the number of free drivers $I$ becomes very small. Below the unstable point the city does not recover by itself. A price that brings the demand below the maximum leads back to the good point, with short pickups and *more* completed trips. So here surge is more than revenue. There are alternatives without a price: limit the pickup distance, collect requests for a minute, or show an honest queue. I would prove it with two numbers before and after: completed trips per driver hour, and the share of driving time that is spent on pickups.

**Q6 (forecast metric). “A new demand model improves forecast RMSE by 5%, but stockouts rose after launch. How can both be true?”** The RMSE has the mean as its best answer, and the order uses a high quantile. A model can win in RMSE by smoothing: it predicts fewer peaks, and it is more often slightly right. Exactly the strong days that empty the shelf are then underestimated. It can also be overconfident, so that its 80 percent quantile covers only 70 percent. In our experiment, three forecasts with the same squared error had costs that differed by three percent, only because of the sign of their error. I look at the coverage of the ordered quantile by group, at the bias, and at the promotion days. Then I select by the cost in the backtest. A correction of the quantile on fresh data can be installed within a day.

**Q7 (lead time). “We use the formula mean plus 1.96 times sigma times the square root of the lead time. The target is 97.5 percent, but the products are sold out in 10 percent of the cycles. Give reasons and tell how you would find the right one.”** Five candidates. The formula covers only the lead time and forgets the time until the next order. The errors of the days belong together, because a wrong level is wrong on all days. Then the variance is larger than $L\sigma^2$. The lead time varies, which adds $\mu^2\mathrm{Var}(L)$. The sigma was calculated from sales that were cut off by stockouts, so it is too small. Or the distribution is skewed, and 1.96 is wrong. One measurement decides among them: for each past order, compare the real demand over the *whole* protection interval with the predicted one, and divide by the predicted standard deviation. If the scatter of this ratio is much larger than 1, look at the terms one by one. The practical solution uses the quantile of these measured errors and needs no formula.

**Q8 (quantiles). “We have the 95 percent quantile of the demand per day. How do we get the one for the week?”** Not by multiplying with seven. That would assume that all days are extreme at once. With independent days, mean 100 and standard deviation 20 per day, seven times the daily quantile is $7\cdot(100+1.645\cdot20)=930$. The right one is $700+1.645\cdot20\sqrt7=787$. But if a common factor moves the whole week, the truth is between the two. So one needs the *joint* distribution: draw sample paths of the week and add them up, or train a model directly for the weekly sum, or measure past errors of the weekly sum.

**Q9 (value of a forecast). “How much is one percentage point less WAPE worth?”** I translate it into the standard deviation, because the smallest cost is $(C_u+C_o)\varphi(z)\sigma$. For a normal error the mean absolute error is $\sigma\sqrt{2/\pi}=0.80\sigma$. Suppose that a product sells 50 per day and the WAPE falls from 20 to 19 percent. The mean absolute error falls by 0.5 units and $\sigma$ by 0.63. With 8 and 2 euros, the saving is $2.8\cdot0.63=1.75$ euros per day. For 1,000 such products it is 640,000 euros per year. Then I list what weakens this: the orders come in whole packages, the space is limited, planners change orders, and a part of the gain may lie in products where nothing is decided. So I would replace the formula by a backtest with the real ordering rule before I promise the number.

**Q10 (reported). “How do price and ETA influence each other, and how do you separate the two directions?”** *(Reported: Uber, PracHub, 2025, in our wording.)* A higher price lowers the demand, free drivers become more frequent, and the ETA falls. In the other direction, a long ETA is a sign of shortage, and the algorithm raises the price. If I regress one on the other, I get a mixture, and usually a *positive* connection, because both rise with the demand. For the effect of the price on the ETA, I need variation in the price that has nothing to do with the shortage: random changes in time blocks, or a legal upper limit that takes effect only in one city. For the opposite direction, I need something that changes the ETA and not the demand, for example a closed bridge between drivers and riders. Weather is a bad instrument, because rain also changes the demand. That violates the exclusion. With logarithms on both sides, the coefficient is the elasticity. I group the standard errors by city and time block, report the strength of the first stage, and compare with the randomized blocks.

**Q11 (reported). “An experiment to shorten the pickup time shows an interval for the change in conversion from −5 to +1 percent. What do you decide?”** *(Reported: Uber, PracHub, 2026, in our wording.)* The interval contains zero, so there is no proof of an effect, and much of it is negative. This is no proof of “no effect” either. I first ask whether the design is right. If riders were randomized, both groups share the drivers, and faster pickups in one group may have taken drivers from the other. Then the comparison is not the effect of a launch. Next, was the pickup time really shorter in the treated group? If not, the test says nothing about the question. If yes, I would not launch on this result. I estimate the size of an effect that would pay for the change, and I plan a switchback that is long enough to see it. Looking at the frequent users afterwards gives ideas, but not a decision, because among many groups one always looks good.

**Q12 (reported). “Passengers arrive at an airport with uncertain landing times, and drivers wait in a lot. Design the dispatch.”** *(Reported: Uber, PracHub, 2025, in our wording.)* The arrival at the curb is the landing time plus the way out, each with a distribution. If the error has a standard deviation of 5 minutes, a driver who is called for the expected moment waits in half of the cases and is late in the others. So this is a newsvendor in time. If a waiting passenger costs three times as much per minute as a waiting driver, the driver should be there when only 25 percent of the possible arrivals are over, which is $0.67\cdot5=3.4$ minutes before the expected time. For many flights, I sum up the expected demand for the next 30 minutes with its scatter and keep a high quantile of drivers in the lot. Passengers who have landed are matched every 30 seconds by an assignment with the predicted costs. Each new landing time only changes the numbers for the next round, so no plan must be repaired. Fairness means that the drivers' waiting time enters the cost. In a peak the system calls drivers from the city early, because they need longer than the passengers.

**Q13 (capacity). “All products want more shelf space than there is. Your colleague cuts every order by the same percentage. Improve this without a large solver.”** Give the space a price $\nu$ per box. Each product then orders the quantile with the ratio $(C_u-\nu w)/(C_u+C_o)$, where $w$ is its number of boxes per unit. Raise $\nu$ until everything fits. Bisection needs perhaps twenty rounds, and each round is only a table lookup per product. Products with a high loss per box keep their stock, and cheap bulky ones give way. The colleague's rule takes the same share from baby food and from garden chairs. In the example of this chapter, the better plan saved 4 percent of the cost. The price $\nu$ is also useful by itself: it says what another shelf would be worth.

**Q14 (evaluation). “A vendor shows that a foundation model beats your trees on a public benchmark. How do you test it for us?”** I ask first whether the benchmark could have been in the training data, and whether the trees had the planned promotions as inputs. Then I run both on our own data with the same origins and the same known future information, for the horizon that we order. I report pinball loss at our critical ratios and not only the median. Some of these models stop at the 90 percent quantile, and we may need 95. I look separately at new products, slow sellers, promotions and long histories, since published comparisons find different winners there. The sold-out days must be marked for both. Finally I count the euros after the optimizer, the running costs, and the time until the orders must leave. A likely result is a division: the pretrained model for new products and the trees for the rest, or the mean of the two.

## Exercises

**Exercise 84.1.** Underage cost is 12 and overage cost 3. Which quantile of demand should be ordered? If demand is normal with mean 100 and standard deviation 20, what order?

*Solution.* The critical ratio is $12/15=0.8$, so the 80 percent quantile. The normal quantile is 0.8416, and the order is $100+0.8416\cdot20\approx117$.

**Exercise 84.2.** Daily demand has mean 50 and standard deviation 15; the lead time is 4 days. What safety stock gives a 97.5% service level?

*Solution.* For independent days, the standard deviation over four days is $15\sqrt4=30$, and $z=1.96$. The safety stock is about 59 units above the expected 200. If the stock is checked once per day, one more day must be covered: $1.96\cdot15\sqrt5=66$ units above 250.

**Exercise 84.3.** Demand has constant elasticity 3 and unit cost 10. What is the profit-maximizing price?

*Solution.* $p^\star=c\thinspace\varepsilon/(\varepsilon-1)=10\cdot3/2=15$. As a check: at 15 the profit is proportional to $5\cdot15^{-3}=0.00148$, at 14 to $4\cdot14^{-3}=0.00146$, and at 16 to $6\cdot16^{-3}=0.00146$.

**Exercise 84.4.** On 30% of days a product sells out, and on those days sales equal inventory. Why does averaging daily sales underestimate demand, and in which direction would a forecast trained on it bias inventory decisions?

*Solution.* On the sold-out days the demand was at least as large as the sales, and often larger. So the average is too low. A forecast trained on it is too low as well, the orders become too small, and there will be more than 30 percent of such days.

**Exercise 84.5.** Two warehouses each face independent daily demand with standard deviation 30. How much safety stock (for $z=2$) is needed if they hold separate stocks versus a pooled stock serving both?

*Solution.* Separate: $2\cdot2\cdot30=120$. Pooled: $2\cdot30\sqrt2\approx85$, which is 29 percent less.

**Exercise 84.6.** Nine stores face independent daily demand with standard deviation 40 each. How much safety stock does a 97.5% cycle service level need for separate stocks and for one pooled stock, and how much if store demands have correlation 0.5?

*Solution.* With $z=1.96$, separate stocks need $9\cdot1.96\cdot40=705.6$. One stock for independent demands needs $1.96\cdot40\cdot\sqrt9=235.2$. With $\rho=0.5$ it needs $1.96\cdot40\cdot\sqrt{9(1+8\cdot0.5)}=1.96\cdot40\cdot\sqrt{45}\approx525.9$.

**Exercise 84.7.** In the fluid dispatch model with $N=100$ drivers, $c=10$ minutes and $T=20$ minutes, compare completed trips per minute with 4 and with 25 idle drivers.

*Solution.* $Q(4)=96/(10/2+20)=3.84$ and $Q(25)=75/(10/5+20)\approx3.41$. Four free drivers give more trips here, because with 25 too many wait. With only one, $Q(1)=99/30=3.3$, less than both, since each pickup takes ten minutes.

### More practice, from easy to hard

**Exercise 84.8 (easy).** Three weeks of sales are: Saturday 60, 63, 66 and Sunday 40, 42, 44. Split the series into the weekly mean and the factors of the days, and forecast week 4.

*Solution.* The weekly means are 50, 52.5 and 55, a trend of 2.5. The factors are 1.2 and 0.8. Week 4 has the mean 57.5, so 69 and 46.

**Exercise 84.9 (easy).** The level of simple smoothing is 200, and $\alpha=0.2$. The next sales are 250 and 180. What are the levels? Which weight will the value 250 have after three more days?

*Solution.* $200+0.2\cdot50=210$, then $210-0.2\cdot30=204$. Directly after its arrival the weight was 0.2. One later value has already come, and three more follow, so the weight is $0.2\cdot0.8^4=0.082$.

**Exercise 84.10 (easy).** Real sales are 10, 0, 5 and 25. The forecasts are 12, 2, 4 and 20. Calculate MAE, WAPE and bias. What about MAPE?

*Solution.* The absolute errors are 2, 2, 1 and 5, so the MAE is 2.5 and the WAPE $10/40=25$ percent. The forecasts sum to 38, so the bias is $-2/40=-5$ percent. The MAPE does not exist because of the zero. For the other three days it is $(20+20+20)/3=20$ percent.

**Exercise 84.11 (easy).** For each covariate, say whether it may be used for a forecast seven days ahead: day of the week; the rain that really fell on the target day; the price planned for that day; the number of visitors on that day; the weather forecast that was published on the origin day.

*Solution.* Allowed are the day of the week, the planned price and the published weather forecast. The real rain and the visitors of the target day are not known at the origin. One can use the visitors of days before the origin.

**Exercise 84.12 (easy).** A 90 percent quantile was exceeded on 30 of 200 days. Is this chance?

*Solution.* One expects 20 with a standard deviation of $\sqrt{200\cdot0.1\cdot0.9}=4.2$, if the days are independent. The difference is 2.4 standard deviations, which is unlikely by chance. The quantile is too low. If strong days come in groups, the scatter is larger, and one should look at more weeks.

**Exercise 84.13 (easy).** Orders take three days, and the shop looks at its stock every Monday. For how many days must an order last?

*Solution.* For $R+L=7+3=10$ days. The order arrives on Thursday, and the next one only on the Thursday after that.

**Exercise 84.14 (easy).** The demand curve is $q=300-50p$, and the cost is 1 euro. Which price maximizes the profit, how large is it, and what is the elasticity there?

*Solution.* $p=(300+50)/100=3.50$. The quantity is 125 and the profit $2.5\cdot125=312.50$ euros. The elasticity is $50\cdot3.5/125=1.4$. This fits the general rule that the margin divided by the price, $2.5/3.5$, equals $1/\varepsilon$.

**Exercise 84.15 (easy).** Two couriers and two orders have these pickup times: order 1 needs 4 minutes with A and 5 with B, order 2 needs 3 with A and 8 with B. What do the greedy rule and the best assignment give, if order 1 comes first?

*Solution.* Greedy: 1 with A (4), 2 with B (8), sum 12. Best: 1 with B (5), 2 with A (3), sum 8.

**Exercise 84.16 (medium).** Demand is 0, 1, 2 or 3 with the probabilities 0.4, 0.3, 0.2 and 0.1. A missing unit costs 5 euros, a surplus unit 3. How many units do you order, and what is the expected cost?

*Solution.* The critical ratio is $5/8=0.625$. $F(0)=0.4$ and $F(1)=0.7$, so one unit. The missing units are $0.2\cdot1+0.1\cdot2=0.4$ and the surplus $0.4\cdot1=0.4$ on average. The cost is $5\cdot0.4+3\cdot0.4=3.2$ euros. For comparison, zero units cost $5\cdot1=5$ euros, and two cost $5\cdot0.1+3\cdot(0.8+0.3)=3.8$.

**Exercise 84.17 (medium).** The demand has an exponential distribution. Observed are 12, 20, 9 (sold out), 15 and 30 (sold out). What is the censored estimate of the mean, and what do the two naive methods say?

*Solution.* All sales together are 86, and three days were not sold out, so $86/3=28.7$. The mean of all sales is 17.2, and of the complete days $47/3=15.7$.

**Exercise 84.18 (medium).** Six days: 5, 8 (sold out), 10, 10, 12 (sold out), 15. What does Kaplan–Meier give for the probability that the demand is above 10?

*Solution.* At 5, six days are alive and one ends: $5/6$. The day with 8 leaves. At 10, four are alive and two end: $\frac56\cdot\frac24=0.417$. A count of the sales would give $2/6=0.33$.

**Exercise 84.19 (medium).** A product is sold with the probability 0.3 on a day, and then the amount is 1, 2 or 3 with equal probability. Calculate the mean and the 75 and 90 percent quantiles.

*Solution.* The mean is $0.3\cdot2=0.6$. $F(0)=0.7$, $F(1)=0.8$, $F(2)=0.9$. The 75 percent quantile is 1 and the 90 percent quantile 2.

**Exercise 84.20 (medium).** The mean demand is 25, and the variance is 150. Which shape $r$ does a negative binomial distribution need? What standard deviation would a Poisson distribution assume?

*Solution.* $25+625/r=150$, so $r=5$. The Poisson distribution has the standard deviation 5 instead of 12.2. Its safety stock would be less than half of the correct one.

**Exercise 84.21 (medium).** The city forecast is 500 with an error variance of 100. The districts are predicted as 300 and 230, with variances 200 and 100. Reconcile them.

*Solution.* The gap is 30, and the variances sum to 400. The total goes up by $30\cdot100/400=7.5$ to 507.5. The first district goes down by 15 to 285, the second by 7.5 to 222.5. The sum is 507.5.

**Exercise 84.22 (medium).** Products of a category sell on average 6 per day, and the rates differ with a variance of 12. A new product sold 20 pieces in 4 days. What do you predict? What if the variance were 1.5?

*Solution.* $b=6/12=0.5$, and the estimate is $(3+20)/4.5=5.1$. With a variance of 1.5, $b=4$ and $(24+20)/8=5.5$. If the products of a category are similar, the category counts more.

**Exercise 84.23 (medium).** The forecast samples are 10, 20 and 30, and the truth is 25. Calculate the CRPS, and compare it with the point forecast 20.

*Solution.* The mean distance to the truth is $(15+5+5)/3=8.33$. The distances between two draws are 0, 10, 20, 10, 0, 10, 20, 10 and 0, with the mean 8.89. The CRPS is $8.33-4.44=3.89$. The point forecast has the error 5. The honest uncertainty is rewarded here.

**Exercise 84.24 (medium).** With $\sigma=10$ and $\alpha=0.4$, how large is the standard deviation of the forecast for the sum of the next three days in the model of simple smoothing? Compare with independent days.

*Solution.* $1+1.4^2+1.8^2=6.2$, so $10\sqrt{6.2}=24.9$. Independent days would give $10\sqrt3=17.3$.

**Exercise 84.25 (medium).** A supplier needs 5 days on average with a standard deviation of 2. The demand per day has the mean 20 and the standard deviation 8. Which part of the variance of the demand during the lead time comes from the supplier? A better forecast halves the daily variance. A better supplier halves the standard deviation of the lead time. Which helps more?

*Solution.* $64\cdot5=320$ and $400\cdot4=1600$, together 1920. The supplier causes 83 percent. The better forecast gives $160+1600=1760$. The better supplier gives $320+400=720$. The supplier helps far more.

**Exercise 84.26 (medium).** The prior for today's demand factor has mean 1 and standard deviation 0.25. The forecast for the day is 200, and 30 percent are usually sold by 11 o'clock. Until then 90 were sold. What do you expect for the rest of the day?

*Solution.* The prior counts like $1/0.0625=16$ units. The factor is $(16+90)/(16+60)=1.39$. For the rest $140\cdot1.39=195$, and 285 in total.

**Exercise 84.27 (medium).** The costs are 8 and 2 euros, and a unit needs 1.5 boxes. The space has the shadow price of 2 euros per box. Which quantile is ordered? At which price is nothing ordered any more, even if a sale is certain?

*Solution.* $(8-3)/10=0.5$, the median. If a sale is certain, a unit saves 8 euros. Nothing is ordered if $1.5\nu\ge8$, so from 5.33 euros per box.

**Exercise 84.28 (medium).** A tree model is trained on products with sales up to 500 per day. A product becomes famous and sells 2,000. What does the model predict at most, and which two changes help?

*Solution.* At most about 500, because the leaves contain means of training values. Either one predicts the ratio to the recent level and multiplies, or one predicts the difference to last week. The first is usual. For boosted trees the bound is not exactly the maximum, because many small corrections are added, but they cannot follow a trend either.

**Exercise 84.29 (medium).** Two promise policies: A is kept in 97 percent and promises 52 minutes on average, B in 95 percent and 41 minutes. How do you decide?

*Solution.* Neither dominates. If the target is 95 percent *in every group*, look whether B reaches it in the evening and at the edge of the city. If it does, B is better, because it has the shorter promise. Otherwise calculate the cost: two more broken promises per 100 orders against the additional orders that an 11 minutes shorter promise brings. The second number needs an experiment.

**Exercise 84.30 (hard).** Show that the mean of the forecast is enough if the cost is linear in the demand, and give a small example in which it is not enough.

*Solution.* Let the cost of the decision $x$ be $g(x)+h(x)Y$. Its expectation is $g(x)+h(x)\mathbb E[Y]$, so two distributions with the same mean lead to the same best $x$. Now let the cost be $8(Y-x)^++2(x-Y)^+$. If $Y$ is always 40, the best $x$ is 40. If $Y$ is 20 or 60 with equal probability, the mean is also 40, and the best $x$ is 60, because $F(20)=0.5<0.8$. At 40 the cost would be $0.5\cdot160+0.5\cdot40=100$, and at 60 it is $0.5\cdot80=40$.

**Exercise 84.31 (hard).** In the dispatch model, find the number of free drivers with the most trips. Show that it satisfies $T I^{3/2}+\frac32cI=\frac12cN$, and check it for $N=60$, $c=10$, $T=15$.

*Solution.* Write $Q=(N-I)/(cI^{-1/2}+T)$. At the maximum the derivative of the numerator times the denominator equals the numerator times the derivative of the denominator: $-(cI^{-1/2}+T)=-(N-I)\cdot\frac12cI^{-3/2}$. Multiply by $-I^{3/2}$: $cI+TI^{3/2}=\frac12c(N-I)$. Bring $I$ to the left, and you have the formula. For $I=5.8$ the left side is $15\cdot13.97+15\cdot5.8=296.5$ and the right side 300. For 5.85 it is 300. This agrees with the program.

**Exercise 84.32 (hard).** A simple rule fixes the price at 1.0 and refuses every pickup longer than 5 minutes. Explain with the fluid model why this prevents the chase, and what it costs.

*Solution.* A pickup of at most 5 minutes means $10/\sqrt I\le5$, so $I\ge4$. If fewer drivers are free, no far match is made, and the requests must wait or leave. The number of free drivers cannot stay much below 4, and the city works near $Q(4)=56/20=2.8$, almost the maximum of 2.83. The cost is that riders in empty areas get no driver, although one could come in 8 minutes, and that the refused requests are not chosen by how much people need the ride. A price selects by willingness to pay, and a limit selects by place. Neither is neutral.

**Exercise 84.33 (hard).** Two forecasts for two suppliers whose true costs are 5 and 6: A says 7 and 6, B says 1 and 9. Compute the squared errors, the SPO loss and the SPO+ loss of both for choosing one supplier.

*Solution.* A has the squared error $4+0=4$, B $16+9=25$. A chooses supplier 2 and loses 1. B chooses supplier 1 and loses 0. For A, $c-2\hat c=(5-14,6-12)=(-9,-6)$, so SPO+ is $-6+2\cdot7-5=3$. For B it is $\max(3,-12)+2\cdot1-5=0$. SPO+ is at least as large as SPO in both cases, and it prefers B, as it should.

**Exercise 84.34 (hard).** You want to learn how large the demand is above the usual stock of 50. Each day you may order more in some shops. Design the exploration, and calculate what it costs, if the surplus is worth 2 euros per unit and the extra order is 20 units in 5 percent of 400 shop-product pairs.

*Solution.* Choose the pairs at random every day and store the probability of the choice. Then the days with a high stock are comparable with the others. The cost is at most $400\cdot0.05\cdot20\cdot2=800$ euros per day, if nothing of the extra is sold. In fact a part is sold, exactly where there was hidden demand, and brings profit. In one month there are about 600 observations with a stock of 70. They show the distribution up to 70 for groups of similar products. For a single product with one or two such days they say little, so use them in the global model. Above 70 nothing is known, as before.

### Check the small calculations of this chapter

```python
# The small hand calculations of this chapter.
import math
import numpy as np
from math import exp, log, sqrt
from statistics import NormalDist
from scipy.integrate import quad

def near(x, y, tol=0.006):
    return np.allclose(x, y, rtol=tol, atol=1e-12)

nd = NormalDist()
phi, Phi, inv = nd.pdf, nd.cdf, nd.inv_cdf
# Salads: cost of an order for a table of demands.
def order_cost(q, demand, prob, under, over):
    d, p = np.array(demand), np.array(prob)
    return p @ (under * np.maximum(d - q, 0) + over * np.maximum(q - d, 0))
table = [20, 30, 40, 50, 60], [0.1, 0.2, 0.4, 0.2, 0.1], 8, 2
assert near([order_cost(q, *table) for q in (40, 50, 60)], [40, 30, 40])
assert near([0.95 / 0.05, 82.97 / 58.38, (0.2 * 50 + 0.1 * 60) / 0.3], [19, 1.42, 53.3])
# Time series: smoothing, Holt, season, AR(1), horizon.
assert near([100 + 0.3 * 20, 106 - 0.3 * 16, 0.7 / 0.3], [106, 101.2, 2.33])
damped = [106 + 4 * sum(0.8 ** k for k in range(1, h + 1)) for h in (1, 2, 3)]
assert near(damped, [109.2, 111.76, 113.8]) and near(106 + 4 * 0.8 / 0.2, 122)
assert near([126 / 1.2, 0.5 * 105 + 50, 126 / 102.5, 0.9 * 1.2 + 0.1 * 126 / 102.5],
            [105, 102.5, 1.229, 1.203], 0.001)
assert near([100 + 30 * 0.6 ** h for h in (1, 2, 3)], [118, 110.8, 106.5])
assert near(10 * sqrt(1 + 13 * 0.09), 14.7)
# Censoring, Kaplan-Meier, counts, slow sellers.
assert near([50 / 0.7, 140 / 2, 4 / 5 * 2 / 3, sqrt(40), sqrt(40 + 1600 / 5)],
            [71, 70, 0.53, 6.3, 19], 0.01)
assert near([5 - 0.1 * 2, 5 + 0.1 * 5, 4.8 / 5.5], [4.8, 5.5, 0.87])
bias = sum(0.2 * 0.8 ** (k - 1) / k for k in range(1, 400))
assert near([bias, -0.2 * log(0.2) / 0.8], [0.40, 0.40])
# Reconciliation by hand equals the matrix formula.
def reconcile(y, v):
    S = np.array([[1, 1], [1, 0], [0, 1.0]])
    Wi = np.diag(1 / np.array(v))
    return S @ np.linalg.solve(S.T @ Wi @ S, S.T @ Wi @ np.array(y))
assert near(reconcile([100, 60, 50], [25, 100, 25]), [101.67, 53.33, 48.33])
assert near(reconcile([500, 300, 230], [100, 200, 100]), [507.5, 285, 222.5])
# New products, measures, CRPS.
assert near([(0.4 * 10 + 3) / 1.4, 34 / 10.4], [5, 3.3], 0.02)
assert near([14 / 102, -6 / 102, (2.0 + 0.4) / 2, 0.8 / 2],
            [0.137, -0.059, 1.2, 0.4], 0.01)
def crps(x, y):
    x = np.array(x, float)
    return np.abs(x - y).mean() - np.abs(x[:, None] - x).mean() / 2
assert near([crps([30, 50], 40), crps([10, 20, 30], 25)], [5, 3.89])
# Stock: safety, sums of days, uncertain lead time, cost of uncertainty, pooling.
assert near([200 + 1.96 * 30, sum((1 + 0.3 * i) ** 2 for i in range(4))], [259, 8.86])
assert near([sqrt(8.86) / 2, 225 * 4 + 2500, sqrt(3400)], [1.49, 3400, 58], 0.01)
z = inv(0.8)
loss = quad(lambda x: (x - z) * phi(x), z, 12)[0]
assert near(loss, phi(z) - z * (1 - Phi(z))) and near([10 * phi(z), 28], [2.8, 28])
assert near([1.96 * 30, 4 * 225 + 12 * 0.5 * 225, 1.96 * sqrt(2250)], [58.8, 2250, 93])
eoq = sqrt(2 * 40 * 50 / 0.1)
daily = [40 * 50 / q + 0.1 * q / 2 for q in (200, 250)]
assert near([eoq, *daily, 10 + 5 * 0.3 * 10], [200, 20, 20.5, 25])
# CVaR as a minimum: the mean of the worst 5 percent.
cost = np.arange(1, 101.0)
values = [t + np.maximum(cost - t, 0).mean() / 0.05 for t in cost]
assert near(min(values), cost[-5:].mean()) and cost[-5:].mean() == 98
# Dispatch: nearest driver, throughput, values of places, prices.
dist = quad(lambda r: exp(-4 * math.pi * r * r / 100), 0, 60)[0]
assert near([dist, 5 / sqrt(4)], [2.5, 2.5])
def trips(I, N=60, c=10, T=15):
    return (N - I) / (c / sqrt(I) + T)
assert near([trips(1), trips(5.8), trips(20), 10 / sqrt(5.8)], [2.36, 2.83, 2.32, 4.15])
g = 0.985
assert near([8.7 + g ** 13 * 45 - g * 45, 15.7 + g ** 23 * 41 - g * 45],
            [1.35, 0.34], 0.02)
assert near(1 + log(3.5 / 2.83) / 1.5, 1.14)
# Prices: line, elasticity, instrument.
profit = lambda p, a=200, b=20, c=2: (p - c) * (a - b * p)
assert [profit(p) for p in (5, 6, 7)] == [300, 320, 300] and near(20 * 6 / 80, 1.5)
assert near([2 * 1.5 / 0.5, 2 * 2 / 1, 2 - 0.045 / 0.0506], [6, 4, 1.11])
# Decisions with a wrong mean, SPO+, noon, night.
def shifted(k, s=20, under=4, over=1):
    return s * ((under + over) * phi(k) + k * ((under + over) * Phi(k) - under))
assert near([shifted(z), shifted(z + 0.5), 5 * phi(z) * sqrt(500)], [28.0, 31.0, 31.3])
def spo_plus(f, c):
    f, c = np.array(f, float), np.array(c, float)
    best = c.argmin()
    return max(c - 2 * f) + 2 * f[best] - c[best]
assert spo_plus([12, 11], [10, 13]) == 5 and spo_plus([20, 21], [10, 13]) == 1
assert spo_plus([7, 6], [5, 6]) == 3 and spo_plus([1, 9], [5, 6]) == 0
assert near([85 / 65, 60 * 85 / 65, 2e7 * 14 * 5 * 4 / 1e9], [1.31, 78, 5.6])
assert 20_000 * 4 * 14 * 5 == 5_600_000 and 280e6 / 200e3 == 1400
# Interview questions.
assert near([7 * (100 + 1.645 * 20), 700 + 1.645 * 20 * sqrt(7)], [930, 787])
assert near([sqrt(2 / math.pi), 0.5 / 0.798, 2.8 * 0.627], [0.80, 0.63, 1.75], 0.01)
assert near([1.754 * 365 * 1000, -inv(0.25) * 5, 1 - 546.1 / 570.6],
            [640e3, 3.4, 0.043], 0.02)
# Exercises.
assert near([100 + z * 20, 1.96 * 15 * sqrt(5), 1.96 * 40 * sqrt(45)], [117, 66, 525.9])
assert near([5 / 15 ** 3, 4 / 14 ** 3, 6 / 16 ** 3], [0.00148, 0.00146, 0.00146], 0.01)
assert near([1 - 85 / 120, 9 * 1.96 * 40, 3 * 1.96 * 40], [0.29, 705.6, 235.2], 0.01)
assert near([trips(4, 100, 10, 20), trips(25, 100, 10, 20), 0.2 * 0.8 ** 4],
            [3.84, 3.41, 0.082])
assert near([10 / sqrt(18), 2.5 * 125, 50 * 3.5 / 125], [2.36, 312.5, 1.4])
demand = [0, 1, 2, 3], [0.4, 0.3, 0.2, 0.1], 5, 3
assert near([order_cost(q, *demand) for q in (0, 1, 2)], [5, 3.2, 3.8])
assert near([86 / 3, 86 / 5, 47 / 3, 5 / 6 / 2], [28.7, 17.2, 15.7, 0.417])
assert near([625 / 125, sqrt(150), 23 / 4.5, 44 / 8], [5, 12.2, 5.1, 5.5])
assert near([10 * sqrt(1 + 1.4 ** 2 + 1.8 ** 2), 1600 / 1920], [24.9, 0.83])
assert near([106 / 76, 140 * 106 / 76, 8 / 1.5], [1.39, 195, 5.33])
two = [20, 60], [0.5, 0.5], 8, 2
assert order_cost(40, *two) == 100 and order_cost(60, *two) == 40
assert near([15 * 5.8 ** 1.5 + 15 * 5.8, 15 * 5.85 ** 1.5 + 15 * 5.85], [296.5, 300])
assert near([trips(4), 400 * 0.05 * 20 * 2], [2.8, 800])
print("all small examples of this chapter: passed")
```

## Fundamentals and follow-up

### ETA decisions and asymmetric cost

**Fundamentals.** A delay forecast predicts 15 minutes and the actual delay is 20. What is the absolute error?

**Follow-up.** A promise that is too short costs three units per minute and one that is too long costs one. Which conditional quantile is optimal for continuous delay?

### Worked solutions

**Fundamentals.** The absolute error is $\vert20-15\vert=5$ minutes. This measure does not distinguish the directions: a forecast of 25 minutes would have the same error.

**Follow-up.** Let the promise be $q$ and the real delay $Y$. Make the promise a tiny step longer. If $Y< q$, the promise was already too long, and the step costs 1 unit per minute. If $Y>q$, the step saves 3 units per minute. The expected change per minute is $P(Y< q)-3P(Y>q)$. For a continuous distribution, $P(Y>q)=1-P(Y< q)$, so it is $4P(Y< q)-3$. It is zero when $P(Y\le q)=3/4$. The best promise is the 75 percent quantile, given everything that is known about this order. This is the newsvendor once more, with $C_u=3$ and $C_o=1$. If the delay takes only whole minutes, one takes the first minute at which the probability reaches three quarters.

## Further reading

Rob Hyndman and George Athanasopoulos, *Forecasting: Principles and Practice* (third edition, 2021, free online). David Salinas et al., "DeepAR: probabilistic forecasting with autoregressive recurrent networks" (2020); Bryan Lim et al., "Temporal fusion transformers" (2021); Spyros Makridakis et al., "The M5 competition" (International Journal of Forecasting, 2022). Shanika Wickramasuriya, George Athanasopoulos and Rob Hyndman, "Optimal forecast reconciliation" (JASA 2019). J. D. Croston, "Forecasting and stock control for intermittent demands" (1972). Edward Silver, David Pyke and Douglas Thomas, *Inventory and Production Management in Supply Chains* (2016). Xinyu Hu et al., "DeepETA" (Uber engineering, 2022). Adam Elmachtoub and Paul Grigas, "Smart 'predict, then optimize'" (Management Science, 2022). Chapter 53 develops forecasting models and Chapter 96 experiments in marketplaces. Gary Eppen, "Effects of centralization on expected costs in a multi-location newsboy problem" (Management Science, 1979). Juan Camilo Castillo, Dan Knoepfle and Glen Weyl, "Surge pricing solves the wild goose chase" (EC 2017; final version in Management Science, 2025). Joshua Angrist and Jörn-Steffen Pischke, *Mostly Harmless Econometrics* (2009), for instrumental variables. Abhimanyu Das et al., "A decoder-only foundation model for time-series forecasting" (ICML 2024); Abdul Fatir Ansari et al., "Chronos" (2024) and "Chronos-2" (2025); Xinyu Hu et al., "DeeprETA" (2022).

**Primary course material (Appendix E).** [D01: Machine Learning Systems, Volume I: Introduction to Machine Learning Systems](source:D01).

*Added in December 2026.* What was read for this edition, and how far.

Read as abstracts, and compared with the sentences of this chapter: [DeepAR](https://arxiv.org/abs/1704.04110) (2017), [the multi-horizon quantile forecaster MQ-RNN](https://arxiv.org/abs/1711.11053) (2017), [Temporal fusion transformers](https://arxiv.org/abs/1912.09363) (2019), [Conformalized quantile regression](https://arxiv.org/abs/1905.03222) (2019), [Are transformers effective for time series forecasting?](https://arxiv.org/abs/2205.13504) (2022), [Chronos](https://arxiv.org/abs/2403.07815) (2024), [Chronos-2](https://arxiv.org/abs/2510.15821) (2025), [TimesFM](https://arxiv.org/abs/2310.10688) (2023), [Moirai 2.0](https://arxiv.org/abs/2511.11698) (2025), [fev-bench](https://arxiv.org/abs/2509.26468) (2025), [t0, a foundation model for forecasting with context](https://arxiv.org/abs/2609.24559) (2026), [A more realistic evaluation of cross-frequency transfer learning and foundation forecasting models](https://arxiv.org/abs/2509.19465) (Olivares et al., 2025), [Forecasting retail sales at every grain](https://arxiv.org/abs/2610.25170) (Iyer and Dabbeeru, 2026), [Global tree forecasters collapse at the hierarchical aggregate](https://arxiv.org/abs/2609.27912) (Islam and Mohammed, 2026) and [The complexity router](https://arxiv.org/abs/2605.24381) (Soni et al., 2026). On censored demand: [What is the value of censored data?](https://arxiv.org/abs/2602.16842) (Kumar and Mouchtaki, 2026), [In-context learning for data-driven censored inventory control](https://arxiv.org/abs/2605.14840) (Mukherjee et al., 2026) and [Nonparametric contextual pricing and inventory learning under censored demand](https://arxiv.org/abs/2608.30944) (Han et al., 2026). On decisions: [Smart “predict, then optimize”](https://arxiv.org/abs/1710.08005) (2017), [Decision-focused learning](https://arxiv.org/abs/2307.13565) (Mandi et al., 2023; read as a summary of its abstract page), [Deep inventory management](https://arxiv.org/abs/2210.03137) (Madeka et al., 2022), [DeepStock](https://arxiv.org/abs/2603.19621) (2026) and [ORPR](https://arxiv.org/abs/2512.19001) (Zhao et al., 2025). On arrival times and dispatch: [DeeprETA](https://arxiv.org/abs/2206.02127) (2022), [ETA prediction with graph neural networks in Google Maps](https://arxiv.org/abs/2108.11482) (2021), [the ETA system of DoorDash](https://arxiv.org/abs/2612.13759) (Zhang et al., 2026) and [A better match for drivers and riders](https://arxiv.org/abs/2310.13810) (Lyft, 2023). Many of them are preprints, and numbers about their own products come from the companies. A survey for further reading on dispatch is [Reinforcement learning for ridesharing](https://arxiv.org/abs/2105.01099) (2021).

Read in parts: the [report on the M5 competition](https://statmodeling.stat.columbia.edu/wp-content/uploads/2021/10/M5_accuracy_competition.pdf) in its preprint of October 2020. All numbers about M5 in this chapter come from it, and the printed article may differ. From [Forecasting with trees](https://cdn.amazon.science/17/31/0d99831d4add92e711a56abc75f8/forecasting-with-trees.pdf) (Januschowski et al., 2021) come the remarks on the Tweedie loss. The pages of [Uber on DeepETA](https://www.uber.com/en-US/blog/deepeta-how-uber-predicts-arrival-times/) and of [Google on TimesFM-3](https://research.google/blog/timesfm-3-a-zero-shot-foundation-model-for-multivariate-forecasting/) (August 2026), and the abstract of [Matching and pricing in ride hailing](https://econpapers.repec.org/RePEc:inm:ormnsc:v:71:y:2025:i:5:p:4377-4395) (Castillo, Knoepfle and Weyl, Management Science, 2025), were read through a tool that summarizes pages.

Read as an extract of its abstract: [Effective forecasting and judgmental adjustments](https://eprints.lancs.ac.uk/id/eprint/45487/) (Fildes, Goodwin, Lawrence and Nikolopoulos, 2009).

Not opened again, and named as standard references: Taylor and Letham, "Forecasting at scale" (2018, on Prophet), Croston (1972), Syntetos and Boylan (2005), Teunter, Syntetos and Babai (2011), Eppen (1979), Wickramasuriya et al. (2019), Rockafellar and Uryasev, "Optimization of conditional value-at-risk" (2000), and the books. The formulas that we take from them are derived in the text or checked by a program, except the optimality of MinT and the correction factor of Syntetos and Boylan.

The questions marked as reported come from PracHub: [food stocking](https://prachub.com/interview-questions/forecast-food-stocking-needs-under-waste-and-stockout-costs) and [perishable groceries](https://prachub.com/interview-questions/design-perishable-grocery-replenishment-ranges) (C3 AI), [arrival times](https://prachub.com/interview-questions/design-eta-prediction-for-uber-rides), [price and ETA](https://prachub.com/interview-questions/estimate-priceeta-trade-offs-causally), [the value of a shorter ETA](https://prachub.com/interview-questions/how-to-evaluate-lowering-eta) and [airport dispatch](https://prachub.com/interview-questions/design-airport-dispatch-with-eta-uncertainty) (Uber), [delivery times](https://prachub.com/interview-questions/build-eta-prediction-and-simulate-impact) (DoorDash), [dynamic pricing](https://prachub.com/interview-questions/design-dynamic-pricing-system-for-lyft-key-features-and-models) and [rising waiting times](https://prachub.com/interview-questions/investigate-causes-and-effects-of-dynamic-pricing-on-etas) (Lyft), and [regional surge pricing](https://prachub.com/interview-questions/design-a-regional-surge-pricing-strategy) (OpenAI). We saw them as summaries of the pages. The wording and the solutions are ours. Whether these questions were really asked at these companies was not verified.
