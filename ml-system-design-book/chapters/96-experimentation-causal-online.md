# Experimentation, causal inference, and online decisions

A retailer tests a new ranking policy. The experiment dashboard reports revenue went up, but most of the increase comes from customers who saw both versions on different devices. Before discussing statistical significance, check who was assigned to each version, who could be affected, and how the outcome was counted.

A useful experiment starts with a decision the team might make. We will define the outcome and the assignment unit, work out what the experiment can detect, and check cases where the usual assumptions fail.

## Potential outcomes and the assumptions behind an experiment

For each unit $i$ (a user, a session, a seller) and treatment $T\in\lbrace0,1\rbrace$, the potential outcomes $Y_i(1)$ and $Y_i(0)$ describe what would happen under each condition; only one is observed. The **average treatment effect** is $\tau=\mathbb E[Y(1)-Y(0)]$. Randomization makes treatment independent of the potential outcomes, so the difference in observed means between arms is an unbiased estimate of $\tau$. Three assumptions are easy to violate in production. **Stable assignment**: a unit stays in its arm for the duration, so its outcomes reflect the treatment it was assigned; assignment by a deterministic hash of the unit identifier and the experiment identifier provides this. **No interference** (part of SUTVA, the stable unit treatment value assumption): a unit's outcome depends only on its own treatment, which fails in social networks, marketplaces, auctions with shared budgets, and any system where units compete for or share resources. **Correct analysis unit**: the unit of analysis should match the unit of randomization, since randomizing by user and analysing by page view treats correlated views as independent and understates variance.

## The experimentation platform

A platform (Figure 96.1) has five parts. **Assignment** maps each unit to an arm deterministically, typically $\text{hash}(\text{unit id},\text{experiment salt})\bmod 1000$ into buckets allocated to arms, so assignment is stable, reproducible and requires no stored state. **Layering** lets many experiments run at once on the same traffic: experiments that could interact (two changes to the same ranker) are placed in the same layer and receive disjoint traffic, while experiments in different layers (a ranker change and a UI colour change) are assigned with independent hashes, so each user can be in one experiment per layer, and their effects are assumed approximately additive (Tang et al., 2010). **Exposure logging** records when a unit actually encountered the treated feature (triggering), which enables analysis restricted to affected units. **Metric pipelines** join exposure and assignment logs with outcome events and compute per-unit metrics daily, at scale. **Analysis** computes effects, confidence intervals and checks, and presents them with guardrails and decision guidance.

![Figure 96.1. An experimentation platform. Hash-based assignment in layers gives stable, independent randomization for concurrent experiments; exposure logs and outcome events are joined into per-unit metrics; the analysis service runs validity checks before reporting effects with confidence intervals.](../diagrams/sd-experimentation-platform.pdf)

## Metrics

Experiments measure a **primary metric** tied to the objective (purchases per user, retention, sessions per user), **guardrail metrics** that must not degrade (latency, errors, crashes, unsubscribes, revenue for non-revenue experiments, safety signals), and **diagnostic metrics** that explain the mechanism (clicks, impressions, candidate-source shares). The definition of each metric needs care with its **denominator**. A per-user metric (purchases per user over the experiment) has one value per randomized unit and standard variance estimates. A **ratio metric** such as click-through rate, total clicks divided by total impressions, has a numerator and denominator that both vary by user and are correlated; treating impressions as independent units understates the variance because impressions of one user are correlated. The **delta method** gives the correct variance: for $R=\bar X/\bar Y$ with per-user sums $X_i,Y_i$,

```math
\mathrm{Var}(R)\approx\frac{1}{n\bar Y^2}\left(\sigma_X^2-2R\thinspace\sigma_{XY}+R^2\sigma_Y^2\right),
```

which the laboratory checks against a bootstrap and compares with the naive per-impression variance. Ratio metrics can also move in misleading ways: CTR rises if the treatment reduces impressions of low-quality items, even if total clicks fall, so ratio metrics are always read together with their numerator and denominator.

**Heavy-tailed metrics** (revenue, watch time) have enormous variance driven by a few users; a handful of outliers can swing the result. Capping (winsorizing) at a high percentile, log transforms, or analysing medians and quantiles stabilize them, at the cost of measuring a slightly different quantity, which must be stated.

### See how an imbalanced split changes precision

An experiment measures one spend outcome per randomized user. Assume outcomes are independent across users, with standard deviation 10 dollars in each arm. The difference in means has variance $100/n_T+100/n_C$, where $n_T$ and $n_C$ are the numbers assigned to treatment and control. Each sample mean has variance $10^2/n$, and adding the two variances gives the variance of their difference because the arms are independent in this model.

With 1,000 users split evenly, the variance is $100/500+100/500=0.4$ square dollars. The standard error is $\sqrt{0.4}\approx0.63$ dollars. Now give the new policy only 10% of the traffic. With 100 treated and 900 controls, the variance is $100/100+100/900=10/9$, so the standard error is about 1.05 dollars. The standard error grows by a factor of $1.05/0.63\approx1.67$. To recover the precision of the even split at the same 10% allocation, multiply the total sample size by the square of that factor. Using the exact variances gives $(10/9)/0.4=25/9$, or roughly 2,778 users before rounding to a feasible assignment count.

A small exposure can be justified during a safety ramp. For the confirmatory estimate, plan the precision around the actual allocation and use the user as the unit even if that user makes several visits. If variance differs by arm or assignment happens by store or market, this calculation needs a different variance model.

```python
from fractions import Fraction

equal = Fraction(100, 500) + Fraction(100, 500)
skewed = Fraction(100, 100) + Fraction(100, 900)
assert equal == Fraction(2, 5)
assert skewed / equal == Fraction(25, 9)
```

## Power and the minimum detectable effect

The **minimum detectable effect** is a change the experiment is designed to detect with a specified probability. Suppose observations are independent, the two arms have $n$ observations each, and a single observation in either arm has variance approximately $\sigma^2$. The variance of each sample mean is $\sigma^2/n$. Independence between arms gives standard error $\mathrm{SE}=\sqrt{2\sigma^2/n}$ for their difference.

Let $\alpha$ be the two-sided false-positive rate allowed when the null is true. Under a normal approximation, reject for an estimated difference larger than $z_{1-\alpha/2}\mathrm{SE}$ in magnitude, where $z_q$ is the $q$-quantile of a standard normal. To detect a positive effect $\Delta$, center the sampling distribution at $\Delta$ instead of zero. It crosses the positive rejection boundary with probability approximately $1-\beta$ when $\Delta-z_{1-\alpha/2}\mathrm{SE}=z_{1-\beta}\mathrm{SE}$. This calculation neglects the small probability of crossing the opposite boundary. Solving for $n$ gives an approximate per-arm sample size:

```math
n\approx \frac{2(z_{1-\alpha/2}+z_{1-\beta})^2\sigma^2}{\Delta^2}.
```

For a baseline conversion probability of 5%, a 2% **relative** lift is $0.05\cdot0.02=0.001$, or 0.1 percentage points. Use $\sigma^2=0.05(0.95)=0.0475$. At $\alpha=0.05$ and 80% power, the normal quantiles are about 1.96 and 0.84, giving about 745,000 users per arm, or 1.49 million total. A per-session formula cannot be used directly if repeated sessions from one user share the same assignment and behavior. Estimate variance at the randomization unit and allow for exclusions or clustering when planning the experiment. Choose the size of effect that matters to the decision before calculating the sample size.

## Validity checks

Before reading effects, the platform checks the experiment. **Sample ratio mismatch** (SRM): the observed split of units between arms is compared with the design by a chi-square test (Chapter 77); a mismatch means assignment, logging or filtering is broken and invalidates the result. **A/A tests**, running experiments in which both arms are identical, verify that the pipeline produces the expected rate of false positives. **Pre-period balance** on key metrics confirms randomization. **Triggering consistency** checks that exposure is logged identically in both arms (if treatment logs exposure only when its new feature renders, while control logs always, the triggered populations differ). **Bot and employee traffic** is excluded consistently.

## Peeking and sequential testing

Checking results daily and stopping as soon as $p<0.05$ inflates the false-positive rate far above 5%, because each look is another chance for noise to cross the threshold; the laboratory shows the inflation. Remedies are to fix the duration in advance from the power analysis and look only at the end, or to use **sequential methods** that remain valid under continuous monitoring: group-sequential designs with alpha spending (pre-planned interim analyses with stricter thresholds), and **always-valid** inference (mixture sequential probability ratio tests and confidence sequences), which give intervals that hold at every time and allow stopping early for large effects or harms. Bayesian analyses report posterior probabilities and expected loss; they do not by themselves solve the peeking problem for frequentist error rates, but they support decision-making when properly specified.

## Sequential tests that remain valid under continuous monitoring

The two remedies for peeking can be derived and compared.

**Group-sequential designs.** Plan $K$ looks at information fractions $t_k=n_k/n_{\max}$ and reject at look $k$ if $|Z_k|>c_k$. Under the null the vector $(Z_1,\dots,Z_K)$ is multivariate normal with $\mathrm{Cov}(Z_j,Z_k)=\sqrt{t_j/t_k}$ for $j\le k$, because the statistics share the data of the earlier look; the boundaries are chosen so that $P(\exists k:|Z_k|>c_k)=\alpha$ under this distribution. O'Brien and Fleming's boundaries $c_k=c\sqrt{K/k}$ are very strict early and close to the fixed-horizon value at the end ($c=2.040$ for $K=5$ looks at two-sided 5%), so they lose almost no power; alpha-spending functions (Lan and DeMets) let the looks be unplanned in number and timing by spending a cumulative error $\alpha(t)$ as information accrues.

**The mixture sequential probability ratio test.** For paired differences $x_i\sim N(\theta,\sigma^2)$ and $H_0:\theta=0$, the likelihood ratio for a fixed alternative is not usable because $\theta$ is unknown; averaging it over a normal mixing distribution $\theta\sim N(0,\tau^2)$ gives, with $S_n=\sum_{i\le n}x_i$, the closed form

```math
\Lambda_n=\int\prod_{i\le n}\frac{\varphi_\sigma(x_i-\theta)}{\varphi_\sigma(x_i)}\thinspace\varphi_\tau(\theta)\thinspace d\theta=\sqrt{\frac{\sigma^2}{\sigma^2+n\tau^2}}\thinspace\exp\Big(\frac{\tau^2S_n^2}{2\sigma^2(\sigma^2+n\tau^2)}\Big).
```

Under the null, each fixed-$`\theta`$ likelihood ratio is a nonnegative martingale with mean one, and so is their mixture. **Ville's inequality**, the maximal inequality for nonnegative supermartingales, gives $P(\exists n:\Lambda_n\ge1/\alpha)\le\alpha$: the test that rejects the first time $\Lambda_n$ reaches $1/\alpha$ has type I error at most $\alpha$ however often it is checked and whenever it is stopped. Inverting it gives always-valid p-values, $p_n=\min(1,1/\max_{m\le n}\Lambda_m)$, and confidence sequences (Johari et al., 2015; Howard et al., 2021). The mixing scale $\tau$ tunes the test toward effects of a given size. The price of validity at every time is power at any particular time: at the sample size where a fixed-horizon test has 80% power, the mSPRT has less, and its advantage is that it stops early for large effects and never needs a planned horizon. Anytime-valid inference has been extended to regression-adjusted estimators (Lindon et al., 2022) and is part of the broader theory of e-values (Ramdas et al., 2022).

**Laboratory.** Thirty daily looks at 1,000 paired differences each; the effect is either zero or the fixed-horizon test's minimum detectable effect at 80% power.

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

Peeking daily at the fixed-horizon threshold has a type I error of 0.282. The fixed-horizon test and O'Brien–Fleming with five looks both hold 0.049, and O'Brien–Fleming keeps nearly all the power (0.790 against 0.801) while stopping on average at 0.80 of the maximum sample when the effect is real. The daily mSPRT is conservative (0.012) and has power 0.506 at the fixed horizon's MDE, also stopping at 0.80 of the maximum; at twice the MDE it stops at 0.36 of the maximum sample against 0.48 for O'Brien–Fleming. Group-sequential designs are the better tool when looks can be planned; always-valid tests are the right tool for continuously monitored guardrails and for experiments whose horizon is not fixed.

## Variance reduction

Reducing variance is equivalent to increasing sample size. **CUPED** (Deng et al., 2013) uses a pre-experiment covariate $X$ correlated with the outcome $Y$ (often the same metric in the weeks before the experiment) and analyses the adjusted outcome

```math
Y_{\text{adj}}=Y-\theta\big(X-\mathbb E[X]\big),\qquad\theta=\frac{\mathrm{Cov}(Y,X)}{\mathrm{Var}(X)},
```

whose mean is unchanged (because $X$ is unaffected by treatment and balanced by randomization) and whose variance is $\mathrm{Var}(Y)(1-\rho^2)$, where $\rho$ is the correlation between $X$ and $Y$. A pre-period correlation of 0.7 halves the variance and therefore the required sample size. The covariate must be measured **before** treatment, or it absorbs part of the effect. CUPED is a special case of **regression adjustment**, which can use several covariates. **Stratified randomization** (blocking by country or platform) and **post-stratification** reduce variance from known strong predictors. **Triggered analysis**, restricting to units that were exposed to the change, removes the noise of unaffected units and greatly increases sensitivity for changes that affect a small fraction of users, provided triggering is logged identically in both arms.

## Regression adjustment beyond CUPED

CUPED is the simplest member of a family. Write the adjusted estimator with any pre-treatment covariate $X$ as $\hat\tau=(\bar Y_1-\bar Y_0)-\theta(\bar X_1-\bar X_0)$. Because $X$ is measured before treatment and assignment is random, $\mathbb E[\bar X_1-\bar X_0]=0$ and the estimator is unbiased for any fixed $\theta$; its variance, $\mathrm{Var}(\bar Y_1-\bar Y_0)-2\theta\mathrm{Cov}+\theta^2\mathrm{Var}(\bar X_1-\bar X_0)$, is minimized at $\theta=\mathrm{Cov}(Y,X)/\mathrm{Var}(X)$, giving the factor $1-\rho^2$. Estimating $\theta$ from the same data adds a bias of order $1/n$, negligible at experiment scale. Three extensions follow from this structure. **Any function of pre-treatment data is a valid covariate**, including a machine-learned prediction $\hat g(X)$ of the outcome, so the variance factor becomes $1-\mathrm{corr}(Y,\hat g(X))^2$, which can be much smaller than for any single linear covariate (CUPAC, control using predictions as covariates). The prediction must be fitted on data independent of the experiment's outcomes (historical periods, or cross-fitting across folds), or it can absorb part of the treatment effect. **Several covariates** enter by ordinary least squares on the pooled data. **Treatment-specific slopes**: when the effect varies with $X$, a common $\theta$ is no longer optimal; Lin (2013) showed that regressing $Y$ on treatment, the centred covariates and their interaction is never less precise asymptotically than the unadjusted difference, with heteroskedasticity-robust standard errors, which settles Freedman's critique of regression adjustment in experiments.

**Laboratory.** Outcomes depend nonlinearly on pre-period activity $X$ (lognormal) and on a categorical feature; the prediction is a binned mean fitted on 200,000 historical users, and each of 400 experiments has 20,000 users with a true effect of 0.05.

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

All four estimators are unbiased (means 0.0489–0.0493 against 0.05, within simulation error). CUPED on the raw covariate leaves 0.657 of the variance and the prediction-based adjustment 0.490, close to the theoretical factors $1-\rho^2$ of 0.624 and 0.457; the interacted regression on the prediction matches CUPAC here because the effect is homogeneous. A variance factor of 0.49 halves the sample needed for a given MDE, which is why platforms invest in pre-period prediction models.

## Long-term effects and surrogates

Many effects take time: users react to novelty (**novelty effects**, an initial boost that fades) or must learn a new feature (**learning effects**, an initial dip that recovers); the system's feedback loops change the data and the models over weeks; and the outcomes that matter (retention, lifetime value) take months to observe. Experiments should run at least one or two full weekly cycles and long enough for novelty to fade, with effects plotted by day of exposure. **Long-term holdouts** keep a small fraction of users on the old system for months to measure cumulative effects of many launches. **Surrogate metrics** are short-term metrics validated as predictors of long-term outcomes; a **surrogate index** combines several short-term metrics into a prediction of the long-term outcome, estimated on historical experiments (Athey et al., 2019), and is valid when the surrogates capture the treatment's effect on the long-term outcome (the surrogacy assumption). Notification volume, ad load and engagement-optimization changes are classic cases where short-term gains reverse in the long term.

## Interference and the designs that address it

When units interact, user-level randomization can estimate a different quantity from the full-launch effect of interest. In a **social network**, a treatment that changes what treated users post changes control users' feeds. In a **marketplace**, treatment and control share supply: a treatment that helps buyers in treatment book more hotel rooms leaves fewer rooms for control, so the measured difference overstates the effect at full launch (and can even have the wrong sign). In **ads**, arms share advertisers' budgets (Chapter 80). In **ride-hailing**, arms share drivers.

Designs reduce interference by randomizing at a level where units interact little. **Cluster randomization** assigns groups (graph communities, cities, stores) to arms; variance must then be computed at the cluster level, inflated by the **design effect** $1+(m-1)\rho_{\text{ICC}}$ for clusters of size $m$ and intracluster correlation $\rho_{\text{ICC}}$, so cluster experiments need many clusters. **Switchback** experiments alternate an entire market between treatment and control over time windows (for example, two-hour blocks per city), which suits marketplaces where everyone interacts; the windows must be long enough for the system to reach the treated equilibrium and short enough to give many units, and **carryover** (effects lingering into the next window) is handled by discarding burn-in periods or modelling it. **Geographic experiments** assign regions and analyse them with difference-in-differences or synthetic controls. **Budget-split** designs give each arm its own share of shared resources. **Two-sided randomization** (randomizing both buyers and sellers) and **saturation designs** (varying the share of treated units per cluster) estimate spillovers directly.

## Interference in a market, modelled

The direction of interference bias depends on which side of the market is scarce, and a simple model makes this exact enough to reason with (Johari et al., 2022). Customers arrive at rate $\lambda$; each sees the listings available at that moment and books listing $\ell$ with probability $v_\ell/(\varepsilon+\sum_{\text{available}}v)$ or leaves with the remaining probability; a booked listing is unavailable for a random time with rate $\mu$. A treatment (a better ranking, photos, a price display) multiplies the attractiveness of a listing by $1+\delta$. The global treatment effect is the change in the booking probability per customer when every listing is treated.

**Customer-side randomization** shows treated customers the treated market and control customers the untreated one. When supply is plentiful (demand-constrained), customers barely compete for listings and each customer's outcome depends only on their own treatment, so the estimate is close to the global effect. When supply is scarce, treated customers book listings that control customers would have booked; control customers are harmed by the experiment itself, and the difference overstates the global effect.

**Listing-side randomization** treats half the listings for every customer. When supply is plentiful, the binding constraint is the customer's single choice, so treated listings take bookings from control listings within the same choice set: the difference in booking rates between treated and control listings reflects substitution as much as creation, and overstates the global effect. When supply is scarce, every available listing is booked quickly whatever its treatment, the substitution is small, and the listing-side estimate is close to the truth.

Hence neither design is right everywhere: customer-side randomization is accurate when demand is the constraint, listing-side when supply is. **Two-sided randomization** treats a booking only if both the customer and the listing are treated, and comparisons across the four cells estimate and partially cancel both biases; **cluster** and **switchback** designs remove interference within a market at a large cost in variance (the design effect earlier in this chapter). The market's balance also changes by hour and city, so the bias of one design is not a constant.

**Laboratory.** One hundred listings, attractiveness 0.3 against an outside option of 30, a treatment lift of 50%, 80,000 customers per run, and arrival rates that make supply plentiful (5 per unit time) or scarce (200).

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

With plentiful supply the global effect is +0.1001 in booking probability; customer-side randomization estimates +0.0979 and listing-side +0.2082, about double. With scarce supply the global effect is +0.0400; customer-side randomization estimates +0.0858, about double, and listing-side +0.0466. Each design is nearly unbiased in one regime and roughly doubles the effect in the other.

## Quasi-experiments

When randomization is impossible (a policy change applied everywhere, a pricing change that cannot be personalized, a past event), quasi-experimental methods estimate effects under stronger assumptions (Chapter 4). **Difference-in-differences** compares the change over time in a treated group with the change in an untreated group, $\hat\tau=(\bar Y_{T,\text{after}}-\bar Y_{T,\text{before}})-(\bar Y_{C,\text{after}}-\bar Y_{C,\text{before}})$, valid under **parallel trends** (without treatment, both groups would have changed equally), whose implications can be investigated in pre-periods; compatible pre-trends do not prove its unobserved post-period counterfactual. **Synthetic control** builds a weighted combination of untreated units that matches the treated unit's pre-period trajectory. **Regression discontinuity** exploits thresholds (a credit score cut-off, a ranking position) where units just above and below are comparable. **Instrumental variables** use a variable that affects treatment but not the outcome directly (Chapter 84 used cost shocks for prices). **Propensity-score** methods weight or match observational data to balance observed confounders and cannot address unobserved ones. These methods support decisions when experiments are infeasible and should be validated against experiments where possible.

## Heterogeneous effects and uplift

An average effect can hide opposite effects in different groups: a change that helps new users and hurts experienced ones. **Heterogeneous treatment effect** analysis estimates effects by segment (pre-specified to avoid fishing) or with models of the **conditional average treatment effect** $\tau(x)=\mathbb E[Y(1)-Y(0)\mid X=x]$ (causal forests, meta-learners such as the T-learner and X-learner, doubly robust learners). **Uplift modelling** uses these estimates to target treatment to units whose outcome it improves, as with incremental bidding in ads (Chapter 80) or targeting retention offers. Predicting the outcome is not the same as predicting uplift: the customers most likely to buy are often those whom a discount affects least.

## Off-policy evaluation and the experimentation cascade

For decision policies such as recommenders and bandits, logged data with propensities supports **off-policy evaluation**: estimating how a new policy $\pi$ would perform from data collected under the logging policy $\mu$ (Chapter 31). The inverse-propensity estimator reweights logged rewards by $\pi(a\mid x)/\mu(a\mid x)$; the self-normalized version divides by the sum of weights to reduce variance; **doubly robust** estimators combine a reward model with propensity weighting. Their population score identity is correct when either nuisance component is correct, with support and integrability and with the fitted functions treated as fixed. Exact propensities do not make arbitrary same-row reward-model reuse finite-sample unbiased. Fit nuisances independently or cross-fit, and distinguish the population identity, finite-sample unbiasedness under exact independent components, and asymptotic consistency/inference with estimated components (Chapter 4). All require **positivity** (the logging policy must have explored the actions the new policy takes), which deterministic logging policies violate, hence the importance of logged exploration. Variance grows with the divergence between $\pi$ and $\mu$, so assess support, function-specific weight variability and uncertainty. Nearness to the logging policy can help but does not itself establish reliability; a large divergence can still be harmless for some reward functions.

In practice, candidates pass through a **cascade** of increasingly expensive and realistic evaluations: offline metrics on logged data, off-policy estimates, interleaving for ranking changes (Chapter 79), small online experiments, full A/B tests, and long-term holdouts. Each stage filters candidates and calibrates expectations for the next; the correlation between stages is itself tracked, since it determines how much offline gains should be trusted.

## Experimenting with machine-learning models

Model experiments have specific pitfalls. **Latency confounds benefit**: a heavier model that is slower may lose engagement through latency while gaining through quality, so latency should be matched (or measured as a separate component) to attribute effects. **Treatment bundles** (a new model plus new features plus a new UI) cannot attribute effects to components without factorial designs. **Feedback loops** make short experiments incomplete: a recommender's effect on training data and future models appears only after retraining, so some effects are measured only in long holdouts. **Shared models** contaminate arms: if both arms' data train the same next model, the arms are not independent over time.

## Governance

A platform with thousands of experiments needs governance: pre-registration of hypotheses, primary metrics and durations; review of experiments that affect sensitive areas (pricing, health, minors, safety) for ethical and legal concerns; standard metric definitions shared across teams; documentation of results and decisions, including negative results; and automated guardrails that stop experiments harming users. Most changes fail to improve their primary metric, so a culture that treats negative results as information, rather than as failures to be reanalysed until significant, is part of the system's validity.

## The portfolio of experiments: winner's curse and shrinkage

A platform that runs thousands of experiments and launches the significant ones systematically overstates what it has achieved. Each launched effect was selected for a large estimate, and the estimate of a selected effect is biased upward: under a normal model the expected estimate given selection exceeds the true effect by an amount that grows as the true effect shrinks relative to its standard error. Summed over a year's launches, the claimed impact can be several times the realized one, and the share of launches with no real effect can be large when most ideas do nothing, as Kohavi et al. report is common.

**Empirical Bayes** corrects this using the portfolio itself. Model the true effects $\tau_j$ of past experiments as draws from a prior $G$, and each estimate as $\hat\tau_j=\tau_j+\varepsilon_j$ with known standard error $s_j$. The marginal distribution of the estimates is the prior convolved with the noise, so $G$ can be estimated by maximizing the marginal likelihood over all experiments; the posterior mean $\mathbb E[\tau_j\mid\hat\tau_j]$ then shrinks each estimate toward the bulk of the prior, strongly for noisy and surprising estimates, weakly for precise ones. A prior with a point mass at zero and a continuous part gives the posterior probability that an effect is null, which is a better input to a launch decision than a p-value. The prior family matters: effects in many platforms are heavy-tailed (Azevedo et al., 2020, find a few large wins among many small effects), so a normal prior shrinks the largest wins too much; scale mixtures or nonparametric priors fit better. The same machinery reports the expected impact of a set of launches, and the decision rule "launch if the posterior expected effect exceeds the cost of launching" uses the prior's knowledge of how rare large effects are.

**Laboratory.** Five thousand experiments with standard error 1 (z units); 60% of ideas have no effect and the rest have heavy-tailed effects (a Student-$`t`$ with 3 degrees of freedom scaled by 0.8). The prior fitted is deliberately simpler than the truth: a point mass at zero plus a normal.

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

The 290 launches by $z>1.96$ have estimated effects summing to 811 and true effects summing to 405: the claimed impact is twice the realized one, and 29.3% of launches have no positive effect. The misspecified empirical-Bayes prior (a point mass of 0.92 and a wide normal, instead of 0.60 and a heavy tail) still brings the estimated impact of the same launches to 381, within 6% of the truth. As a decision rule it did not help here: launching when the posterior mean exceeds the launch cost of 0.3 gives a net value of 300 against 318 for the significance rule, and a stricter cut of 0.6 lowers the share of null launches to 17.8% at the cost of net value. The robust gain from shrinkage is honest accounting of impact; better decisions require a prior that fits the tails.

## Research state, 2023–2026

Anytime-valid inference became practical for platforms: Lindon et al. (2022) extended it to regression-adjusted estimators used in production, and Ramdas et al. (2022) survey the game-theoretic foundation (e-values, test martingales) behind it. Johari et al. (2022) analysed the bias of customer-side and listing-side randomization in two-sided platforms and proposed two-sided designs; Bojinov, Simchi-Levi and Zhao (2023) derived optimal switchback designs under carryover of known length; and graph-cluster randomization (Ugander et al., 2013) remains the reference for network experiments. These are read at the level of their abstracts. Machine-learned covariates for variance reduction and empirical-Bayes treatment of experiment portfolios are standard industrial practice described in Kohavi, Tang and Xu (2020). Open problems include experiments on generative products whose outcomes are delayed and text-valued, interference through shared models retrained on all arms' data, and surrogate indices whose validity drifts as the product changes.

## Worked design: an experimentation platform

*Requirements.* Thousands of concurrent experiments across products; stable assignment; daily results with validity checks; support for user, session, cluster and switchback designs; guardrails that stop harmful experiments automatically.

*Design.* An assignment service (a library embedded in services, with configuration distributed through a consistent store) computing salted hashes per layer, with traffic allocation and holdouts; exposure logging through a standard client and server API with event identifiers; a metric pipeline that joins assignment, exposure and outcome events daily in a warehouse, producing per-unit metric tables with pre-period covariates; an analysis service computing effects with delta-method or bootstrap variances, CUPED adjustment, SRM and balance checks, sequential monitoring for guardrails with always-valid intervals, multiple-comparison control for secondary metrics, and heterogeneous effects for pre-specified segments; cluster and switchback analyses with appropriate variance; a results interface that shows checks before effects; automatic shutdown when guardrails breach their sequential bounds.

## Worked design: testing a marketplace ranking change

*Situation.* A new hotel-ranking model is expected to increase bookings, but treatment users booking more may take inventory from control users.

*Design.* User-level randomization overstates the effect, so choose between a geographic cluster design (cities assigned to arms, many cities for power, analysis at the city level with pre-period covariates) and a switchback (each city alternates between models in two-hour windows, with the first half hour of each window discarded for carryover), possibly running both: the switchback for fast reading, the cluster design to validate the equilibrium effect. Primary metric: bookings per available room-night (supply-normalized); guardrails: cancellations, price paid, host satisfaction, latency. Compare with a small user-level experiment to estimate the size of the interference bias for future decisions.

## A worked switchback: assignment units, carryover and uncertainty

Consider one market with shared drivers, where treating buyers individually changes the supply available to controls. Randomize the whole market's policy in time. A concrete design uses sixteen 20-minute blocks, grouped into eight adjacent pairs. Independently randomize each pair to AB or BA, with one treatment and one control block. Record those eight random assignments. Keeping one block of each arm per pair helps balance slow time trends; it does not guarantee that two adjacent periods have identical demand.

Assume operational evidence supports a five-minute upper bound on policy carryover. Discard the first five minutes of **every** block under a rule chosen before looking at results, and measure completed rides per 100 eligible requests during the remaining fifteen. The estimand is the average effect for these settled measurement windows under this experiment's market conditions. It is not automatically the lifetime or full-launch equilibrium effect. Eligibility, delayed completions, market boundaries and budgets must be defined at the same policy boundary. If supply moves between nominally separate markets, market assignment has not eliminated all interference.

A possible AB/BA schedule is AB, BA, AB, AB, BA, BA, AB, BA. Suppose the observed treatment-minus-control contrasts for the eight pairs are $(2,3,1,2,4,2,3,1)$ percentage points. Their mean is 2.25. Each pair is one independently randomized unit; millions of requests within those blocks do not create millions of independent assignments. Conditional on fixed block potential outcomes and no residual inter-block interference, the pair contrast is unbiased for the mean of the two block-level effects. Averaging pairs estimates the corresponding finite collection's average effect.

The sample standard deviation of pair contrasts divided by $\sqrt8$ is about .366 percentage points. With independent pair assignments its usual variance estimate is conservative in expectation when pair-average effects vary, because between-pair effect heterogeneity adds variation. An approximate normal or t interval still needs an adequate approximation; eight pairs should not be sold as a large-sample guarantee. Dependence of baseline demand over time is not itself fatal to randomization inference when potential outcomes are treated as fixed and assignments are independent. Carryover that changes one block's outcome under another block's assignment is a different violation.

An exact Fisher test of the **sharp null of no effect in any block** enumerates all $2^8$ assignments. Under that null, swapping AB with BA changes each signed pair contrast's sign while leaving its observed magnitudes fixed. The probability of an absolute mean at least 2.25 is $2/256=.0078125$: all signs positive or all negative. This tests a sharp no-effect null, not every null asserting that the average effect is zero. Inverting tests for a proposed constant additive effect requires subtracting that effect from the treated observations and making that stronger effect model explicit.

If carryover lasts twelve minutes, throwing away five does not restore the assumed potential-outcome structure. One can lengthen washout, redesign assignments with longer separated runs, or define and estimate a sequence-dependent effect such as $Y_t(a_t,a_{t-1})$. Adding a generic autocorrelation-robust standard error repairs neither contamination nor an incorrectly defined estimand. Likewise, a switchback that resets budgets each block estimates a different policy environment from a launch with a single weekly budget. The schedule, state reset and target question belong in the design answer before its p-value.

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

**Exercise 96.S1.** A dashboard computes a request-level standard error with ten million rows, although policy was randomized in eight pairs. What is the primary error? **Solution.** It treats correlated outcomes sharing an assignment as independent treatment draws. Analyze at the randomized unit or with an equivalent design-respecting method. More requests can improve measurement within a block but cannot create more independent assignments or remove carryover.

**Exercise 96.S2.** The sharp-null p-value is small. Does that prove the effect after a permanent launch is 2.25 points? **Solution.** No. The estimate concerns the selected settled windows and market state, while the test addresses a sharp null under its design assumptions. Long-run adaptation, feedback, budget depletion and cross-market spillovers require their own estimand and evidence.


### Practice with inventory that remains after a switch

A marketplace alternates its ranking policy in time blocks. In a treated block, the top-ranked sellers sell their limited inventory during the first ten minutes. When control starts, the sellers are still out of stock. Dropping the first five minutes of the control block leaves much of the shift in inventory in place, so the next estimate mixes the current policy with the previous one. Measure replenishment times and track the available inventory at each boundary. Longer blocks or independent markets can help when they create enough comparable periods with settled inventory. If the target question is what happens under repeated switching itself, keep the policy history in the analysis and state which sequences and outcomes are being compared. The individual requests share the same assignment and inventory state, so their count alone does not set the precision of the experiment.

## Implementation laboratory

The laboratory computes sample sizes, demonstrates CUPED, checks the delta method for ratio metrics, and shows the false-positive inflation from peeking.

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

The sample-size calculation gives about 750,000 users per arm to detect a 0.1-point change in a 5% conversion rate, and the simulation confirms 80% power. CUPED leaves the effect estimate unbiased and narrows its interval, with the variance ratio matching $1-\rho^2$. For the ratio metric, the naive per-impression standard error (0.00037) is about 30% too small because impressions of the same user are correlated; the delta method (0.00052) agrees with the user-level bootstrap, and the gap grows with heterogeneity between users. Daily peeking at an A/A test over 20 days produces a false-positive rate of about 27%, more than five times the nominal 5%.

## Interview questions with model answers

**"How do you choose the randomization unit?"** The unit at which treatment is experienced and interference is limited: usually the user; clusters, regions or time windows when users interact through networks, shared supply or budgets. Analyse at the same unit.

**"Your CTR went up but clicks per user fell. What happened?"** The denominator changed: the treatment reduced impressions (perhaps by showing fewer low-quality items), raising the ratio while reducing total clicks. Read ratio metrics with their components and decide by the per-user objective.

**"How do you get results faster without more traffic?"** Variance reduction (CUPED or regression adjustment with pre-period covariates, stratification), triggered analysis restricted to exposed users, better-chosen metrics with lower variance, and sequential designs that allow early stopping for large effects.

**"What is sample ratio mismatch and why does it matter?"** An observed arm split that differs significantly from the design; it signals broken assignment or logging, and the populations compared are no longer comparable, so the result is invalid.

**"How do you test a change in a two-sided marketplace?"** Cluster (geographic) randomization or switchbacks, with supply-normalized metrics, burn-in for carryover, and comparison with a user-level test to gauge interference.

**"When would you use difference-in-differences?"** When a change was applied to some groups and not others without randomization, assuming parallel pre-trends, verified on pre-period data.

## Hard interview questions with worked answers

**Q1 (novelty). "A new feed ranker shows +3% engagement in week one, +1% in week two and −0.5% in week four. What do you conclude?"** The early gain is likely novelty (users explore changed content) or a short-term trade-off against long-term satisfaction; the trend matters more than the average. Analyse effects by days since first exposure, check guardrails and satisfaction signals, check whether the ranker changes the training data of future models (feedback effects), and decide on the long-run effect, extending the experiment or using a long-term holdout. Do not launch on the week-one number.

**Q2 (interference). "A user-level A/B test of a ride-hailing pricing change shows riders in treatment get shorter waits. Is that the effect of the policy?"** Partly an artifact: treatment and control share drivers, so if the treatment reduces demand among treated riders (higher prices), drivers become available to control riders too, or the treatment may pull drivers toward its own riders. User-level differences do not estimate the effect of applying the policy to everyone. Use switchbacks by city and time window (or city-level randomization) and measure market-level outcomes (wait times, completed trips, driver earnings).

**Q3 (power). "The team wants to detect a 0.5% relative change in revenue per user, which has a coefficient of variation of 5. How many users are needed, and what can you do?"** With relative MDE $m=0.005$ and coefficient of variation $c=5$, $n\approx16c^2/m^2=16\times25/2.5\times10^{-5}=1.6\times10^7$ users per arm, likely infeasible. Options: cap outliers (reducing $c$), CUPED with pre-period revenue (correlation often 0.5–0.8), trigger on exposed users, use a more sensitive surrogate metric validated against revenue, or accept a larger MDE.

**Q4 (OPE). "Can off-policy evaluation replace the A/B test for a new recommender?"** Only for policies close to the logging policy, with logged propensities and adequate exploration; a new model that recommends items the old one never showed violates positivity, and variance explodes. Use OPE to screen candidates and calibrate expectations, then confirm online.

**Q5 (monitoring). "Product wants to look at the dashboard every day and stop as soon as it is significant. Give them a valid procedure."** Either plan the looks and use a group-sequential design with O'Brien–Fleming or alpha-spending boundaries, which keeps nearly the fixed-horizon power (0.79 against 0.80 in the laboratory, with 20% less data on average when the effect is real), or use an always-valid test such as the normal-mixture SPRT, whose likelihood ratio is a nonnegative martingale under the null so that Ville's inequality bounds the error at any stopping time; it costs power at a fixed horizon but stops early for large effects. Naive daily peeking had a 28% false-positive rate.

**Q6 (marketplace). "Should we randomize buyers or listings for a ranking change?"** It depends on which side is scarce. When supply is plentiful, buyers barely compete, so buyer-side randomization is nearly unbiased, while listing-side randomization measures substitution between treated and control listings and overstates the effect; when supply is scarce, buyer-side randomization overstates because treated buyers take inventory from control buyers, while listing-side is nearly unbiased. In the laboratory each design doubled the effect in its bad regime. Use two-sided randomization, clusters or switchbacks when the regime is mixed, and measure market tightness to know which bias to expect.

**Q7 (portfolio). "Our launched experiments claimed 8% total revenue lift last year, but revenue grew 3%. Why?"** Selection: launched effects were chosen for large estimates, so each is biased upward, and many launches had no real effect; summed, claimed impact can be twice the realized one. Fit an empirical-Bayes prior to all experiments' estimates and report shrunken effects, keep long-term holdouts to measure cumulative impact directly, and account for interactions and novelty decay.

## Exercises

**Exercise 96.1.** A metric has standard deviation 4 per user. How many users per arm are needed to detect a change of 0.05 at 5% significance and 80% power?

*Solution.* $n\approx16\times16/0.0025=102{,}400$ per arm.

**Exercise 96.2.** A pre-period covariate has correlation 0.6 with the outcome. By what factor does CUPED reduce the required sample size?

*Solution.* Variance is multiplied by $1-0.36=0.64$, so the sample size falls by 36%.

**Exercise 96.3.** A cluster experiment uses 200 clusters of 500 users with intracluster correlation 0.02. What is the design effect and the effective sample size?

*Solution.* $1+499\times0.02=10.98$; effective sample size $100{,}000/10.98\approx9{,}100$ users.

**Exercise 96.4.** Treated cities' bookings rose from 100 to 120 per day after a change, untreated cities' from 80 to 90. What is the difference-in-differences estimate, and what must hold?

*Solution.* $(120-100)-(90-80)=10$ bookings per day; parallel trends: without the change, treated cities would have risen by 10 like the untreated ones.

**Exercise 96.5.** With $\sigma=1$ and $\tau=0.02$, what value of $S_n$ makes the mixture likelihood ratio reach 20 at $n=10{,}000$?

*Solution.* $\Lambda=\sqrt{1/(1+4)}\exp\big(0.0004S^2/(2\times5)\big)$; setting $\Lambda=20$ gives $0.00004S^2=\ln(20\sqrt5)\approx3.80$, so $|S|\approx308$, a z-score of 3.08 at this sample size.

**Exercise 96.6.** A pre-period prediction has correlation 0.7 with the outcome. How many users does CUPAC save for a fixed MDE?

*Solution.* The variance factor is $1-0.49=0.51$, so about 49% fewer users.

**Exercise 96.7.** Estimates have standard error 1 and true effects are drawn from $N(0,0.5^2)$. What is the posterior mean of an effect estimated at 2.5?

*Solution.* $0.25/(1+0.25)\times2.5=0.5$: an estimate of 2.5 corresponds on average to a true effect of 0.5.

## Supplementary cases from the first-edition handbook

The first-edition handbook's chapter "Experimentation, Causal Inference, Bandits, and Online Decisions" contained 38 further points, follow-up questions and failure cases whose key terms do not occur together elsewhere in this book. They are kept here in the handbook's wording, converted from its source by `tools/build_handbook_supplements.py`, as compact notes and drills; some restate ideas developed above in other words. Figures are illustrative assumptions, as everywhere in Parts XII to XVI.

**Metric Denominator Matters.** Consider: $\mathrm{CTR} = \frac{\mathrm{clicks}}{\mathrm{impressions}}$. Versus: clicks/user. If treatment increases impressions per user, CTR can fall while total clicks rise. Always understand what denominator means operationally. Metric definitions should be versioned.

**Effect Size Versus Relative Uplift.** Suppose conversion baseline: 10%. New: 10.5%. Absolute lift: 0.5 percentage points. Relative lift: 5%. Always specify which. “5% improvement” is ambiguous.

**Pre-Experiment Power Analysis.** You should know approximately: traffic/day, baseline variance, MDE, experiment duration. If estimated duration is 90 days but business needs answer in 1 week, redesign metric or test. Experiment feasibility is part of system design.

**Why SRM Is Dangerous.** Suppose treatment page crashes for some users. Those users never emit outcome event. Observed treatment population becomes selected. Then $T\not\perp Y$. Randomization advantage is broken. Sample-ratio checks should be automatic.

**Concurrent Controls Are Crucial.** Never compare: last month control with: this month treatment if randomization is possible. Time introduces confounders: seasonality, marketing, macro conditions, traffic composition. Concurrent A/B controls eliminate most of these.

**Pre-Post Comparison Is Weak.** Metric before launch: 100. After: 105. Cannot infer treatment effect. Maybe underlying market would have risen to 110. Without counterfactual, causal effect unknown. This is why “before vs after” is not equivalent to experimentation.

**CUPED Example.** If $\rho=0.8$, residual variance factor: 1-0.64=0.36. You may need roughly 36% as much sample for same power under simplified conditions. That is a major gain. This is why variance reduction is valuable at Amazon-scale experimentation.

**Uplift Modeling.** Estimate $\tau(x) = E[Y(1)-Y(0)|X=x]$. Then target treatment if $\tau(x)>\mathrm{cost}$. Useful for promotions, interventions, notifications. Unlike ordinary prediction: $P(Y|X)$, uplift predicts incremental effect. A high-propensity buyer may need no coupon.

**IPW Instability.** If $e(x)\approx0$ for treated unit, weight becomes huge. Variance explodes. Need positivity: 0<e(x)<1. Practical clipping/stabilization often used. Overlap is essential for causal identification.

**Why “Doubly Robust” Is Not Magical.** If both models are badly wrong, estimator can still fail. Unobserved confounding remains. The name does not mean robust to every causal violation. It means robustness to misspecification of one of two nuisance models.

**Deterministic Logging Is Bad for OPE.** If old policy always chooses one action: $\pi_0(a|x)\in\lbrace 0,1\rbrace$, you get no information about unchosen actions. Cannot evaluate radically different policy. This motivates randomized exploration.

**Long-Term Effects Break Bandit Assumption.** Recommendation today changes future user preferences. Then reward is not only immediate: $r_t$. State evolves: $s_{t+1}\sim P(s'|s_t,a_t)$. This becomes RL/MDP. Bandit is appropriate only when delayed state effects can be ignored or approximated.

**Short-Term Reward Can Hurt Retention.** Bandit maximizing CTR may learn sensational content. Immediate reward rises. Long-term user value drops. Reward definition is more important than algorithm. Consider delayed composite reward or constrained metrics.

**Counterfactual Evaluation Cannot Replace Online Test Completely.** OPE relies on: correct propensities, support overlap, model assumptions. Online randomized experiment remains strongest validation. Use OPE for screening candidates before expensive A/B test. This is an excellent production workflow.

**Heavy Tails Can Dominate That Calculation.** Revenue standard deviation could be $\mathrm{EUR}100$ even if mean only $\mathrm{EUR}5$. Then required sample explodes. CUPED and longer windows become important. Never power experiments using only metric mean. Variance matters.

**Triggered Analysis Benefit.** If only 10% users see feature, analyzing all users dilutes effect. Triggered analysis can increase power. But intention-to-treat at population level remains relevant for business impact. Often report both.

**Bots Can Distort Metrics.** A crawler may generate thousands of impressions with no clicks. If unevenly assigned or treatment affects bot detection, metrics shift. Experiment pipeline should define eligible population.

**Experiment Metric Pipelines Need Reproducibility.** Metric definition: $`\mathrm{Metric}_v`$. Changing SQL halfway through experiment invalidates comparisons unless backfilled consistently. Version queries. Backfill all arms with same definition. Do not compare metrics computed under different logic.

**CUPED Leakage.** Historical covariate should come strictly before treatment start. If it overlaps experiment period, treatment can affect covariate. Then adjustment biases effect. Point-in-time correctness again.

**Crossover Experiments.** Same unit receives both treatments at different times. Useful when effects reversible and washout short. Each unit acts as own control. But carryover and ordering effects can bias. Common in medical/systems contexts; less appropriate when treatment changes long-term behavior.

**Novelty and Cannibalization.** New feature may shift behavior from another product surface. Local metric improves. Total ecosystem unchanged or worse. Example recommendation widget steals clicks from organic search. Measure total user value, not only local surface metric. Experiment scope should match business objective.

**Cannibalization Example.** New homepage recommender revenue: $+\mathrm{EUR}1/\mathrm{user}$. Search-page revenue: $-\mathrm{EUR}0.8/\mathrm{user}$. Net: $+\mathrm{EUR}0.2$. If only homepage metric monitored, effect exaggerated. Cross-surface guardrails matter.

**Causal Metrics in LLM Systems.** For LLM assistant: primary might be: task completion, retention, CSAT. Guardrails: latency, cost, safety incidents, escalation. Offline judge score is not a causal product metric. A/B tests are still required for major product changes.

**LLM Session-Level Randomization.** Randomize conversation/session. Do not switch model mid-conversation. Context generated by earlier model affects later turns. Session is natural treatment unit. If model experience influences future sessions, user-level assignment may be even better.

**Thompson Sampling Example.** Two recommendation policies A/B. Posterior conversion: $p_A\sim \mathrm{Beta}(\alpha_A,\beta_A)$, $p_B\sim \mathrm{Beta}(\alpha_B,\beta_B)$.
Sample: $\tilde p_A,\tilde p_B$. Serve whichever sampled value larger. Better arm receives more traffic as evidence accumulates. Yet weaker arm still receives exploration proportional to uncertainty.

**Offline Policy Evaluation Before Bandit Launch.** Use historical randomized traffic. Estimate candidate policy value. Reject obviously bad policies. Then small online exploration. This protects users and reduces experimentation cost.

**Deterministic Model With Randomized Wrapper.** Even if ranker deterministic, experiment layer can introduce known randomization. Example: top candidate chosen 95%, second 5%. Log randomization probability. This creates causal support. Small intentional randomness can enable much stronger future learning.

**Early Stopping for Futility.** If probability of reaching meaningful lift is very low, stop. This saves traffic and engineering time. Sequential designs can include efficacy and futility boundaries.

**Holdout Traffic Is Scarce Resource.** If each experiment wants 50% traffic, cannot run many simultaneously without interactions. Mutually exclusive layers and factorial designs increase throughput. Experiment platform itself requires architecture.

**Exposure Bias During Ramp.** Early canary cohort may be atypical. Do not combine biased canary with randomized main experiment without accounting for assignment. Main causal analysis should use properly randomized eligible population.

**One-Sided Versus Two-Sided Tests.** If treatment can only be launched if better, one-sided test may be justified. But if harmful effects matter, two-sided often safer. Choose before results. Do not switch to one-sided because two-sided is nonsignificant.

**Expected Value of Perfect Information.** How much would knowing true treatment effect be worth? If decision barely uncertain and stakes huge, more experiment data has high value. If outcome already obvious or stakes low, continuing may not be worth it. This is a principled way to think about experiment duration.

**Causal Evaluation of Offline Metric Improvements.** Offline NDCG +5% tells you: ranking under labeled benchmark improved. It says nothing directly about: user behavior, latency impact, feedback loops. You still need online causal measurement. This distinction should be explicit in interviews.

**Strong Answer: “What Is the Difference Between Prediction and Causal Inference?”.** Prediction estimates: $E[Y|X]$. Causal inference asks: $E[Y(1)-Y(0)]$. A feature highly predictive of purchase does not imply intervening on it changes purchase. And a user with highest treatment outcome is not necessarily one with highest treatment uplift. This distinction is fundamental.

**Strong Answer: “Why Not Optimize CTR With a Bandit?”.** Because CTR may be an incomplete objective and immediate reward may alter future user state. If CTR is a validated short-horizon objective and action effects are mostly immediate, contextual bandit is appropriate. If actions influence long-term preferences/retention, you need longer-horizon reward or RL/experimentation safeguards. Algorithm choice follows causal horizon.

**Strong Answer: “IPS Has Huge Variance—What Do You Do?”.** Check overlap first. If target policy differs too much from logging policy, no estimator can fully solve missing support. Then consider: weight clipping, self-normalized IPS, doubly robust estimators, restrict candidate policy near logging policy, collect additional randomized exploration. The structural fix is usually better support.

**Strong Answer: “When Is A/B Testing Impossible?”.** When treatment has unacceptable risk, insufficient independent units, severe unavoidable interference, or the outcome horizon is impractically long. Then use: simulation, natural experiments, cluster/switchback designs, observational causal methods, offline policy evaluation. But uncertainty will generally be higher. Be explicit about limitations.

**The Core Causal Equations.** Individual effect:

```math
\tau_i=Y_i(1)-Y_i(0)
```

Average treatment effect:

```math
\mathrm{ATE}=E[Y(1)-Y(0)]
```

Randomized estimator:

```math
\hat\tau = \bar Y_T-\bar Y_C
```

Difference-in-differences:

```math
\tau_{\mathrm{DiD}} = (Y_{T,\mathrm{post}}-Y_{T,\mathrm{pre}}) - (Y_{C,\mathrm{post}}-Y_{C,\mathrm{pre}})
```

Inverse propensity weight:

```math
w_i = \frac{T_i}{e(X_i)} + \frac{1-T_i}{1-e(X_i)}
```

Off-policy value:

```math
\hat V(\pi) = \frac1N \sum_i \frac{\pi(a_i|x_i)} {\pi_0(a_i|x_i)} r_i
```

CUPED:

```math
Y^{\mathrm{adj}} = Y-\theta(X-E[X])
```

These are the main equations to remember.

## Fundamentals and follow-up

### Experiments and assignment

**Fundamentals.** A test assigns 1,000 users per group. Outcomes occur for 50 in control and 65 in treatment. Find the absolute rate difference.

**Follow-up.** Only 70% of users assigned treatment actually see the feature. Explain which comparison estimates the effect of assignment.

### Worked solutions

**Fundamentals.** Control is 5% and treatment is 6.5%, for a 1.5 percentage-point lift.

**Follow-up.** Compare outcomes for all users by original randomized assignment. This is the intention-to-treat effect of offering the feature under the measured delivery rate. Comparing users who used the feature to those who did not can confound feature exposure with their prior preferences and engagement.

## Further reading

Ron Kohavi, Diane Tang and Ya Xu, *Trustworthy Online Controlled Experiments* (Cambridge, 2020). Diane Tang et al., "Overlapping experiment infrastructure: more, better, faster experimentation" (KDD 2010). Alex Deng et al., "Improving the sensitivity of online controlled experiments by utilizing pre-experiment data" (CUPED, WSDM 2013); Alex Deng, Ulf Knoblich and Jiannan Lu, "Applying the delta method in metric analytics" (KDD 2018). Ramesh Johari et al., "Always valid inference: continuous monitoring of A/B tests" (Operations Research, 2022). Susan Athey et al., "The surrogate index" (2019). Johan Ugander et al., "Graph cluster randomization" (KDD 2013); Iavor Bojinov, David Simchi-Levi and Jinglong Zhao, "Design and analysis of switchback experiments" (Management Science, 2023). Stefan Wager and Susan Athey, "Estimation and inference of heterogeneous treatment effects using random forests" (JASA 2018). Miroslav Dudík, John Langford and Lihong Li, "Doubly robust policy evaluation and learning" (ICML 2011). Chapters 4 and 31 develop the statistical foundations.

*Added for the theory sections (November 2026):* Robbins (1970) and Ville (1939) on mixture martingales and the maximal inequality; O'Brien and Fleming (1979); Lan and DeMets (1983); Johari et al., "Always valid inference" (2015, arXiv:1512.04922); Howard et al., "Time-uniform, nonparametric, nonasymptotic confidence sequences" (Annals of Statistics 2021); Lindon et al., "Anytime-valid linear models and regression adjusted causal inference in randomized experiments" (2022, arXiv:2210.08589); Ramdas et al., "Game-theoretic statistics and safe anytime-valid inference" (2022, arXiv:2210.01948); Lin, "Agnostic notes on regression adjustments to experimental data" (Annals of Applied Statistics 2013); Johari et al., "Experimental design in two-sided platforms: an analysis of bias" (Management Science 2022, arXiv:2002.05670); Bojinov, Simchi-Levi and Zhao, "Design and analysis of switchback experiments" (Management Science 2023, arXiv:2009.00148); Ugander et al., "Graph cluster randomization" (KDD 2013, arXiv:1305.6979); Azevedo et al., "A/B testing with fat tails" (Journal of Political Economy 2020); Efron, *Large-Scale Inference* (2010).

**Primary course material (Appendix E).** [D12: Online experimentation: variance reduction with pre-experiment data (CUPED)](source:D12).
