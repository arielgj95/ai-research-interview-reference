# Time series and forecasting

A retailer wants to forecast tomorrow's demand before deciding how much stock to order. The demand history is useful, but a promotion tomorrow may matter more than the most recent sales figure. Before choosing a model, identify the forecast date, the forecast horizon, and which inputs will already be known when the prediction is made. We will begin with a model that uses only past observations, then see how to test forecasts and quantify their uncertainty.

## Classical foundations

### Stationarity and autocorrelation

A process $`\lbrace X_t\rbrace`$ is **weakly stationary** if its mean $\mathbb{E}X_t=\mu$ is constant and its autocovariance $\gamma(h)=\mathrm{Cov}(X_t,X_{t+h})$ depends only on the lag $h$. The **autocorrelation function** is $\rho(h)=\gamma(h)/\gamma(0)$. The **partial autocorrelation** at lag $h$ is the correlation between $X_t$ and $X_{t+h}$ after regressing out the intermediate values. Stationarity is what makes the past informative about the future in a statistically stable way: statistics estimated on history apply going forward. Trends, seasonality, structural breaks, and changing variance violate it, and they are handled by transformation (logarithms for multiplicative growth, Box–Cox), differencing, seasonal adjustment, or explicit modelling.

### Autoregressive and moving-average models

An autoregression of order $p$, written AR($p$), uses the previous $p$ values,

```math
X_t=c+\sum_{i=1}^p\phi_iX_{t-i}+\epsilon_t.
```

Here $c$ is an intercept, $\phi_i$ is the coefficient on the observation $i$ steps ago, and $\epsilon_t$ is an innovation. We assume each innovation has mean zero, variance $\sigma^2$, and zero covariance with past values. For conditional forecasts below, assume the innovations are independent of the past. The usual causal stationary solution of AR($p$) exists when all roots of $1-\phi_1 z-\cdots-\phi_p z^p$ are outside the unit circle. We can see how this requirement arises in the case $p=1$.

Write $\phi=\phi_1$. With a constant mean $\mu$, taking expectations gives $\mu=c+\phi\mu$, so $\mu=c/(1-\phi)$ when $\phi\ne1$. Center the process by writing $Y_t=X_t-\mu$. The recursion becomes $Y_t=\phi Y_{t-1}+\epsilon_t$. Substituting it into itself $r$ times gives $Y_t=\phi^rY_{t-r}+\sum_{j=0}^{r-1}\phi^j\epsilon_{t-j}$. If $|\phi|<1$, the coefficient of the initial state tends to zero. The squared coefficients of the innovations sum to $\sum_{j\ge0}\phi^{2j}=1/(1-\phi^2)$, so the infinite linear combination converges in mean square and has variance $\sigma^2/(1-\phi^2)$.

At a lag $h\ge0$, expand $Y_{t+h}=\phi^hY_t+\sum_{j=0}^{h-1}\phi^j\epsilon_{t+h-j}$. Each future innovation is uncorrelated with $Y_t$, so $\mathop{\mathrm{Cov}}\nolimits (Y_t,Y_{t+h})=\phi^h\mathop{\mathrm{Var}}\nolimits (Y_t)$. Dividing by the common stationary variance gives the autocorrelation $\rho(h)=\phi^{|h|}$, using symmetry for negative lags. For the forecast made at time $t$, this expansion gives conditional mean $\mu+\phi^h(X_t-\mu)$ and conditional variance $\sigma^2\sum_{j=0}^{h-1}\phi^{2j}$. Each new horizon adds a possible innovation that we cannot observe at the forecast date.

**Worked example.** Suppose $c=2$, $\phi=0.5$, and the innovation variance is $1$. The stationary mean is $4$. If $X_t=8$, the one-step conditional mean is $4+0.5(8-4)=6$. The two-step mean is $4+0.5^2(8-4)=5$. The two-step forecast error is $0.5\epsilon_{t+1}+\epsilon_{t+2}$, so its variance is $0.25+1=1.25$.

For a centered AR($p$), multiply the defining equation by $Y_{t-k}$ and average for $k\ge1$. The innovation term has expectation zero by its lack of covariance with the past. Calling the covariance at lag $k$ $\gamma(k)$ gives $\gamma(k)=\sum_i\phi_i\gamma(k-i)$. For $k=1,\ldots,p$ these are the Yule–Walker linear equations for $\phi_1,\ldots,\phi_p$. Their coefficient matrix is Toeplitz, meaning that its entries are constant on diagonals because they depend only on $k-i$. Replacing covariances by sample estimates gives a fitting method.

An MA($q$) model takes a different form. It combines $q+1$ innovations, $X_t=\mu+\epsilon_t+\sum_{j=1}^q\theta_j\epsilon_{t-j}$. Two such observation sums more than $q$ steps apart have no innovations in common. If the innovations are uncorrelated across time, the sums have covariance zero. This finite cutoff in the theoretical autocorrelation is a clue for model diagnosis, but noisy sample correlations rarely cut off exactly. An ARMA($p,q$) model combines past observations with current and past innovations.

### Unit roots, differencing, and ARIMA

A **random walk** $X_t=X_{t-1}+\epsilon_t$ is AR(1) with $\phi=1$, a unit root. Its variance $t\sigma^2$ grows without bound, shocks are permanent, and its sample autocorrelation decays slowly. Differencing, $\nabla X_t=X_t-X_{t-1}=\epsilon_t$, makes it stationary. **ARIMA($p,d,q$)** applies an ARMA($p,q$) model to the $d$-times differenced series, and seasonal ARIMA adds seasonal differencing $X_t-X_{t-s}$ and seasonal AR and MA terms. Regressing one random walk on another independent random walk produces significant-looking coefficients and high $R^2$ (**spurious regression**; Granger and Newbold, 1974). Unit-root tests (augmented Dickey–Fuller and KPSS) and differencing, or cointegration analysis when series share a common stochastic trend, guard against it. For forecasting, the random walk's best forecast is the last value, the **naive forecast**, which is a surprisingly strong baseline for many financial and economic series.

### Exponential smoothing and state-space models

**Simple exponential smoothing** updates a level, $\ell_t=\alpha y_t+(1-\alpha)\ell_{t-1}$, and forecasts $\hat y_{t+h}=\ell_t$ for all horizons $h$. Unrolling shows that it is a weighted average of past observations with geometrically decaying weights $\alpha(1-\alpha)^k$. Holt's method adds a trend, $b_t=\beta(\ell_t-\ell_{t-1})+(1-\beta)b_{t-1}$, with forecasts $\ell_t+hb_t$ (often damped). Holt–Winters adds additive or multiplicative seasonal components. Each method is the optimal forecaster of a corresponding innovations state-space model (the **ETS** framework: error, trend, and seasonal components, each additive, multiplicative, or absent), which gives likelihoods for parameter estimation, model selection by AIC, and prediction intervals (Hyndman et al., 2008). Simple exponential smoothing is exactly optimal for ARIMA(0,1,1). Structural time-series models decompose a series into level, trend, seasonal, and regression components and fit them with the Kalman filter and smoother (Chapter 48), which also handles missing observations naturally. These classical models, fitted per series, remain strong on short and noisy series, and the M-competitions repeatedly found simple methods and their combinations hard to beat. Machine-learning methods won M5 (retail sales with many related series and covariates), where gradient-boosted trees on engineered lag features dominated.

## Machine-learning and deep forecasting

**Global models.** Classical models fit one model per series. Machine-learning models are usually **global**: one model is trained across many related series, sharing statistical strength, which helps short and new series. Gradient-boosted trees on features (lags, rolling statistics, calendar variables, prices, and promotions) with the series identity as a feature are a strong baseline (LightGBM in M5). Targets are often normalized per series (scaling by the series mean or by its recent level) so that series of different magnitudes can share a model.

**Deep models.** DeepAR (Salinas et al., 2020) is an autoregressive RNN that outputs the parameters of a likelihood (Gaussian for real values, negative binomial for counts) at each step and is trained by maximum likelihood across series. It produces probabilistic forecasts by sampling trajectories. N-BEATS stacks fully connected blocks with backward and forward residual links, and it can be constrained to interpretable trend and seasonal bases. The Temporal Fusion Transformer handles static covariates, known future inputs, and observed past inputs with variable selection networks and interpretable attention. PatchTST splits each series into patches as tokens and treats channels independently. DLinear's finding that a linear model on decomposed inputs matched several Transformer forecasters on standard long-horizon benchmarks (Zeng et al., 2023) is a reminder to include simple baselines. Those benchmarks were also criticized for including series that are close to unforecastable. **Foundation forecasting models** (Chronos, which tokenizes scaled values and trains a language model; TimesFM; Moirai; Lag-Llama) are pretrained on large corpora of series and forecast zero-shot. They are competitive on many datasets, but they must be checked for leakage of benchmark data into pretraining and for domain fit.

**Covariates and the information set.** For each input, ask whether it is known at prediction time for the target period. Calendar features and planned prices or promotions are **known future inputs** and can be used as such. Weather is known only as a forecast, so training must use the forecast that was available at prediction time, not the realized weather. **Observed covariates**, such as other series' values, are available only up to the forecast origin. Using realized future values of covariates in training or backtesting is leakage that inflates offline accuracy and fails in production. Data revisions (preliminary figures later corrected) cause the same problem unless "as-of" vintages of the data are used.

### Multi-step strategies

To forecast $h$ steps ahead, a **recursive** (iterated) strategy trains a one-step model and feeds its own predictions back as inputs. It uses one model and is consistent across horizons, but errors compound, and the model is trained on true lags while predicting from predicted ones (exposure bias, as in Chapter 33). A **direct** strategy trains a separate model, or a separate output head, per horizon $h$ to predict $y_{t+h}$ from information at $t$. There is no compounding, and each horizon is optimized for its own loss, but forecasts across horizons can be inconsistent and each model sees less data. **Multi-output** (sequence-to-sequence) models predict the whole horizon jointly, which is the common choice for deep models. The laboratory compares recursive and direct forecasting on a nonlinear series.

## Probabilistic forecasting

Decisions depend on uncertainty: how much stock covers the 95th percentile of demand, or how much reserve capacity is needed. A point forecast hides it. Probabilistic forecasts output quantiles, intervals, or full predictive distributions.

**The pinball (quantile) loss.** For quantile level $\tau\in(0,1)$,

```math
\rho_\tau(y,q)=\begin{cases}\tau(y-q)&y\ge q,\\(1-\tau)(q-y)&y< q.\end{cases}
```

For a fixed realized value $y$, increasing the forecast $q$ reduces loss at slope $-\tau$ while $q< y$ and increases loss at slope $1-\tau$ when $q>y$. At $q=y$ there is a kink. Take expectations of the slopes on each side. If $F(q)=\Pr(Y\le q)$ and $F(q^-)=\Pr(Y< q)$, the right and left derivatives are $F(q)-\tau$ and $F(q^-)-\tau$, respectively. The expected loss is convex, so any forecast with $F(q^-)\le\tau\le F(q)$ minimizes it. For a continuous distribution this reduces to $F(q)=\tau$. Separately fitted quantiles can cross. A joint model can enforce their order through its parameterization.

**Practice.** Demand is 0 units with probability 0.6 and 10 units otherwise. What forecasts minimize pinball loss at levels 0.6 and 0.8?

**Solution.** Between 0 and 10 the slope is $0.6-\tau$. For $\tau=0.6$ it is zero, so every point in $[0,10]$ minimizes the expected loss. For $\tau=0.8$ the loss decreases up to 10 and increases after that, giving the unique optimum 10. The case uses a discrete demand distribution, where the minimum can sit at a kink or occupy an interval.

### Score a whole forecast distribution

A scoring rule for which smaller is better is **proper** when reporting the true distribution minimizes expected loss under that distribution. It is **strictly proper** when the true distribution is the only minimizer. For example, a log score uses $-\log f(y)$ if the forecast has density or mass function $f$ for the type of observations collected. It assigns infinite loss when the forecast gives the observed outcome zero density or mass. [Gneiting and Raftery, 2007](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf).

The **continuous ranked probability score**, or CRPS, compares the forecast CDF $F(z)$ with the step function $\mathbf 1[y\le z]$ for the realized value $y$:

```math
\mathrm{CRPS}(F,y)=\int_{-\infty}^{\infty}
\big(F(z)-\mathbf 1[y\le z]\big)^2\,dz.
```

This has the same units as $y$. For a point forecast the two CDFs are step functions, so the integral is the distance between their steps, the absolute forecast error.

To evaluate CRPS from samples, take independent draws $X,X'$ from $F$. For a fixed $z$, let $A=\mathbf 1[X\le z]$, $A'=\mathbf 1[X'\le z]$ and $B=\mathbf 1[y\le z]$. The means of $A$ and $A'$ are $F(z)$. Since the indicators are binary, $\mathbb E|A-B|=F(z)+B-2F(z)B$ and $\mathbb E|A-A'|=2F(z)(1-F(z))$. Subtracting half the second expression from the first gives $(F(z)-B)^2$. Integrate over $z$: the distance between the steps of $A$ and $B$ is $|X-y|$, and between those of $A$ and $A'$ it is $|X-X'|$. Thus for forecasts with a finite first moment,

```math
\mathrm{CRPS}(F,y)=\mathbb E|X-y|-\tfrac12\mathbb E|X-X'|.
```

If the report itself is an empirical forecast with $M$ equally weighted members, the second expectation averages all $M^2$ ordered pairs, including the zero diagonal. If the members are independent Monte Carlo samples and the goal is to estimate the score of the underlying distribution, averaging only distinct sample indices in the second term instead gives an unbiased estimate of that expectation for $M\ge2$.

**Worked example.** A forecast places weights $(1/4,1/2,1/4)$ on values $(0,2,6)$, and the observation is 2. The CDF discrepancy is $1/4$ on $[0,2)$ and $-1/4$ on $[2,6)$, so the score is $2/16+4/16=0.375$. In the distance form, the expected distance to 2 is 1.5 and the expected distance between draws is 2.25, giving the same score. For a Gaussian forecast with $z=(y-\mu)/\sigma$, the closed form is $\sigma\big(z(2\Phi(z)-1)+2\varphi(z)-1/\sqrt\pi\big)$, where $\Phi$ and $\varphi$ are the standard normal CDF and density.

**Calibration and sharpness.** For continuous predictive distributions, the probability integral transform $F(Y)$ should be uniform when forecasts are calibrated. For count outcomes or forecasts with probability atoms, randomize uniformly between $F(Y^-)$ and $F(Y)$ to account for the jumps. Evaluate intervals using coverage and width together, or use an interval score that penalizes both width and missing the observation. Compare calibration by horizon and group: good overall coverage can hide undercoverage during promotions or at longer horizons.

### Conformal prediction for series

Split conformal prediction (Chapter 11) wraps any point forecaster. On a calibration period, compute absolute residuals, take their $\lceil(n+1)(1-\alpha)\rceil$-th smallest value $\hat q$, and report $\hat y\pm\hat q$. If the requested order statistic is $n+1$, use an infinite threshold for the finite-sample guarantee. The exchangeability assumption can fail for dependent series and under drift, so the usual split-conformal coverage proof does not automatically apply. Adaptive conformal inference adjusts the miscoverage level online, $`\alpha_{t+1}=\alpha_t+\gamma(\alpha-\mathrm{err}_t)`$, which gives long-run coverage guarantees even under arbitrary distribution shift, at the cost of fluctuating interval widths (Gibbs and Candès, 2021). Rolling calibration windows are a simpler heuristic.

## Evaluation

### Point metrics

The median minimizes expected absolute error, while the mean minimizes expected squared error when the second moment is finite. RMSE applies a monotone square root after averaging squared errors, so it orders forecasts the same way as MSE on a fixed evaluation set. **MAPE**, $\frac1n\sum|y-\hat y|/|y|$, is undefined at zero. At a fixed positive target, equal absolute errors have equal percentage error. Across targets, an error of one unit counts more when the target is small. This changes which forecast minimizes expected loss. For positive demand, the MAPE optimum is a median with each target weighted by $1/y$. **MASE** scales the MAE by the in-sample MAE of the naive (or seasonal naive) forecast:

```math
\mathrm{MASE}=\frac{\frac1h\sum_{j=1}^h|y_{T+j}-\hat y_{T+j}|}{\frac1{T-m}\sum_{t=m+1}^T|y_t-y_{t-m}|}.
```

It is scale-free when its denominator is positive and permits zero actual values. A constant training series, or one that repeats exactly with period $m$, gives a zero denominator. Report the scaled error as undefined for such a series, or state the convention used to aggregate it. A value below one means the evaluated forecast’s out-of-sample absolute error is below the in-sample scale. [Hyndman and Koehler, 2006](https://robjhyndman.com/papers/mase.pdf). To establish a head-to-head gain, compare both forecasts on the same held-out origins. For nonnegative outcomes, weighted absolute percentage error (WAPE) divides total absolute error by total actual demand. The score is undefined when aggregate actual demand is zero. Pooling this way gives high-volume series more influence than a macro average of scaled errors. Explicit revenue weights implement a different aggregation. Aggregating metrics across series with different scales requires scale-free metrics or explicit weights.

### Backtesting

In **rolling-origin evaluation**, choose an issue time, fit using data available at that time, and forecast the next $h$ periods. Then advance the issue time and repeat. The training window can expand or stay fixed in length. Recreate the actual deployment cadence. If the live model trains once per week and predicts every morning, a daily refit in the backtest measures a different policy. Score the same origins and horizons for competing models. [Hyndman, Measuring Forecast Accuracy](https://www.robjhyndman.com/papers/forecast-accuracy.pdf).

Sorting rows by timestamp is only the first step. A feature can have a historical observation date and still arrive after the issue time. Training labels can also have a delay. Use both constraints when deciding which rows enter a fit. Overlapping future label windows create additional leakage if a split trains on a label that extends across the evaluation boundary or was still unreported at that origin. Retain the issue times and score the same horizon across them. Tune on earlier origins and reserve later origins for the final estimate. Where adjacent errors share outcomes, account for that dependence in uncertainty estimates.

**Baselines.** Always compare against the naive forecast, the seasonal naive forecast (same value one season ago), a simple moving average or exponential smoothing, and, for models trained across series, a global gradient-boosted model. A seasonal naive baseline can be hard to beat for regular seasonal demand. Compare the models at the horizons and for the decision that matter in deployment.

### Forecast demand when sales are capped

If a shop starts with 40 units and cannot restock during the day, its recorded sales are $S=\min(D,40)$, where $D$ is demand. Selling 39 units reveals $D=39$. Selling all 40 reveals $D\ge40$. Even with an accurate sales feed, a sellout hides how many more units customers wanted.

Suppose demand under the model is 39, 40 or 100 with probability $1/3$ each. Seeing $S=40$ rules out 39. The probability of selling out is then $2/3$, so the conditional weight on each remaining demand is $(1/3)/(2/3)=1/2$. Mean demand on days with these conditions and a sellout is $(40+100)/2=70$. This calculation illustrates how censoring works under a specified model. An observed sales value of 40 does not identify that mean on its own. Data from well-stocked periods or a model of lost sales helps distinguish the possibilities.

When scoring a demand forecast, decide which observations actually reveal the demand target. A forecast made Sunday night can use an inventory count recorded on Sunday only if the count was available when the forecast ran. Monday's sellout flag can inform the training likelihood once that day closes. It cannot be used to construct the features for that Sunday forecast. Store both the time the event occurred and the time it became available to the forecast system.

Two equally likely positive target values, 1 and 9, illustrate the loss choice. For a prediction $a$ between them the expected percentage loss is $(a-1)/2+(9-a)/18$. Its slope is $1/2-1/18>0$, so the optimum in this interval is 1. Below 1 the loss falls as $a$ increases, and above 9 it rises, so 1 is also the global optimum. With absolute error, the loss on $[1,9]$ is $(a-1)/2+(9-a)/2=4$ and every point in that interval is optimal. Squared error is minimized at the mean, 5.

```python
import numpy as np

demand = np.array([39, 40, 100])
sales = np.minimum(demand, 40)
prior = np.full(3, 1 / 3)
likelihood = sales == 40
posterior = prior * likelihood / prior[likelihood].sum()
np.testing.assert_allclose(posterior, [0, 0.5, 0.5])
np.testing.assert_allclose(posterior @ demand, 70)

grid = np.arange(11)
error = np.abs(grid[:, None] - np.array([1, 9]))
assert grid[(error / [1, 9]).mean(axis=1).argmin()] == 1
assert np.array_equal(grid[error.mean(axis=1) == 4], np.arange(1, 10))
assert grid[(error ** 2).mean(axis=1).argmin()] == 5
```

## Hierarchies, intermittency, and anomalies

**Hierarchical forecasting.** Business series aggregate: stores sum to regions, which sum to the total, and products sum to categories. Independent forecasts at each level are incoherent, because they do not add up. Write all series as $y=Sb$, where $b$ holds the bottom-level series and $S$ is the summing matrix. **Bottom-up** forecasts the bottom level and sums it, which is noisy at the bottom. **Top-down** disaggregates a top-level forecast by historical proportions, which loses bottom-level detail. **Reconciliation** forecasts every level and projects the forecasts onto the coherent subspace: $\tilde y=S(S^\top W^{-1}S)^{-1}S^\top W^{-1}\hat y$. With $W$ the covariance of base-forecast errors, this is MinT (minimum trace), which minimizes the variance of the reconciled errors among unbiased reconciliations (Wickramasuriya et al., 2019). $W=I$ gives OLS reconciliation. Reconciliation often improves accuracy at all levels.

**Intermittent demand.** Many retail series are mostly zeros. Croston's method separately smooths the sizes of nonzero demands and the intervals between them. Count likelihoods (Poisson and negative binomial, with zero inflation) suit probabilistic models. Metrics such as MAPE are useless for such series.

**Anomaly detection.** Model the normal behaviour and flag large standardized residuals. Thresholds must account for seasonality (a value normal on Monday may be abnormal on Sunday), changing variance, multiple testing across thousands of series (which yields many false alarms at fixed thresholds; Chapter 4), and the distinction between point anomalies, collective anomalies, and level shifts (change-point detection such as CUSUM or Bayesian online change-point detection). Anomalies in the training data contaminate the model of normality, so robust fitting or cleaning is needed. Labels are rare, so evaluation uses injected anomalies or expert review, with precision at a fixed alert budget.

**Diagnosing offline–online gaps.** If a forecaster validates well and fails in production, suspect, in order: leakage in features or evaluation (future covariates, revised data, or random splits); differences between the backtest and the production pipeline (feature computation timing and data latency, such as yesterday's data not having arrived at forecast time); distribution shift (a promotion policy change, a new product mix, or an external shock); and feedback effects (forecasts drive inventory decisions, which censor observed demand: sales are capped at stock, so stockouts understate demand).

## Reconstructing a forecasting model under follow-up questions

A forecasting answer should distinguish a stochastic model, an estimation procedure, an information set, and a decision horizon. Naming ARIMA or a Transformer without specifying these objects leaves most of the difficult interview unanswered.

### Causality, invertibility, and what an ACF can identify

For the causal AR(1) model $X_t=\phi X_{t-1}+\epsilon_t$ with white innovations of variance $\sigma^2$ and $|\phi|<1$, repeatedly substitute the previous state:

```math
X_t=\sum_{j=0}^{m-1}\phi^j\epsilon_{t-j}+\phi^mX_{t-m}
\longrightarrow\sum_{j=0}^\infty\phi^j\epsilon_{t-j}.
```

The geometric coefficients are square summable, yielding $\mathrm{Var}(X_t)=\sigma^2/(1-\phi^2)$ and $\gamma(h)=\phi^{|h|}\gamma(0)$. This is the stable causal solution driven by past innovations. The root condition given earlier is the condition for this causal stationary representation; if one allows dependence on future innovations, additional noncausal stationary representations exist. In forecasting, state which representation and information set are intended.

For MA(1), $X_t=\epsilon_t+\theta\epsilon_{t-1}$, direct multiplication gives $\gamma(0)=\sigma^2(1+\theta^2)$, $\gamma(1)=\theta\sigma^2$, and $\gamma(h)=0$ beyond lag one. The lag-one autocorrelation is $\theta/(1+\theta^2)$, unchanged when $\theta$ is replaced by $1/\theta$. Rescaling the innovation variance gives the same entire covariance sequence. The **invertibility** restriction $|\theta|<1$ selects the representation whose innovations can be recovered stably from the observed past. In the Gaussian case equal covariance and mean imply equal finite-dimensional distributions, so this is a real identification issue. A plot of the ACF cannot resolve it by itself.

For ARMA models, also exclude canceling common factors in the AR and MA polynomials; otherwise different parameterizations represent the same process. ACF and PACF cutoff rules are population statements. Sample plots fluctuate, and seasonal effects, mixtures of regimes, or short series can make a visual order choice unreliable. Use validation and residual diagnostics alongside likelihood-based criteria.

### Forecast error is an innovations calculation

With parameters known and the AR(1) state observed, the h-step forecast is $\phi^hX_t$, and its error is $\sum_{j=0}^{h-1}\phi^j\epsilon_{t+h-j}$. Therefore

```math
v_h=\sigma^2\sum_{j=0}^{h-1}\phi^{2j}
=\sigma^2\frac{1-\phi^{2h}}{1-\phi^2}.
```

Stable AR forecast variance approaches the unconditional variance; random-walk forecast variance is $h\sigma^2$ and grows without bound. This calculation omits parameter-estimation uncertainty, which matters with short histories or a coefficient close to one. Simulating innovations from one fitted coefficient is not the same as integrating over coefficient uncertainty.

For a linear-Gaussian state-space model, the Kalman filter supplies one-step innovations $e_t=y_t-\hat y_{t\mid t-1}$ and their variances $S_t$. The log-likelihood is

```math
\ell=-\frac12\sum_t\left(\log(2\pi)+\log S_t+e_t^2/S_t\right).
```

For vector observations, replace $\log S_t$ by a log-determinant and $e_t^2/S_t$ by a quadratic form. This connects forecasting, exact Bayesian filtering, and maximum-likelihood fitting. Missing observations skip the measurement update while the state prediction continues; missingness that depends on the unseen outcome still requires a model of observation. Standardized innovations should have no predictable mean or autocorrelation under a correct model. A Ljung–Box statistic aggregates residual autocorrelations, but its reference degrees of freedom need fitting adjustments and its validity depends on the setting; a nonsignificant diagnostic is not evidence that every forecasting assumption is correct.

### Unit-root tests and spurious regression

The augmented Dickey–Fuller regression uses

```math
\Delta X_t=a+bt+\gamma X_{t-1}
+\sum_{j=1}^k\psi_j\Delta X_{t-j}+u_t.
```

The unit-root null is $\gamma=0$, against a negative value under an appropriate stationary alternative. Under that null, the regressor $X_{t-1}$ is itself an accumulated stochastic process. The familiar stationary-regression t reference distribution does not apply. The null distribution and critical values depend on deterministic terms such as an intercept and trend; selecting those terms changes the test. Lagged differences absorb short-run dependence, and insufficient lag control can distort size. Failure to reject a unit root can also reflect low power against a near-unit-root stationary process. KPSS starts from a stationarity null, so it complements ADF rather than duplicating it.

Two independent random walks can exhibit persistent coincident trends over a finite window. Regressing their levels can give a large slope and small conventional p-value because residual serial dependence invalidates the apparent count of independent observations. **Cointegration** asks a different question: do individually nonstationary series possess a stationary linear combination? If $Y_t-\beta X_t$ is stationary, an error-correction term can predict adjustments even when each level is not stationary. A residual unit-root test after estimating $\beta$ needs its own calibration; it is not an ordinary ADF test with an externally fixed residual series. Differencing everything can remove useful long-run information, while regressing arbitrary levels can invent it.

Changing variance is another distinction. An uncorrelated return series need not be independent. A GARCH(1,1) model uses $\epsilon_t=\sigma_tz_t$ and $\sigma_t^2=\omega+\alpha\epsilon_{t-1}^2+\beta\sigma_{t-1}^2$. Under appropriate innovation assumptions, $\omega>0$, $\alpha,\beta\ge0$, and $\alpha+\beta<1$ give finite unconditional variance $\omega/(1-\alpha-\beta)$. Squared returns can remain predictable when return means are not. This does not imply that predicting volatility produces an easily profitable directional signal.

### Leakage is defined by the information available at the origin

A forecast origin is the time a prediction is issued. A record can carry two dates: the period it refers to and the time it became available. A future holiday can be known today. Realized future weather will only be observed later, but a weather forecast issued before the origin can be a valid feature. For revised data, keep the value from the latest release available at the time. Recomputing a backtest from today's final values can make a poor model look accurate.

**Worked example.** Day 4 demand was first reported on day 6 as 80 and revised on day 9 to 100. Day 5 demand was first reported on day 8 as 120. A forecast issued after publication on day 7 can use 80 for day 4, while day 5 is missing. At the end of day 8, day 5 becomes available and day 4 still contributes 80. A day 9 forecast can use the revision to 100. A query joining on the observation day alone would see day 5 too early and might replace 80 with 100 at earlier origins.

Training features for a historical issue should be reconstructed from their historical snapshots. The outcomes used to fit that row must also have become available by the date of the current fit. Suppose a training row was issued on day $s$, predicts the sum over days $s+1$ and $s+2$, and the second day's total is published one day later. That row's label is first available at $s+3$. A refit at the end of day 9 can include training rows through day 6. The day 7 row has a target window that ends on day 9 but still lacks its final label until day 10. For evaluation, use the eventual outcome version specified by the scoring protocol. Availability for scoring later does not make that outcome a valid training input today.

**Worked decision.** Suppose stocking $q$ costs $c_u$ per unit of unmet demand and $c_o$ per unit left over. For realized demand $y$, cost is $`c_u(y-q)_++c_o(q-y)_+`$. Divide by $c_u+c_o$ to get exactly the pinball loss with $\tau=c_u/(c_u+c_o)$. For $c_u=9,c_o=1$ the forecast used for stocking is a 90th percentile. If censored sales stand in for latent demand during stockouts, that percentile can be too low no matter how carefully the forecasting model fits its training target.

### Laboratory: forecast variance, historical snapshots and CRPS

```python
def forecasting_depth_checks():
    import numpy as np
    theta, innovation_var = 0.5, 2.
    alternative = 1/theta
    alternative_var = innovation_var*theta**2
    original_cov = [innovation_var*(1+theta**2), innovation_var*theta]
    equivalent_cov = [alternative_var*(1+alternative**2), alternative_var*alternative]
    assert np.allclose(original_cov, equivalent_cov)
    phi = 0.7
    for horizon in (1, 2, 10, 100):
        direct = sum(phi**(2*j) for j in range(horizon))
        closed = (1-phi**(2*horizon))/(1-phi**2)
        assert np.isclose(direct, closed)
    alpha, beta, omega = 0.1, 0.8, 0.2
    unconditional = omega/(1-alpha-beta)
    assert np.isclose(unconditional, 2)
    assert np.isclose(omega+(alpha+beta)*unconditional, unconditional)
    assert np.isclose(9/(9+1), 0.9)
    from datetime import date

    releases = [
        (4, date(2026, 1, 6), 80),
        (4, date(2026, 1, 9), 100),
        (5, date(2026, 1, 8), 120),
    ]

    def latest_release(observation_day, issue_time):
        published = [row for row in releases
                     if row[0] == observation_day and row[1] <= issue_time]
        return max(published, key=lambda row: row[1])[2] if published else None

    assert latest_release(4, date(2026, 1, 7)) == 80
    assert latest_release(5, date(2026, 1, 7)) is None
    assert latest_release(5, date(2026, 1, 8)) == 120
    assert latest_release(4, date(2026, 1, 9)) == 100
    assert [issue for issue in (5, 6, 7) if issue + 2 + 1 <= 9] == [5, 6]

    members = np.array([0., 2., 6.])
    weights = np.array([.25, .50, .25])
    grid = np.sort(np.r_[members, 2.])
    midpoints = (grid[1:] + grid[:-1]) / 2
    cdf = (members[:, None] <= midpoints).T @ weights
    integrated_score = np.diff(grid) @ (cdf - (midpoints >= 2.))**2
    pair_distances = np.abs(members[:, None] - members[None, :])
    expectation_score = weights @ np.abs(members - 2.) - .5 * weights @ pair_distances @ weights
    np.testing.assert_allclose([integrated_score, expectation_score], [.375, .375])
    print("Forecast variances, historical release dates and CRPS passed.")
forecasting_depth_checks()
```

## Spectral analysis and the sampling theory of autocorrelations

**Wold and the spectrum.** Every weakly stationary, purely nondeterministic process has a **Wold representation** $X_t-\mu=\sum_{j\ge0}\psi_j\epsilon_{t-j}$ with $\psi_0=1$, $\sum\psi_j^2< \infty$ and white innovations $\epsilon_t$, the one-step prediction errors of the best linear predictor. ARMA models are parsimonious rational approximations of the $\psi_j$. The same second-order structure has a frequency-domain description: the **spectral density** $f(\omega)=\frac1{2\pi}\sum_h\gamma(h)e^{-ih\omega}$ for $\omega\in[-\pi,\pi]$, which distributes the variance over frequencies, $\gamma(0)=\int f$. For an ARMA process $\phi(B)X_t=\theta(B)\epsilon_t$,

```math
f(\omega)=\frac{\sigma^2}{2\pi}\frac{\vert\theta(e^{-i\omega})\vert^2}{\vert\phi(e^{-i\omega})\vert^2},
```

so an AR(1) with $\phi>0$ concentrates its power at low frequencies and a seasonal process shows peaks at the seasonal frequency and its harmonics.

**The periodogram is not consistent.** The natural estimate, $I(\omega_k)=\frac1{2\pi n}\big\vert\sum_tx_te^{-it\omega_k}\big\vert^2$ at the Fourier frequencies $\omega_k=2\pi k/n$, is asymptotically unbiased, but $I(\omega_k)/f(\omega_k)$ converges in distribution to an exponential random variable ($\chi^2_2/2$) at each frequency, independently across frequencies. Its standard deviation therefore stays equal to its mean however long the series: more data gives more frequencies, not better estimates at each. Consistent estimates average $m$ neighbouring ordinates (Daniell smoothing), taper and average segments (Welch), or fit a parametric AR spectrum; the variance falls like $1/m$, so consistency needs $m\to\infty$ with $m/n\to0$, a bias–variance trade-off in the bandwidth. For forecasting, the practical uses are diagnosing seasonal periods and modelling seasonality with **Fourier terms**: regressors $\sin(2\pi kt/s)$, $\cos(2\pi kt/s)$ for $k=1,\dots,K$, which represent a smooth seasonal pattern of long period $s$ (weekly seasonality in hourly data, $s=168$) with $2K$ parameters instead of $s-1$ dummies.

**Sampling error of the ACF.** For white noise, the sample autocorrelations at nonzero lags are approximately independent $\mathcal N(0,1/n)$ (Bartlett's formula, which for general linear processes gives $\mathrm{Var}\thinspace\hat\rho(h)\approx\frac1n\sum_k\big(\rho(k+h)+\rho(k-h)-2\rho(h)\rho(k)\big)^2$). The $\pm1.96/\sqrt n$ bands drawn on ACF plots are therefore pointwise 95% bands under white noise: with 20 lags, about one exceedance is expected by chance. The partial autocorrelations are the last coefficients of successively larger Yule–Walker fits, computed in $O(p^2)$ by the Durbin–Levinson recursion, the same algorithm as Levinson–Durbin in speech coding (Chapter 52).

### Laboratory: the periodogram and ACF bands

For an AR(1) with $\phi=0.7$, the periodogram at frequency $\pi/4$ averaged 0.313, 0.280 and 0.313 over 300 series of lengths 128, 1,024 and 8,192 (true spectral density 0.318), but its relative standard deviation stayed at 1.04, 0.99 and 1.02: no improvement with $n$. Averaging 17 neighbouring ordinates reduced it to about 0.25 at every length, which is $1/\sqrt{17}$; it would fall further only if the window grew with $n$. For white noise of length 500, 4.5% of the sample autocorrelations at lags 1–20 fell outside $\pm1.96/\sqrt n$.

```python
def chapter53_spectral_lab():
    import numpy as np
    rng = np.random.default_rng(5301)
    phi, s2 = 0.7, 1.0
    f_true = lambda w: s2 / (2 * np.pi * np.abs(1 - phi * np.exp(-1j * w)) ** 2)
    def ar1(n):
        x = np.zeros(n + 200); e = rng.normal(0, np.sqrt(s2), n + 200)
        for t in range(1, n + 200): x[t] = phi * x[t - 1] + e[t]
        return x[200:]
    for n in (128, 1024, 8192):
        raw, smooth = [], []
        for _ in range(300):
            x = ar1(n); I = np.abs(np.fft.rfft(x - x.mean())) ** 2 / (2 * np.pi * n)
            k = n // 8                                                   # frequency pi/4
            raw.append(I[k]); smooth.append(I[k - 8:k + 9].mean())      # Daniell average over 17 neighbouring frequencies
        raw, smooth = np.array(raw), np.array(smooth)
        print(f"n={n:5d}: periodogram at pi/4 mean {raw.mean():.3f} (true {f_true(np.pi / 4):.3f}), relative sd {raw.std() / raw.mean():.2f}; "
              f"smoothed relative sd {smooth.std() / smooth.mean():.2f}")
    # Bartlett: for white noise the sample autocorrelations are approximately N(0, 1/n).
    n = 500; outside = []
    for _ in range(400):
        e = rng.normal(size=n); e -= e.mean(); acf = np.array([e[:-h] @ e[h:] for h in range(1, 21)]) / (e @ e)
        outside.append(np.mean(np.abs(acf) > 1.96 / np.sqrt(n)))
    print(f"white noise, n={n}: fraction of sample autocorrelations (lags 1-20) outside +-1.96/sqrt(n): {np.mean(outside):.3f}")
chapter53_spectral_lab()
```

## Estimation, model selection and unit-root asymptotics

**Estimation.** ARMA parameters are estimated by exact Gaussian maximum likelihood computed with the Kalman filter's innovations (the likelihood formula above), by conditional least squares, or for pure AR models by Yule–Walker. These agree asymptotically for stationary models, but in small samples near the unit root least squares is biased downward: for an AR(1) with intercept, Kendall's approximation gives $\mathbb E[\hat\phi]-\phi\approx-(1+3\phi)/n$, which at $\phi=0.9$ and $n=50$ is $-0.074$. Persistence is therefore underestimated, and forecast intervals built from the estimate are too narrow, before parameter uncertainty is even accounted for. Yule–Walker estimates are biased further toward zero in that regime because they shrink the implied autocorrelation.

**Model selection.** Akaike's criterion $\mathrm{AIC}=-2\ell+2k$ estimates the expected Kullback–Leibler divergence of the fitted model from the truth for new data, so it targets prediction; it is not consistent for the order, because the probability of choosing a model with a superfluous parameter does not vanish (asymptotically about 16% for one extra parameter, from the $\chi^2_1$ tail beyond 2). The Bayesian criterion $\mathrm{BIC}=-2\ell+k\log n$ approximates the log marginal likelihood and is consistent when the true model is among the candidates; $\mathrm{AICc}$ corrects AIC for small samples. Criteria compare models fitted to the same data, so differencing and transformations must be fixed before comparing them.

**Unit-root asymptotics.** Under the null of a random walk, the least-squares estimate of $\phi$ in $X_t=\phi X_{t-1}+\epsilon_t$ converges at rate $n$, not $\sqrt n$ (**superconsistency**), and $n(\hat\phi-1)$ converges to a functional of Brownian motion, $\big(W(1)^2-1\big)/\big(2\int_0^1W(r)^2dr\big)$ without an intercept, which is skewed to the left. The $t$-statistic of $\gamma=\phi-1$ in the Dickey–Fuller regression has a nonstandard limit too, with a 5% critical value of about $-2.86$ when an intercept is included, far from the normal $-1.645$; using normal critical values rejects a true unit root far too often. The deterministic terms matter because the limit depends on them. **Cointegration**: if $y_t$ and $x_t$ are integrated and $y_t-\beta x_t$ is stationary, least squares on the levels estimates $\beta$ superconsistently (the Engle–Granger first step), the residuals are tested for a unit root against critical values that account for the estimated $\beta$, and the **error-correction model** $\Delta y_t=c+a\Delta x_t+\lambda(y_{t-1}-\beta x_{t-1})+e_t$ with $\lambda<0$ describes how deviations from the long-run relation are corrected. With more than two series, Johansen's procedure estimates the number of cointegrating relations from the eigenvalues of a reduced-rank regression.

### Laboratory: small-sample bias, order selection and the Dickey–Fuller distribution

Over 4,000 simulated series, the least-squares AR(1) bias was $-0.0502$ at $\phi=0.5,n=50$ (Kendall $-0.0500$), $-0.0812$ at $\phi=0.9,n=50$ (Kendall $-0.0740$, less accurate near the unit root) and $-0.0184$ at $\phi=0.9,n=200$ (Kendall $-0.0185$). For a true AR(2), AIC chose order 2 in 65% of 300 series of length 100 and overfitted in 31%; with length 2,000 it chose correctly in 79% and still overfitted in 21%, while BIC chose correctly in 82% and 99% and overfitted in 4% and 1%. For random walks of length 100 and 500, the 5% quantile of the Dickey–Fuller $t$-statistic was $-2.87$ and $-2.84$, and the normal critical value rejected the true unit root in 45% and 46% of series; the 5% quantile of $n(\hat\phi-1)$ was $-13.5$ and $-14.1$, stable across $n$ as superconsistency implies. For a cointegrated pair with slope 2, the levels regression estimated 1.993, the residuals had AR coefficient 0.608, and the error-correction coefficient was $-0.390$.

```python
def chapter53_estimation_unitroot_lab():
    import numpy as np
    rng = np.random.default_rng(5302)
    def ar_sim(phis, n, burn=200):
        x = np.zeros(n + burn); e = rng.normal(size=n + burn)
        for t in range(len(phis), n + burn): x[t] = sum(p * x[t - 1 - i] for i, p in enumerate(phis)) + e[t]
        return x[burn:]
    # Small-sample bias of the AR(1) least-squares estimate (with intercept): about -(1 + 3 phi) / n.
    for phi, n in ((0.5, 50), (0.9, 50), (0.9, 200)):
        est = []
        for _ in range(4000):
            x = ar_sim([phi], n); X = np.c_[np.ones(n - 1), x[:-1]]; est.append(np.linalg.lstsq(X, x[1:], rcond=None)[0][1])
        print(f"phi={phi}, n={n}: mean bias {np.mean(est) - phi:+.4f}; Kendall approximation {-(1 + 3 * phi) / n:+.4f}")
    # Order selection for an AR(2): AIC vs BIC over p = 0..6.
    def select(x, pmax=6):
        n = len(x); crit = {"AIC": [], "BIC": []}
        for p in range(pmax + 1):
            y = x[pmax:]; X = np.c_[np.ones(len(y))] if p == 0 else np.c_[np.ones(len(y)), np.column_stack([x[pmax - i:-i] for i in range(1, p + 1)])]
            r = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]; ll = -0.5 * len(y) * np.log(r @ r / len(y))
            crit["AIC"].append(-2 * ll + 2 * (p + 1)); crit["BIC"].append(-2 * ll + np.log(len(y)) * (p + 1))
        return {k: int(np.argmin(v)) for k, v in crit.items()}
    for n in (100, 2000):
        picks = [select(ar_sim([0.5, -0.3], n)) for _ in range(300)]
        print(f"n={n}: AIC picks the true order 2 in {np.mean([p['AIC'] == 2 for p in picks]):.2f}, overfits in "
              f"{np.mean([p['AIC'] > 2 for p in picks]):.2f}; BIC true {np.mean([p['BIC'] == 2 for p in picks]):.2f}, overfits {np.mean([p['BIC'] > 2 for p in picks]):.2f}")
    # Dickey-Fuller: the t-statistic of gamma in dX = a + gamma X_{t-1} + e under a random walk is not normal.
    for n in (100, 500):
        tstats, scaled = [], []
        for _ in range(4000):
            x = np.cumsum(rng.normal(size=n)); dx = np.diff(x); X = np.c_[np.ones(n - 1), x[:-1]]
            b = np.linalg.lstsq(X, dx, rcond=None)[0]; r = dx - X @ b
            se = np.sqrt(r @ r / (n - 3) * np.linalg.inv(X.T @ X)[1, 1]); tstats.append(b[1] / se); scaled.append(n * b[1])
        tstats = np.array(tstats)
        print(f"random walk, n={n}: 5% quantile of the DF t-statistic {np.quantile(tstats, 0.05):.2f} (normal -1.645); "
              f"rejection rate at -1.645 {np.mean(tstats < -1.645):.2f}; 5% quantile of n*(phi_hat - 1) {np.quantile(scaled, 0.05):.1f}")
    # Engle-Granger: y and x share a stochastic trend; the levels regression residual is stationary, and the ECM adjusts.
    n = 500; trend = np.cumsum(rng.normal(size=n))
    x = trend + rng.normal(0, 0.5, n); u = np.zeros(n)
    for t in range(1, n): u[t] = 0.6 * u[t - 1] + rng.normal(0, 0.5)
    y = 2.0 * x + u
    beta = np.linalg.lstsq(np.c_[np.ones(n), x], y, rcond=None)[0]; resid = y - np.c_[np.ones(n), x] @ beta
    dr = np.diff(resid); g = np.linalg.lstsq(np.c_[np.ones(n - 1), resid[:-1]], dr, rcond=None)[0][1]
    ecm = np.linalg.lstsq(np.c_[np.ones(n - 1), np.diff(x), resid[:-1]], np.diff(y), rcond=None)[0]
    print(f"Engle-Granger: cointegrating slope {beta[1]:.3f} (true 2); residual AR coefficient {1 + g:.3f}; "
          f"error-correction coefficient {ecm[2]:+.3f} (negative: deviations are corrected)")
chapter53_estimation_unitroot_lab()
```

## Vector autoregressions, Granger causality and impulse responses

A **VAR($p$)** models a vector series as $z_t=c+\sum_{i=1}^pA_iz_{t-i}+u_t$ with innovation covariance $\Sigma$. It is stable when all eigenvalues of the companion matrix lie inside the unit circle (for a VAR(1), the eigenvalues of $A_1$). Each equation can be estimated by least squares separately, which is efficient because all equations share regressors. Parameters grow as $pk^2$ for $k$ series, so larger systems use shrinkage (Bayesian VARs with Minnesota priors) or factor structure.

**Granger causality** is predictive, not causal: $x$ Granger-causes $y$ if past $x$ improves the prediction of $y$ given past $y$, tested by an $F$-test that the coefficients of lagged $x$ in the $y$ equation are zero (Granger, 1969). A confounder that drives both series, or a variable omitted from the system, produces Granger causality without any causal link, and a relation faster than the sampling interval appears as contemporaneous correlation of innovations rather than as lagged prediction. Chapter 4 treats causal identification.

**Impulse responses** trace the effect of a shock: the response at horizon $h$ is the coefficient matrix of the moving-average representation $z_t=\sum_h\Psi_hu_{t-h}$, $\Psi_h=A_1^h$ for a VAR(1). Because innovations are correlated, a "shock to $x$ alone" is not defined until the innovations are orthogonalised, usually by the Cholesky factor $L$ of $\Sigma$, giving responses $\Psi_hL$. The Cholesky factor depends on the ordering of variables: the variable placed first may affect all others contemporaneously, the last affects none. Different orderings give different responses whenever $\Sigma$ is not diagonal, and the ordering is an identifying assumption that must be argued from timing or economics (Sims, 1980).

### Laboratory: a VAR, Granger tests and ordering-dependent responses

A bivariate VAR(1) in which $x$ drives $y$ (eigenvalues 0.3 and 0.5) and the innovations have correlation 0.5 was simulated for 600 steps; least squares estimated the coefficient matrix as $[[0.543,-0.037],[0.385,0.293]]$ against $[[0.5,0],[0.4,0.3]]$. The Granger test of $x\to y$ gave $F=80.48$, $p=3.8\times10^{-18}$, and of $y\to x$ gave $F=0.72$, $p=0.397$. A unit orthogonalised shock to $x$ moved $(x,y)$ on impact by $(1.028,0.491)$ with $x$ ordered first and by $(0.892,0.0)$ with $y$ first; after two steps the responses were $(0.273,0.366)$ and $(0.25,0.287)$.

```python
def chapter53_var_lab():
    import numpy as np
    from scipy import stats
    rng = np.random.default_rng(5303)
    # Bivariate VAR(1): x drives y, y does not drive x; correlated innovations.
    A = np.array([[0.5, 0.0], [0.4, 0.3]]); Sig = np.array([[1.0, 0.5], [0.5, 1.0]])
    print("VAR(1) stable: eigenvalues of A", np.round(np.linalg.eigvals(A), 3))
    n = 600; L = np.linalg.cholesky(Sig); z = np.zeros((n + 100, 2))
    for t in range(1, n + 100): z[t] = A @ z[t - 1] + L @ rng.normal(size=2)
    z = z[100:]
    Y, X = z[1:], np.c_[np.ones(n - 1), z[:-1]]
    B = np.linalg.lstsq(X, Y, rcond=None)[0]; print("estimated A:", np.round(B[1:].T, 3).tolist())
    def granger(cause, effect):                                     # F-test of excluding the cause's lag
        y = z[1:, effect]; full = np.c_[np.ones(n - 1), z[:-1, effect], z[:-1, cause]]; red = full[:, :2]
        rss = lambda M: np.sum((y - M @ np.linalg.lstsq(M, y, rcond=None)[0]) ** 2)
        F = (rss(red) - rss(full)) / (rss(full) / (n - 1 - 3)); return F, stats.f.sf(F, 1, n - 4)
    for c, e, name in ((0, 1, "x -> y"), (1, 0, "y -> x")):
        F, p = granger(c, e); print(f"Granger test {name}: F = {F:.2f}, p = {p:.3g}")
    # Impulse responses to orthogonalised shocks depend on the Cholesky ordering when innovations are correlated.
    U = Y - X @ B; S_hat = np.cov(U.T)
    for order in ((0, 1), (1, 0)):
        P = np.eye(2)[list(order)]; Lc = P.T @ np.linalg.cholesky(P @ S_hat @ P.T) @ P
        irf = [np.linalg.matrix_power(B[1:].T, h) @ Lc for h in range(4)]
        print(f"ordering {'x first' if order == (0, 1) else 'y first'}: impact of a unit x-shock on (x, y) "
              f"{np.round(irf[0][:, 0], 3).tolist()}, after 2 steps {np.round(irf[2][:, 0], 3).tolist()}")
chapter53_var_lab()
```

## Exponential smoothing as a state-space model, damped trends and Theta

The ETS framework writes each smoothing method as a **single-source-of-error** state-space model, in which one innovation $\epsilon_t$ drives both the observation and the state updates. Holt's additive-trend method is ETS(A,A,N):

```math
y_t=\ell_{t-1}+b_{t-1}+\epsilon_t,\qquad\ell_t=\ell_{t-1}+b_{t-1}+\alpha\epsilon_t,\qquad b_t=b_{t-1}+\beta\epsilon_t,
```

with $\epsilon_t$ the one-step forecast error. Because the model is explicit, the likelihood is a product of innovation densities, parameters and initial states are estimated by maximum likelihood, information criteria choose among error, trend and seasonal forms, and prediction intervals follow from the state recursions (Hyndman et al., 2008). Multiplicative errors make the innovation proportional to the level and yield intervals that widen with it. A **damped trend** multiplies the trend by $\phi<1$ each step, so the $h$-step forecast is $\ell_t+(\phi+\phi^2+\dots+\phi^h)b_t$, which converges to $\ell_t+\phi b_t/(1-\phi)$ instead of growing without bound; damped trends were among the most reliable methods in the M-competitions because long linear extrapolation is rarely right. Holt–Winters adds a seasonal state updated with its own smoothing parameter. The **Theta method** (Assimakopoulos and Nikolopoulos, 2000), which did well in the M3 competition, combines a linear-trend extrapolation with simple exponential smoothing of a "theta line" that doubles the series' local curvature; Hyndman and Billah (2003) showed that its forecasts are those of simple exponential smoothing with a drift equal to half the slope of a linear trend fitted to the data, which explains its success as a well-regularised trend method. STL decomposes a series into trend, seasonal and remainder components with iterated local regressions (Cleveland et al., 1990), a robust preprocessing step for seasonal adjustment before forecasting the adjusted series.

## Multi-step strategies under misspecification, and what a metric's optimum is

**Recursive versus direct, derived.** Suppose the data come from a stationary process with autocorrelations $\rho(h)$, and a forecaster fits an AR(1), estimating $\phi=\rho(1)$. The recursive $h$-step forecast is $\phi^hx_t$, while the direct forecast regresses $x_{t+h}$ on $x_t$, whose population coefficient is $\rho(h)$, the best linear predictor of $x_{t+h}$ from $x_t$. Their normalised mean squared errors are

```math
\mathrm{MSE}_{\mathrm{rec}}(h)=1-2\rho(1)^h\rho(h)+\rho(1)^{2h},\qquad\mathrm{MSE}_{\mathrm{dir}}(h)=1-\rho(h)^2,
```

and the difference is $\big(\rho(h)-\rho(1)^h\big)^2\ge0$: when the one-step model is wrong, iterating it compounds the error, while the direct regression estimates the $h$-step relation it is evaluated on. If the model is correctly specified, $\rho(h)=\rho(1)^h$ and both agree in population; then the recursive forecast is more efficient because it estimates fewer parameters from more informative one-step data, and the direct forecasts' separate models add variance and can be inconsistent across horizons. This is the content of the classical comparison (Chevillon, 2007), and it is why the nonlinear example of the implementation laboratory favours the direct strategy: the gradient-boosted one-step model is not the true dynamics.

**The point forecast a metric asks for.** Squared error is minimised by the mean and absolute error by the median. The mean absolute percentage error asks for something less obvious: minimising $\mathbb E\vert Y-q\vert/Y=\int\vert y-q\vert f(y)/y\thinspace dy$ is an absolute-error problem under the density proportional to $f(y)/y$, so the MAPE-optimal forecast is the **median of that reweighted distribution**, which shifts mass toward small values. For a log-normal $Y$ with parameters $(\mu,\sigma)$, multiplying the density by $1/y$ and completing the square in $\log y$ gives another log-normal with parameters $(\mu-\sigma^2,\sigma)$, so the MAPE-optimal forecast is $e^{\mu-\sigma^2}$, below the median $e^\mu$ and the mean $e^{\mu+\sigma^2/2}$. A model selected or trained by MAPE therefore under-forecasts systematically, by a factor $e^{-\sigma^2}$ relative to the median, which is the precise version of the asymmetry described earlier.

### Laboratory: misspecified multi-step forecasts and the MAPE optimum

For an AR(2) with coefficients $(0.5,0.35)$ forecast by an AR(1), the simulated normalised MSEs of the recursive and direct forecasts at horizons 1, 2, 4 and 6 were 0.407/0.407, 0.477/0.457, 0.715/0.663 and 0.851/0.787, against the formulas' 0.408/0.408, 0.481/0.460, 0.720/0.669 and 0.854/0.791. For a log-normal with $\mu=1$, $\sigma=0.6$, the grid minimiser of the empirical MAPE was 1.900 against $e^{\mu-\sigma^2}=1.896$, compared with a median of 2.718 and a mean of 3.254.

```python
def chapter53_multistep_mape_lab():
    import numpy as np
    rng = np.random.default_rng(5304)
    # True process AR(2); a misspecified AR(1) used recursively (phi^h) vs directly (regress x_{t+h} on x_t).
    p1, p2 = 0.5, 0.35
    rho = [1.0, p1 / (1 - p2)]
    for h in range(2, 8): rho.append(p1 * rho[-1] + p2 * rho[-2])
    n = 200000; x = np.zeros(n); e = rng.normal(size=n)
    for t in range(2, n): x[t] = p1 * x[t - 1] + p2 * x[t - 2] + e[t]
    x = x[1000:]; var = x.var()
    phi_hat = (x[:-1] @ x[1:]) / (x[:-1] @ x[:-1])
    rows = []
    for h in (1, 2, 4, 6):
        direct = (x[:-h] @ x[h:]) / (x[:-h] @ x[:-h])
        mse_rec = np.mean((x[h:] - phi_hat ** h * x[:-h]) ** 2) / var; mse_dir = np.mean((x[h:] - direct * x[:-h]) ** 2) / var
        theory_rec = 1 - 2 * rho[1] ** h * rho[h] + rho[1] ** (2 * h); theory_dir = 1 - rho[h] ** 2
        rows.append(f"h={h}: recursive {mse_rec:.3f} (theory {theory_rec:.3f}), direct {mse_dir:.3f} (theory {theory_dir:.3f})")
    print("normalised MSE with a misspecified AR(1):", "; ".join(rows))
    # The MAPE-optimal point forecast is the median of the distribution with density proportional to f(y)/y.
    mu, s = 1.0, 0.6
    y = rng.lognormal(mu, s, 400000); grid = np.linspace(0.5, 4, 1401)
    mape = [np.mean(np.abs(y - q) / y) for q in grid]
    print(f"lognormal(mu={mu}, sigma={s}): MAPE-optimal forecast {grid[int(np.argmin(mape))]:.3f}, formula exp(mu - sigma^2) "
          f"{np.exp(mu - s * s):.3f}; median {np.exp(mu):.3f}; mean {np.exp(mu + s * s / 2):.3f}")
chapter53_multistep_mape_lab()
```

## Hierarchical reconciliation derived, and intermittent demand

**MinT.** Let the base forecasts of all series in a hierarchy be $\hat y$, with summing matrix $S$ mapping bottom-level series to all levels. A linear reconciliation computes bottom-level forecasts $G\hat y$ and aggregates them, $\tilde y=SG\hat y$, which is coherent by construction. If the base forecasts are unbiased, the reconciled forecasts are unbiased for every possible bottom-level mean exactly when $SGS=S$, equivalently $GS=I$. The reconciled errors then have covariance $SGWG^\top S^\top$, where $W$ is the covariance of the base-forecast errors. Wickramasuriya, Athanasopoulos and Hyndman (2019) minimised the trace of this covariance subject to $GS=I$ and obtained

```math
G=(S^\top W^{-1}S)^{-1}S^\top W^{-1},
```

the generalised least-squares projection onto the coherent subspace: reconciliation regresses the base forecasts on $S$ with error covariance $W$. With $W=I$ it is OLS reconciliation; with a diagonal $W$ of error variances it is weighted least squares; MinT uses the full covariance, in practice a sample covariance of in-sample one-step errors shrunk toward its diagonal because the full matrix is poorly estimated for large hierarchies. The derivation assumes unbiased base forecasts and a stable $W$; biased base forecasts stay biased after projection.

**Croston's bias.** Croston's method smooths nonzero demand sizes $z$ and inter-demand intervals $q$ separately with exponential smoothing and forecasts the demand rate $\hat z/\hat q$. Even if $\hat z$ and $\hat q$ were unbiased for the mean size and mean interval, $\mathbb E[1/\hat q]>1/\mathbb E[\hat q]$ by Jensen's inequality, so the rate is biased upward. Syntetos and Boylan (2005) derived the approximate correction factor $1-\alpha/2$ for smoothing constant $\alpha$ (the SBA method). TSB (Teunter, Syntetos and Babai, 2011) instead smooths the probability of demand occurring every period, which also lets the forecast decay when an item becomes obsolete, something Croston's method cannot do because it updates only when demand occurs.

### Laboratory: reconciliation variances and Croston's bias

For a two-level hierarchy whose base-forecast errors (total, A, B) have variances 4, 1 and 0.25 and positive correlations, the error variances were $(3.984,1.002,0.25)$ for the incoherent base forecasts (trace 5.235), $(2.619,1.16,0.575)$ after OLS reconciliation (trace 4.354), $(1.727,1.021,0.26)$ after WLS (trace 3.008) and $(1.642,0.986,0.249)$ after MinT (trace 2.877), with the unbiasedness condition $SGS=S$ checked for each. OLS made the bottom-level forecast B worse, because it treats the noisy total as being as informative as B. For demand occurring with probability 0.2 and exponential sizes of mean 5 (true mean rate 1.000), Croston's forecast with $\alpha=0.2$ averaged 1.095 and the SBA-corrected forecast 0.985.

```python
def chapter53_hierarchy_intermittent_lab():
    import numpy as np
    rng = np.random.default_rng(5305)
    # Reconciliation of total = A + B. Base-forecast errors: unbiased, correlated, very different variances.
    S = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    W = np.array([[4.0, 1.0, 0.5], [1.0, 1.0, 0.2], [0.5, 0.2, 0.25]])        # covariance of (total, A, B) base errors
    def projector(Wm):
        Wi = np.linalg.inv(Wm); G = np.linalg.solve(S.T @ Wi @ S, S.T @ Wi); return S @ G, G
    errs = rng.multivariate_normal(np.zeros(3), W, 200000)                    # truth is 0, so errors = base forecasts
    for name, Wm in (("base (incoherent)", None), ("OLS (W = I)", np.eye(3)), ("WLS (diagonal of W)", np.diag(np.diag(W))), ("MinT (full W)", W)):
        if Wm is None: e = errs
        else:
            P, G = projector(Wm); e = errs @ P.T
            assert np.allclose(S @ G @ S, S)                                   # SGS = S: unbiased reconciliation
        print(f"{name:22s}: error variances (total, A, B) {np.round(e.var(0), 3).tolist()}, trace {e.var(0).sum():.3f}")
    # Croston's method is biased upward; the Syntetos-Boylan correction multiplies by (1 - alpha/2).
    p, mean_size, alpha, n = 0.2, 5.0, 0.2, 400000
    occur = rng.random(n) < p; sizes = rng.exponential(mean_size, n)
    z_hat, q_hat, since, fc = mean_size, 1 / p, 0, []
    for t in range(n):
        since += 1
        if occur[t]:
            z_hat = alpha * sizes[t] + (1 - alpha) * z_hat; q_hat = alpha * since + (1 - alpha) * q_hat; since = 0
        fc.append(z_hat / q_hat)
    fc = np.array(fc[1000:])
    print(f"true mean demand per period {p * mean_size:.3f}; Croston average forecast {fc.mean():.3f}; "
          f"SBA (x {1 - alpha / 2}) {fc.mean() * (1 - alpha / 2):.3f}")
chapter53_hierarchy_intermittent_lab()
```

## Change detection and online coverage guarantees

**CUSUM from the likelihood ratio.** To detect a change in the mean of unit-variance Gaussian data from 0 to $\delta$, the log-likelihood ratio of one observation is $\delta x_t-\delta^2/2$, proportional to $x_t-\delta/2$. Page's CUSUM accumulates it with a reset at zero, $S_t=\max(0,S_{t-1}+x_t-\delta/2)$, and alarms when $S_t>h$: the statistic is the largest log-likelihood ratio of "a change happened at some time $\tau\le t$" against "no change", maximised over $\tau$. The threshold trades the in-control average run length (the mean time to a false alarm), which grows roughly exponentially in $h$, against the detection delay, which grows roughly linearly in $h$ and inversely with the Kullback–Leibler divergence $\delta^2/2$ between the two regimes; CUSUM is optimal in Lorden's minimax sense for this trade-off (Lorden, 1971; Moustakides, 1986). **Bayesian online change-point detection** (Adams and MacKay, 2007) maintains a posterior over the run length since the last change, updating it with a hazard function and the predictive probability of the new observation under each run length, which handles unknown post-change parameters with conjugate models. Thresholds must account for thousands of monitored series (Chapter 4), and published anomaly-detection benchmarks deserve suspicion: Wu and Keogh (2020) argued that most exemplars in popular benchmarks suffer from at least one of four flaws, making many published comparisons unreliable, and released the UCR anomaly archive (from the abstract).

**Why adaptive conformal inference keeps its coverage.** ACI updates its target miscoverage by $`\alpha_{t+1}=\alpha_t+\gamma(\alpha-\mathrm{err}_t)`$. Summing over $t=1,\dots,T$ gives $`\alpha_{T+1}-\alpha_1=\gamma\big(T\alpha-\sum_t\mathrm{err}_t\big)`$. The sequence $\alpha_t$ cannot leave $[-\gamma,1+\gamma]$: when $\alpha_t<0$ the interval is the whole line, so $`\mathrm{err}_t=0`$ and $\alpha_t$ increases, and when $\alpha_t>1$ the interval is empty, so $`\mathrm{err}_t=1`$ and it decreases. Hence

```math
\Big\vert\frac1T\sum_{t=1}^T\mathrm{err}_t-\alpha\Big\vert\le\frac{\max(\alpha_1,1-\alpha_1)+\gamma}{\gamma T},
```

for any data sequence whatsoever (Gibbs and Candès, 2021). The guarantee is about the long-run average; it says nothing about coverage within a regime or conditional on features, and a large $\gamma$ buys faster adaptation at the price of jumpy interval widths. Conformal PID control (Angelopoulos, Candès and Tibshirani, 2023) adds integral and model-based ("scorecasting") terms to anticipate systematic errors from seasonality and trends, with guarantees that, per the authors' abstract, simplify and strengthen the earlier analyses.

### Laboratory: CUSUM run lengths and the ACI bound

For a one-standard-deviation shift, CUSUM with $h=3$ had an in-control average run length of 107 and a detection delay of 6.5 steps; with $h=5$, 906 and 10.4: raising the threshold multiplied the false-alarm interval by about eight and added four steps of delay. ACI with $\alpha=0.1$ and $\gamma=0.01$ on 20,000 heavy-tailed scores with regime switches had long-run miscoverage 0.0999, a deviation of 0.0001 against the bound 0.0046.

```python
def chapter53_detection_conformal_lab():
    import numpy as np
    rng = np.random.default_rng(5306)
    # CUSUM for a mean shift from 0 to delta (unit variance): S_t = max(0, S_{t-1} + x_t - delta/2), alarm at S_t > h.
    delta = 1.0
    def run_length(shift_at, h, n_max=20000):
        S = 0.0; x = rng.normal(size=n_max); x[shift_at:] += delta
        for t in range(n_max):
            S = max(0.0, S + x[t] - delta / 2)
            if S > h: return t
        return n_max
    for h in (3.0, 5.0):
        arl0 = np.mean([run_length(10**9, h) for _ in range(200)])
        delay = np.mean([run_length(0, h) for _ in range(2000)]) + 1
        print(f"CUSUM h={h}: false-alarm run length (in control) {arl0:.0f}; detection delay after a 1-sd shift {delay:.1f}")
    # Adaptive conformal inference: |mean error rate - alpha| <= (max(alpha_1, 1 - alpha_1) + gamma) / (gamma T), for any data.
    alpha, gamma, T = 0.1, 0.01, 20000
    scores = np.abs(rng.standard_cauchy(T)) * np.where(np.arange(T) % 3000 < 1500, 1.0, 5.0)   # heavy tails and regime switches
    a, errs, hist = alpha, [], list(np.abs(rng.standard_cauchy(200)))
    for t in range(T):
        q = np.inf if a <= 0 else (0.0 if a >= 1 else np.quantile(hist[-500:], 1 - a))
        err = float(scores[t] > q); errs.append(err); a += gamma * (alpha - err); hist.append(scores[t])
    bound = (max(alpha, 1 - alpha) + gamma) / (gamma * T)
    print(f"ACI: long-run miscoverage {np.mean(errs):.4f} (target {alpha}); |difference| {abs(np.mean(errs) - alpha):.4f} <= bound {bound:.4f}")
chapter53_detection_conformal_lab()
```

## Global, deep and foundation forecasters: mechanisms and evidence

**Why global models work.** Montero-Manso and Hyndman (2020) formalised local (one model per series) and global (one function for all series) forecasting and showed that global methods are not more restrictive: both can produce the same forecasts without assumptions about the similarity of the series, and they derived basic generalisation bounds comparing the two (from the abstract). The practical consequence is that a global model's complexity should grow with the total amount of data across series, while a local model's is limited by the length of each series, which is why global gradient-boosted models and networks win on collections of many short series.

**Deep forecasters.** DeepAR (Salinas et al., 2017) is an autoregressive RNN that outputs likelihood parameters per step, scales each series by its mean so that one network serves series of very different magnitudes, and forecasts by ancestral sampling. N-BEATS and N-HiTS stack fully connected blocks that each output a partial backcast and forecast, optionally constrained to polynomial and Fourier bases; N-HiTS pools inputs at multiple rates to cover long horizons cheaply. PatchTST (Nie et al., 2022) splits each univariate channel into patches used as tokens and shares one Transformer across channels (**channel independence**), which, per its abstract, retains local semantics, cuts attention cost and lets the model attend to longer histories. DLinear (Zeng et al., 2022) questioned whether Transformers suit the problem at all: a one-layer linear model outperformed the then-published Transformer forecasters on nine long-horizon benchmarks, often by a large margin (from the abstract). iTransformer inverts the tokenisation, using each variate's whole history as a token so that attention models cross-variate dependence. **Reversible instance normalisation**, subtracting each input window's mean and dividing by its standard deviation before the network and restoring them afterwards, removes level shifts between training and test windows and is a large part of these models' robustness (Kim et al., 2022).

**Foundation models.** Chronos (Ansari et al., 2024) tokenises values by scaling and quantisation into a fixed vocabulary and trains T5-family language models with cross-entropy, adding Gaussian-process synthetic data; in a 42-dataset benchmark it significantly outperformed other methods on datasets in its training corpus and was comparable, occasionally superior, zero-shot on new ones (from the abstract). TimesFM (Das et al., 2023) is a patched decoder-only model whose zero-shot accuracy approaches dataset-specific supervised models (from the abstract). The 2025 generation added covariates and multivariate structure: Chronos-2 (Ansari et al., 2025) uses group attention to share information within groups of related series, variates or covariates, trained on synthetic multivariate data, and reports state-of-the-art results on fev-bench, GIFT-Eval and Chronos Benchmark II; Moirai 2.0 (Liu et al., 2025) replaced its predecessor's masked encoder and mixture outputs with a decoder-only quantile model and reports that performance plateaus with parameter count and declines at longer horizons; TiRex (Auer et al., 2025) builds on xLSTM to retain state tracking; Toto (Cohen et al., 2025) targets observability data and introduces the BOOM benchmark (all from the abstracts). Evaluation has matured with them: GIFT-Eval (Aksu et al., 2024) spans 23 datasets and 144,000 series with a non-leaking pretraining corpus, and fev-bench (Shchur et al., 2025) has 100 tasks, 46 with covariates, and reports win rates and skill scores with bootstrapped confidence intervals (from the abstracts). Large language models repurposed for forecasting fared poorly under ablation: Tan et al. (2024) found that removing the language model or replacing it with a basic attention layer did not degrade, and usually improved, three popular LLM-based forecasters (from the abstract).

## Research state, 2024–2026

Zero-shot foundation models are now strong baselines for univariate and, since 2025, covariate-informed forecasting, and they have moved evaluation toward many-dataset benchmarks with confidence intervals and leakage-controlled pretraining corpora. Three cautions remain the substance of interviews. Pretraining corpora overlap public benchmarks, so zero-shot claims need the benchmark's leakage controls. Aggregate win rates hide domains where simple statistical models or a tuned global gradient-boosted model still win, especially with strong covariates, intermittency or decision-specific losses. And forecast accuracy is not decision quality: hierarchical coherence, quantile calibration under shift (the ACI and PID guarantees above), censored demand and the cost asymmetry of the decision determine whether a better metric translates into better outcomes (Chapter 84).

## Implementation laboratory

```python
import numpy as np, math
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold
rng = np.random.default_rng(0)

# 1. AR(2): Yule-Walker vs OLS estimates; ACF of AR(1); random walk variance growth.
phi = np.array([0.6, -0.3]); n = 5000; x = np.zeros(n)
for t in range(2, n): x[t] = phi[0] * x[t - 1] + phi[1] * x[t - 2] + rng.normal()
def acov(x, h): x = x - x.mean(); return np.dot(x[:len(x) - h], x[h:]) / len(x)
g = np.array([acov(x, h) for h in range(3)])
yw = np.linalg.solve(np.array([[g[0], g[1]], [g[1], g[0]]]), g[1:])
ols = np.linalg.lstsq(np.c_[x[1:-1], x[:-2]], x[2:], rcond=None)[0]
print("AR(2) true", phi, "| Yule-Walker", yw.round(3), "| OLS", ols.round(3))
rw = np.cumsum(rng.normal(size=(2000, 400)), axis=1)
print("random walk variance at t=100, 400:", rw[:, 99].var().round(1), rw[:, 399].var().round(1), "(theory 100, 400)")
a, b = np.cumsum(rng.normal(size=(500, 300)), 1), np.cumsum(rng.normal(size=(500, 300)), 1)
r2 = [np.corrcoef(a[i], b[i])[0, 1] ** 2 for i in range(500)]
print(f"spurious regression of independent random walks: median R^2 {np.median(r2):.2f}; differenced: {np.median([np.corrcoef(np.diff(a[i]), np.diff(b[i]))[0, 1] ** 2 for i in range(500)]):.4f}")

# 2. Leakage: random K-fold vs rolling-origin on a nonstationary series with lag features.
T = 1200; trend = np.cumsum(rng.normal(0.02, 0.3, T)); season = 2 * np.sin(2 * np.pi * np.arange(T) / 50)
y = trend + season + rng.normal(0, 0.5, T)
L = 10; X = np.stack([y[t - L:t] for t in range(L, T)]); Y = y[L:]; tidx = np.arange(L, T)
X = np.c_[X, tidx]                                                                    # a time index feature invites interpolation
def fit_score(tr, te):
    m = GradientBoostingRegressor(n_estimators=200, max_depth=3, random_state=0).fit(X[tr], Y[tr])
    return np.mean(np.abs(m.predict(X[te]) - Y[te]))
kf = [fit_score(tr, te) for tr, te in KFold(5, shuffle=True, random_state=0).split(X)]
ro = [fit_score(np.arange(0, s), np.arange(s, s + 100)) for s in (600, 700, 800, 900, 1000)]
naive = [np.mean(np.abs(Y[s:s + 100] - X[s:s + 100, L - 1])) for s in (600, 700, 800, 900, 1000)]
print(f"MAE: random 5-fold {np.mean(kf):.3f} | rolling-origin {np.mean(ro):.3f} | naive (last value) on the same windows {np.mean(naive):.3f}")

# 3. Recursive vs direct multi-step forecasting on a nonlinear AR series.
T = 3000; z = np.zeros(T)
for t in range(2, T): z[t] = 0.9 * np.tanh(1.8 * z[t - 1]) - 0.4 * z[t - 2] + rng.normal(0, 0.3)
L, H = 5, 10; Xs = np.stack([z[t - L:t] for t in range(L, T - H)]); split = 2000
one = GradientBoostingRegressor(n_estimators=200, max_depth=3, random_state=0).fit(Xs[:split], z[L:T - H][:split])
direct = [GradientBoostingRegressor(n_estimators=200, max_depth=3, random_state=0).fit(Xs[:split], z[L + h:T - H + h][:split]) for h in range(H)]
rec_err, dir_err = np.zeros(H), np.zeros(H)
test_idx = range(split, len(Xs), 7)
for i in test_idx:
    hist = list(Xs[i])
    for h in range(H):
        p = one.predict(np.array(hist[-L:])[None])[0]; rec_err[h] += abs(p - z[L + i + h]); hist.append(p)
        dir_err[h] += abs(direct[h].predict(Xs[i][None])[0] - z[L + i + h])
k = len(test_idx)
print("MAE by horizon  recursive:", (rec_err / k).round(3)[[0, 2, 5, 9]], " direct:", (dir_err / k).round(3)[[0, 2, 5, 9]], "(h = 1, 3, 6, 10)")

# 4. The pinball loss is minimized at the quantile; Gaussian CRPS closed form vs samples.
s = rng.lognormal(0, 1, 100_000); grid = np.linspace(0.1, 10, 2000)
for tau in (0.1, 0.5, 0.9):
    losses = [np.mean(np.where(s >= q, tau * (s - q), (1 - tau) * (q - s))) for q in grid]
    print(f"tau={tau}: argmin pinball {grid[int(np.argmin(losses))]:.3f}, empirical quantile {np.quantile(s, tau):.3f}")
mu, sd, yv = 1.0, 2.0, 2.5; zz = (yv - mu) / sd
crps_closed = sd * (zz * (2 * stats.norm.cdf(zz) - 1) + 2 * stats.norm.pdf(zz) - 1 / math.sqrt(math.pi))
Xa, Xb = rng.normal(mu, sd, 400_000), rng.normal(mu, sd, 400_000)
print(f"Gaussian CRPS closed form {crps_closed:.4f}, sample estimate {np.mean(np.abs(Xa - yv)) - 0.5 * np.mean(np.abs(Xa - Xb)):.4f}")
print("MAPE for y=100: forecast 50 ->", abs(100 - 50) / 100, "; forecast 150 ->", abs(100 - 150) / 100, "; forecast 250 ->", abs(100 - 250) / 100)

# 5. Hierarchical reconciliation (OLS, W = I): total = A + B; incoherent base forecasts become coherent.
S = np.array([[1, 1], [1, 0], [0, 1]]); yhat = np.array([105.0, 60.0, 50.0])         # total, A, B (60 + 50 != 105)
Pm = S @ np.linalg.solve(S.T @ S, S.T); ytil = Pm @ yhat
print("reconciled (total, A, B):", ytil.round(3), "coherent:", np.isclose(ytil[0], ytil[1] + ytil[2]))

# 6. Split conformal intervals: coverage under exchangeable noise vs under a variance shift; adaptive conformal.
res_cal = np.abs(rng.normal(0, 1, 500)); alpha = 0.1
qhat = np.sort(res_cal)[int(np.ceil((len(res_cal) + 1) * (1 - alpha))) - 1]
print(f"split conformal coverage, same distribution: {np.mean(np.abs(rng.normal(0, 1, 20000)) <= qhat):.3f}; "
      f"after the noise sd doubles: {np.mean(np.abs(rng.normal(0, 2, 20000)) <= qhat):.3f}")
at, gam, cover = alpha, 0.01, []
hist_res = list(res_cal)
for t in range(5000):
    sdt = 1.0 if t < 2500 else 2.0; r = abs(rng.normal(0, sdt))
    q = np.quantile(hist_res[-500:], min(max(1 - at, 0), 1)); err = float(r > q); cover.append(1 - err)
    at = at + gam * (alpha - err); hist_res.append(r)
print(f"adaptive conformal: coverage before shift {np.mean(cover[:2500]):.3f}, after shift {np.mean(cover[2500:]):.3f} (target 0.90)")
```

**Measured results.** On 5,000 samples of an AR(2) process with $\phi=(0.6,-0.3)$, Yule–Walker and OLS both estimated $(0.599,-0.292)$. Random-walk variances at $t=100$ and $400$ were 98 and 401, against the theoretical 100 and 400. Regressing independent random walks of length 300 on each other gave a median $R^2$ of 0.18, which is spurious, while their differences gave 0.0015. The leakage experiment shows the trap concretely. A gradient-boosted model with 10 lags and a time-index feature had an MAE of 0.602 under shuffled 5-fold cross-validation. Under rolling-origin evaluation its MAE was 1.012, worse than the naive last-value forecast's 0.655 on the same windows. Shuffled folds let the trees interpolate the trend between neighbouring training points, but trees cannot extrapolate a trend beyond the range seen in training, so the time feature that helped under shuffling hurt in genuine forecasting. On the nonlinear AR series, recursive and direct strategies agreed at horizon 1 (MAE 0.253). Recursive error grew to 0.502 and 0.516 at horizons 6 and 10, while direct error stayed at 0.424 and 0.417. The pinball loss on log-normal samples was minimized within grid resolution at the empirical 0.1, 0.5, and 0.9 quantiles. The closed-form Gaussian CRPS (0.8963) matched the sample estimate (0.8966). For an actual value of 100, forecasts of 50 and 150 both had 50% absolute percentage error, while 250 had 150%. Under-forecasts can never exceed 100%, which is the asymmetry that biases MAPE-optimal forecasts low. OLS reconciliation turned the incoherent forecasts (105, 60, 50) into the coherent (106.67, 58.33, 48.33). Split conformal intervals covered 88.9% of new draws from the calibration distribution, within sampling error of the 90% target. After the noise standard deviation doubled, coverage fell to 57.3%. Adaptive conformal inference with step 0.01 maintained 89.8% coverage before the shift and 90.2% after it.

## Interview questions with model answers

**"Why can't you use random K-fold cross-validation for forecasting?"** It trains on the future and tests on the past. With autocorrelation and lag or time features, the model interpolates between neighbouring training points, so the error estimate is optimistic and does not reflect forecasting. Use rolling-origin evaluation with features computed only from information available at each origin.

**"What is wrong with MAPE?"** It is undefined at zero and can be very large for small targets. It gives the same score to equally large errors on either side of one fixed target. Across targets, it weights each absolute error by $1/|y|$, favoring accuracy on small positive targets. MASE, WAPE and an explicit inventory cost answer different evaluation questions.

**"Recursive or direct multi-step?"** Recursive uses one model but compounds errors and suffers exposure bias. Direct avoids compounding at the cost of one model per horizon and possible inconsistency. Sequence-output models predict all horizons jointly.

**"How do you produce and evaluate probabilistic forecasts?"** Train with pinball losses for quantiles or with a likelihood. Evaluate with CRPS or weighted quantile loss, check calibration with PIT histograms or quantile coverage, and compare sharpness.

**"Your demand forecaster performs well offline but poorly in production. Why?"** Look for leakage (future covariates, revised data, random splits, or full-series scaling), backtest–production mismatches in feature timing, distribution shift, and censored demand from stockouts feeding back into training.

**"How do you make forecasts at the store, region, and national levels consistent?"** Reconcile them: project base forecasts onto the coherent subspace defined by the summing matrix, with OLS or MinT weights, rather than forecasting each level independently.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Time-series questions are frequent in quantitative-research and applied-science interviews (demand, pricing, finance), where the classic traps are non-stationarity, leakage through time, and over-trust in in-sample fit.

**Q1 (stats). "You regress one random walk on another, independent one, and get $R^2=0.5$ with a tiny p-value. What is happening?"** Spurious regression (Granger and Newbold, 1974). Random walks are non-stationary: their variance grows with time and they wander, so two independent walks often trend in similar or opposite directions over a sample, and OLS finds a strong linear relation. The usual $t$-statistics assume stationary, independent errors; here the residuals are themselves a random walk, highly autocorrelated, and the effective sample size is tiny, so significance is wildly overstated: in the laboratory, with 200 observations, a nominal 5% test rejects the null of no relation for 83% of independent pairs, with a median $R^2$ of $0.17$ and many far higher; after differencing, the rejection rate is the nominal 5%. Remedies are to difference the series (regress changes on changes), test for unit roots (augmented Dickey–Fuller), and, when series share a common stochastic trend, use cointegration methods. The same issue arises whenever trending metrics, such as user counts and revenue, are correlated over time.

**Q2 (math). "For an AR(1) process, how does forecast uncertainty grow with the horizon?"** With $x_t=\phi x_{t-1}+\varepsilon_t$, $\vert\phi\vert<1$, and noise variance $\sigma^2$, the $h$-step forecast is $\phi^hx_t$, decaying to the mean, and the forecast error is $\sum_{k=0}^{h-1}\phi^k\varepsilon_{t+h-k}$, with variance $\sigma^2(1-\phi^{2h})/(1-\phi^2)$. It grows with $h$ and approaches the unconditional variance $\sigma^2/(1-\phi^2)$: beyond a few multiples of the correlation time $-1/\ln\vert\phi\vert$, the best forecast is the mean and the interval is as wide as the data's spread. For a random walk ($\phi=1$) the variance is $h\sigma^2$ and grows without bound, so the standard deviation grows like $\sqrt h$. Interviewers use this to check that a candidate expects forecast intervals to widen with the horizon and recognizes as suspicious a model whose intervals do not.

**Q3 (stats). "What baseline must a forecasting model beat, and how do you measure that?"** Naive baselines are hard to beat on many series: the last value (random-walk forecast), the value one season ago (seasonal naive), and simple exponential smoothing. A complex model that does not beat them on a proper backtest has no value. The mean absolute scaled error (MASE) divides the model's mean absolute error by the in-sample mean absolute error of the (seasonal) naive one-step forecast, so MASE below one means better than the naive method, and values are comparable across series of different scales, unlike MAPE (Chapter 11, Q10). Backtests should use a rolling forecast origin: fit on data up to time $t$, forecast $t+1,\dots,t+H$, advance $t$, and average errors by horizon. In the M4 and M5 forecasting competitions, simple methods and their combinations were strong baselines, and the winners of M5 were gradient-boosted trees trained globally across many series, which illustrates that methodology and features matter more than model class.

**Q4 (debugging). "Your forecasting model's backtest error is far below its live error. List the leakage paths."** Features computed with future information: rolling means or standard deviations centred on the target date instead of ending before it, normalization statistics computed over the whole series, target encodings or category statistics computed on all data, and interpolation of missing values using later observations. Data availability: features that are revised later (economic statistics, late-arriving transactions) are used in their final form in the backtest but are only available in preliminary form, or with a delay, at forecast time; the backtest should use the data as it was known at each forecast origin ("as-of" or point-in-time joins). Hyperparameters tuned on the same period used for the backtest. And random cross-validation instead of time-ordered splits (the short questions above). In the laboratory, a centred 20-step rolling mean used as a forecast has a mean absolute error of $0.80$ against $0.85$ for the correctly trailing one, an improvement that is entirely leakage.

**Q5 (math). "Show that simple exponential smoothing is an exponentially weighted average, and say which ARIMA model it corresponds to."** Simple exponential smoothing updates the level $\ell_t=\alpha x_t+(1-\alpha)\ell_{t-1}$ and forecasts $\hat x_{t+h}=\ell_t$ for every horizon. Unrolling, $\ell_t=\alpha\sum_{k\ge0}(1-\alpha)^kx_{t-k}$, so the forecast is a weighted average of past observations with weights decaying geometrically, with effective memory of about $1/\alpha$ observations. It is the optimal forecast for an ARIMA(0,1,1) process, $x_t-x_{t-1}=\varepsilon_t-\theta\varepsilon_{t-1}$, with $\theta=1-\alpha$, a random walk observed with noise. This equivalence explains why exponential smoothing is a strong baseline: many real series behave like a slowly drifting level plus noise. Holt's method adds a trend and Holt–Winters a seasonal component, corresponding to other ARIMA structures, and state-space formulations (ETS) give likelihoods and prediction intervals.

**Q6 (stats). "How do you produce prediction intervals with valid coverage for a forecasting model?"** Model-based intervals assume the model and its noise distribution are correct, which rarely holds. Empirical alternatives use backtest residuals by horizon: take the quantiles of past $h$-step errors and add them to the point forecast, which captures the model's actual error distribution. Quantile regression or quantile loss training (Chapter 7, Q9) learns conditional quantiles directly, including their dependence on features. Conformal prediction gives distribution-free coverage under exchangeability, which time series violate; adaptive conformal inference (Gibbs and Candès, 2021) adjusts the miscoverage level online, raising the interval width after misses, and achieves the target long-run coverage even under distribution shift. Coverage should be checked on a recent holdout by horizon, together with interval width, since wide intervals are easy to make valid and useless for decisions.

**Q7 (stats). "Your augmented Dickey–Fuller test 'rejects a unit root' at the 5% level using a critical value of $-1.645$. What is wrong?"** Under the unit-root null, the regressor $X_{t-1}$ is a random walk, the estimator converges at rate $n$, and the $t$-statistic has a nonstandard, left-skewed limit that depends on the deterministic terms; with an intercept its 5% critical value is about $-2.86$. Using the normal value rejects a true unit root about 45% of the time, as the laboratory measured. Use Dickey–Fuller (MacKinnon) critical values for the chosen deterministic terms, choose the lag length so residuals are white, and pair the test with KPSS, whose null is stationarity, because near-unit-root stationary series are hard to distinguish from random walks in short samples.

**Q8 (math). "When is direct multi-step forecasting better than recursive, and when worse?"** For a fitted AR(1) on data with autocorrelations $\rho(h)$, the recursive forecast uses $\rho(1)^h$ and the direct one the best linear coefficient $\rho(h)$; the recursive MSE exceeds the direct by $(\rho(h)-\rho(1)^h)^2$, zero only when the one-step model is correct. So direct wins under misspecification, and the gap grows with the horizon (0.715 against 0.663 at $h=4$ in the laboratory). Under correct specification both target the same predictor, and recursive is more efficient because it estimates fewer parameters and uses all one-step transitions; direct models also forecast inconsistently across horizons. Multi-output models and recursive models with multi-horizon training losses sit between the two.

**Q9 (math). "Prove that MinT is the best unbiased linear reconciliation, and say when it can make a series worse."** Reconciled forecasts are $SG\hat y$; unbiasedness for all bottom-level means requires $GS=I$; the reconciled error covariance is $SGWG^\top S^\top$; minimising its trace subject to $GS=I$ gives $G=(S^\top W^{-1}S)^{-1}S^\top W^{-1}$, a generalised least-squares projection. Optimality is with respect to the true $W$; with an estimated $W$ (shrinkage is standard) or a misspecified one, individual series can get worse, as OLS reconciliation did for the precise bottom series in the laboratory (variance 0.25 to 0.575). Biased base forecasts are not repaired by any projection.

**Q10 (depth). "Your demand model is chosen by MAPE. What does that do to the forecasts?"** The MAPE-optimal point forecast is the median of the distribution reweighted by $1/y$, which lies below the median; for log-normal demand it is $e^{\mu-\sigma^2}$, a factor $e^{-\sigma^2}$ below the median (1.90 against 2.72 for $\sigma=0.6$ in the laboratory). Selecting models by MAPE therefore rewards systematic under-forecasting, which for inventory means stockouts. Choose the metric from the decision: a quantile loss at the newsvendor critical ratio for stocking, MASE or WAPE for accuracy reporting, and probabilistic scores when the distribution is used.

**Q11 (depth). "How can an online interval method guarantee 90% coverage on data that shift arbitrarily, and what does the guarantee not say?"** Adaptive conformal inference adjusts its miscoverage target by $`\gamma(\alpha-\mathrm{err}_t)`$ after each step; the target stays in $[-\gamma,1+\gamma]$ because infinite intervals never miss and empty ones always do, so summing the updates bounds the average error rate's deviation from $\alpha$ by $(\max(\alpha_1,1-\alpha_1)+\gamma)/(\gamma T)$ for any sequence. It does not guarantee coverage within a regime, for a subgroup, or at a given time, and the intervals may be very wide or jumpy after shifts; the step size trades adaptation speed against stability. In the laboratory, with regime switches and Cauchy scores, the long-run miscoverage was 0.0999 against a bound of 0.0046 on the deviation.

```python
# Checks for the interview answers of this section.
import numpy as np
from scipy import stats
rng = np.random.default_rng(0)

# Q1: spurious regression between independent random walks (n = 200).
rej, r2 = 0, []
for _ in range(2000):
    a = np.cumsum(rng.standard_normal(200)); b = np.cumsum(rng.standard_normal(200))
    res = stats.linregress(b, a); rej += res.pvalue < 0.05; r2.append(res.rvalue ** 2)
print(f"Q1 fraction of 'significant' regressions {rej / 2000:.2f}, median R^2 {np.median(r2):.2f}")
rej_d = np.mean([stats.linregress(np.diff(np.cumsum(rng.standard_normal(200))), np.diff(np.cumsum(rng.standard_normal(200)))).pvalue < 0.05 for _ in range(2000)])
print(f"Q1 after differencing: fraction significant {rej_d:.3f}")

# Q2: AR(1) forecast error variance by horizon.
phi, s2 = 0.8, 1.0
x0 = 2.0; sims = np.full(200_000, x0); out = {}
for h in range(1, 21):
    sims = phi * sims + rng.standard_normal(sims.size)
    if h in (1, 5, 20): out[h] = sims.var()
print("Q2 simulated vs formula:", {h: (round(v, 3), round(s2 * (1 - phi ** (2 * h)) / (1 - phi ** 2), 3)) for h, v in out.items()}, " unconditional:", round(1 / (1 - phi ** 2), 3))

# Q4: a centred rolling mean leaks the future and makes the backtest optimistic.
n = 3000; y = np.cumsum(rng.standard_normal(n)) * 0.1 + rng.standard_normal(n)
def roll(v, w, centred):
    out = np.full(len(v), np.nan)
    for t in range(w, len(v) - w):
        out[t] = v[t - w // 2:t + w // 2 + 1].mean() if centred else v[t - w:t].mean()
    return out
for centred in (True, False):
    f = roll(y, 20, centred); m = ~np.isnan(f); print(f"Q4 centred={centred}: MAE of rolling-mean 'forecast' {np.mean(np.abs(y[m] - f[m])):.3f}")

# Q5: simple exponential smoothing equals an exponentially weighted average.
alpha = 0.3; xs = rng.standard_normal(50); level = xs[0]
for v in xs[1:]: level = alpha * v + (1 - alpha) * level
weights = alpha * (1 - alpha) ** np.arange(49); ewma = np.sum(weights * xs[:0:-1]) + (1 - alpha) ** 49 * xs[0]
print("Q5 SES level vs explicit weighted sum:", round(level, 10), round(ewma, 10))
```

## Exercises

**Exercise 53.1.** For a stationary AR(1) with $\phi=0.8$ and $\sigma^2=1$, compute the variance and $\rho(3)$.

*Solution.* $\gamma(0)=\sigma^2/(1-\phi^2)=1/0.36\approx2.78$, and $\rho(3)=0.8^3=0.512$.

**Exercise 53.2.** Show that simple exponential smoothing's forecast is a geometric weighted average of past observations.

*Solution.* Substituting repeatedly, $\ell_t=\alpha y_t+(1-\alpha)\ell_{t-1}=\alpha\sum_{k=0}^{t-1}(1-\alpha)^ky_{t-k}+(1-\alpha)^t\ell_0$. The weights decay geometrically and sum to 1 together with the initial-level weight.

**Exercise 53.3.** Derive the minimizer of the expected pinball loss.

*Solution.* The expected loss is convex. At $q$ its left derivative is $\Pr(Y< q)-\tau$ and its right derivative is $\Pr(Y\le q)-\tau$. The minimum is attained when the left derivative is nonpositive and the right derivative is nonnegative. For continuous $F$ this reduces to $F(q)=\tau$.

**Exercise 53.4.** A series has seasonal naive in-sample MAE 20, and your model's test MAE is 25. Interpret the MASE.

*Solution.* MASE is $25/20=1.25$: the model's out-of-sample error is 25% worse than the seasonal naive method's in-sample error. That is a warning sign, so compare with seasonal naive's out-of-sample error as well.

**Exercise 53.5.** Write the spectral density of an AR(1) with coefficient $\phi$ and innovation variance $\sigma^2$, and its value at frequencies 0 and $\pi$ for $\phi=0.7$, $\sigma^2=1$.

*Solution.* $f(\omega)=\sigma^2/\big(2\pi(1-2\phi\cos\omega+\phi^2)\big)$. At 0: $1/(2\pi\cdot0.09)\approx1.77$; at $\pi$: $1/(2\pi\cdot2.89)\approx0.055$.

**Exercise 53.6.** A damped-trend forecast has level 100, trend 2 and $\phi=0.9$. What is its limit as $h\to\infty$?

*Solution.* $\ell+\phi b/(1-\phi)=100+0.9\times2/0.1=118$.

**Exercise 53.7.** With $\alpha_1=0.1$, $\gamma=0.005$ and $T=10{,}000$, bound the deviation of ACI's long-run miscoverage from $\alpha=0.1$.

*Solution.* $(0.9+0.005)/(0.005\times10{,}000)=0.0181$.

**Exercise 53.8.** For log-normal demand with $\mu=2$, $\sigma=0.5$, compare the median, the mean and the MAPE-optimal forecast.

*Solution.* Median $e^2\approx7.39$, mean $e^{2.125}\approx8.37$, MAPE-optimal $e^{1.75}\approx5.75$.

**Exercise 53.9.** A promotion calendar shows the final sale price for each day, and backtest errors improve when the next week's prices are included. In production the team sometimes changes prices the night before a promotion. How do you find out whether the gain would survive?

*Solution.* Rebuild each past forecast using the promotion plan as published at its issue time. Keep that plan separate from the prices later enacted. Compare a model using plans, one using only historical prices, and one using final future prices on the same horizons and issue times. The final-price run measures the value of knowing future outcomes of pricing decisions and serves as a diagnostic. Check changed and unchanged plans separately. If past plan versions were never recorded, the historical gain from the plan feature cannot be measured from the final table alone.

## Fundamentals and follow-up

### Forecast evaluation and information dates

**Fundamentals.** A weekly forecast made on Friday uses a rolling average of past weeks. Can it include the current week's final demand if final totals arrive Sunday?

**Follow-up.** Design a backtest for a two-week horizon when observations arrive with a one-week reporting delay.

### Worked solutions

**Fundamentals.** The final value is unavailable at the forecast origin. Including it would give the evaluation access to information the deployed forecaster lacks.

**Follow-up.** At each forecast origin, reconstruct the data snapshot available then. The last fully reported week ends at least a week before the origin. Fit or update on those snapshots, predict the two future weeks, and score later against finalized outcomes. Aggregate across origins and preserve pairing when comparing forecasters at the same times.

## Further reading

Hyndman and Athanasopoulos, *Forecasting: Principles and Practice* (3rd ed., 2021, free online). Box, Jenkins, Reinsel, and Ljung, *Time Series Analysis* (5th ed., 2015). Hamilton, *Time Series Analysis* (1994). Hyndman et al., *Forecasting with Exponential Smoothing* (2008). Durbin and Koopman, *Time Series Analysis by State Space Methods* (2012). Gneiting and Raftery, "Strictly proper scoring rules, prediction, and estimation" (JASA 2007). Hyndman and Koehler, "Another look at measures of forecast accuracy" (2006). Makridakis, Spiliotis, and Assimakopoulos on the M4 and M5 competitions (2020, 2022). Salinas et al., "DeepAR" (2020). Oreshkin et al., "N-BEATS" (ICLR 2020). Lim et al., "Temporal fusion Transformers" (2021). Nie et al., "PatchTST" (ICLR 2023). Zeng et al., "Are Transformers effective for time series forecasting?" (AAAI 2023). Ansari et al., "Chronos" (2024). Wickramasuriya, Athanasopoulos, and Hyndman, "Optimal forecast reconciliation" (JASA 2019). Gibbs and Candès, "Adaptive conformal inference under distribution shift" (NeurIPS 2021). Brockwell and Davis, *Time Series: Theory and Methods* (1991). Dickey and Fuller (1979); Phillips (1987); Engle and Granger (1987). Granger (1969); Sims, "Macroeconomics and reality" (1980). Assimakopoulos and Nikolopoulos (2000) and Hyndman and Billah (2003) on the Theta method. Cleveland et al., STL (1990). Chevillon, "Direct multi-step estimation and forecasting" (2007). Croston (1972); Syntetos and Boylan (2005); Teunter, Syntetos and Babai (2011). Page (1954); Lorden (1971). Adams and MacKay, BOCPD ([arXiv:0710.3742](https://arxiv.org/abs/0710.3742)). Wu and Keogh on anomaly benchmarks ([arXiv:2009.13807](https://arxiv.org/abs/2009.13807)). Angelopoulos, Candès and Tibshirani, conformal PID control ([arXiv:2307.16895](https://arxiv.org/abs/2307.16895)). Montero-Manso and Hyndman, locality and globality ([arXiv:2008.00444](https://arxiv.org/abs/2008.00444)). Challu et al., N-HiTS ([arXiv:2201.12886](https://arxiv.org/abs/2201.12886)). Liu et al., iTransformer ([arXiv:2310.06625](https://arxiv.org/abs/2310.06625)). Das et al., TimesFM ([arXiv:2310.10688](https://arxiv.org/abs/2310.10688)). Ansari et al., Chronos-2 ([arXiv:2510.15821](https://arxiv.org/abs/2510.15821)). Liu et al., Moirai 2.0 ([arXiv:2511.11698](https://arxiv.org/abs/2511.11698)). Auer et al., TiRex ([arXiv:2505.23719](https://arxiv.org/abs/2505.23719)). Cohen et al., Toto ([arXiv:2505.14766](https://arxiv.org/abs/2505.14766)). Aksu et al., GIFT-Eval ([arXiv:2410.10393](https://arxiv.org/abs/2410.10393)). Shchur et al., fev-bench ([arXiv:2509.26468](https://arxiv.org/abs/2509.26468)). Tan et al., "Are language models actually useful for time series forecasting?" ([arXiv:2406.16964](https://arxiv.org/abs/2406.16964)). Chapter 48 covers the Kalman filter, and Chapter 11 covers calibration and conformal prediction.
