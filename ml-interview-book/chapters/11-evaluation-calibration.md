# Evaluation metrics, calibration, and uncertainty sets

A fraud detector flags ten transactions. Nine of those transactions are fraudulent. That tells us how often the detector is right when it raises an alert. It tells us nothing about the fraudulent transactions that the detector missed. To answer that question we need to know how many fraudulent transactions there were in total. Both measurements use the same nine correct alerts. They differ in what goes in the denominator.

![A complete rare-event confusion matrix makes competing evaluation denominators visible.](../diagrams/foundation-rare-events.pdf)

## Classification metrics

### The confusion matrix

For a binary classifier with a decision threshold, every example falls into one of four cells: true positives (TP), false positives (FP), true negatives (TN), and false negatives (FN). Almost every classification metric is a ratio of these counts.

Accuracy is $\frac{TP+TN}{TP+FP+TN+FN}$. Precision (positive predictive value) is $\frac{TP}{TP+FP}$: of the items flagged positive, the fraction that are positive. Recall (sensitivity, true positive rate) is $\frac{TP}{TP+FN}$: of the actual positives, the fraction found. Specificity (true negative rate) is $\frac{TN}{TN+FP}$, and the false positive rate is $1-\text{specificity}=\frac{FP}{FP+TN}$.

**Accuracy and imbalance.** With 1% positives, predicting "negative" for everything is 99% accurate and useless. Accuracy weights all errors equally and is dominated by the majority class. Balanced accuracy, the mean of recall and specificity, removes the dependence on prevalence.

**Changing the mix of positives and negatives.** Let $\pi=P(Y=1)$ be the positive prevalence and let $A$ be the event that the detector raises an alert. Recall $P(A\mid Y=1)$ and the false-positive rate $P(A\mid Y=0)$ condition on the true class. They stay fixed when only the class proportions change, provided the score distribution within each class and the threshold stay fixed. A shift within a class can change either rate.

The unconditional chance of a correct alert is the chance a transaction is positive times the chance of flagging it given that it is positive. The unconditional chance of a false alert is the corresponding product for negatives. These events are disjoint and together make up all alerts. Thus, for a positive probability of an alert,
$$
P(Y=1\mid A)=
\frac{\pi\,P(A\mid Y=1)}
{\pi\,P(A\mid Y=1)+(1-\pi)\,P(A\mid Y=0)}.
$$
With 90 percent recall and a 1 percent false-positive rate, a balanced test set gives precision $0.45/(0.45+0.005)\approx0.989$. At deployment with 1 percent positives and the same conditional rates, 10,000 transactions give about 90 true alerts and 99 false alerts. The expected-rate precision is $90/(90+99)\approx0.476$. The comparison depends on stable conditional rates; in a changed deployment it is better to check them than to assume them.

### F-scores

The $F_1$ score is the harmonic mean of precision $P$ and recall $R$,

$$
F_1=\frac{2PR}{P+R}=\frac{2TP}{2TP+FP+FN}.
$$

The harmonic mean is dominated by the smaller value: $P=1$, $R=0.01$ gives $F_1\approx0.02$, where the arithmetic mean would give about 0.5. The general $F_\beta=\frac{(1+\beta^2)PR}{\beta^2P+R}$ gives precision and recall different weights via $1/F_\beta=(1/P+\beta^2/R)/(1+\beta^2)$ when both are positive. Increasing $\beta$ places more emphasis on recall; $F_2$ suits screening, where misses are costly, and $F_{0.5}$ suits settings where false alarms are costly. $F_1$ ignores true negatives entirely, which is appropriate for retrieval-like tasks and inappropriate when correct rejections matter. It is also not a linear function of per-example outcomes, so the $F_1$ of a dataset is not the average of the $F_1$ scores of its parts.

### Multiclass averaging

With $K$ classes, per-class precision, recall, and $F_1$ are computed one-versus-rest and then combined. Macro averaging takes the unweighted mean over classes, giving every class equal importance, so rare classes matter as much as common ones. Micro averaging pools the counts over classes before computing the ratio; for single-label multiclass problems, micro precision, micro recall, and micro $F_1$ all equal accuracy. Weighted averaging weights each class by its support. Reported numbers can differ substantially between these choices, so the averaging must be stated. The same distinction applies to averaging over tasks or benchmarks: macro averaging over tasks treats each task equally regardless of its size (Chapter 4).

## Threshold-free summaries

### ROC curves and AUC

Let $s(x)$ be a real-valued score, with higher values meant to indicate the positive class. Predict positive when $s(x)$ is above a threshold. As we lower the threshold, more positive examples are accepted, and so are more negative examples. At each threshold, the receiver operating characteristic (ROC) curve plots the fraction of all negatives accepted on the horizontal axis and the fraction of all positives accepted on the vertical axis.

For an empirical curve with $n_+$ positives and $n_-$ negatives, sort the scores from high to low. Process equal scores together, since a threshold cannot split a tie. Consider a group that contains $g_+$ positives and $g_-$ negatives, with $p$ positives already passed. Sweeping past the group moves horizontally by $g_-/n_-$ and vertically from $p/n_+$ to $(p+g_+)/n_+$. Trapezoidal area over that interval is

$$
\frac{g_-}{n_-}\left(\frac p{n_+}+\frac{g_+}{2n_+}\right).
$$

For every negative in the group, the $p$ earlier positives beat it and the $g_+$ positives in the group tie it. The area thus counts all correctly ordered positive-negative pairs, gives half credit to ties, and divides by $n_+n_-$. The population version uses independently drawn positive and negative examples $X^+$ and $X^-$:

$$
\mathrm{AUC}=P\big(s(X^+)>s(X^-)\big)+\tfrac12P\big(s(X^+)=s(X^-)\big).
$$

**Quick exercise.** The positive scores are $0.9$ and $0.5$. The negative scores are $0.5$ and $0.2$. What is the AUC?

**Solution.** The higher positive beats both negatives. The lower positive beats $0.2$ and ties $0.5$. That is $2+1+1/2=3.5$ out of four pairs, for AUC $0.875$. Treating the tied examples as if one had a higher score would give a result that depended on their order in the data file.

Any strictly increasing transformation keeps every pair in the same order and preserves ties. This is why AUC can stay fixed even if the transformation substantially changes probability calibration. AUC also stays fixed under a pure prevalence change with the same class-conditional score distributions. If those distributions change, AUC can change too. For a service that only tolerates very few false alarms, report the relevant part of the curve and the metrics at the intended threshold.

### Precision-recall curves

The precision-recall curve plots precision against recall as the threshold varies. For a score independent of the label, conditioning on acceptance leaves the positive probability equal to the prevalence $\pi$ whenever some examples are accepted. This is the population precision baseline. A finite random ranking can produce a different average precision. With rare positives, PR curves expose differences between classifiers that look nearly identical in ROC space, because precision reacts strongly to the absolute number of false positives. The area under the PR curve is usually estimated by average precision, $\mathrm{AP}=\sum_k(R_k-R_{k-1})P_k$ over the ranked list, a step-function sum; linear interpolation between PR points is incorrect, because precision is not linear in recall between operating points. Prefer PR curves and AP when positives are rare and the positive class is the focus, as in fraud detection, retrieval, and object detection (where mean average precision over classes and IoU thresholds is the standard metric, Chapter 50).

### Verification metrics: DET curves, equal error rate and detection cost

Biometric and identity **verification** systems (speaker verification, face verification as in FaceNet, fraud and duplicate-account checks) compare a trial against a claimed identity and accept or reject. The two errors have their own names: the **false-reject rate** (FRR, also miss rate, $P_{\mathrm{miss}}$: genuine trials rejected) and the **false-accept rate** (FAR, also false-alarm rate, $P_{\mathrm{fa}}$: impostor trials accepted). They are the complement of the true-positive rate and the false-positive rate of a ROC curve. The **detection error trade-off** (DET) curve (Martin et al., 1997) plots $P_{\mathrm{miss}}$ against $P_{\mathrm{fa}}$ with both axes on a normal-deviate (probit) scale, so that two Gaussian score distributions of equal variance give a straight line and good systems, whose curves sit near the origin, remain readable.

The **equal error rate** (EER) is the error rate at the threshold where FRR and FAR are equal, the point where the DET curve crosses the diagonal. It summarises the curve in one number without choosing a threshold. If genuine scores are $\mathcal N(\mu_1,\sigma^2)$ and impostor scores $\mathcal N(\mu_0,\sigma^2)$, with separation $d'=(\mu_1-\mu_0)/\sigma$, the errors are equal at the midpoint threshold, and
$$
\mathrm{EER}=\Phi\left(-d'/2\right),
$$
where $\Phi$ is the standard normal distribution function. This links EER to the AUC of the same model, $\mathrm{AUC}=\Phi(d'/\sqrt2)$, but the two are different summaries.

The EER is a convenient comparison number but rarely the operating point. Deployed systems run at very low false-accept rates (one in ten thousand for device unlocking) or with very rare targets, so the NIST speaker recognition evaluations use the **detection cost function**
$$
C_{\mathrm{det}}=C_{\mathrm{miss}}\thinspace P_{\mathrm{target}}\thinspace P_{\mathrm{miss}}(\tau)+C_{\mathrm{fa}}\thinspace(1-P_{\mathrm{target}})\thinspace P_{\mathrm{fa}}(\tau),
$$
normalised by $\min(C_{\mathrm{miss}}P_{\mathrm{target}},C_{\mathrm{fa}}(1-P_{\mathrm{target}}))$, the cost of the better of the two trivial systems that always accept or always reject. The **minimum DCF** minimises over the threshold $\tau$ and measures discrimination at the operating point; the **actual DCF** uses the threshold the system actually chose (for calibrated log-likelihood-ratio scores, the Bayes threshold $\tau=\log\frac{C_{\mathrm{fa}}(1-P_{\mathrm{target}})}{C_{\mathrm{miss}}P_{\mathrm{target}}}$), and the gap between them measures calibration loss. A normalised DCF of 1 means the system is no better than rejecting everything at that prior. $C_{\mathrm{llr}}$, the average log-likelihood-ratio cost, integrates the cost over all priors and is a proper scoring rule (Brümmer and du Preez, 2006).

**Laboratory.** The code computes the EER from scores by linear interpolation between the threshold sweep points where the error curves cross, checks it against $\Phi(-d'/2)$, and shows a case in which the EER improves while the cost at a low target prior gets worse.

```python
import numpy as np
from scipy.stats import norm
# Laboratory: equal error rate and the detection cost function for a verification system.
eer_rng = np.random.default_rng(1101)
def eer_and_threshold(target, nontarget):
    """Compute linearly interpolated EER across distinct score levels."""
    if len(target) == 0 or len(nontarget) == 0:
        raise ValueError("both score groups must be nonempty")
    scores = np.concatenate([target, nontarget])
    if not np.all(np.isfinite(scores)):
        raise ValueError("scores must be finite")
    is_target = np.arange(len(scores)) < len(target)
    order = np.argsort(scores)
    scores, is_target = scores[order], is_target[order]
    group_ends = np.r_[np.flatnonzero(scores[1:] != scores[:-1]), len(scores) - 1]
    misses = np.cumsum(is_target)[group_ends]
    rejected_nontargets = np.cumsum(~is_target)[group_ends]
    frr = np.r_[0, misses] / len(target)
    far = 1 - np.r_[0, rejected_nontargets] / len(nontarget)
    i = np.flatnonzero(frr >= far)[0]
    a, b = frr[i - 1] - far[i - 1], frr[i] - far[i]
    weight = a / (a - b)
    return (1 - weight) * frr[i - 1] + weight * frr[i]

assert eer_and_threshold([0., 0.], [0., 0., 0.]) == 0.5

for d in (1.0, 2.0, 3.0):                                          # separation in standard deviations
    tgt, non = eer_rng.normal(d, 1, 5000), eer_rng.normal(0, 1, 50000)
    print(f"d' = {d}: empirical EER {eer_and_threshold(tgt, non):.4f}, Gaussian theory Phi(-d'/2) = {norm.cdf(-d / 2):.4f}")

def min_dcf(target, nontarget, p_target, c_miss=1.0, c_fa=1.0):
    """Minimum normalised detection cost over thresholds (NIST speaker recognition evaluations)."""
    th = np.sort(np.concatenate([target, nontarget, [np.inf]]))
    pmiss = np.searchsorted(np.sort(target), th, side="left") / len(target)
    pfa = 1 - np.searchsorted(np.sort(nontarget), th, side="left") / len(nontarget)
    dcf = c_miss * p_target * pmiss + c_fa * (1 - p_target) * pfa
    return dcf.min() / min(c_miss * p_target, c_fa * (1 - p_target))
tgt, non = eer_rng.normal(2.0, 1, 5000), eer_rng.normal(0, 1, 50000)
for pt in (0.5, 0.01):
    print(f"P_target = {pt}: minimum normalised DCF {min_dcf(tgt, non, pt):.3f}")
# Unequal variances: the EER no longer summarises the operating points that matter.
tgt2 = eer_rng.normal(2.0, 0.5, 5000)
print(f"narrow target scores: EER {eer_and_threshold(tgt2, non):.4f} vs {eer_and_threshold(tgt, non):.4f}; "
      f"min DCF at P_target=0.01: {min_dcf(tgt2, non, 0.01):.3f} vs {min_dcf(tgt, non, 0.01):.3f}")
```

With 5,000 genuine and 50,000 impostor scores, the empirical EERs (0.3110, 0.1600, 0.0664 for $d'=1,2,3$) agree with $\Phi(-d'/2)$ (0.3085, 0.1587, 0.0668) to within sampling error. At $d'=2$, the minimum normalised DCF is 0.310 at $P_{\mathrm{target}}=0.5$, close to $2\times\mathrm{EER}$ as expected for symmetric costs, but 0.961 at $P_{\mathrm{target}}=0.01$: when targets are rare, the operating point lies far out on the false-accept side, and the system is only slightly better than rejecting every trial. Narrowing the genuine-score distribution to standard deviation 0.5 lowers the EER from 0.1552 to 0.0899, yet the minimum DCF at $P_{\mathrm{target}}=0.01$ rises from 0.961 to 1.000, because the operating point at this prior requires accepting only very high scores, and narrow genuine scores rarely reach the impostor tail where the threshold sits. The lesson for interviews: report the EER for comparability, but choose and report the operating point the product requires.

## Proper scoring rules

A scoring rule $S(q,y)$ assigns a loss to a predictive distribution $q$ when outcome $y$ occurs. It is proper if the expected loss under the true distribution $p$, $\mathbb{E}_{y\sim p}[S(q,y)]$, is minimized by reporting $q=p$, and strictly proper if $p$ is the unique minimizer. Proper scoring rules reward honest probabilities.

**The log score** $S(q,y)=-\log q(y)$ is strictly proper: its expectation is the cross-entropy $H(p,q)=H(p)+D_{\mathrm{KL}}(p\Vert q)$, minimized uniquely at $q=p$ by Gibbs' inequality (Chapter 3). It is local (depending only on the probability of the observed outcome) and heavily penalizes confident mistakes: $-\log0.001\approx6.9$.

**The Brier score** for binary outcomes is $(q-y)^2$ with $q$ the predicted probability of $y=1$. Its expectation under $y\sim\mathrm{Bernoulli}(p)$ is

$$
p(q-1)^2+(1-p)q^2=(q-p)^2+p(1-p),
$$

obtained by expanding: $pq^2-2pq+p+q^2-pq^2=q^2-2pq+p=(q-p)^2+p-p^2$. It is minimized uniquely at $q=p$, so the Brier score is strictly proper. The multiclass version is $\sum_k(q_k-y_k)^2$ with one-hot $y$. The Brier score is bounded, so it punishes confident mistakes less severely than the log score. The expected Brier score over a dataset decomposes (Murphy, 1973) into reliability (how far predicted probabilities are from observed frequencies, smaller is better), minus resolution (how much the observed frequencies vary across predicted values, larger is better), plus uncertainty (the variance of the outcome, fixed by the data).

**Accuracy does not strictly elicit probabilities.** Under the definition above, argmax zero-one loss is weakly proper: reporting the truth selects a modal class and minimizes classification loss. It is not strictly proper. It depends only on the argmax, so many distributions earn the same accuracy; $(0.51,0.49)$ and $(0.99,0.01)$ score identically when the first class is correct. Optimizing accuracy gives no incentive to report calibrated probabilities. When decisions depend on probabilities, evaluate with log loss or Brier score alongside accuracy.

## Calibration

### Definition

A classifier is calibrated if its confidence matches its accuracy: among all inputs for which it reports probability $p$ for a class, that class occurs a fraction $p$ of the time. For the top-label version,

$$
P\big(Y=\hat Y\ \big|\ \hat p=p\big)=p\quad\text{for all }p.
$$

Calibration and discrimination are distinct. A model predicting the base rate for every input is perfectly calibrated and useless for ranking; a model with perfect ranking can output wildly miscalibrated probabilities. A 100%-accurate model that always reports 0.6 is underconfident; an 80%-accurate model that always reports 0.99 is overconfident. Modern deep networks trained to minimize cross-entropy are often overconfident (Guo et al., 2017), particularly after long training that keeps decreasing the training loss by inflating logit norms; large pretrained language models are often reasonably calibrated before preference tuning and less so after (Chapter 36).

### Reliability diagrams and expected calibration error

A reliability diagram bins predictions by confidence and plots, for each bin $B_m$, the observed accuracy $\mathrm{acc}(B_m)$ against the mean confidence $\mathrm{conf}(B_m)$; perfect calibration lies on the diagonal. The expected calibration error summarizes it:

$$
\mathrm{ECE}=\sum_{m=1}^M\frac{|B_m|}{n}\big|\mathrm{acc}(B_m)-\mathrm{conf}(B_m)\big|.
$$

ECE is not a uniquely defined quantity. It depends on the number of bins and their boundaries (equal-width bins leave high-confidence bins crowded and others nearly empty; equal-mass bins adapt to the data), it is a biased estimator (finite samples produce positive ECE even for a calibrated model), and top-label ECE ignores the calibration of non-top classes. It can be small on average while specific subgroups or confidence regions are badly miscalibrated. Report the binning scheme, look at the diagram, consider classwise calibration, and pair ECE with a proper score.

### Post-hoc calibration methods

All of these are fitted on a held-out calibration set, never on the training set, where the model is overconfident by construction.

**Temperature scaling** divides all logits by a single scalar $T>0$, $q=\mathrm{softmax}(z/T)$, with $T$ chosen to minimize the negative log-likelihood on the calibration set. $T>1$ softens overconfident predictions. Because dividing by a positive constant preserves the order of the logits, the argmax and therefore accuracy are unchanged, while calibration often improves dramatically. With one parameter, it is hard to overfit.

**Platt scaling** fits a logistic regression $\sigma(as+b)$ on the scores of a binary classifier, such as SVM margins (Chapter 8). Vector and matrix scaling generalize temperature scaling to per-class scales or a full affine map of the logits, gaining flexibility at the risk of overfitting.

**Isotonic regression** fits a nondecreasing piecewise-constant map from scores to probabilities by the pool-adjacent-violators algorithm. It is nonparametric and can fix any monotone miscalibration, but needs more calibration data and can overfit with few. **Histogram binning** assigns each bin its observed frequency.

**Calibration under shift.** A calibration map fitted on one distribution can fail on another. Under label shift, where class proportions change but $p(x\mid y)$ does not, Bayes' theorem gives the exact correction: multiply each class probability by the ratio of new to old priors and renormalize,

$$
q_{\text{new}}(k\mid x)\propto q(k\mid x)\frac{\pi_k^{\text{new}}}{\pi_k^{\text{old}}}.
$$

The new priors can be estimated from unlabelled deployment data by EM or by inverting the confusion matrix (black-box shift estimation). Under covariate shift and out-of-distribution inputs, confidence can remain high where accuracy collapses, and no post-hoc map fitted in-distribution fixes that (Chapter 57).

## Decisions and thresholds

Probabilities serve decisions. If a false positive costs $c_{FP}$ and a false negative $c_{FN}$, and the calibrated probability of the positive class is $p$, predicting positive has expected cost $(1-p)c_{FP}$ and predicting negative $pc_{FN}$. Predict positive when $(1-p)c_{FP}<pc_{FN}$, that is, when

$$
p>\frac{c_{FP}}{c_{FP}+c_{FN}}.
$$

The threshold of 0.5 is optimal only for equal costs and calibrated probabilities. If missing a fraud case costs 50 times a false alarm, the threshold is $1/51\approx0.02$. This requires calibration; with uncalibrated scores, choose the threshold on validation data to meet a target, such as a fixed recall or a false-alarm budget, and recheck it when prevalence changes. Metrics such as precision and recall are properties of a classifier at a threshold, not of the model alone.

### Selective prediction

A classifier may abstain when uncertain, deferring to a human or a fallback. With a confidence score and threshold $\tau$, the coverage is the fraction of inputs answered, $P(\text{conf}\ge\tau)$, and the selective risk is the error rate on those, $\mathbb{E}[\ell\mid\text{conf}\ge\tau]$. The risk-coverage curve, traced by varying $\tau$, and its area summarize how useful the confidence score is for abstention: a good score yields low risk at high coverage. In high-stakes settings, a model that is right 99.5% of the time on the 80% of cases it accepts may be worth more than one that is 95% accurate on everything.

## Conformal prediction

Conformal prediction converts any model into one that outputs prediction sets with a finite-sample, distribution-free coverage guarantee, assuming only exchangeability of the calibration and test data.

**Split conformal for classification.** Choose a nonconformity score, for example $s(x,y)=1-\hat p(y\mid x)$, large when the model finds label $y$ implausible. On a calibration set of $n$ labelled examples, compute the scores $s_i=s(x_i,y_i)$ at the true labels, and let $\hat q$ be the $\lceil(n+1)(1-\alpha)\rceil$-th smallest of them, with $\hat q=+\infty$ when that rank is $n+1$. The scoring model is fitted independently of the calibration labels under the split construction. For a test input, output the set

$$
C(x)=\lbrace y:s(x,y)\le\hat q\rbrace.
$$

**Coverage guarantee.** If the calibration examples and the test example are exchangeable, the test score $s_{n+1}=s(x_{n+1},y_{n+1})$ is equally likely to occupy any rank among the $n+1$ scores (ignoring ties). The test label is included exactly when $s_{n+1}\le\hat q$, that is, when $s_{n+1}$ is among the $\lceil(n+1)(1-\alpha)\rceil$ smallest, which happens with probability at least $\lceil(n+1)(1-\alpha)\rceil/(n+1)\ge1-\alpha$. So

$$
P\big(y_{n+1}\in C(x_{n+1})\big)\ge1-\alpha,
$$

for any model, however poor, and any data distribution. A poor model gives large sets, not a broken guarantee.

**Regression.** With score $|y-\hat f(x)|$, the set is the interval $\hat f(x)\pm\hat q$, of constant width. Conformalized quantile regression uses fitted lower and upper quantiles and the score $\max(\hat q_{lo}(x)-y,\ y-\hat q_{hi}(x))$, giving intervals that adapt their width to the input.

**Caveats.** The guarantee is marginal, averaged over test inputs, not conditional on each input: $P(y\in C(x)\mid x)$ can be far below $1-\alpha$ for some subgroups while others are over-covered. Exact conditional coverage is impossible in general without assumptions; group-conditional (Mondrian) conformal and adaptive scores (such as APS, which accumulates sorted class probabilities) improve conditional behaviour. Exchangeability fails under distribution shift, and coverage can then fail; weighted conformal prediction corrects for known covariate shift using density ratios, under stronger assumptions. "Distribution-free" does not mean "assumption-free".

## Regression metrics

Mean squared error averages squared prediction errors. Its square root, RMSE, is expressed in the original target units. Under squared loss the population-optimal prediction given an input is its conditional mean, but the metric can be applied to any predictor. Mean absolute error averages absolute deviations and has a conditional median as a population optimum. Squaring gives large errors more influence. The coefficient of determination $R^2=1-\frac{\sum_i(y_i-\hat y_i)^2}{\sum_i(y_i-\bar y)^2}$ compares squared error with that of the constant mean on the evaluated data. It can be negative when the model is worse than that constant. If every target equals the same value, the denominator is zero. State how your evaluator reports that case before averaging results across data sets. Mean absolute percentage error, $\frac1n\sum_i|y_i-\hat y_i|/|y_i|$, is undefined at zero, explodes near zero, and penalizes over-prediction more than under-prediction for positive data; symmetric variants and scaled errors (MASE, which divides by a naive forecast's error, Chapter 53) avoid some of these problems. For probabilistic regression, the pinball loss evaluates quantiles, interval coverage and width evaluate prediction intervals, the Gaussian negative log-likelihood evaluates predicted means and variances, and the continuous ranked probability score evaluates whole predictive distributions and is proper.

## Ranking and retrieval metrics

For one query, precision at $k$ asks how many of the first $k$ results are relevant, divided by $k$. Here unfilled slots count as nonrelevant. Recall at $k$ divides the same count by the total number of judged relevant documents for the query, including those the system failed to retrieve. A query without any judged relevant documents has no recall denominator. Decide whether to exclude it or assign a convention, and report how many such queries you encountered.

Reciprocal rank uses only the first relevant result. At rank $i$ it is $1/i$, and it is zero when no relevant result is returned. Average precision credits every relevant result. At each relevant rank $i$, add $\mathrm{precision@}i$ and divide the final sum by the total number of judged relevant documents. Missing relevant documents then contribute zero. A truncated version must state its cutoff and denominator. Mean reciprocal rank and mean average precision average their per-query scores over the declared query set.

Suppose two queries each have two relevant documents. For the first query the relevant ranks are 1 and 2, and for the second they are 1 and 4. Both reciprocal ranks are 1. Average precision for the first query is $(1/1+2/2)/2=1$. For the second it is $(1/1+2/4)/2=0.75$. The system's mean reciprocal rank is 1 and its mean average precision is 0.875. The difference matters if users benefit from seeing more than one result. These metrics use an ordered list. If scores tie, pick a deterministic ordering or compute an explicit expected score over tie orders before reporting results.

With graded relevance $\mathrm{rel}_i$, discounted cumulative gain rewards relevant items more when they appear earlier:

$$
\mathrm{DCG@}k=\sum_{i=1}^k\frac{2^{\mathrm{rel}_i}-1}{\log_2(i+1)},\qquad\mathrm{NDCG@}k=\frac{\mathrm{DCG@}k}{\mathrm{IDCG@}k},
$$

where IDCG is the DCG of the ideal ordering. For nonnegative relevance grades and positive IDCG, the ratio lies in $[0,1]$. If every available grade is zero, IDCG is zero. The evaluation must state whether such queries are excluded or assigned a convention such as zero. The logarithmic discount models declining attention down the list. Some definitions use $\mathrm{rel}_i$ instead of $2^{\mathrm{rel}_i}-1$ in the numerator; results must state which. Offline ranking metrics are proxies for online outcomes such as clicks or purchases and are biased by the logging policy that determined what users saw (Chapter 54).

## Metrics for generative models

**Perplexity** and bits per byte measure likelihood (Chapter 3), comparable only under the same tokenization or normalized per byte. **N-gram overlap** metrics compare generated text with references: BLEU combines clipped n-gram precisions with a brevity penalty, ROUGE emphasizes recall of n-grams or longest common subsequences, and both correlate weakly with human judgment for open-ended generation. **Learned metrics** (BERTScore, COMET) compare embeddings or are trained on human ratings. **LLM-as-judge** evaluation asks a strong model to grade or compare outputs; it scales well but has position, length, and self-preference biases that must be controlled by swapping order, normalizing length, and validating against human labels (Chapter 37). **Pairwise preferences** are aggregated into Elo or Bradley-Terry ratings, with uncertainty from bootstrapping over comparisons.

**pass@$k$** for code generation is the probability that at least one of $k$ samples passes the unit tests. Estimating it as the fraction of problems solved by the first $k$ of $n$ samples is high-variance; drawing exactly $k$ samples is wasteful. The unbiased estimator (Chen et al., 2021) draws $n\ge k$ samples per problem, counts the $c$ that pass, and computes

$$
\widehat{\text{pass@}k}=1-\frac{\binom{n-c}{k}}{\binom nk},
$$

the probability that a random subset of size $k$ of the $n$ samples contains at least one correct sample, averaged over problems. It should be computed as a product $\prod_{i=n-c+1}^{n}(1-k/i)$ to avoid overflowing binomial coefficients. Image generators are evaluated with the Fréchet Inception Distance, the Fréchet distance between Gaussian fits of Inception features of real and generated images, which mixes fidelity and diversity and depends on sample size and the feature network (Chapter 24).

## Choosing what to measure

Metrics shape behaviour: when a measure becomes a target, it ceases to be a good measure (Goodhart's law). Optimizing click-through can reward clickbait; optimizing BLEU can reward generic translations; optimizing a reward model can reward its exploitable flaws (Chapter 36). A sound evaluation plan states the estimand (the deployment population and the decision the model supports), uses a primary metric aligned with it plus guardrail metrics for costs it might hide (latency, fairness, calibration, tail errors), reports results by meaningful slices (class, language, context length, user group) and the worst group as well as the average, and quantifies uncertainty with paired comparisons (Chapter 4).

## Finite-sample prediction sets: the boundary cases are the theorem

![Three finite calibration scores cannot generally give 90% marginal rank coverage using only their maximum.](../diagrams/publication-conformal-ranks.pdf)

The split-conformal threshold needs an important convention when the requested rank exceeds the calibration sample size. Let $k=\lceil(n+1)(1-\alpha)\rceil$. If $k\le n$, use the $k$-th calibration order statistic; if $k=n+1$, define the threshold as $+\infty$. This is not an inconvenient implementation detail to clip away. With only three calibration examples, a 90% marginal coverage guarantee cannot in general be obtained from their finite maximum: the test score is largest with probability one quarter under continuous exchangeability. An infinite threshold produces the whole label space or real line and preserves the guarantee at the cost of usefulness.

For distinct exchangeable scores, the test rank among all $n+1$ scores is uniform. The threshold constructed from the other $n$ scores includes the test score if and only if its rank is at most $k$, for $k\le n$. To see this, remove the test score from the sorted list. If its rank is at most $k$, the calibration's $k$-th item lies above it. If its rank exceeds $k$, at least $k$ calibration items lie below it. Therefore coverage is exactly $k/(n+1)$ in this idealized no-ties case, not simply the nominal decimal $1-\alpha$.

With ties and an inclusive comparison $s\le\widehat q$, coverage is conservative under the standard construction. Randomized tie handling can target finer exact probabilities but must be specified and independent in the required way. Numerical interpolation between order statistics can invalidate the stated rank argument. A generic library call to a “90th percentile” is not automatically the finite-sample conformal quantile. Convert the rank explicitly or verify that the library's discrete quantile convention implements it.

### Split roles: fitting, tuning, calibration and final assessment

Conditional on a fitted scoring rule that does not use the calibration labels improperly, calibration and the future example must be exchangeable under that rule. Training on the calibration labels, selecting a model that gives the smallest calibration sets, and then applying the original split-conformal guarantee creates a different procedure. The model was selected using the same information that calibrates its threshold. Use a separate tuning split, a justified simultaneous procedure, or another conformal construction with a proof for that reuse.

Feature preprocessing is part of the score. A scaler fitted on the calibration covariates can sometimes be compatible with a symmetric transductive procedure, but it is not the ordinary independent-training split argument. Do not rely on a vague statement that labels were untouched when the transformation changes asymmetrically between calibration and test examples. Specify exactly which fitted objects use which observations.

For time series, overlapping windows and repeated users, iid reasoning is not restored by shuffling the rows. Exchangeability is a property of the joint law, not the display order. Block methods, weighted methods and online adaptive procedures can be useful, but each has different assumptions and guarantees. Chapter 53 treats forecasting-specific calibration. The correct general statement is that the basic finite-sample rank guarantee applies under its exchangeability and score-construction conditions.

### Marginal coverage can conceal a failing subgroup

Suppose a population contains 90% easy cases and 10% hard cases. A prediction-set procedure always covers the easy cases and never covers the hard ones. Its marginal coverage is 90%, while coverage in the hard group is zero. This is compatible with a 90% marginal target; it is not a numerical failure of that target. It is an inadequate guarantee if the application requires protection for the hard group.

If groups are specified in advance and each group's calibration/test scores are exchangeable, calibrating separately within groups gives a group-wise construction. Small groups then face coarse ranks and wide or vacuous sets. Choosing groups after inspecting failures introduces a selection issue. Requiring arbitrary exact input-conditional coverage without distributional assumptions generally forces uninformative procedures in broad settings; modeling assumptions or restricted group classes trade universality for usefulness.

Coverage is also not selective risk. A classification set with 90% coverage does not imply that the error rate among singleton sets is at most 10%. The event “the set is a singleton” is a data-dependent selection. If the system auto-answers singleton cases and sends larger sets to humans, evaluate and, if required, control the accepted population's risk directly. Report coverage, average set size, singleton rate and risk among accepted cases as separate quantities.

### Choosing an abstention threshold is a second estimation problem

Suppose the system must answer at least half its requests while keeping accepted error below 1%. A threshold chosen because it gave .8% error on one small validation set has not established the bound. Measure an upper confidence bound on the accepted error using an eligible sample and a selection-aware procedure. Searching many thresholds and presenting the best unadjusted confidence interval uses the data twice. A separate calibration/test split, simultaneous bounds, or a method proved for monotone threshold selection can address the search.

The denominator is the number of accepted independent units, which shrinks as abstention increases. With zero observed errors among 100 accepted iid cases, a one-sided 95% binomial upper bound is $1-.05^{1/100}\approx2.95\%$, not zero and not below 1%. Roughly 299 accepted error-free iid cases are needed for that same zero-error upper bound to fall below 1%. Correlated task repetitions or a changing deployment distribution require a different argument.

A model can abstain on the hardest cases and make its accepted accuracy look excellent while serving too little useful traffic. Compare the entire risk–coverage curve, action costs, human capacity and behavior under shift. Conformal coverage controls a prediction-set event; a product policy has several additional decisions and costs.

### Laboratory: exhaustive ranks and a small-sample counterexample

```python
import itertools
import math
import numpy as np


def p11_conformal_threshold(scores, alpha):
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or len(values) == 0 or np.any(~np.isfinite(values)):
        raise ValueError('nonempty finite one-dimensional calibration scores required')
    if not 0 < alpha < 1:
        raise ValueError('alpha must lie strictly between zero and one')
    rank = math.ceil((len(values)+1)*(1-alpha))
    if rank > len(values):
        return math.inf
    return float(np.partition(values, rank-1)[rank-1])

# Every ordering of n+1 distinct scores is equally likely under the rank model.
for p11_n in range(1, 6):
    for p11_alpha in [.1, .2, .5]:
        p11_covered = 0
        p11_paths = 0
        for p11_perm in itertools.permutations(range(p11_n+1)):
            p11_q = p11_conformal_threshold(p11_perm[:-1], p11_alpha)
            p11_covered += p11_perm[-1] <= p11_q
            p11_paths += 1
        assert p11_covered/p11_paths >= 1-p11_alpha-1e-12
assert math.isinf(p11_conformal_threshold([.1, .2, .3], .1))
# A finite maximum from three examples covers only 3/4 in the no-ties rank model.
assert 3/4 < .9
p11_upper_zero_errors = 1-.05**(1/100)
assert math.isclose(p11_upper_zero_errors, .029513049607039932)
assert 1-.05**(1/299) < .01
print('Exhaustive conformal ranks, infinite-quantile boundary and zero-error bound: pass')
```

**Exercise 11.P1 (interpolated quantile).** Why is interpolation between the largest two calibration scores not a substitute for the required largest order statistic? **Solution.** It can lower the threshold and exclude test ranks that the finite-sample proof requires including. Quantile implementations differ. Write the rank index explicitly and validate the discrete boundary cases.

**Exercise 11.P2 (a singleton policy).** A classifier's prediction sets cover 95% of labels, and singleton sets occur on 20% of examples. Does singleton error have to be at most 5%? **Solution.** No. The marginal error budget could be concentrated entirely in the singleton subset, allowing an error rate as high as 25% there under these frequencies. Accepted-population risk needs a separate guarantee or assessment.

**Exercise 11.P3 (new test population).** A calibration set has only desktop users, while deployment includes mobile users with different score errors. Is the original exchangeability argument intact? **Solution.** Not generally. The deployment law changed. Evaluate support and score distribution by group, collect representative calibration data, or use a method with assumptions justified for the actual shift. Merely reweighting by device frequencies is insufficient if its required density ratio or conditional-invariance assumptions fail.


## Theory of probabilistic evaluation

The chapter defines proper scoring rules, the Brier score's decomposition, calibration, ECE and AUC, and it notes that ECE is a biased estimator. An expert interviewer goes further: which scoring rules are proper, all of them; how the Brier score separates calibration from discrimination; how the different notions of calibration relate; how large the bias of binned ECE is and what replaces it; and how uncertain an AUC estimated from a few hundred examples is. This section gives the theory and tests each claim.

### All proper scoring rules for a binary outcome

Write a scoring rule as a loss $\ell(q,y)$ for forecast $q\in[0,1]$ and outcome $y\in\lbrace0,1\rbrace$, with expected loss $L(p,q)=p\ell(q,1)+(1-p)\ell(q,0)$ when $y\sim\mathrm{Bernoulli}(p)$. Its **generalised entropy** is the Bayes risk $H(p)=L(p,p)$, the expected loss of the honest forecast.

**Theorem (Savage 1971; Gneiting and Raftery 2007).** A scoring rule is proper if and only if there is a concave $H$ on $[0,1]$ such that, for a supergradient $H'(q)$,

$$
\ell(q,y)=H(q)+H'(q)\thinspace(y-q),
$$

and it is strictly proper if and only if $H$ is strictly concave.

*Proof of sufficiency.* The expected loss of reporting $q$ is $L(p,q)=H(q)+H'(q)(p-q)$, the value at $p$ of the tangent line to $H$ at $q$. A concave function lies below each of its tangent lines, so $L(p,q)\ge H(p)=L(p,p)$, with equality only at $q=p$ when $H$ is strictly concave. *Necessity* follows by noting that $H(p)=\min_qL(p,q)$ is a minimum of functions linear in $p$, hence concave, and that properness makes $L(p,q)$ a supporting line of $H$ at $q$. $\square$

The representation organises everything else. The log score corresponds to Shannon entropy, $H(q)=-q\log q-(1-q)\log(1-q)$; the Brier score to $H(q)=q(1-q)$; the spherical score to another strictly concave $H$. The excess expected loss $L(p,q)-H(p)$ is the **Bregman divergence** of $-H$ between $p$ and $q$: KL divergence for the log score, $(p-q)^2$ for the Brier score. Every proper scoring rule is a mixture of cost-weighted misclassification losses at thresholds $c\in(0,1)$, with the mixing weight given by $-H''$ (Schervish 1989), which is the precise sense in which the choice of score is a choice of which decision thresholds matter: the log score weights extreme thresholds heavily, the Brier score uniformly. Rules outside the family elicit something else: the absolute error $|q-y|$ is minimised by the median of $y$, which is 0 or 1, so it rewards overconfidence.

```python
import numpy as np, math
from scipy.optimize import minimize_scalar

# Proper scoring rules from a concave entropy, and a rule that is not proper.
def ev_proper(p=0.3):
    rules = {'log': lambda q, y: -math.log(q if y else 1 - q), 'Brier': lambda q, y: (q - y) ** 2,
             'spherical': lambda q, y: -(q if y else 1 - q) / math.sqrt(q * q + (1 - q) ** 2),
             'absolute': lambda q, y: abs(q - y)}
    for name, S in rules.items():
        r = minimize_scalar(lambda q: p * S(q, 1) + (1 - p) * S(q, 0), bounds=(1e-6, 1 - 1e-6), method='bounded',
                            options={'xatol': 1e-10})
        print(f'{name:9s} score, true p={p}: expected loss minimised at q={r.x:.4f}')
    H = lambda q: q * (1 - q)                                        # Brier's entropy
    for q in (0.2, 0.6):
        print(f'  Brier from its entropy at q={q}: H(q)+H\'(q)(1-q) = {H(q)+(1-2*q)*(1-q):.4f} vs (q-1)^2 = {(q-1)**2:.4f}; '
              f'H(q)+H\'(q)(0-q) = {H(q)-(1-2*q)*q:.4f} vs q^2 = {q*q:.4f}')
ev_proper()
```

Numerically minimising the expected loss when the true probability is 0.3 returns $q=0.3000$ for the log, Brier and spherical scores and $q=0.0000$ for the absolute error. The Brier losses rebuilt from $H(q)=q(1-q)$ by the theorem's formula equal $(q-1)^2$ and $q^2$ exactly at $q=0.2$ and 0.6.

### Murphy's decomposition: calibration and discrimination in one score

Suppose the forecast takes finitely many values $v$ (or is binned), with $n_v$ cases at value $v$, observed frequency $\bar o_v$ among them, and overall frequency $\bar o$. Then the mean Brier score decomposes exactly as

$$
\frac1n\sum_i(q_i-y_i)^2=\underbrace{\sum_v\frac{n_v}n(v-\bar o_v)^2}_{\text{reliability}}-\underbrace{\sum_v\frac{n_v}n(\bar o_v-\bar o)^2}_{\text{resolution}}+\underbrace{\bar o(1-\bar o)}_{\text{uncertainty}}.
$$

*Derivation.* Within the group at value $v$, $\sum_i(v-y_i)^2=n_v(v-\bar o_v)^2+\sum_i(y_i-\bar o_v)^2$, because the cross term vanishes by the definition of $\bar o_v$, and $\frac1{n_v}\sum_i(y_i-\bar o_v)^2=\bar o_v(1-\bar o_v)$ for binary outcomes. Summing over groups and using $\sum_v\frac{n_v}n\bar o_v(1-\bar o_v)=\bar o(1-\bar o)-\sum_v\frac{n_v}n(\bar o_v-\bar o)^2$, the law of total variance for the outcome, gives the result. $\square$ (Murphy 1973.) Reliability is a calibration error (zero for a calibrated forecast), resolution measures how much the forecast's groups differ from the base rate (discrimination), and uncertainty depends only on the data. The decomposition shows why a calibrated but uninformative forecast (always the base rate) scores exactly the uncertainty, and why post-hoc recalibration can lower the reliability term but never raise resolution. The same decomposition holds for every proper score with its own divergence and entropy (Bröcker 2009).

```python
# Murphy's decomposition of the Brier score, exact for forecasts with finitely many values.
def ev_murphy(seed=1101, n=50000):
    g = np.random.default_rng(seed)
    p_true = g.beta(2, 5, n)
    q = np.round(np.clip(p_true ** 0.8, 0, 1), 1)                   # a miscalibrated forecast on a 0.1 grid
    y = (g.uniform(size=n) < p_true).astype(float)
    bs = np.mean((q - y) ** 2); ybar = y.mean()
    rel = res = 0.0
    for v in np.unique(q):
        m = q == v; ok = y[m].mean(); w = m.mean()
        rel += w * (v - ok) ** 2; res += w * (ok - ybar) ** 2
    unc = ybar * (1 - ybar)
    print(f'Brier {bs:.6f} = reliability {rel:.6f} - resolution {res:.6f} + uncertainty {unc:.6f} = {rel-res+unc:.6f}')
ev_murphy()
```

For 50,000 forecasts rounded to a 0.1 grid from a deliberately miscalibrated transformation of the true probabilities, the Brier score 0.185297 equals reliability 0.005605 minus resolution 0.024006 plus uncertainty 0.203698 to all six digits.

### Notions of calibration and how they relate

For a $K$-class predictor $q(x)\in\Delta_K$, the strongest common notion is **canonical** (distribution) calibration, $P(Y=k\mid q(X)=q)=q_k$ for every $k$ and every $q$. **Class-wise** calibration requires it only for each coordinate separately, $P(Y=k\mid q_k(X)=c)=c$, and **top-label** (confidence) calibration only for the predicted class, $P(Y=\hat Y\mid\max_kq_k=c)=c$, which is what the ECE of this chapter measures. Canonical implies class-wise and top-label, and neither of the weaker notions implies the other. A model can be top-label calibrated and badly miscalibrated on the probabilities it assigns to the second most likely class, which matters for any decision that uses the full distribution. **Multicalibration** (Hébert-Johnson, Kim, Reingold and Rothblum 2018) asks for calibration simultaneously on every subgroup in a rich collection $\mathcal C$, $\mathbb E[Y-q(X)\mid q(X)=c,X\in S]\approx0$ for all $S\in\mathcal C$; it is the formal version of "calibrated for every demographic group", is achievable by an iterative boosting-like post-processing, and implies good performance for downstream loss minimisation over $\mathcal C$ (the omniprediction results). Marginal calibration, like marginal conformal coverage in the sections above, can hide failures on subgroups.

### The bias of binned ECE, and what to use instead

For a perfectly calibrated model, each bin's empirical accuracy differs from its mean confidence only by sampling noise. If bin $m$ holds $n_m$ points with typical confidence $\bar p_m$, that difference is approximately normal with standard deviation $\sqrt{\bar p_m(1-\bar p_m)/n_m}$, and the expected absolute value of a centred normal is $\sqrt{2/\pi}$ times its standard deviation. The binned ECE of a calibrated model therefore has expectation

$$
\mathbb E[\mathrm{ECE}]\approx\sum_m\frac{n_m}n\sqrt{\frac{2\bar p_m(1-\bar p_m)}{\pi n_m}},
$$

which with $M$ equal-mass bins is of order $\sqrt{M/n}$. Doubling the number of bins raises the bias by about $\sqrt2$, and models evaluated on different test-set sizes cannot be compared by raw ECE. The plug-in estimator is also not a continuous function of the predictor: moving predictions across a bin boundary changes it discontinuously, and a model that is far from calibrated can have small binned ECE by the choice of bins. Błasiok, Gopalan, Hu and Nakkiran (2023) formalise the requirement as **consistent calibration measures**, those within constant or polynomial factors of the distance to the nearest perfectly calibrated predictor, and show that binned ECE is not one while smoothed and interval variants are. **SmoothECE** (Błasiok and Nakkiran, ICLR 2024, [arXiv:2309.12236](https://arxiv.org/abs/2309.12236)) smooths the outcomes with a Gaussian kernel in the confidence before measuring the miscalibration, with a principled bandwidth, and is consistent in that sense. Debiased estimators that subtract the expected noise contribution (Kumar, Liang and Ma 2019) address the bias without the discontinuity. In practice, report a proper score (NLL or Brier) together with a calibration measure, and give the calibration measure's confidence interval.

```python
# Binned ECE of a perfectly calibrated model is biased upward by about sqrt(M/n).
def ev_ece(q, y, M):
    b = np.minimum((q * M).astype(int), M - 1); e = 0.0
    for m in range(M):
        s = b == m
        if s.any(): e += s.mean() * abs(y[s].mean() - q[s].mean())
    return e
def ev_ece_bias(seed=1102, reps=300):
    g = np.random.default_rng(seed)
    for n in (500, 5000, 50000):
        for M in (10, 30):
            vals, pred = [], 0.0
            for r in range(reps):
                q = g.uniform(0, 1, n); y = (g.uniform(size=n) < q).astype(float)   # calibrated by construction
                vals.append(ev_ece(q, y, M))
            # prediction: sum over bins of (n_m/n) E|N(0, pbar(1-pbar)/n_m)| with n_m = n/M
            pc = (np.arange(M) + 0.5) / M; nm = n / M
            pred = np.sum((1 / M) * np.sqrt(2 * pc * (1 - pc) / (math.pi * nm)))
            print(f'n={n:6d}, M={M:2d} bins: mean ECE of a calibrated model {np.mean(vals):.4f}; predicted bias {pred:.4f}')
ev_ece_bias()
```

For predictions that are calibrated by construction, the mean binned ECE over 300 test sets is 0.0437 and 0.0772 with 10 and 30 bins at $n=500$, 0.0142 and 0.0242 at $n=5000$, and 0.0045 and 0.0077 at $n=50{,}000$, against predicted biases of 0.0447, 0.0769, 0.0141, 0.0243, 0.0045 and 0.0077. A reported ECE of 0.04 on 500 examples is indistinguishable from perfect calibration.

### The uncertainty of an AUC

The empirical AUC is a two-sample U-statistic, $\hat A=\frac1{mk}\sum_{i,j}\psi(s_i^+,s_j^-)$ with $\psi(a,b)=\mathbf 1[a>b]+\tfrac12\mathbf 1[a=b]$, over $m$ positives and $k$ negatives. U-statistic theory (Hoeffding's decomposition) gives its variance through two **structural components**: for each positive, $V_{10}(s_i^+)=\frac1k\sum_j\psi(s_i^+,s_j^-)$, the fraction of negatives it outranks, and for each negative, $V_{01}(s_j^-)=\frac1m\sum_i\psi(s_i^+,s_j^-)$. To first order,

$$
\mathrm{Var}(\hat A)\approx\frac{\mathrm{Var}(V_{10})}m+\frac{\mathrm{Var}(V_{01})}k,
$$

and DeLong, DeLong and Clarke-Pearson (1988) estimate it with the sample variances of these components; the same construction gives the covariance of two AUCs computed on the same examples, which is what a paired comparison of two models needs. Two consequences matter in practice. The variance is dominated by the smaller class: with 60 positives the first term is typically the larger, however many negatives there are, so a test set's effective size for AUC is closer to its number of positives than to its total. And the variance shrinks as the AUC approaches 1, so differences between strong models are measured more precisely in absolute terms than differences between weak ones; the Hanley–McNeil formula (1982) makes this explicit under an exponential-score model. The stratified bootstrap (resampling positives and negatives separately) estimates the same variance without the U-statistic algebra.

```python
# DeLong's variance of the empirical AUC against the bootstrap and the true sampling spread.
def ev_delong(pos, neg):
    V10 = np.array([np.mean((p > neg) + 0.5 * (p == neg)) for p in pos])
    V01 = np.array([np.mean((pos > q) + 0.5 * (pos == q)) for q in neg])
    return V10.mean(), math.sqrt(V10.var(ddof=1) / len(pos) + V01.var(ddof=1) / len(neg))
def ev_auc(seed=1103, m=60, k=240, reps=1000):
    g = np.random.default_rng(seed)
    aucs, ses, cover = [], [], 0
    true_auc = 0.5 * math.erfc(-1.0 / 2)                          # P(N(1,1) > N(0,1)) = Phi(1/sqrt 2)
    for r in range(reps):
        pos = g.normal(1, 1, m); neg = g.normal(0, 1, k)
        a, se = ev_delong(pos, neg); aucs.append(a); ses.append(se)
        cover += abs(a - true_auc) <= 1.96 * se
    pos = g.normal(1, 1, m); neg = g.normal(0, 1, k)
    boot = [ev_delong(g.choice(pos, m), g.choice(neg, k))[0] for _ in range(1000)]
    print(f'AUC with {m} positives and {k} negatives: true {true_auc:.4f}; sd over data sets {np.std(aucs):.4f}; '
          f'mean DeLong SE {np.mean(ses):.4f}; one-sample stratified bootstrap SE {np.std(boot):.4f}; '
          f'95% DeLong interval coverage {cover/reps:.3f}')
ev_auc()
```

With 60 positives and 240 negatives whose scores are normal with unit separation (true AUC 0.7602), the AUC's standard deviation over 1,000 independent test sets is 0.0351, DeLong's estimated standard error averages 0.0341, and 95 percent DeLong intervals cover the true AUC in 94.5 percent of test sets; a stratified bootstrap on one test set gives a standard error of 0.0270, an estimate with its own sampling variability. A reported AUC difference of 0.02 between two models on such a test set is well within noise unless the paired covariance is large.

**Exercise 11.T1.** A team selects a model by the lowest absolute error between predicted probabilities and outcomes. What forecasts does this criterion reward? **Solution.** Absolute error is not a proper scoring rule: for $y\sim\mathrm{Bernoulli}(p)$ its expected value $p(1-q)+(1-p)q$ is linear in $q$ and minimised at $q=1$ if $p>\tfrac12$ and $q=0$ otherwise. It rewards pushing every forecast to 0 or 1. Use a proper rule (log loss or Brier score).

**Exercise 11.T2.** Model A has ECE 0.031 with 15 bins on 2,000 test examples; model B has ECE 0.024 with 10 bins on 20,000 examples. Which is better calibrated? **Solution.** The numbers are not comparable. A perfectly calibrated model with confidences spread over $[0,1]$ would show a binned ECE of about $0.31\sqrt{M/n}$: roughly 0.027 for A's setting and 0.007 for B's (less if confidences cluster near 1, where $\bar p(1-\bar p)$ is small). A's value is consistent with perfect calibration, B's is about three times its noise floor. Recompute both with the same estimator, the same binning (or SmoothECE) and confidence intervals on a common test set.

**Exercise 11.T3.** After temperature scaling, a classifier's NLL improves but its top-label ECE stays the same. How is that possible? **Solution.** Temperature scaling is one parameter fitted to minimise NLL, a proper score that weighs all classes' probabilities; it can improve the full predictive distribution (canonical calibration) while leaving the top-label reliability curve unchanged, or it can trade one for the other. The two measures target different notions of calibration, and neither can change accuracy or the ranking of classes.

## Implementation laboratory

```python
import numpy as np, torch
rng = np.random.default_rng(0)

# ROC-AUC from scratch: fraction of correctly ordered positive-negative pairs (ties count 1/2).
def auc(scores, labels):
    order = np.argsort(scores); s = scores[order]; y = labels[order]
    ranks = np.empty(len(s)); i = 0
    while i < len(s):                              # average ranks over ties
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]: j += 1
        ranks[i:j + 1] = (i + j) / 2 + 1; i = j + 1
    npos, nneg = y.sum(), len(y) - y.sum()
    if npos == 0 or nneg == 0:
        raise ValueError("AUC requires positive and negative examples")
    return (ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)

y = (rng.random(2000) < 0.1).astype(int)
score = y * 1.0 + rng.standard_normal(2000)
brute = np.mean([[sp > sn for sn in score[y == 0]] for sp in score[y == 1]])
print("AUC:", auc(score, y), "pairwise:", brute, "after monotone transform:", auc(np.exp(3 * score), y))

# Average precision over score thresholds, with equal scores grouped.
def average_precision(scores, labels):
    scores, labels = np.asarray(scores), np.asarray(labels)
    positives = labels.sum()
    if positives == 0:
        raise ValueError("average precision requires at least one positive")
    order = np.argsort(-scores)
    scores, hits = scores[order], labels[order]
    group_ends = np.r_[np.flatnonzero(scores[1:] != scores[:-1]), len(scores) - 1]
    true_positives = np.cumsum(hits)[group_ends]
    precision = true_positives / (group_ends + 1)
    recall = true_positives / positives
    return np.sum(precision * np.diff(np.r_[0, recall]))

assert average_precision([.5, .5], [1, 0]) == .5
assert average_precision([.5, .5], [0, 1]) == .5
print("AP:", average_precision(score, y), " random-score AP:",
      average_precision(rng.random(2000), y), " prevalence:", y.mean())

# Overconfident logits, ECE, and temperature scaling (accuracy unchanged).
n, K = 6000, 10
true = rng.integers(0, K, n)
logits = rng.standard_normal((n, K)); logits[np.arange(n), true] += 2.0
logits *= 3.0                                      # inflate logits: overconfident model
def ece(probs, labels, bins=15):
    conf = probs.max(1); pred = probs.argmax(1); acc = (pred == labels)
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return e
tune, cal, test = slice(0, 2000), slice(2000, 4000), slice(4000, None)
assert set(range(n)[tune]).isdisjoint(range(n)[cal])
assert set(range(n)[cal]).isdisjoint(range(n)[test])
assert set(range(n)[tune]).isdisjoint(range(n)[test])
z = torch.tensor(logits); t = torch.tensor(true)
logT = torch.zeros(1, requires_grad=True)
opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=200)
def closure():
    opt.zero_grad(); loss = torch.nn.functional.cross_entropy(z[tune] / logT.exp(), t[tune]); loss.backward(); return loss
opt.step(closure)
T = logT.exp().item()
p_before = torch.softmax(z[test], 1).numpy(); p_after = torch.softmax(z[test] / T, 1).numpy()
print(f"T={T:.2f}  ECE before={ece(p_before, true[test]):.3f} after={ece(p_after, true[test]):.3f}  "
      f"accuracy before={(p_before.argmax(1) == true[test]).mean():.3f} after={(p_after.argmax(1) == true[test]).mean():.3f}")

# Split conformal: temperature is frozen from tune; cal labels were untouched.
# The guarantee is marginal under exchangeability, not a claim about one test sample.
alpha = 0.1
probs_cal = torch.softmax(z[cal] / T, 1).numpy(); probs_test = p_after
n_cal = len(probs_cal)
s_cal = 1 - probs_cal[np.arange(n_cal), true[cal]]
rank = int(np.ceil((n_cal + 1) * (1 - alpha)))
qhat = np.sort(s_cal)[rank - 1] if rank <= n_cal else np.inf
sets = (1 - probs_test) <= qhat
coverage = sets[np.arange(len(sets)), true[test]].mean()
print(f"conformal coverage={coverage:.3f} (target >= {1 - alpha}), mean set size={sets.sum(1).mean():.2f}")

# Unbiased pass@k.
def pass_at_k(n, c, k):
    if n - c < k: return 1.0
    return 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))
print("pass@1, pass@10 with n=200 samples, c=12 correct:", pass_at_k(200, 12, 1), pass_at_k(200, 12, 10))

# NDCG@5 for graded relevance.
def ndcg(rels, k):
    rels = np.asarray(rels, float)
    dcg = lambda r: ((2 ** r[:k] - 1) / np.log2(np.arange(2, min(k, len(r)) + 2))).sum()
    ideal = dcg(np.sort(rels)[::-1])
    # This example assigns zero to queries with no positive graded gains.
    return dcg(rels) / ideal if ideal > 0 else 0.0
assert ndcg([0, 0, 0], 3) == 0.0
print("NDCG@5:", ndcg([3, 2, 0, 1, 2], 5), ndcg([0, 1, 2, 2, 3], 5))
```

## Interview questions with model answers

**"What does an AUC of 0.85 mean?"** If the score distributions have no ties, a randomly chosen positive receives a higher score than a randomly chosen negative 85% of the time. With ties, the 0.85 includes half the tie probability. It measures ranking only: it is unchanged by monotone transformations of the scores, insensitive to prevalence, and silent about calibration and about performance at any particular threshold.

**"ROC or precision-recall curve for fraud detection?"** Precision-recall: positives are rare, and the operating region of interest has a very low false positive rate, where the ROC curve compresses large differences in the number of false alarms. Precision reflects the actual alert workload.

**"Your classifier is 95% accurate. Is it good?"** Compare with the majority-class baseline and the cost of each error type; report precision, recall, and a threshold-free metric, check calibration if probabilities are used, and break results down by class and slice.

**"What is a proper scoring rule, and why is accuracy not one?"** A rule whose expected value is optimized by reporting the true distribution; log loss and Brier score are strictly proper. Accuracy depends only on the argmax, so it does not reward honest probabilities.

**"How do you calibrate a neural network, and does it change accuracy?"** Fit a temperature on held-out data by minimizing NLL; dividing logits by a positive scalar preserves the argmax, so accuracy is unchanged. Use isotonic regression or vector scaling with more data; recalibrate after distribution shift.

**"What does conformal prediction guarantee?"** Under exchangeability, the prediction set contains the true label with probability at least $1-\alpha$, marginally over test points, for any model; it does not guarantee coverage for every input or under distribution shift.

**"How do you estimate pass@k?"** Sample $n\ge k$ completions, count $c$ correct, and use $1-\binom{n-c}{k}/\binom nk$ per problem, averaged over problems; it is unbiased and lower-variance than taking the first $k$ samples.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Evaluation questions are where interviewers find out whether a candidate can be trusted with a decision: almost every metric has a regime in which it misleads, and the answers below say which.

**Q1 (math). "Prove that ROC AUC equals the probability that a random positive is scored above a random negative."** The ROC curve plots $\mathrm{TPR}(t)=P(S^+>t)$ against $\mathrm{FPR}(t)=P(S^->t)$ as the threshold $t$ decreases. The area is $\int\mathrm{TPR}\thinspace d\mathrm{FPR}$. Changing variables to the threshold, $d\mathrm{FPR}=f^-(t)\thinspace dt$ in magnitude, where $f^-$ is the density of negative scores, gives $\int P(S^+>t)f^-(t)\thinspace dt=P(S^+>S^-)$ for independent draws. With ties counted as one half, the empirical AUC is the Mann–Whitney $U$ statistic divided by $n^+n^-$. Consequences: AUC is invariant to any strictly increasing transformation of the scores, so it says nothing about calibration; it does not depend on the class prior; and it weighs all thresholds, including ones that will never be used. The Gini coefficient used in credit scoring is $2\thinspace\mathrm{AUC}-1$.

**Q2 (math). "A fraud model has a true-positive rate of 90% and a false-positive rate of 1%. Fraud prevalence is 0.1%. What is its precision?"** Precision is $P(\text{fraud}\mid\text{flagged})=\mathrm{TPR}\thinspace\pi/(\mathrm{TPR}\thinspace\pi+\mathrm{FPR}(1-\pi))$. With $\pi=0.001$, this is $0.0009/(0.0009+0.00999)\approx0.083$: about 92% of alerts are false. The same ROC point gives precision $0.909$ at prevalence $10\%$. Precision, and the precision–recall curve, depend on prevalence, while the ROC curve does not. That is why the PR curve is the more informative display for rare-positive problems (the baseline of a random classifier's PR-AUC is the prevalence, not $0.5$), and why a precision number reported on a balanced test set says nothing about deployment unless it is converted with the deployment prevalence. The operational follow-up is capacity: at 100,000 transactions a day, this model flags about 1,090, of which 90 are fraud.

**Q3 (math). "For a calibrated classifier, which threshold minimizes the expected cost, and which maximizes F1?"** If false positives cost $c_{\text{FP}}$ and false negatives $c_{\text{FN}}$, predicting positive at a point with probability $p$ costs $(1-p)c_{\text{FP}}$ in expectation, and predicting negative costs $pc_{\text{FN}}$. So predict positive when $p>c_{\text{FP}}/(c_{\text{FP}}+c_{\text{FN}})$; with equal costs the threshold is $1/2$, and if a missed fraud costs 50 times a false alert, it is $1/51\approx0.02$. F1 is not an expected cost of individual decisions, and its optimal threshold depends on the data: Lipton, Elkan, and Naryanaswamy (2014) showed that for a calibrated classifier the F1-optimal threshold equals half of the optimal F1 score. (In the laboratory's simulation the best F1 is $0.434$, reached at a threshold of $0.21$, against the prediction $0.217$; the F1 curve is flat near its maximum.) Since the best F1 is below one, the optimal threshold is below $1/2$, often far below for rare classes. In practice the threshold should be chosen on validation data for the metric that reflects the decision, and recomputed when prevalence changes.

**Q4 (math). "Decompose the Brier score. How is it related to calibration?"** The Brier score is the mean squared error of probabilistic predictions, $\frac1n\sum_i(p_i-y_i)^2$. Grouping predictions into bins with mean forecast $\bar p_k$, observed frequency $\bar y_k$, and count $n_k$, Murphy's decomposition is $\mathrm{BS}=\underbrace{\tfrac1n\sum_kn_k(\bar p_k-\bar y_k)^2}_{\text{reliability}}-\underbrace{\tfrac1n\sum_kn_k(\bar y_k-\bar y)^2}_{\text{resolution}}+\underbrace{\bar y(1-\bar y)}_{\text{uncertainty}}$ (exact when predictions take only the bin values). Reliability is a calibration error; resolution measures how much the forecasts separate cases with different outcome rates; uncertainty depends only on the base rate. A forecaster that always predicts the base rate is perfectly calibrated (reliability zero) and useless (resolution zero). This is the precise sense in which calibration is necessary but not sufficient, and why calibration methods such as temperature scaling, which change reliability but cannot increase resolution beyond what the ranking provides, never make a poor model good.

**Q5 (depth). "What is wrong with the expected calibration error (ECE) as usually reported?"** ECE bins predictions by confidence, typically into 15 equal-width bins, and averages $\vert\mathrm{acc}-\mathrm{conf}\vert$ weighted by bin size. Its value depends on the number and placement of bins, so numbers from different papers are not comparable. With equal-width bins most predictions of a confident model fall in the top bin and the rest are estimated from few points, which adds noise. The estimator is biased upward for small samples: even a perfectly calibrated model has positive expected ECE because of sampling noise in each bin's accuracy. ECE can also be minimized by a useless predictor (the base rate in every case, Q4). And for multiclass models, top-label ECE ignores the calibration of the other classes. Better practice reports a proper scoring rule such as log loss or the Brier score alongside ECE, uses equal-mass bins or a debiased estimator, shows a reliability diagram with bin counts, and gives a bootstrap interval.

**Q6 (depth). "Why does temperature scaling not change accuracy, and why are deep networks often overconfident?"** Temperature scaling divides all logits by a scalar $T>0$ fitted by minimizing negative log-likelihood on a validation set. Dividing by a positive constant preserves the order of the logits, so the argmax, and therefore accuracy, is unchanged; only the confidence changes. Overconfidence arises because cross-entropy training keeps pushing logits apart after the training set is classified correctly: the loss approaches zero only as the margin approaches infinity, and large-capacity networks trained to near-zero training loss, with weak weight decay and batch normalization, end with logits that are too large for held-out data (Guo et al., 2017). Label smoothing, mixup, and focal loss reduce overconfidence during training; the laboratory in this chapter fits a temperature by one-dimensional optimization. Under distribution shift, a temperature fitted in-distribution is again overconfident, which is a limit of every post-hoc method.

**Q7 (stats). "Your test set has 1,000 examples and model A scores 85.0% while model B scores 86.5%. Is B better?"** The standard error of one accuracy near $0.85$ is $\sqrt{0.85\times0.15/1000}\approx0.011$, so each 95% interval is about $\pm2.2$ points and the two intervals overlap. But comparing overlapping intervals is the wrong test, because both models are evaluated on the same examples and their errors are correlated. McNemar's test uses only the discordant examples: if A is wrong and B right on $b$ examples, and the reverse on $c$, then under the null each discordant example is equally likely to favour either, and $(b-c)^2/(b+c)$ is approximately $\chi^2_1$. With $b=45$ and $c=30$ (a difference of 15 examples, 1.5 points), the statistic is $3.0$ and $p\approx0.083$: not significant at the 5% level. With $b=25$ and $c=10$, the same 1.5-point difference gives $6.4$ and $p\approx0.011$. The paired analysis can therefore be much more powerful than the unpaired one, depending on how often the models disagree. Variability across training seeds is a separate source of uncertainty that a single test-set comparison ignores (Chapter 62).

**Q8 (breadth). "Macro-, micro-, and weighted-averaged F1: which do you report for an imbalanced multiclass problem?"** Micro-averaging pools all decisions before computing precision and recall; for single-label multiclass classification micro-F1 equals accuracy and is dominated by frequent classes. Macro-averaging computes F1 per class and takes the unweighted mean, so every class counts equally, which exposes poor performance on rare classes. Weighted averaging weights per-class F1 by support and therefore sits close to micro. If rare classes matter, report macro-F1 together with per-class metrics and a confusion matrix; if the operational cost is per decision, micro (accuracy) or an explicit cost matrix is right. The trap is to report a weighted average on an imbalanced problem and call it balanced.

**Q9 (breadth). "Define NDCG and say when MRR or recall@k is more appropriate."** For a ranked list with graded relevance $r_i$ at position $i$, $\mathrm{DCG@}k=\sum_{i=1}^k(2^{r_i}-1)/\log_2(i+1)$, and NDCG divides by the DCG of the ideal ordering, so it lies in $[0,1]$ and rewards putting highly relevant items early. Mean reciprocal rank averages $1/\mathrm{rank}$ of the first relevant item and suits tasks with one correct answer, such as question answering or known-item search. Recall@k measures the fraction of relevant items retrieved in the top $k$ and suits the candidate-generation stage of a recommender or RAG pipeline (Chapter 34), where a later reranker fixes the order. Offline ranking metrics are only proxies: they are computed on logged interactions that the previous system chose to show, so they are biased toward that system unless corrected by counterfactual methods (Chapter 54).

**Q10 (stats). "Why is MAPE a dangerous metric for forecasting?"** The mean absolute percentage error, $\frac1n\sum\vert y_i-\hat y_i\vert/\vert y_i\vert$, is undefined when an actual value is zero and explodes when actuals are small, so a few low-volume items dominate it. It is asymmetric: an over-forecast can have unbounded percentage error while an under-forecast is capped at 100% (for non-negative forecasts), so minimizing MAPE favours forecasts that are biased low. In fact the minimizer of expected absolute percentage error for a single series is a weighted median that lies below the ordinary median. Alternatives are the weighted absolute percentage error, $\sum\vert y-\hat y\vert/\sum\vert y\vert$, which aggregates before dividing, scaled errors such as MASE, which divide by the error of a naive forecast, and quantile losses when the decision depends on a service level (Chapter 53).

**Q11 (stats). "A team has submitted to a held-out leaderboard 300 times. Can you trust the top score?"** Each submission that is kept or discarded based on the test score turns the test set into a validation set, and the best of many noisy scores is biased upward. With 300 models that are all equally good, scored on 10,000 examples with accuracy around $0.9$ (standard error $0.003$), the maximum observed score exceeds the true accuracy by about $2.9$ standard errors, roughly $0.9$ points, purely by selection. Adaptivity, choosing what to try next based on previous scores, makes this worse in principle, although large empirical studies of Kaggle and of reproduced ImageNet test sets found less overfitting than worst-case theory allows. Safeguards are a final held-out set used once, limits on the number of submissions, coarse-grained leaderboard feedback, and reporting confidence intervals that account for the number of comparisons (Chapter 63's laboratory checks the winner's curse among null variants).

**Q12 (breadth). "What is the equal error rate, and when is it the wrong metric?"** It is the error rate at the threshold where the false-reject and false-accept rates are equal, read off the DET or ROC curve; for equal-variance Gaussian scores it is $\Phi(-d'/2)$. It is threshold-free and good for comparing verification systems, but deployed systems operate far from it, at very low false-accept rates or rare targets. Use the detection cost at the deployment prior and costs (minimum DCF for discrimination, actual DCF for the chosen threshold) or the miss rate at a fixed false-accept rate; two systems can rank differently by EER and by cost at the operating point.

```python
# Checks for the interview answers of this section.
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score, f1_score, ndcg_score
rng = np.random.default_rng(0)

# Q1: AUC equals P(S+ > S-) and is invariant to monotone transforms.
sp = rng.normal(1.0, 1.0, 3000); sn = rng.normal(0.0, 1.0, 5000)
yv = np.r_[np.ones(3000), np.zeros(5000)]; s = np.r_[sp, sn]
pairs = np.mean(sp[:, None] > sn[None, :])
print("Q1 AUC, pairwise probability, AUC of exp(score):", round(roc_auc_score(yv, s), 5), round(pairs, 5), round(roc_auc_score(yv, np.exp(s)), 5))

# Q2: precision at low prevalence.
for pi in (0.001, 0.1):
    print(f"Q2 prevalence {pi}: precision {0.9 * pi / (0.9 * pi + 0.01 * (1 - pi)):.3f}")
print("Q2 flags per 100k at 0.1%:", 100_000 * (0.9 * 0.001 + 0.01 * 0.999), " of which fraud:", 100_000 * 0.9 * 0.001)

# Q3: F1-optimal threshold = F1*/2 for calibrated probabilities.
p = rng.beta(0.5, 4, 400_000); y = rng.random(p.size) < p
ths = np.linspace(0.01, 0.9, 300); f1s = []
for t in ths:
    pred = p > t; tp = np.sum(pred & y); f1s.append(2 * tp / (pred.sum() + y.sum()))
f1s = np.array(f1s); print("Q3 best F1:", round(f1s.max(), 4), " at threshold", round(ths[f1s.argmax()], 4), " F1*/2 =", round(f1s.max() / 2, 4))
print("Q3 cost threshold for c_FN = 50 c_FP:", round(1 / 51, 4))

# Q4: Murphy decomposition is exact for binned forecasts; base-rate forecaster has zero reliability and resolution.
pb = rng.choice([0.1, 0.3, 0.6, 0.9], 50_000); yb = rng.random(pb.size) < np.clip(pb + 0.05, 0, 1)
bs = np.mean((pb - yb) ** 2); ybar = yb.mean(); rel = res = 0.0
for v in np.unique(pb):
    m = pb == v; rel += m.sum() * (v - yb[m].mean()) ** 2; res += m.sum() * (yb[m].mean() - ybar) ** 2
print("Q4 Brier, rel - res + unc:", round(bs, 6), round(rel / pb.size - res / pb.size + ybar * (1 - ybar), 6))

# Q5: ECE of a perfectly calibrated model is positive on a finite sample and depends on the bin count.
def ece(conf, correct, bins):
    edges = np.linspace(0, 1, bins + 1); e = 0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return e
conf = rng.uniform(0.5, 1.0, 1000); correct = rng.random(1000) < conf
print("Q5 ECE of a calibrated model with 1000 points, 10/15/50 bins:", [round(ece(conf, correct, b), 4) for b in (10, 15, 50)])

# Q6: temperature scaling preserves the argmax.
logits = rng.standard_normal((1000, 10)) * 3
print("Q6 argmax unchanged for T = 0.5, 2, 10:", all((np.argmax(logits / T, 1) == np.argmax(logits, 1)).all() for T in (0.5, 2, 10)))

# Q7: McNemar's test.
for b, c in ((45, 30), (25, 10)):
    chi = (b - c) ** 2 / (b + c); print(f"Q7 b={b}, c={c}: chi2 = {chi:.2f}, p = {stats.chi2.sf(chi, 1):.3f}")
print("Q7 SE of one accuracy at 0.85, n=1000:", round(np.sqrt(0.85 * 0.15 / 1000), 4))

# Q8: micro-F1 equals accuracy for single-label multiclass.
yt = rng.choice(3, 2000, p=[0.8, 0.15, 0.05]); yp = np.where(rng.random(2000) < 0.8, yt, rng.integers(0, 3, 2000))
print("Q8 micro-F1, accuracy, macro-F1:", round(f1_score(yt, yp, average='micro'), 4), round(np.mean(yt == yp), 4), round(f1_score(yt, yp, average='macro'), 4))

# Q9: NDCG by hand vs sklearn.
rel = np.array([[3, 2, 0, 1, 0]]); score = np.array([[0.9, 0.2, 0.8, 0.4, 0.1]])
order = np.argsort(-score[0]); dcg = np.sum((2.0 ** rel[0][order] - 1) / np.log2(np.arange(2, 7)))
idcg = np.sum((2.0 ** np.sort(rel[0])[::-1] - 1) / np.log2(np.arange(2, 7)))
print("Q9 NDCG by hand:", round(dcg / idcg, 4), " (sklearn uses linear gains; with gains 2^r-1 it gives)", round(ndcg_score(2.0 ** rel - 1, score), 4))

# Q10: the MAPE-optimal constant forecast lies below the median.
yy = rng.lognormal(0, 0.8, 100_000); cs = np.linspace(0.2, 3, 1401)
mape = [np.mean(np.abs(yy - c) / yy) for c in cs]
print("Q10 MAPE-optimal constant:", round(cs[np.argmin(mape)], 3), " median:", round(np.median(yy), 3), " mean:", round(yy.mean(), 3))

# Q11: winner's curse among 300 equally good models.
best = (rng.binomial(10_000, 0.9, size=(2000, 300)) / 10_000).max(1)
print("Q11 expected max - true accuracy:", round(best.mean() - 0.9, 4), " in SEs:", round((best.mean() - 0.9) / 0.003, 2))
```

## Exercises

**Exercise 11.1.** A test with recall 0.95 and specificity 0.98 is applied where prevalence is 0.5% . Compute precision and $F_1$.

*Solution.* Per 100,000 people: 500 positives, 475 detected; 99,500 negatives, 1,990 false positives. Precision $475/2465\approx0.193$, recall 0.95, $F_1=2\cdot0.193\cdot0.95/(1.143)\approx0.32$.

**Exercise 11.2.** Prove that AUC is unchanged by any strictly increasing transformation of the scores.

*Solution.* The empirical AUC counts pairs with $s(x^+)>s(x^-)$ (plus half the ties); a strictly increasing $g$ preserves every such inequality and every tie.

**Exercise 11.3.** Show that the expected Brier score of a forecast $q$ for a Bernoulli($p$) event is $(q-p)^2+p(1-p)$.

*Solution.* In the text: expand $p(q-1)^2+(1-p)q^2$.

**Exercise 11.4.** A spam filter outputs calibrated probabilities. Misclassifying legitimate mail as spam costs 20 times as much as letting spam through. What threshold should it use?

*Solution.* Here the "positive" is spam, $c_{FP}=20$ (legitimate flagged), $c_{FN}=1$ (spam passed); flag as spam when $p>20/21\approx0.952$.

**Exercise 11.5.** With $n=999$ calibration points and $\alpha=0.1$, which order statistic is $\hat q$, and what is the exact coverage guarantee?

*Solution.* $\lceil1000\cdot0.9\rceil=900$-th smallest score. The coverage is at least $900/1000=0.9$ under exchangeability. With no ties, the rank of the new score among all 1,000 scores is uniform. The new score is included precisely when its rank is at most 900, so its coverage is exactly 0.9 in that case. Including ties at the cutoff can make coverage larger.

**Exercise 11.6.** Why does the empirical ECE of a perfectly calibrated model tend to be positive, and what happens as the number of bins increases with fixed data?

*Solution.* Within each bin, the observed accuracy fluctuates around the true accuracy, and the absolute value of a zero-mean fluctuation has positive expectation. More bins mean fewer samples per bin, larger fluctuations, and a larger upward bias.

**Exercise 11.7.** Show that for genuine scores $\mathcal N(\mu_1,\sigma^2)$ and impostor scores $\mathcal N(\mu_0,\sigma^2)$ the EER is $\Phi(-d'/2)$ with $d'=(\mu_1-\mu_0)/\sigma$.

*Solution.* At threshold $\tau$, $\mathrm{FRR}=\Phi((\tau-\mu_1)/\sigma)$ and $\mathrm{FAR}=1-\Phi((\tau-\mu_0)/\sigma)=\Phi((\mu_0-\tau)/\sigma)$. They are equal when $\tau-\mu_1=\mu_0-\tau$, i.e. $\tau=(\mu_0+\mu_1)/2$, where both equal $\Phi(-(\mu_1-\mu_0)/(2\sigma))=\Phi(-d'/2)$. Because FRR increases and FAR decreases in $\tau$, the crossing is unique.

## Fundamentals and follow-up

### Calibration and threshold metrics

**Fundamentals.** Three predictions all have score $0.8$, interpreted as a predicted event probability. Two events occur. How does the observed frequency compare?

**Follow-up.** A detector has 90 true positives, 10 false negatives and 90 false positives. Find precision and recall. If tighter thresholding removes 40 false positives and 20 true positives, recompute both.

### Worked solutions

**Fundamentals.** The observed frequency is $2/3$, about $0.667$. It is below $0.8$ by about $0.133$. This group is too small to infer a reliable population calibration error.

**Follow-up.** Precision is the fraction of alerts that are correct, so it starts at $90/(90+90)=0.5$. Recall is the fraction of all positives that are found, so it starts at $90/100=0.9$. The tighter threshold gives precision $70/(70+50)\approx0.583$ and recall $70/100=0.7$. The population of actual positives stays at 100 under either threshold.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS229 (2026)](source:C01). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

For verification metrics: Martin et al., "The DET curve in assessment of detection task performance" (Eurospeech 1997); Brümmer and du Preez, "Application-independent evaluation of speaker detection" (Computer Speech and Language 2006); the NIST Speaker Recognition Evaluation plans, which define the detection cost function; Schroff, Kalenichenko and Philbin, "FaceNet" (CVPR 2015), which reports face verification at fixed false-accept rates.

Fawcett, "An introduction to ROC analysis" (Pattern Recognition Letters, 2006), and Davis and Goadrich, "The relationship between precision-recall and ROC curves" (ICML 2006), cover threshold-free metrics. Gneiting and Raftery, "Strictly proper scoring rules, prediction, and estimation" (JASA, 2007), is the reference on scoring rules. Guo et al., "On calibration of modern neural networks" (ICML 2017), introduced temperature scaling to deep learning; Kumar, Liang, and Ma (NeurIPS 2019) and Nixon et al. (2019) analyse ECE estimation. Angelopoulos and Bates, "A gentle introduction to conformal prediction and distribution-free uncertainty quantification" (2021), is the standard tutorial. Chen et al., "Evaluating large language models trained on code" (2021), introduced the unbiased pass@k estimator. Järvelin and Kekäläinen (2002) defined NDCG.

For prediction-set construction and its limitations, see Angelopoulos and Bates, [A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification](https://arxiv.org/abs/2107.07511). Use the finite-sample order-statistic convention proved above, including the infinite-threshold case, rather than an unspecified interpolated percentile.
