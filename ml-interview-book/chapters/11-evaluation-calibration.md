# Evaluation metrics, calibration, and uncertainty sets

A fraud detector flags ten transactions. Nine of those transactions are fraudulent. That tells us how often the detector is right when it raises an alert. It tells us nothing about the fraudulent transactions that the detector missed. To answer that question we need to know how many fraudulent transactions there were in total. Both measurements use the same nine correct alerts. They differ in what goes in the denominator.

![A complete rare-event confusion matrix makes competing evaluation denominators visible.](../diagrams/foundation-rare-events.svg)

## Classification metrics

### The confusion matrix

For a binary classifier with a decision threshold, every example falls into one of four cells: true positives (TP), false positives (FP), true negatives (TN), and false negatives (FN). Almost every classification metric is a ratio of these counts.

Accuracy is $\frac{TP+TN}{TP+FP+TN+FN}$. Precision (positive predictive value) is $\frac{TP}{TP+FP}$: of the items flagged positive, the fraction that are positive. Recall (sensitivity, true positive rate) is $\frac{TP}{TP+FN}$: of the actual positives, the fraction found. Specificity (true negative rate) is $\frac{TN}{TN+FP}$, and the false positive rate is $1-\text{specificity}=\frac{FP}{FP+TN}$.

**Accuracy and imbalance.** With 1% positives, predicting "negative" for everything is 99% accurate and useless. Accuracy weights all errors equally and is dominated by the majority class. Balanced accuracy gives the same weight to recall and specificity. Its value stays fixed under a change in prevalence if these two class-conditional rates stay fixed.

**Changing the mix of positives and negatives.** Let $\pi=P(Y=1)$ be the positive prevalence and let $A$ be the event that the detector raises an alert. Recall $P(A\mid Y=1)$ and the false-positive rate $P(A\mid Y=0)$ condition on the true class. They stay fixed when only the class proportions change, provided the score distribution within each class and the threshold stay fixed. A shift within a class can change either rate.

The unconditional chance of a correct alert is the chance a transaction is positive times the chance of flagging it given that it is positive. The unconditional chance of a false alert is the corresponding product for negatives. These events are disjoint and together make up all alerts. Thus, for a positive probability of an alert,

```math
P(Y=1\mid A)=
\frac{\pi\thinspace P(A\mid Y=1)}
{\pi\thinspace P(A\mid Y=1)+(1-\pi)\thinspace P(A\mid Y=0)}.
```

With 90 percent recall and a 1 percent false-positive rate, a balanced test set gives precision $0.45/(0.45+0.005)\approx0.989$. At deployment with 1 percent positives and the same conditional rates, 10,000 transactions give about 90 true alerts and 99 false alerts. The expected-rate precision is $90/(90+99)\approx0.476$. The comparison depends on stable conditional rates; in a changed deployment it is better to check them than to assume them.

### F-scores

The $F_1$ score is the harmonic mean of precision $P$ and recall $R$,

```math
F_1=\frac{2PR}{P+R}=\frac{2TP}{2TP+FP+FN}.
```

The harmonic mean is dominated by the smaller value: $P=1$, $R=0.01$ gives $F_1\approx0.02$, where the arithmetic mean would give about 0.5. The general $F_\beta=\frac{(1+\beta^2)PR}{\beta^2P+R}$ gives precision and recall different weights via $1/F_\beta=(1/P+\beta^2/R)/(1+\beta^2)$ when both are positive. Increasing $\beta$ places more emphasis on recall; $F_2$ suits screening, where misses are costly, and $F_{0.5}$ suits settings where false alarms are costly. $F_1$ ignores true negatives entirely, which is appropriate for retrieval-like tasks and inappropriate when correct rejections matter. It is also not a linear function of per-example outcomes, so the $F_1$ of a dataset is not the average of the $F_1$ scores of its parts.

### Multiclass averaging

With $K$ classes, per-class precision, recall, and $F_1$ are computed one-versus-rest and then combined. Macro averaging takes the unweighted mean over classes, giving every class equal importance, so rare classes matter as much as common ones. Micro averaging pools the counts over classes before computing the ratio. For single-label multiclass problems, micro precision, micro recall and micro $F_1$ all equal accuracy. The reason is that every misclassified example is counted exactly twice: as a false positive for the class it was assigned to, and as a false negative for its true class. So the pooled false positives and pooled false negatives both equal the number of errors, and the pooled true positives equal the number of correct predictions. Micro precision and micro recall are then both the number correct divided by the number of examples. Weighted averaging weights each class by its support. Reported numbers can differ substantially between these choices, so the averaging must be stated. The same distinction applies when evaluating across domains. Choose weights that describe the population you want to measure.

**Two domains, two meanings of average.** Model A is 92 percent accurate on English inputs and 60 percent accurate on Spanish inputs. Model B scores 90 and 76 percent. Giving both languages equal weight yields $(0.92+0.60)/2=0.76$ for A and $(0.90+0.76)/2=0.83$ for B. If actual traffic is 95 percent English and 5 percent Spanish, the expected accuracy per request is $0.95(0.92)+0.05(0.60)=0.904$ for A and $0.95(0.90)+0.05(0.76)=0.893$ for B. The ranking changes because the weights answer different questions. Report the two language results beside either average. A benchmark assembled with 100 examples per language cannot estimate the traffic-weighted result by pooling its raw counts.

## Threshold-free summaries

### ROC curves and AUC

Let $s(x)$ be a real-valued score, with higher values meant to indicate the positive class. Predict positive when $s(x)$ is above a threshold. As we lower the threshold, more positive examples are accepted, and so are more negative examples. At each threshold, the receiver operating characteristic (ROC) curve plots the fraction of all negatives accepted on the horizontal axis and the fraction of all positives accepted on the vertical axis.

For an empirical curve with $n_+$ positives and $n_-$ negatives, sort the scores from high to low. Process equal scores together, since a threshold cannot split a tie. Consider a group that contains $g_+$ positives and $g_-$ negatives, with $p$ positives already passed. Sweeping past the group moves horizontally by $g_-/n_-$ and vertically from $p/n_+$ to $(p+g_+)/n_+$. Trapezoidal area over that interval is

```math
\frac{g_-}{n_-}\left(\frac p{n_+}+\frac{g_+}{2n_+}\right).
```

For every negative in the group, the $p$ earlier positives beat it and the $g_+$ positives in the group tie it. The area thus counts all correctly ordered positive-negative pairs, gives half credit to ties, and divides by $n_+n_-$. The population version uses independently drawn positive and negative examples $X^+$ and $X^-$:

```math
\mathrm{AUC}=P\big(s(X^+)>s(X^-)\big)+\tfrac12P\big(s(X^+)=s(X^-)\big).
```

**Quick exercise.** The positive scores are $0.9$ and $0.5$. The negative scores are $0.5$ and $0.2$. What is the AUC?

**Solution.** The higher positive beats both negatives. The lower positive beats $0.2$ and ties $0.5$. That is $2+1+1/2=3.5$ out of four pairs, for AUC $0.875$. Treating the tied examples as if one had a higher score would give a result that depended on their order in the data file.

Any strictly increasing transformation keeps every pair in the same order and preserves ties. This is why AUC can stay fixed even if the transformation substantially changes probability calibration. AUC also stays fixed under a pure prevalence change with the same class-conditional score distributions. If those distributions change, AUC can change too. For a service that only tolerates very few false alarms, report the relevant part of the curve and the metrics at the intended threshold.

### Precision-recall curves

The precision-recall curve plots precision against recall as the threshold varies. For a score independent of the label, conditioning on acceptance leaves the positive probability equal to the prevalence $\pi$ whenever some examples are accepted. This is the population precision baseline. A finite random ranking can produce a different average precision. With rare positives, PR curves expose differences between classifiers that look nearly identical in ROC space, because precision reacts strongly to the absolute number of false positives. **Average precision (AP)** summarizes the threshold sweep. At distinct score threshold $k$, write $P_k$ for precision and $R_k$ for recall. Start the sweep above the highest score with $R_0=0$. Each newly included group contributes $(R_k-R_{k-1})P_k$, its share of positive examples times the precision at that threshold. Sum these terms to get AP. A threshold accepts or rejects a whole tie group, so process equal scores together. For scores $(0.5,0.5)$ with one positive and one negative, there is one threshold with a positive recall gain. Its recall is 1 and its precision is $1/2$, so AP is $1/2$ in either row order. This step sum is a different convention from trapezoidal area. State which summary you use. Prefer PR curves and AP when positives are rare and the positive class is the focus, as in fraud detection, retrieval, and object detection (where mean average precision over classes and IoU thresholds is the standard metric, Chapter 50).

### Verification metrics: DET curves, equal error rate and detection cost

Biometric and identity **verification** systems (speaker verification, face verification as in FaceNet, fraud and duplicate-account checks) compare a trial against a claimed identity and accept or reject. The two errors have their own names: the **false-reject rate** (FRR, also miss rate, $P_{\mathrm{miss}}$: genuine trials rejected) and the **false-accept rate** (FAR, also false-alarm rate, $P_{\mathrm{fa}}$: impostor trials accepted). They are the complement of the true-positive rate and the false-positive rate of a ROC curve. The **detection error trade-off** (DET) curve (Martin et al., 1997) plots $P_{\mathrm{miss}}$ against $P_{\mathrm{fa}}$, with both axes on a **probit** scale. An error rate $P$ is plotted at the position $\Phi^{-1}(P)$, where $\Phi$ is the standard normal distribution function and $\Phi^{-1}$ its inverse. This stretches the region of small error rates, so good systems, whose curves sit near the origin, remain readable. It also turns a common case into a straight line, as the next paragraph shows.

The **equal error rate** (EER) is the error rate at the threshold where FRR and FAR are equal, the point where the DET curve crosses the diagonal. It summarises the curve in one number without choosing a threshold.

**The Gaussian case, step by step.** Suppose genuine scores are $\mathcal N(\mu_1,\sigma^2)$ and impostor scores $\mathcal N(\mu_0,\sigma^2)$, with $\mu_1>\mu_0$. Their separation in standard deviations is $d'=(\mu_1-\mu_0)/\sigma$. A trial is accepted when its score is at least the threshold $t$. A genuine trial is rejected when its score falls below $t$, so $P_{\mathrm{miss}}(t)=\Phi\left((t-\mu_1)/\sigma\right)$. An impostor is accepted when its score is at least $t$, so $P_{\mathrm{fa}}(t)=1-\Phi\left((t-\mu_0)/\sigma\right)=\Phi\left((\mu_0-t)/\sigma\right)$, using the symmetry $1-\Phi(a)=\Phi(-a)$.

On the probit axes the curve has coordinates $\Phi^{-1}(P_{\mathrm{fa}})=(\mu_0-t)/\sigma$ and $\Phi^{-1}(P_{\mathrm{miss}})=(t-\mu_1)/\sigma$. Their sum is $-d'$ for every threshold, so the DET curve is the straight line $x+y=-d'$. The two errors are equal when $t-\mu_1=\mu_0-t$, that is, at the midpoint $t=(\mu_0+\mu_1)/2$, which gives

```math
\mathrm{EER}=\Phi\left(-d'/2\right).
```

For $d'=2$, $\mathrm{EER}=\Phi(-1)\approx0.159$. The AUC of the same scores is the probability that a genuine score exceeds an impostor score. The difference of the two scores is Gaussian with mean $\mu_1-\mu_0$ and variance $2\sigma^2$, so $\mathrm{AUC}=\Phi\left((\mu_1-\mu_0)/(\sigma\sqrt2)\right)=\Phi(d'/\sqrt2)$, about $0.921$ for $d'=2$. Both depend only on $d'$ here, but they are different summaries, and with unequal variances they can rank systems differently.

The EER is a convenient comparison number but rarely the operating point. Deployed systems run at very low false-accept rates (one in ten thousand for device unlocking) or with very rare targets, so the NIST speaker recognition evaluations use the **detection cost function**

```math
C_{\mathrm{det}}=C_{\mathrm{miss}}\thinspace P_{\mathrm{target}}\thinspace P_{\mathrm{miss}}(\tau)+C_{\mathrm{fa}}\thinspace(1-P_{\mathrm{target}})\thinspace P_{\mathrm{fa}}(\tau),
```

Here $P_{\mathrm{target}}$ is the prior probability that a trial is genuine, and $C_{\mathrm{miss}}$ and $C_{\mathrm{fa}}$ are the costs of the two errors. The cost is normalised by $\min(C_{\mathrm{miss}}P_{\mathrm{target}},C_{\mathrm{fa}}(1-P_{\mathrm{target}}))$. That is the cost of the better of the two trivial systems: rejecting everything costs $C_{\mathrm{miss}}P_{\mathrm{target}}$, and accepting everything costs $C_{\mathrm{fa}}(1-P_{\mathrm{target}})$. A normalised DCF of 1 therefore means the system is no better than the better trivial one at that prior.

The **minimum DCF** minimises over the threshold $\tau$ and measures discrimination at the operating point. The **actual DCF** uses the threshold the system actually chose, and the gap between the two measures calibration loss. Many verification systems output a **log-likelihood ratio** $\mathrm{LLR}(s)=\log\frac{p(s\mid\text{genuine})}{p(s\mid\text{impostor})}$. If those ratios are calibrated, the optimal threshold follows from expected costs. Accepting a trial with score $s$ has expected cost proportional to $C_{\mathrm{fa}}(1-P_{\mathrm{target}})\thinspace p(s\mid\text{impostor})$, and rejecting it has cost proportional to $C_{\mathrm{miss}}P_{\mathrm{target}}\thinspace p(s\mid\text{genuine})$. Accepting is cheaper exactly when

```math
\mathrm{LLR}(s)>\tau=\log\frac{C_{\mathrm{fa}}(1-P_{\mathrm{target}})}{C_{\mathrm{miss}}P_{\mathrm{target}}}.
```

With equal costs and $P_{\mathrm{target}}=0.01$, $\tau=\log99\approx4.60$: a trial is accepted only if it is about 99 times more likely under the genuine hypothesis. $C_{\mathrm{llr}}$, the log-likelihood-ratio cost (Brümmer and du Preez, 2006), is the average of $\log_2\left(1+e^{-\mathrm{LLR}}\right)$ over genuine trials and $\log_2\left(1+e^{\mathrm{LLR}}\right)$ over impostor trials, with the two averages weighted equally. It is the log score of the LLRs at prior one half, it integrates the detection cost over all operating points, and it is a proper scoring rule.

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

## More classification metrics that interviews ask about

The metrics above cover most questions. A few others come up regularly in credit scoring, marketing, recommendation and tagging. Each answers a question that accuracy, $F_1$ or AUC leaves open. One small example serves for the first three.

**The example.** Ten customers are sorted by a model's score, highest first. The true labels, in that order, are 1, 1, 0, 1, 0, 0, 1, 0, 0, 0, so there are 4 positives and 6 negatives. Suppose the four highest-scoring customers are predicted positive. Three of them are positive, so $TP=3$ and $FP=1$. One positive was left out, so $FN=1$, and the remaining five are correct rejections, so $TN=5$.

### Matthews correlation coefficient

$F_1$ ignores true negatives, and it changes if the two classes swap names. The **Matthews correlation coefficient** (MCC) uses all four cells and treats the two classes symmetrically. It is the ordinary Pearson correlation between two columns of zeros and ones: the true label $y$ and the predicted label $\hat y$.

To derive it, let $n$ be the number of examples. The average of $y\hat y$ is $TP/n$, because the product is 1 only for true positives. The average of $y$ is $(TP+FN)/n$ and the average of $\hat y$ is $(TP+FP)/n$. The covariance is the average of the product minus the product of the averages. Put both over $n^2$ and use $n=TP+FP+FN+TN$:

```math
\frac{TP(TP+FP+FN+TN)-(TP+FN)(TP+FP)}{n^2}=\frac{TP\cdot TN-FP\cdot FN}{n^2}.
```

A zero-one variable with mean $m$ has variance $m(1-m)$. For $y$ this is $(TP+FN)(TN+FP)/n^2$, and for $\hat y$ it is $(TP+FP)(TN+FN)/n^2$. Dividing the covariance by the square root of the product of the variances cancels $n^2$:

```math
\mathrm{MCC}=\frac{TP\cdot TN-FP\cdot FN}{\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}}.
```

It is 1 for perfect predictions, 0 when prediction and label are uncorrelated, and $-1$ when every prediction is wrong. If the model predicts a single class for everything, the denominator is zero and the correlation is undefined; libraries commonly return 0. In the example, $\mathrm{MCC}=(3\cdot5-1\cdot1)/\sqrt{4\cdot4\cdot6\cdot6}=14/24\approx0.583$.

**Why it is asked.** Take 95 positives and 5 negatives, and a model with $TP=90$, $FN=5$, $FP=4$, $TN=1$. Accuracy is 0.91 and $F_1$ is 0.952, which look excellent. But the model recognizes only one of the five negatives. MCC is $(90-20)/\sqrt{94\cdot95\cdot5\cdot6}\approx0.135$, which exposes the problem. Computing $F_1$ for the rare class instead gives 0.18, which exposes it too. So the first repair for a misleading $F_1$ is to make the rare class the positive one. MCC still depends on prevalence, so a value from one dataset should not be compared with a value from another that has a different class mix.

### The Kolmogorov–Smirnov statistic

Credit-risk teams often report **KS**. Lower the threshold one example at a time and record the true-positive rate minus the false-positive rate. KS is the largest value of that difference:

```math
\mathrm{KS}=\max_\tau\big(\mathrm{TPR}(\tau)-\mathrm{FPR}(\tau)\big).
```

In the example, each positive adds $1/4$ and each negative subtracts $1/6$. The differences after each customer are 0.25, 0.50, 0.33, 0.58, 0.42, 0.25, 0.50, 0.33, 0.17 and 0. The maximum is $3/4-1/6\approx0.583$, reached after four customers. On the ROC plot, KS is the largest vertical distance between the curve and the diagonal. It equals the two-sample Kolmogorov–Smirnov statistic of Chapter 4, applied to the scores of the positives and the scores of the negatives.

KS describes one threshold, and that threshold maximizes the average of recall and specificity. It is therefore the right operating point only when a missed positive, weighted by how common positives are, costs the same as a false alarm weighted by how common negatives are. AUC averages over all thresholds. The two can rank models differently, so choose the operating threshold from costs (see "Decisions and thresholds" below) and use KS as a summary of separation.

### Cumulative gains and lift

A marketing team can call only some customers. It asks: if we call the top 40% by score, what share of all the buyers do we reach? The **cumulative gain** at depth $q$ is that share. It is recall when the fraction $q$ with the highest scores is predicted positive. **Lift** divides it by $q$, the share that random calling would reach. Since recall is $TP/(n\pi)$, where $\pi$ is the prevalence, and $qn$ customers are called,

```math
\mathrm{lift}(q)=\frac{\mathrm{recall}(q)}{q}=\frac{TP}{qn\pi}=\frac{\mathrm{precision}(q)}{\pi}.
```

In the example, calling the top 4 of 10 reaches 3 of the 4 buyers. The gain is 75% and the lift is $0.75/0.4=1.875$: the calls are 1.875 times as productive as random ones. For the top 2 the lift is $1/0.4=2.5$. No lift can exceed $1/\pi$, because precision cannot exceed 1, nor $1/q$, because recall cannot. A lift of 2.5 is therefore perfect at 40% prevalence and modest at 1% prevalence. Always report the depth and the prevalence with a lift.

### Partial AUC

If a service can never run above a 1% false-positive rate, the rest of the ROC curve is irrelevant. **Partial AUC** is the area under the ROC curve from a false-positive rate of 0 up to a limit $a$. In the example take $a=1/3$, which covers the first two of the six negatives. When the first negative is accepted, 2 of 4 positives have already been accepted, and when the second is accepted, 3 of 4 have. The area is $\frac16\cdot\frac24+\frac16\cdot\frac34\approx0.208$.

The largest possible value is $a\approx0.333$ and a random ranking gives $a^2/2\approx0.056$, so the raw area is hard to read. The standardized version (McClish, 1989) maps random to 0.5 and perfect to 1:

```math
\frac12\left(1+\frac{0.208-0.056}{0.333-0.056}\right)\approx0.775.
```

Some libraries return this standardized value under the name AUC with a maximum false-positive rate, so state which version you report. When there are few negatives below the limit, the estimate is noisy: here it rests on two of them.

### Grouped AUC for ranking within a user

A recommender ranks items *for one user*. A global AUC also compares an item shown to one user with an item shown to another, a comparison the product never makes. **Grouped AUC** (GAUC) computes AUC separately for each user $u$ and averages, usually weighted by the number of impressions $w_u$:

```math
\mathrm{GAUC}=\frac{\sum_uw_u\mathrm{AUC}_u}{\sum_uw_u}.
```

**Example.** Ana clicks often. Her four items have scores 0.9, 0.8, 0.7 and 0.6, with labels 0, 1, 1, 1. Ben clicks rarely. His scores are 0.4, 0.3, 0.2 and 0.1, with labels 0, 0, 0, 1. For both users every clicked item scores below every item that was not clicked, so both AUCs are 0, and GAUC is 0. The global AUC is $9/16\approx0.56$, because Ana's three clicked items beat Ben's three unclicked ones. The model has learned who clicks, not what each person prefers.

A user with only clicks, or no clicks, has no positive-negative pair and no AUC. Such users are left out, and their share should be reported. GAUC is the metric to check when offline AUC rises after adding user features but the online click rate does not move. NDCG per user (below) adds position weights.

### Multi-label metrics

In multi-label classification an example can have several labels at once, or none: a photo may show a beach *and* a dog. Each label gets its own yes-or-no prediction. Take three labels (beach, dog, person) and four photos.

| photo | true labels | predicted labels | label errors |
|---|---|---|---:|
| 1 | beach, person | beach | 1 |
| 2 | dog | dog | 0 |
| 3 | beach, dog, person | beach, person | 1 |
| 4 | none | person | 1 |

**Hamming loss** is the fraction of wrong yes-or-no decisions: $3/12=0.25$. With thousands of possible labels and a few per example it is close to zero even for a model that predicts nothing, so it needs that baseline beside it. **Subset accuracy** counts an example only if all its labels are right: $1/4=0.25$. It is strict, and it falls quickly as the number of labels grows.

The averages of $F_1$ behave differently from the single-label case. Beach has $TP=2$ and no errors, so its $F_1$ is 1. Dog has one hit and one miss, so $F_1=2/3$. Person has one hit, one false alarm and one miss, so $F_1=2/(2+1+1)=1/2$. Macro $F_1$ is their mean, 0.722. Micro $F_1$ pools the counts: $TP=4$, $FP=1$, $FN=2$, giving $8/11\approx0.727$. Micro $F_1$ no longer equals accuracy, because a missed label need not create a false positive somewhere else.

**Metrics taught where they are used.** Cohen's kappa, which corrects agreement between annotators for chance, is in Chapters 37 and 72. Entity-level $F_1$ for sequence labelling is in Chapter 33, and word error rate for speech is in Chapter 52.

### Checks for these metrics

```python
import numpy as np
from sklearn.metrics import matthews_corrcoef, roc_auc_score, hamming_loss, accuracy_score, f1_score
from scipy.stats import ks_2samp
m11_y = np.array([1, 1, 0, 1, 0, 0, 1, 0, 0, 0]); m11_s = np.arange(10, 0, -1) / 10
m11_tpr, m11_fpr = np.cumsum(m11_y) / 4, np.cumsum(1 - m11_y) / 6
m11_ks = (m11_tpr - m11_fpr).max()
assert np.isclose(m11_ks, 7 / 12) and np.isclose(m11_ks, ks_2samp(m11_s[m11_y == 1], m11_s[m11_y == 0]).statistic)
assert np.isclose(matthews_corrcoef(m11_y, m11_s > 0.65), 14 / 24)
assert np.isclose(np.corrcoef(m11_y, m11_s > 0.65)[0, 1], 14 / 24)               # MCC is a Pearson correlation
m11_lift = lambda q: m11_y[:int(q * 10)].mean() / m11_y.mean()
assert np.isclose(m11_lift(0.4), 1.875) and np.isclose(m11_lift(0.2), 2.5)
m11_pauc = (2 / 4 + 3 / 4) / 6                                                   # area up to FPR = 1/3
m11_std = 0.5 * (1 + (m11_pauc - 1 / 18) / (1 / 3 - 1 / 18))
assert np.isclose(m11_std, roc_auc_score(m11_y, m11_s, max_fpr=1 / 3))
m11_true = np.r_[np.ones(95), np.zeros(5)]; m11_pred = np.r_[np.ones(90), np.zeros(5), np.ones(4), 0]
print(f"95/5 example: accuracy {accuracy_score(m11_true, m11_pred):.2f}, F1 {f1_score(m11_true, m11_pred):.3f}, "
      f"F1 of the rare class {f1_score(1 - m11_true, 1 - m11_pred):.2f}, MCC {matthews_corrcoef(m11_true, m11_pred):.3f}")
m11_gl, m11_gs = np.array([0, 1, 1, 1, 0, 0, 0, 1]), np.array([.9, .8, .7, .6, .4, .3, .2, .1])
print("global AUC", roc_auc_score(m11_gl, m11_gs), "per user", [float(roc_auc_score(m11_gl[k], m11_gs[k])) for k in (slice(0, 4), slice(4, 8))])
m11_Y = np.array([[1, 0, 1], [0, 1, 0], [1, 1, 1], [0, 0, 0]]); m11_P = np.array([[1, 0, 0], [0, 1, 0], [1, 0, 1], [0, 0, 1]])
print(f"multi-label: Hamming {hamming_loss(m11_Y, m11_P):.2f}, subset accuracy {accuracy_score(m11_Y, m11_P):.2f}, "
      f"macro F1 {f1_score(m11_Y, m11_P, average='macro'):.3f}, micro F1 {f1_score(m11_Y, m11_P, average='micro'):.3f}")
```

## Proper scoring rules

A scoring rule $S(q,y)$ assigns a loss to a predictive distribution $q$ when outcome $y$ occurs. It is proper if the expected loss under the true distribution $p$, $`\mathbb{E}_{y\sim p}[S(q,y)]`$, is minimized by reporting $q=p$, and strictly proper if $p$ is the unique minimizer. Proper scoring rules reward honest probabilities.

**The log score** $S(q,y)=-\log q(y)$ is strictly proper: its expectation is the cross-entropy $H(p,q)=H(p)+D_{\mathrm{KL}}(p\Vert q)$, minimized uniquely at $q=p$. To see this, compare reporting $q$ with reporting $p$. The difference in expected loss is $\sum_yp(y)\log\frac{p(y)}{q(y)}=D_{\mathrm{KL}}(p\Vert q)$. Using $\log x\le x-1$, with equality only at $x=1$, gives $-D_{\mathrm{KL}}(p\Vert q)=\sum_yp(y)\log\frac{q(y)}{p(y)}\le\sum_yp(y)\left(\frac{q(y)}{p(y)}-1\right)=\sum_yq(y)-1\le0$. So the difference is never negative, and it is zero only when $q=p$. This is Gibbs' inequality. It is local (depending only on the probability of the observed outcome) and heavily penalizes confident mistakes: $-\log0.001\approx6.9$.

**The Brier score** for binary outcomes is $(q-y)^2$ with $q$ the predicted probability of $y=1$. Its expectation under $y\sim\mathrm{Bernoulli}(p)$ is

```math
p(q-1)^2+(1-p)q^2=(q-p)^2+p(1-p),
```

obtained by expanding: $pq^2-2pq+p+q^2-pq^2=q^2-2pq+p=(q-p)^2+p-p^2$. It is minimized uniquely at $q=p$, so the Brier score is strictly proper. The multiclass version is $\sum_k(q_k-y_k)^2$ with one-hot $y$. The Brier score is bounded, so it punishes confident mistakes less severely than the log score. When the forecast takes a few distinct values, the mean Brier score splits into three interpretable parts (Murphy, 1973). Group the cases by forecast value $v$. Let $n_v$ be the number of cases with that value, $\bar o_v$ the observed frequency of positives among them, and $\bar o$ the overall frequency among all $n$ cases. Then

```math
\frac1n\sum_i(q_i-y_i)^2=\underbrace{\sum_v\frac{n_v}{n}(v-\bar o_v)^2}_{\text{reliability}}-\underbrace{\sum_v\frac{n_v}{n}(\bar o_v-\bar o)^2}_{\text{resolution}}+\underbrace{\bar o(1-\bar o)}_{\text{uncertainty}}.
```

**Reliability** measures how far the forecasts are from the observed frequencies, and smaller is better. **Resolution** measures how much the observed frequencies differ between forecast groups, and larger is better. **Uncertainty** is the variance of the outcome, fixed by the data. For example, take ten cases. Five get forecast 0.8 and three of them are positive. The other five get forecast 0.2 and one of them is positive. Then $\bar o_{0.8}=0.6$, $\bar o_{0.2}=0.2$ and $\bar o=0.4$. Reliability is $0.5(0.8-0.6)^2+0.5(0.2-0.2)^2=0.02$, resolution is $0.5(0.6-0.4)^2+0.5(0.2-0.4)^2=0.04$, and uncertainty is $0.4\times0.6=0.24$. The Brier score is $0.02-0.04+0.24=0.22$, which matches the direct average of the ten squared errors. The theory section proves the decomposition.

**Accuracy does not strictly elicit probabilities.** Under the definition above, argmax zero-one loss is weakly proper: reporting the truth selects a modal class and minimizes classification loss. It is not strictly proper. It depends only on the argmax, so many distributions earn the same accuracy; $(0.51,0.49)$ and $(0.99,0.01)$ score identically when the first class is correct. Optimizing accuracy gives no incentive to report calibrated probabilities. When decisions depend on probabilities, evaluate with log loss or Brier score alongside accuracy.

### When accuracy and log loss rank models differently

Both models predict four binary labels. Model A assigns probabilities $(0.51,0.51,0.51,0.01)$ to the four observed labels. Model B assigns $(0.90,0.90,0.49,0.49)$. A label is correct under the default decision threshold when its assigned probability exceeds $0.5$. A therefore gets three correct and B gets two.

Negative log-likelihood per example, or **NLL**, is the mean negative log-probability of the observed labels. For A it is $-[3\log(0.51)+\log(0.01)]/4\approx1.656$ nats. A *nat* is the unit when we use natural logarithms. For B it is $-[2\log(0.90)+2\log(0.49)]/4\approx0.409$ nats. The $0.01$ assignment hurts A much more than crossing the decision boundary from $0.51$ to $0.49$ hurts B. Use accuracy to assess decisions at the given threshold and NLL to assess the reported probabilities. If the decisions carry asymmetric costs, evaluate those costs as well.

## Calibration

### Definition

A classifier is calibrated if its confidence matches its accuracy: among all inputs for which it reports probability $p$ for a class, that class occurs a fraction $p$ of the time. For the top-label version,

```math
P\big(Y=\hat Y\ \big|\ \hat p=p\big)=p\quad\text{for all }p.
```

Calibration and discrimination are distinct. A model predicting the base rate for every input is perfectly calibrated and useless for ranking; a model with perfect ranking can output wildly miscalibrated probabilities. A 100%-accurate model that always reports 0.6 is underconfident; an 80%-accurate model that always reports 0.99 is overconfident. Modern deep networks trained to minimize cross-entropy are often overconfident (Guo et al., 2017), particularly after long training that keeps decreasing the training loss by inflating logit norms; large pretrained language models are often reasonably calibrated before preference tuning and less so after (Chapter 36).

### Reliability diagrams and expected calibration error

A reliability diagram bins predictions by confidence and plots, for each bin $B_m$, the observed accuracy $\mathrm{acc}(B_m)$ against the mean confidence $\mathrm{conf}(B_m)$; perfect calibration lies on the diagonal. The expected calibration error summarizes it:

```math
\mathrm{ECE}=\sum_{m=1}^M\frac{|B_m|}{n}\big|\mathrm{acc}(B_m)-\mathrm{conf}(B_m)\big|.
```

ECE is not a uniquely defined quantity. It depends on the number of bins and their boundaries (equal-width bins leave high-confidence bins crowded and others nearly empty; equal-mass bins adapt to the data), it is a biased estimator (finite samples produce positive ECE even for a calibrated model), and top-label ECE ignores the calibration of non-top classes. It can be small on average while specific subgroups or confidence regions are badly miscalibrated. Report the binning scheme, look at the diagram, consider classwise calibration, and pair ECE with a proper score.

**The same confidence can mean different things in different groups.** Suppose both groups have 100 examples and the model reports confidence $0.8$ on every example. It predicts 90 labels correctly in the first group and 70 in the second. Pooled accuracy is $(90+70)/200=0.8$, so a confidence diagram with one occupied bin has zero calibration error. However, the model is underconfident by 0.1 in the first group and overconfident by 0.1 in the second. Pooling cancels the signs before taking the absolute gap. Report the two sample sizes and gaps as well as the pooled number.

### Post-hoc calibration methods

All of these are fitted on a held-out calibration set, never on the training set, where the model is overconfident by construction.

**Temperature scaling** divides all logits by a single scalar $T>0$, $q=\mathrm{softmax}(z/T)$, with $T$ chosen to minimize the negative log-likelihood on the calibration set. $T>1$ softens overconfident predictions. Because dividing by a positive constant preserves the order of the logits, the argmax and therefore accuracy are unchanged, while calibration often improves dramatically. With one parameter, it is hard to overfit. For logits $(3,1,0)$, the softmax gives $(0.844,0.114,0.042)$. With $T=2$ it gives $(0.629,0.231,0.140)$: the same top class with less confidence.

**Platt scaling** fits a logistic regression $\sigma(as+b)$ on the scores of a binary classifier, such as SVM margins (Chapter 8). Vector and matrix scaling generalize temperature scaling to per-class scales or a full affine map of the logits, gaining flexibility at the risk of overfitting.

**Isotonic regression** fits a nondecreasing piecewise-constant map from scores to probabilities. It minimizes the squared error between the mapped values and the 0/1 labels, subject to the map never decreasing as the score increases. The **pool-adjacent-violators** algorithm computes it. Sort the cases by score and start with each case as its own block, valued at its label. Whenever a block's value exceeds the value of the next block, the order is violated. Merge the two blocks into one whose value is their average, and repeat until the values never decrease.

For labels $(0,1,0,0,1,1)$ in score order, the second block (value 1) exceeds the third (value 0), so they merge into a block with value $1/2$. That block exceeds the next 0, so the merged block of three labels $(1,0,0)$ gets value $1/3$. The first value 0 is below $1/3$, and the last two 1s are above it, so the result is $(0,\tfrac13,\tfrac13,\tfrac13,1,1)$. The method is nonparametric and can fix any monotone miscalibration, but it needs more calibration data and can overfit with few. **Histogram binning** assigns each bin its observed frequency.

**Calibration under shift.** A calibration map fitted on one distribution can fail on another. Under label shift, where class proportions change but $p(x\mid y)$ does not, Bayes' theorem gives the exact correction: multiply each class probability by the ratio of new to old priors and renormalize,

```math
q_{\text{new}}(k\mid x)\propto q(k\mid x)\frac{\pi_k^{\text{new}}}{\pi_k^{\text{old}}}.
```

The new priors can be estimated from unlabelled deployment data by EM or by inverting the confusion matrix (black-box shift estimation). Under covariate shift and out-of-distribution inputs, confidence can remain high where accuracy collapses, and no post-hoc map fitted in-distribution fixes that (Chapter 57).

## Decisions and thresholds

Probabilities serve decisions. If a false positive costs $c_{FP}$ and a false negative $c_{FN}$, and the calibrated probability of the positive class is $p$, predicting positive has expected cost $(1-p)c_{FP}$ and predicting negative $pc_{FN}$. Predict positive when $(1-p)c_{FP}< pc_{FN}$, that is, when

```math
p>\frac{c_{FP}}{c_{FP}+c_{FN}}.
```

The threshold of 0.5 is optimal only for equal costs and calibrated probabilities. If missing a fraud case costs 50 times a false alarm, the threshold is $1/51\approx0.02$. This requires calibration; with uncalibrated scores, choose the threshold on validation data to meet a target, such as a fixed recall or a false-alarm budget, and recheck it when prevalence changes. Metrics such as precision and recall are properties of a classifier at a threshold, not of the model alone.

**Worked decision.** A detector gives a case a probability of $0.20$. If a false alarm costs 1 unit and a miss costs 2, flagging costs $0.8(1)=0.8$ in expectation and passing costs $0.2(2)=0.4$, so pass. If the cost of a miss rises to 9, passing now costs $0.2(9)=1.8$. Flagging still costs $0.8$, so flag using the very same probability estimate. This calculation assumes the two costs cover the relevant consequences and the reported probability describes the cases to which the decision applies.

### Selective prediction

A classifier may abstain when uncertain, deferring to a human or a fallback. With a confidence score and threshold $\tau$, the coverage is the fraction of inputs answered, $P(\text{conf}\ge\tau)$, and the selective risk is the error rate on those, $\mathbb{E}[\ell\mid\text{conf}\ge\tau]$. The risk-coverage curve, traced by varying $\tau$, and its area summarize how useful the confidence score is for abstention: a good score yields low risk at high coverage. In high-stakes settings, a model that is right 99.5% of the time on the 80% of cases it accepts may be worth more than one that is 95% accurate on everything.

## Conformal prediction

Conformal prediction converts any model into one that outputs prediction sets with a finite-sample, distribution-free coverage guarantee, assuming only exchangeability of the calibration and test data.

**Split conformal for classification.** Choose a nonconformity score, for example $s(x,y)=1-\hat p(y\mid x)$, large when the model finds label $y$ implausible. On a calibration set of $n$ labelled examples, compute the scores $s_i=s(x_i,y_i)$ at the true labels, and let $\hat q$ be the $\lceil(n+1)(1-\alpha)\rceil$-th smallest of them, with $\hat q=+\infty$ when that rank is $n+1$. The scoring model is fitted independently of the calibration labels under the split construction. For a test input, output the set

```math
C(x)=\lbrace y:s(x,y)\le\hat q\rbrace.
```

**Coverage guarantee.** If the calibration examples and the test example are exchangeable, the test score $s_{n+1}=s(x_{n+1},y_{n+1})$ is equally likely to occupy any rank among the $n+1$ scores (ignoring ties). The test label is included exactly when $s_{n+1}\le\hat q$, that is, when $s_{n+1}$ is among the $\lceil(n+1)(1-\alpha)\rceil$ smallest, which happens with probability at least $\lceil(n+1)(1-\alpha)\rceil/(n+1)\ge1-\alpha$. So

```math
P\big(y_{n+1}\in C(x_{n+1})\big)\ge1-\alpha,
```

for any model, however poor, and any data distribution. A poor model gives large sets, not a broken guarantee.

**Regression.** With score $|y-\hat f(x)|$, the set is the interval $\hat f(x)\pm\hat q$, of constant width. Conformalized quantile regression uses fitted lower and upper quantiles and the score $\max(\hat q_{lo}(x)-y,\ y-\hat q_{hi}(x))$, giving intervals that adapt their width to the input.

**Worked interval.** With four calibration absolute errors $(1,0,3,2)$ and target coverage $0.8$, the required rank is $\lceil5(0.8)\rceil=4$. The fourth smallest error is 3. If the next prediction is 10, return $[10-3,10+3]=[7,13]$. Outcomes 7 and 13 are both included at the boundary. The guarantee is about repetition over exchangeable calibration and test cases. The interval can miss on a particular case.

**Groups and class scores.** Overall coverage is marginal, averaging over which inputs arrive. An easy group can cover often enough to hide misses in a harder one. For **group-conditional conformal prediction**, define groups ahead of time and find a separate rank threshold using each group's calibration scores. This uses exchangeability within each group. A small calibration group can force the infinite-threshold case. For **adaptive prediction sets (APS)**, sort classes by predicted probability and score a candidate class using the total probability from the top of the list down to that candidate. Calibrate this new score against the true label as above, with a stated convention for equal scores. Choosing an adaptive score can improve set sizes and empirical conditional coverage, while the rank guarantee remains marginal unless the calibration scheme provides more.

**Distribution shift.** Exchangeability can fail when the test inputs come from a different distribution. Under covariate shift, a weighted method can correct for a change in the distribution of $X$ if the conditional law of $Y$ given $X$ is unchanged and the test distribution is supported where calibration examples can occur. The weights come from the ratio of the two input densities.

## Regression metrics

Mean squared error averages squared prediction errors. Its square root, RMSE, is expressed in the original target units. Under squared loss the population-optimal prediction given an input is its conditional mean, but the metric can be applied to any predictor. Mean absolute error averages absolute deviations and has a conditional median as a population optimum. Squaring gives large errors more influence. The coefficient of determination $R^2=1-\frac{\sum_i(y_i-\hat y_i)^2}{\sum_i(y_i-\bar y)^2}$ compares squared error with that of the constant mean on the evaluated data. It can be negative when the model is worse than that constant. If every target equals the same value, the denominator is zero. State how your evaluator reports that case before averaging results across data sets. Mean absolute percentage error, $\frac1n\sum_i|y_i-\hat y_i|/|y_i|$, is undefined at zero and gives more weight to errors on small observed values. For a fixed positive target $y$, forecasts $y-a$ and $y+a$ each contribute $a/y$ for the same absolute miss $a$. Multiplicative misses behave differently: forecasting $2y$ gives 100% error, while forecasting $y/2$ gives 50%. Scaled errors such as MASE divide by the error of a baseline forecast and avoid dividing by each observed value separately. For probabilistic regression, assess an interval using both its coverage and its width. Gaussian negative log-likelihood evaluates a predicted mean and variance jointly.

**Pinball loss for a quantile.** Choose the desired quantile level $\tau\in(0,1)$ and write $q$ for the forecast. If the observation $y$ is above $q$, charge $\tau(y-q)$. If $y$ is below $q$, charge $(1-\tau)(q-y)$. With $\tau=0.9$, underpredicting by 2 costs 1.8 and overpredicting by 2 costs 0.2. If the demand distribution has no atom at $q$, increasing $q$ a little costs $(1-\tau)P(Y< q)$ per unit and saves $\tau P(Y>q)$ per unit. Their difference is $F(q)-\tau$, where $F(q)=P(Y\le q)$. So expected loss is minimized at a quantile. At an atom, the left and right slopes are $P(Y< q)-\tau$ and $P(Y\le q)-\tau$, respectively. A minimizer has the first slope nonpositive and the second nonnegative. This handles integer demand as well as continuous targets.

**A score for a full distribution.** Given a predictive cumulative distribution $F(t)=P(Y\le t)$ and observed outcome $y$, the **continuous ranked probability score** integrates $\big(F(t)-\mathbf 1\lbrace y\le t\rbrace\big)^2$ over all thresholds $t$. At each threshold this is the Brier score for whether the outcome has occurred by that point on the measurement axis. For a point forecast at $q$, the squared difference is one between $q$ and $y$ and zero elsewhere, so the score reduces to the absolute error $|q-y|$.

## Ranking and retrieval metrics

For one query, precision at $k$ asks how many of the first $k$ results are relevant, divided by $k$. Here unfilled slots count as nonrelevant. Recall at $k$ divides the same count by the total number of judged relevant documents for the query, including those the system failed to retrieve. A query without any judged relevant documents has no recall denominator. Decide whether to exclude it or assign a convention, and report how many such queries you encountered.

Reciprocal rank uses only the first relevant result. At rank $i$ it is $1/i$, and it is zero when no relevant result is returned. Average precision credits every relevant result. At each relevant rank $i$, add $\mathrm{precision@}i$ and divide the final sum by the total number of judged relevant documents. Missing relevant documents then contribute zero. A truncated version must state its cutoff and denominator. Mean reciprocal rank and mean average precision average their per-query scores over the declared query set.

Suppose two queries each have two relevant documents. For the first query the relevant ranks are 1 and 2, and for the second they are 1 and 4. Both reciprocal ranks are 1. Average precision for the first query is $(1/1+2/2)/2=1$. For the second it is $(1/1+2/4)/2=0.75$. The system's mean reciprocal rank is 1 and its mean average precision is 0.875. The difference matters if users benefit from seeing more than one result. These metrics use an ordered list. If scores tie, pick a deterministic ordering or compute an explicit expected score over tie orders before reporting results.

With graded relevance $`\mathrm{rel}_i`$, discounted cumulative gain rewards relevant items more when they appear earlier:

```math
\mathrm{DCG@}k=\sum_{i=1}^k\frac{2^{\mathrm{rel}_i}-1}{\log_2(i+1)},\qquad\mathrm{NDCG@}k=\frac{\mathrm{DCG@}k}{\mathrm{IDCG@}k},
```

where IDCG is the DCG obtained by sorting the full set of judged documents by grade and taking up to $k$. Use that same ideal list for every system on the query. For nonnegative relevance grades and positive IDCG, the ratio lies in $[0,1]$. If every available grade is zero, IDCG is zero. The evaluation must state whether such queries are excluded or assigned a convention such as zero. For example, the judgments include one document of grade 3 and one of grade 1. A system retrieves only the grade-1 document at rank one, then an irrelevant document. Its $\mathrm{DCG@}2$ is 1. The ideal includes the missing grade-3 document and gives $7+1/\log_2(3)\approx7.631$, so NDCG is about 0.131. Using only the retrieved list to construct the ideal would give it a perfect 1 and hide the miss. If the system repeats a document, decide whether to deduplicate before applying the rank cutoff or count later copies as nonrelevant. A duplicate cannot earn a second gain for retrieving the same document. The logarithmic discount models declining attention down the list. Some definitions use $`\mathrm{rel}_i`$ instead of $`2^{\mathrm{rel}_i}-1`$ in the numerator; results must state which. Offline ranking metrics are proxies for online outcomes such as clicks or purchases and are biased by the logging policy that determined what users saw (Chapter 54).

## Metrics for generative models

**Perplexity** exponentiates the average negative natural log-probability per evaluation token. If a model assigns probabilities $0.5$, $0.25$ and $0.125$ to three tokens, the average negative log-probability is $(\log2+\log4+\log8)/3=2\log2$, and the perplexity is $e^{2\log2}=4$. That is the geometric mean of $1/p$, as if the model were choosing uniformly among four options at each step. The result changes when the same string is split into different numbers of tokens. For the same evaluation bytes and agreed treatment of boundaries, compare bits per byte across tokenizations instead. Compute negative log-probability in base two, sum over tokens, and divide by the number of input bytes. A file with negative log-probability of 400 bits and length 200 bytes scores 2 bits per byte. **N-gram overlap** metrics compare generated text with references. BLEU (Papineni et al., 2002) computes, for $n=1$ to 4, the fraction of the candidate's $n$-grams that appear in a reference. Each $n$-gram's count is **clipped** at the largest number of times it appears in any single reference. Without clipping, the candidate "the the the the" against the reference "the cat" would score a unigram precision of 1. With clipping, "the" counts only once, giving $1/4$. BLEU takes the geometric mean of the four clipped precisions and multiplies it by a **brevity penalty** $\min(1,e^{1-r/c})$, where $c$ is the candidate length and $r$ the reference length, so short candidates cannot score well by saying little. ROUGE emphasizes recall of $n$-grams or of longest common subsequences. Both correlate weakly with human judgment for open-ended generation. **Learned metrics** (BERTScore, COMET) compare embeddings or are trained on human ratings. **LLM-as-judge** evaluation asks a strong model to grade or compare outputs; it scales well but has position, length, and self-preference biases that must be controlled by swapping order, normalizing length, and validating against human labels (Chapter 37). **Pairwise preferences** are aggregated into ratings. The Bradley–Terry model gives each system a score $r_i$ and models the probability that system $i$ is preferred to system $j$ as $\sigma(r_i-r_j)=1/(1+e^{-(r_i-r_j)})$. A score difference of 1 then means a 73% preference rate. Elo ratings use the same form on a different scale, $1/(1+10^{-(R_i-R_j)/400})$, so a 200-point gap means about a 76% preference rate. Scores are fitted by maximum likelihood on the observed comparisons, with uncertainty from bootstrapping over comparisons.

**pass@$`k`$** for code generation is the probability that at least one of $k$ samples passes the unit tests. Estimating it as the fraction of problems solved by the first $k$ of $n$ samples is high-variance; drawing exactly $k$ samples is wasteful. The unbiased estimator (Chen et al., 2021) draws $n\ge k$ samples per problem, counts the $c$ that pass, and computes

```math
\widehat{\text{pass@}k}=1-\frac{\binom{n-c}{k}}{\binom nk},
```

the probability that a random subset of size $k$ of the $n$ samples contains at least one correct sample, averaged over problems. For $n-c\ge k$, evaluating the ratio of binomial coefficients as $\prod_{i=n-c+1}^{n}(1-k/i)$ avoids constructing large factorials. Subtract the product from one to get the success estimate. If $n-c< k$, every subset contains a passing sample and the estimate is one. Image generators are evaluated with the **Fréchet Inception Distance** (FID). Embed real and generated images with a fixed network (Inception-v3), fit a Gaussian to each set of embeddings, with means $\mu_r,\mu_g$ and covariances $\Sigma_r,\Sigma_g$, and compute the Fréchet (2-Wasserstein) distance between the two Gaussians:

```math
\mathrm{FID}=\lVert\mu_r-\mu_g\rVert^2+\mathrm{tr}\left(\Sigma_r+\Sigma_g-2(\Sigma_r\Sigma_g)^{1/2}\right).
```

The first term penalizes a shift in the average image and the second a mismatch in spread, so FID mixes fidelity and diversity. It is biased upward for small sample sizes and depends on the feature network, so compare FIDs only at the same sample size and with the same features.

### Checks for the worked numbers in this part of the chapter

```python
import numpy as np
from scipy.stats import norm
yt, yp = np.array([0, 1, 2, 2, 1, 0, 2]), np.array([0, 2, 2, 1, 1, 0, 0])
tp = sum(((yp == k) & (yt == k)).sum() for k in range(3)); fp = sum(((yp == k) & (yt != k)).sum() for k in range(3))
print("micro precision", tp / (tp + fp), "accuracy", np.mean(yt == yp))
d = 2.0
print(f"Gaussian verification, d' = 2: EER {norm.cdf(-d / 2):.3f}, AUC {norm.cdf(d / np.sqrt(2)):.3f}, "
      f"probit sum along the DET curve {np.unique((norm.ppf(norm.cdf(np.linspace(-1, 3, 5) - d)) + norm.ppf(norm.sf(np.linspace(-1, 3, 5)))).round(9))}")
print(f"Bayes LLR threshold at P_target = 0.01: {np.log(0.99 / 0.01):.2f}")
q = np.array([0.8] * 5 + [0.2] * 5); y = np.array([1, 1, 1, 0, 0, 1, 0, 0, 0, 0])
rel = sum((q == v).mean() * (v - y[q == v].mean()) ** 2 for v in (0.8, 0.2))
res = sum((q == v).mean() * (y[q == v].mean() - y.mean()) ** 2 for v in (0.8, 0.2))
print(f"Brier {np.mean((q - y) ** 2):.2f} = reliability {rel:.2f} - resolution {res:.2f} + uncertainty {y.mean() * (1 - y.mean()):.2f}")
def pav(labels):                                    # pool adjacent violators
    blocks = [[float(v), 1] for v in labels]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            (a, na), (b, nb) = blocks[i], blocks[i + 1]
            blocks[i:i + 2] = [[(a * na + b * nb) / (na + nb), na + nb]]
            i = max(i - 1, 0)
        else:
            i += 1
    return np.concatenate([[v] * n for v, n in blocks])
print("isotonic fit", pav([0, 1, 0, 0, 1, 1]).round(4))
sm = lambda z: np.exp(z) / np.exp(z).sum()
print("temperature 1 and 2", sm(np.array([3.0, 1, 0])).round(3), sm(np.array([3.0, 1, 0]) / 2).round(3))
print("perplexity", np.exp(np.mean(-np.log([0.5, 0.25, 0.125]))))
print("clipped unigram precision of 'the the the the' against 'the cat':", min(4, 1) / 4)
print(f"Bradley-Terry difference 1: {1 / (1 + np.exp(-1)):.3f}; Elo gap 200: {1 / (1 + 10 ** (-200 / 400)):.3f}")
```

## Choosing what to measure

Metrics shape behaviour: when a measure becomes a target, it ceases to be a good measure (Goodhart's law). Optimizing click-through can reward clickbait; optimizing BLEU can reward generic translations; optimizing a reward model can reward its exploitable flaws (Chapter 36). A sound evaluation plan states the estimand (the deployment population and the decision the model supports), uses a primary metric aligned with it plus guardrail metrics for costs it might hide (latency, fairness, calibration, tail errors), reports results by meaningful slices (class, language, context length, user group) and the worst group as well as the average, and quantifies uncertainty with paired comparisons (Chapter 4).

## Finite-sample prediction sets: the boundary cases are the theorem

![Three finite calibration scores cannot generally give 90% marginal rank coverage using only their maximum.](../diagrams/publication-conformal-ranks.svg)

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

The denominator is the number of accepted independent units, which shrinks as abstention increases. With zero observed errors among 100 accepted iid cases, a one-sided 95% binomial upper bound is $`1-.05^{1/100}\approx2.95\%`$, not zero and not below 1%. Roughly 299 accepted error-free iid cases are needed for that same zero-error upper bound to fall below 1%. Correlated task repetitions or a changing deployment distribution require a different argument.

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

```math
\ell(q,y)=H(q)+H'(q)\thinspace(y-q),
```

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

Suppose the forecast takes finitely many values $v$ (or every forecast in a bin is replaced by a single representative value), with $n_v$ cases at value $v$, observed frequency $\bar o_v$ among them, and overall frequency $\bar o$. Then the mean Brier score decomposes exactly as

```math
\frac1n\sum_i(q_i-y_i)^2=\underbrace{\sum_v\frac{n_v}n(v-\bar o_v)^2}_{\text{reliability}}-\underbrace{\sum_v\frac{n_v}n(\bar o_v-\bar o)^2}_{\text{resolution}}+\underbrace{\bar o(1-\bar o)}_{\text{uncertainty}}.
```

*Derivation.* Within the group at value $v$, $\sum_i(v-y_i)^2=n_v(v-\bar o_v)^2+\sum_i(y_i-\bar o_v)^2$, because the cross term vanishes by the definition of $\bar o_v$, and $\frac1{n_v}\sum_i(y_i-\bar o_v)^2=\bar o_v(1-\bar o_v)$ for binary outcomes. Summing over groups and using $\sum_v\frac{n_v}n\bar o_v(1-\bar o_v)=\bar o(1-\bar o)-\sum_v\frac{n_v}n(\bar o_v-\bar o)^2$, the law of total variance for the outcome, gives the result. $\square$ (Murphy 1973.) Reliability is a calibration error (zero for a calibrated forecast), resolution measures how much the forecast's groups differ from the base rate (discrimination), and uncertainty depends only on the data. The decomposition shows why a calibrated but uninformative forecast (always the base rate) scores exactly the uncertainty, and why a one-to-one recalibration of a binary score can change reliability while leaving resolution intact. Each distinct score still identifies the same group. A mapping that merges several score groups can lose resolution. The same decomposition holds for every proper score with its own divergence and entropy (Bröcker 2009).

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

**An example where pooling hides miscalibration.** A binary classifier reports confidence 0.8 on 200 inputs. It predicts class A on 100 of them and class B on the other 100. Among the A predictions 90 are correct, and among the B predictions 70 are. Top-label calibration conditions only on the confidence. All 200 predictions have confidence 0.8, and $160/200=0.8$ of them are correct, so the model is perfectly top-label calibrated, and its confidence ECE is zero with any binning.

Class-wise calibration asks about each class's probability separately. The model's probability for class A is 0.8 on the first 100 inputs and 0.2 on the other 100, where it gives 0.8 to B. Among inputs with $q_A=0.8$, class A occurs $`90\%`$ of the time. Among inputs with $q_A=0.2$, it occurs $`30\%`$ of the time, namely the 30 wrong B predictions. Neither frequency matches the stated probability. The model is underconfident when it predicts A (0.8 stated, 0.9 observed) and overconfident when it predicts B (0.8 stated, 0.7 observed). The two errors cancel only because correct predictions are pooled across predicted classes. A decision that treats the classes differently, for example one that acts only on predicted B, relies on a 0.8 that is really 0.7. This is the practical reason to report reliability diagrams per predicted class, or a class-wise calibration error, alongside top-label ECE.

### The bias of binned ECE, and what to use instead

For a perfectly calibrated model, each bin's empirical accuracy differs from its mean confidence only by sampling noise. If bin $m$ holds $n_m$ points with typical confidence $\bar p_m$, that difference is approximately normal with standard deviation $\sqrt{\bar p_m(1-\bar p_m)/n_m}$, and the expected absolute value of a centred normal is $\sqrt{2/\pi}$ times its standard deviation. The binned ECE of a calibrated model therefore has expectation

```math
\mathbb E[\mathrm{ECE}]\approx\sum_m\frac{n_m}n\sqrt{\frac{2\bar p_m(1-\bar p_m)}{\pi n_m}},
```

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

**Start with four scores.** Two positives score 0.9 and 0.4, and two negatives score 0.6 and 0.3. The AUC compares every positive with every negative. Arrange the four comparisons in a table with positives as rows and negatives as columns, writing 1 when the positive scores higher:

| | Negative 0.6 | Negative 0.3 | Row mean |
| --- | ---: | ---: | ---: |
| Positive 0.9 | 1 | 1 | 1 |
| Positive 0.4 | 0 | 1 | 0.5 |
| Column mean | 0.5 | 1 | AUC 0.75 |

The AUC is the mean of all four entries, $3/4$. It is also the mean of the row means and the mean of the column means. A row mean is the fraction of negatives that a positive outranks. A column mean is the fraction of positives that outrank a negative.

The four comparisons are not independent, because each score appears in several of them. Both entries in the first row share the positive 0.9. If that positive had scored 0.2 instead, the whole row would change at once. Likewise, each column shares one negative. The randomness of the AUC therefore comes from which positives and which negatives happen to be sampled. Each draw moves a whole row or a whole column, not a single comparison.

That observation gives the variance. Replacing one of the $m$ positives changes the AUC by about $1/m$ times the change in its row mean, and replacing one of the $k$ negatives changes it by about $1/k$ times the change in its column mean. To first order, $\hat A-A$ is the sum of two independent averages: the average deviation of the row means and the average deviation of the column means. Its variance is approximately the variance of the row means divided by $m$, plus the variance of the column means divided by $k$. In the example, the row means $(1,0.5)$ have sample variance $0.125$, and so do the column means $(0.5,1)$. The approximate variance is $0.125/2+0.125/2=0.125$, a standard error of about $0.35$. Treating the four comparisons as independent coin flips would give $0.75\times0.25/4\approx0.047$, a standard error of about $0.22$. That understates the uncertainty, because it ignores the shared scores. Four scores are far too few for the approximation to be accurate. The example only shows where the two terms come from.

```python
import numpy as np
# The pooled-confidence example: 100 predictions of A (90 correct) and 100 of B (70 correct), all at 0.8.
correct_A, correct_B = 90, 70
print("top-label accuracy at confidence 0.8:", (correct_A + correct_B) / 200)
print("P(Y=A | q_A=0.8):", correct_A / 100, " P(Y=A | q_A=0.2):", (100 - correct_B) / 100)
# The four-score AUC example and its two variance terms.
pos, neg = np.array([0.9, 0.4]), np.array([0.6, 0.3])
psi = (pos[:, None] > neg[None]) + 0.5 * (pos[:, None] == neg[None])
rows, cols = psi.mean(1), psi.mean(0)
print("AUC", psi.mean(), "row means", rows, "column means", cols)
print("variance approximation", rows.var(ddof=1) / 2 + cols.var(ddof=1) / 2, " as if independent", 0.75 * 0.25 / 4)
```

The general statement uses the same pieces. The empirical AUC is a two-sample U-statistic, $\hat A=\frac1{mk}\sum_{i,j}\psi(s_i^+,s_j^-)$ with $\psi(a,b)=\mathbf 1[a>b]+\tfrac12\mathbf 1[a=b]$, over $m$ positives and $k$ negatives. U-statistic theory (Hoeffding's decomposition) gives its variance through two **structural components**: for each positive, $V_{10}(s_i^+)=\frac1k\sum_j\psi(s_i^+,s_j^-)$, the fraction of negatives it outranks, and for each negative, $V_{01}(s_j^-)=\frac1m\sum_i\psi(s_i^+,s_j^-)$. To first order,

```math
\mathrm{Var}(\hat A)\approx\frac{\mathrm{Var}(V_{10})}m+\frac{\mathrm{Var}(V_{01})}k,
```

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
def ndcg(rels, k, judged_grades=None):
    ranked = np.asarray(rels, float)
    # Omit judged_grades only when the ranked list contains the full judged pool.
    pool = ranked if judged_grades is None else np.asarray(judged_grades, float)

    def dcg(grades):
        top = grades[:k]
        discounts = np.log2(np.arange(2, len(top) + 2))
        return ((2 ** top - 1) / discounts).sum()

    ideal = dcg(np.sort(pool)[::-1])
    # This example assigns zero to queries with no positive graded gains.
    return dcg(ranked) / ideal if ideal > 0 else 0.0

assert ndcg([0, 0, 0], 3) == 0.0
assert np.isclose(ndcg([1, 0], 2, judged_grades=[3, 1, 0]), 1 / (7 + 1 / np.log2(3)))
assert ndcg([3, 1], 2, judged_grades=[3, 1, 0]) == 1.0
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

**Q2 (math). "A fraud model has a true-positive rate of 90% and a false-positive rate of 1%. Fraud prevalence is 0.1%. What is its precision?"** Precision is $P(\text{fraud}\mid\text{flagged})=\mathrm{TPR}\thinspace\pi/(\mathrm{TPR}\thinspace\pi+\mathrm{FPR}(1-\pi))$. With $\pi=0.001$, this is $0.0009/(0.0009+0.00999)\approx0.083$: about 92% of alerts are false. The same ROC point gives precision $0.909$ at prevalence $`10\%`$. Precision, and the precision–recall curve, depend on prevalence, while the ROC curve does not. That is why the PR curve is the more informative display for rare-positive problems (the baseline of a random classifier's PR-AUC is the prevalence, not $0.5$), and why a precision number reported on a balanced test set says nothing about deployment unless it is converted with the deployment prevalence. The operational follow-up is capacity: at 100,000 transactions a day, this model flags about 1,090, of which 90 are fraud.

**Q3 (math). "For a calibrated classifier, which threshold minimizes the expected cost, and which maximizes F1?"** If false positives cost $c_{\text{FP}}$ and false negatives $c_{\text{FN}}$, predicting positive at a point with probability $p$ costs $(1-p)c_{\text{FP}}$ in expectation, and predicting negative costs $pc_{\text{FN}}$. So predict positive when $p>c_{\text{FP}}/(c_{\text{FP}}+c_{\text{FN}})$; with equal costs the threshold is $1/2$, and if a missed fraud costs 50 times a false alert, it is $1/51\approx0.02$. F1 is not an expected cost of individual decisions, and its optimal threshold depends on the data: Lipton, Elkan, and Naryanaswamy (2014) showed that for a calibrated classifier the F1-optimal threshold equals half of the optimal F1 score. (In the laboratory's simulation the best F1 is $0.434$, reached at a threshold of $0.21$, against the prediction $0.217$; the F1 curve is flat near its maximum.) Since the best F1 is below one, the optimal threshold is below $1/2$, often far below for rare classes. In practice the threshold should be chosen on validation data for the metric that reflects the decision, and recomputed when prevalence changes.

**Q4 (math). "Decompose the Brier score. How is it related to calibration?"** The Brier score is the mean squared error of probabilistic predictions, $\frac1n\sum_i(p_i-y_i)^2$. Grouping predictions into bins with mean forecast $\bar p_k$, observed frequency $\bar y_k$, and count $n_k$, Murphy's decomposition is $`\mathrm{BS}=\underbrace{\tfrac1n\sum_kn_k(\bar p_k-\bar y_k)^2}_{\text{reliability}}-\underbrace{\tfrac1n\sum_kn_k(\bar y_k-\bar y)^2}_{\text{resolution}}+\underbrace{\bar y(1-\bar y)}_{\text{uncertainty}}`$ (exact when predictions take only the bin values). Reliability is a calibration error; resolution measures how much the forecasts separate cases with different outcome rates; uncertainty depends only on the base rate. A forecaster that always predicts the base rate is perfectly calibrated (reliability zero) and useless (resolution zero). This is the precise sense in which calibration is necessary but not sufficient, and why calibration and the ability to separate cases should both be evaluated. A one-to-one score transformation leaves the underlying distinct-score groups intact, while grouping scores into bins can change the measured resolution.

**Q5 (depth). "What is wrong with the expected calibration error (ECE) as usually reported?"** ECE bins predictions by confidence, typically into 15 equal-width bins, and averages $\vert\mathrm{acc}-\mathrm{conf}\vert$ weighted by bin size. Its value depends on the number and placement of bins, so numbers from different papers are not comparable. With equal-width bins most predictions of a confident model fall in the top bin and the rest are estimated from few points, which adds noise. The estimator is biased upward for small samples: even a perfectly calibrated model has positive expected ECE because of sampling noise in each bin's accuracy. ECE can also be minimized by a useless predictor (the base rate in every case, Q4). And for multiclass models, top-label ECE ignores the calibration of the other classes. Better practice reports a proper scoring rule such as log loss or the Brier score alongside ECE, uses equal-mass bins or a debiased estimator, shows a reliability diagram with bin counts, and gives a bootstrap interval.

**Q6 (depth). "Why does temperature scaling not change accuracy, and why are deep networks often overconfident?"** Temperature scaling divides all logits by a scalar $T>0$ fitted by minimizing negative log-likelihood on a validation set. Dividing by a positive constant preserves the order of the logits, so the argmax, and therefore accuracy, is unchanged; only the confidence changes. Overconfidence arises because cross-entropy training keeps pushing logits apart after the training set is classified correctly: the loss approaches zero only as the margin approaches infinity, and large-capacity networks trained to near-zero training loss, with weak weight decay and batch normalization, end with logits that are too large for held-out data (Guo et al., 2017). Label smoothing, mixup, and focal loss reduce overconfidence during training; the laboratory in this chapter fits a temperature by one-dimensional optimization. Under distribution shift, a temperature fitted in-distribution is again overconfident, which is a limit of every post-hoc method.

**Q7 (stats). "Your test set has 1,000 examples and model A scores 85.0% while model B scores 86.5%. Is B better?"** The standard error of one accuracy near $0.85$ is $\sqrt{0.85\times0.15/1000}\approx0.011$, so each 95% interval is about $\pm2.2$ points and the two intervals overlap. But comparing overlapping intervals is the wrong test, because both models are evaluated on the same examples and their errors are correlated. McNemar's test uses only the discordant examples: if A is wrong and B right on $b$ examples, and the reverse on $c$, then under the null each discordant example is equally likely to favour either, and $(b-c)^2/(b+c)$ is approximately $\chi^2_1$. With $b=45$ and $c=30$ (a difference of 15 examples, 1.5 points), the statistic is $3.0$ and $p\approx0.083$: not significant at the 5% level. With $b=25$ and $c=10$, the same 1.5-point difference gives $6.4$ and $p\approx0.011$. The paired analysis can therefore be much more powerful than the unpaired one, depending on how often the models disagree. Variability across training seeds is a separate source of uncertainty that a single test-set comparison ignores (Chapter 62).

**Q8 (breadth). "Macro-, micro-, and weighted-averaged F1: which do you report for an imbalanced multiclass problem?"** Micro-averaging pools all decisions before computing precision and recall; for single-label multiclass classification micro-F1 equals accuracy and is dominated by frequent classes. Macro-averaging computes F1 per class and takes the unweighted mean, so every class counts equally, which exposes poor performance on rare classes. Weighted averaging weights per-class F1 by support and therefore sits close to micro. If rare classes matter, report macro-F1 together with per-class metrics and a confusion matrix; if the operational cost is per decision, micro (accuracy) or an explicit cost matrix is right. The trap is to report a weighted average on an imbalanced problem and call it balanced.

**Q9 (breadth). "Define NDCG and say when MRR or recall@k is more appropriate."** For a ranked list with graded relevance $r_i$ at position $i$, $\mathrm{DCG@}k=\sum_{i=1}^k(2^{r_i}-1)/\log_2(i+1)$, and NDCG divides by the DCG of the ideal ordering, so it lies in $[0,1]$ and rewards putting highly relevant items early. Mean reciprocal rank averages $1/\mathrm{rank}$ of the first relevant item and suits tasks with one correct answer, such as question answering or known-item search. Recall@k measures the fraction of relevant items retrieved in the top $k$ and suits the candidate-generation stage of a recommender or RAG pipeline (Chapter 34), where a later reranker fixes the order. Offline ranking metrics are only proxies: they are computed on logged interactions that the previous system chose to show, so they are biased toward that system unless corrected by counterfactual methods (Chapter 54).

**Q10 (stats). "Why is MAPE a dangerous metric for forecasting?"** The mean absolute percentage error, $\frac1n\sum\vert y_i-\hat y_i\vert/\vert y_i\vert$, is undefined when an actual value is zero and explodes when actuals are small, so a few low-volume items dominate it. For a fixed actual, equal absolute errors in either direction get equal percentage loss. The asymmetry often cited for positive targets is about ratios: twice the target has 100% error, half has 50%, and arbitrarily large forecasts have unbounded error. To see the effect on a constant forecast $c$, write the objective as $\sum_i w_i |y_i-c|/n$ with weights $w_i=1/|y_i|$. Each time $c$ passes one of the observed values, the slope increases by twice that value's weight divided by $n$. An optimum occurs where at least half the total weight lies on each side including the point itself, so $c$ is a weighted median. With positive observations, smaller values receive larger weights, which can pull the optimum below the ordinary median. Alternatives are the weighted absolute percentage error, $\sum\vert y-\hat y\vert/\sum\vert y\vert$, which aggregates before dividing, scaled errors such as MASE, which divide by the error of a naive forecast, and quantile losses when the decision depends on a service level (Chapter 53).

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

**Exercise 11.8 (an end-to-end case, about 45 minutes).** A team has two fraud models, A and B, and a labelled evaluation set of 4,000 transactions collected so that 20% are fraudulent. Both models were scored on the same transactions. In deployment, about 2% of transactions are fraudulent, a missed fraud costs 50 and a false alert costs 1. The team asks four questions. (a) Which metrics should compare the models, and what do they say? (b) Is B's improvement real, given that both models were evaluated on the same examples? (c) What alert threshold should B use in deployment? (d) What should be monitored after launch?

*Solution.* The code below simulates the setting. Both models share a component of difficulty, so their errors are correlated, as with real models evaluated on the same data. Each model's raw score is turned into a probability by logistic (Platt) calibration fitted on half of the data. Everything is evaluated on the other half, which has 373 positives and 1,627 negatives.

(a) Use AUC for ranking quality, which does not depend on prevalence or threshold, and log loss for the quality of the probabilities. B is better on both: AUC 0.887 against 0.840, and log loss 0.304 against 0.351. Both models' mean predicted probability, about 0.20, is close to the observed rate of 0.186, so neither is grossly miscalibrated on the evaluation mix. Precision and recall depend on a threshold and on prevalence, so they belong to question (c).

(b) The AUC difference is 0.047. Because the models were scored on the same transactions, the uncertainty of the difference must account for their correlation. The DeLong construction applies the row-and-column argument above to the *difference* of the two models' row means and column means, which gives a standard error of 0.0097 and a 95% interval of $[0.028,0.066]$. A paired bootstrap, resampling positives and negatives separately and recomputing both AUCs on each resample, agrees, with a standard error of 0.0099. Treating the two AUCs as independent would give 0.0144, about 50% too large, which could hide a real difference in a closer comparison. The improvement is real for this population.

(c) B's probabilities are calibrated for 20% prevalence, not 2%. Under label shift, convert them by multiplying the odds by the ratio of the new prior odds to the old ones, $\frac{0.02/0.98}{0.186/0.814}$. Then apply the cost threshold, flagging when the adjusted probability exceeds $c_{FP}/(c_{FP}+c_{FN})=1/51\approx0.0196$. At that threshold, B catches 82% of fraud and flags 23.7% of legitimate transactions. Precision on the evaluation mix would be 0.44, but at 2% prevalence it is $\frac{0.02(0.820)}{0.02(0.820)+0.98(0.237)}\approx0.066$. That is about 2,500 alerts per 10,000 transactions, of which only 1 in 15 is fraud. With these costs, that is the right trade. The expected cost is 0.41 per transaction, against 1.0 for flagging nothing and 0.98 for flagging everything. Skipping the prior correction and applying 0.0196 to the uncorrected probabilities would flag 81% of legitimate transactions and nearly double the cost, to 0.80. Before launch, confirm that the review team can handle 2,500 alerts per 10,000 transactions. If it cannot, the capacity constraint, not the cost ratio, sets the threshold.

(d) Monitor the alert rate and the distribution of scores, which are available immediately. A rise in the alert rate signals a change in prevalence or in the inputs. Once fraud labels arrive, usually weeks later, monitor recall, precision and calibration, in particular whether the mean predicted probability still matches the observed fraud rate. Re-estimate the prevalence from unlabelled scores if labels are slow. Watch the slices where fraud patterns change fastest, such as new merchants, and keep the evaluation and threshold calculation reproducible so that they can be rerun when the prevalence moves.

```python
import numpy as np
from scipy.stats import norm
rng = np.random.default_rng(1108)
n = 4000
y = (rng.random(n) < 0.2).astype(int)                     # labelled evaluation data: 20% positives
shared = rng.normal(size=n)                               # difficulty shared by both models (pairing)
score = {"A": 1.4 * y + 0.8 * shared + 0.6 * rng.normal(size=n),
         "B": 1.6 * y + 0.8 * shared + 0.6 * rng.normal(size=n)}
cal, test = np.arange(n) < n // 2, np.arange(n) >= n // 2  # fit calibration on one half, evaluate on the other

def platt(s, t, iters=50):                                 # logistic regression of labels on one score (Newton)
    X = np.c_[s, np.ones_like(s)]; w = np.zeros(2)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w)); w -= np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]), X.T @ (p - t))
    return w
def auc_components(pos, neg):
    psi = (pos[:, None] > neg[None]) + 0.5 * (pos[:, None] == neg[None])
    return psi.mean(), psi.mean(1), psi.mean(0)
prob = {}
for m in "AB":
    w = platt(score[m][cal], y[cal]); prob[m] = 1 / (1 + np.exp(-(w[0] * score[m][test] + w[1])))
yt = y[test]
comp = {}
for m in "AB":
    p = prob[m]; auc, v10, v01 = auc_components(p[yt == 1], p[yt == 0]); comp[m] = (v10, v01)
    ll = -np.mean(yt * np.log(p) + (1 - yt) * np.log(1 - p))
    print(f"model {m}: AUC {auc:.4f}, log loss {ll:.4f}, mean predicted {p.mean():.3f} vs observed {yt.mean():.3f}")
# DeLong variance of the paired difference
mpos, kneg = (yt == 1).sum(), (yt == 0).sum()
d10 = comp["B"][0] - comp["A"][0]; d01 = comp["B"][1] - comp["A"][1]
var = d10.var(ddof=1) / mpos + d01.var(ddof=1) / kneg
print(f"AUC difference B - A {d10.mean():.4f}, DeLong SE {np.sqrt(var):.4f}, 95% CI [{d10.mean() - 1.96*np.sqrt(var):.4f}, {d10.mean() + 1.96*np.sqrt(var):.4f}], positives {mpos}, negatives {kneg}")
# paired stratified bootstrap
pi_idx, ni_idx = np.flatnonzero(yt == 1), np.flatnonzero(yt == 0); bs = []
for _ in range(400):
    P = rng.choice(pi_idx, len(pi_idx)); N = rng.choice(ni_idx, len(ni_idx))
    bs.append(auc_components(prob["B"][P], prob["B"][N])[0] - auc_components(prob["A"][P], prob["A"][N])[0])
print(f"paired stratified bootstrap SE {np.std(bs, ddof=1):.4f}")
# unpaired (wrong) SE ignoring the covariance
var_unpaired = sum(comp[m][0].var(ddof=1) / mpos + comp[m][1].var(ddof=1) / kneg for m in "AB")
print(f"SE if the two AUCs were treated as independent {np.sqrt(var_unpaired):.4f}")
# deployment: prevalence 2%, miss costs 50, false alert costs 1
pi_old, pi_new, c_fn, c_fp = yt.mean(), 0.02, 50.0, 1.0
odds = prob["B"] / (1 - prob["B"]) * (pi_new / (1 - pi_new)) / (pi_old / (1 - pi_old)); p_new = odds / (1 + odds)
thr = c_fp / (c_fp + c_fn)
flag = p_new > thr
tpr, fpr = flag[yt == 1].mean(), flag[yt == 0].mean()
prec_dep = pi_new * tpr / (pi_new * tpr + (1 - pi_new) * fpr)
print(f"cost threshold {thr:.4f}; recall {tpr:.3f}, false-positive rate {fpr:.3f}; precision on the test mix {flag[yt==1].sum()/flag.sum():.3f}, expected at 2% prevalence {prec_dep:.3f}; alerts per 10,000 {10000*(pi_new*tpr+(1-pi_new)*fpr):.0f}")
naive = prob["B"] > thr
print(f"without the prior correction: false-positive rate {naive[yt==0].mean():.3f}, alerts per 10,000 {10000*(pi_new*naive[yt==1].mean()+(1-pi_new)*naive[yt==0].mean()):.0f}")
cost = lambda f: c_fn * pi_new * (1 - f[yt == 1].mean()) + c_fp * (1 - pi_new) * f[yt == 0].mean()
print(f"expected cost per transaction at 2% prevalence: corrected {cost(flag):.4f}, uncorrected {cost(naive):.4f}")
```

**Exercise 11.9 (simple).** A churn model is evaluated on 10,000 customers, of whom 5% churn. The top tenth by score contains 200 churners. Compute the precision, recall and lift of the top tenth. What is the largest lift any model could reach at this depth?

*Solution.* There are 500 churners. The top tenth has 1,000 customers, so precision is $200/1000=0.20$, recall is $200/500=0.40$ and lift is $0.20/0.05=4$. A perfect model would put all 500 churners in the top tenth. Precision would be 0.5 and lift 10, which is the $1/q$ limit. The other limit, $1/\pi=20$, cannot be reached at this depth because there are not enough churners to fill it.

**Exercise 11.10 (common interview question).** "We added user-level features to our click model. Offline AUC went from 0.74 to 0.78, but the online click rate did not change. Why?"

*Solution.* A feature that is constant for a user, such as past click rate, shifts all of that user's scores together. In a model where it does not interact with item features, it cannot change the order of items shown to that user. It does help separate clicks by active users from non-clicks by inactive users, so global AUC rises. Compute GAUC or per-user NDCG for both models. If those did not move, the offline gain was between users. If they did move, look for other causes: position bias in the logged clicks, a difference between training and serving features, a later stage that reorders the results, or a test too small to detect the expected effect. The feature may still be useful where calibrated probabilities matter, as in an advertising auction, or if it is allowed to interact with item features.

**Exercise 11.11 (hard).** Let $J=\mathrm{TPR}-\mathrm{FPR}$ and $\Delta=\mathrm{PPV}+\mathrm{NPV}-1$, where PPV is precision and NPV is the fraction of negative predictions that are correct. Show that $\mathrm{MCC}^2=J\Delta$. Explain why MCC and KS were both 0.583 in the example.

*Solution.* Write $D=TP\cdot TN-FP\cdot FN$. Putting the two rates over a common denominator gives

```math
J=\frac{TP}{TP+FN}-\frac{FP}{FP+TN}=\frac{D}{(TP+FN)(TN+FP)}.
```

In the same way, $\Delta=\frac{TP}{TP+FP}-\frac{FN}{TN+FN}=\frac{D}{(TP+FP)(TN+FN)}$. The product is $D^2$ over the four margins, which is $\mathrm{MCC}^2$. In the example the model predicted 4 positives and there were 4 positives, so the two denominators are equal and $J=\Delta=\mathrm{MCC}$. KS is $J$ at its best threshold, which was the threshold used. The formula also shows how prevalence enters: $J$ does not depend on it, but $\Delta$ does.

**Exercise 11.12 (design).** You must evaluate a model that assigns any of 5,000 topics to news articles. Articles have three topics on average. Which metrics do you report?

*Solution.* Hamming loss alone would mislead: predicting nothing gives $3/5000=0.0006$. Report micro $F_1$ for overall quality, which is dominated by common topics, and macro $F_1$ for rare ones. State how topics with no test example are handled, since their $F_1$ is undefined. If the product shows a short list of suggested topics, add precision and recall at 3 or 5, because that is what a reader sees. Choose each topic's threshold on validation data, pooling rare topics, since a separate threshold fitted on five examples is mostly noise. Check whether the labels are complete. If annotators often omit a correct topic, some measured false positives are correct, and a sample of them should be judged by hand.

```python
import numpy as np
assert np.isclose((200 / 1000) / 0.05, 4) and np.isclose((500 / 1000) / 0.05, 10)          # 11.9
m11_rng = np.random.default_rng(1111)                                                      # 11.11 on random tables
for m11_tp, m11_fp, m11_fn, m11_tn in m11_rng.integers(1, 50, size=(200, 4)):
    m11_D = m11_tp * m11_tn - m11_fp * m11_fn
    m11_J = m11_tp / (m11_tp + m11_fn) - m11_fp / (m11_fp + m11_tn)
    m11_delta = m11_tp / (m11_tp + m11_fp) + m11_tn / (m11_tn + m11_fn) - 1
    m11_margins = (m11_tp + m11_fp) * (m11_tp + m11_fn) * (m11_tn + m11_fp) * (m11_tn + m11_fn)
    assert np.isclose(m11_J * m11_delta, m11_D ** 2 / m11_margins)
print("exercise checks 11.9 and 11.11 pass")
```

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
