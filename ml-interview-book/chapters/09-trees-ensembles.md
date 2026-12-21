# Decision trees and ensembles

Suppose you want to predict whether someone will renew a membership. You might first ask whether they used the service in the last month. Among those who did, you might next ask how many times they used it. Among those who did not, a different question might help. A decision tree builds this sequence of tests from examples. Each test is chosen using only the examples that reach that point.

A small change to the training set can change the first test and, with it, much of the tree below. Averaging a collection of trees is one way to reduce this sensitivity. Building trees in sequence to improve the current prediction is another. We start by asking what makes one split better than another.

![Weight each child impurity by its sample share before computing the split gain.](../diagrams/foundation-tree-split.pdf)

## Decision trees

### Recursive partitioning

A decision tree splits the input space by a sequence of tests on one feature at a time, usually thresholds $x_j\le t$ for numeric features or subsets for categorical ones. Each internal node holds a test, each leaf holds a prediction, and an input follows the path of tests it satisfies to a leaf. The leaves partition the space into axis-aligned rectangles, and the tree predicts a constant in each: the majority class or class frequencies for classification, the mean target for regression. The resulting function is piecewise constant, so a tree is nonlinear and models interactions naturally: a split on $x_2$ below a split on $x_1$ applies only within that region of $x_1$.

Finding the optimal tree of a given size is NP-hard (Hyafil and Rivest, 1976), so trees are grown greedily: at each node, choose the split that most improves an objective for that node's data, recurse on the children, and stop by a rule. CART (Breiman et al., 1984) is the standard algorithm, building binary trees.

### Impurity measures for classification

Let $p_k$ be the fraction of class $k$ among the samples at a node. Two impurity measures are standard.

The Gini impurity is

```math
G=\sum_kp_k(1-p_k)=1-\sum_kp_k^2.
```

It is the probability that two samples drawn at random with replacement from the node have different labels, or equivalently the error rate of a classifier that predicts by sampling a label from the node's class distribution. It is 0 for a pure node and maximal, $1-1/K$, for a uniform one.

Another impurity measure is entropy, $H=-\sum_k p_k\log_2 p_k$. A zero-probability class contributes zero by continuity. If a node has only one class, its probability is one and its entropy is zero. If the $K$ classes are equally frequent, every $-\log_2p_k$ equals $\log_2K$, which is also the average. After a split, average the two child entropies using their sample fractions. This is the entropy of the label conditional on knowing which child the example entered. Its difference from the parent entropy is the information gain: it measures the reduction in expected uncertainty about the label from knowing the branch.

Gini and entropy behave very similarly in practice; Gini avoids logarithms and is slightly faster, and entropy penalizes impure nodes slightly more. Misclassification error, $1-\max_kp_k$, is a poor splitting criterion because it is not strictly concave: a split can improve the class purity of both children without changing either child's majority class, so the misclassification error sees no gain. Gini and entropy, being strictly concave, register every such improvement.

### Weighted impurity and the split gain

A split sends $n_L$ of a node's $n$ samples left and $n_R$ right. The quality of a split is the impurity decrease

```math
\Delta=I(\text{parent})-\frac{n_L}{n}I(L)-\frac{n_R}{n}I(R).
```

The children's impurities must be weighted by their sizes. Without weighting, a split that peels off a single sample into a pure child would look excellent, because the pure child has impurity 0, even though it barely changes the larger child.

**Worked example.** A node has 10 samples, 6 positive and 4 negative: $G=1-0.6^2-0.4^2=1-0.36-0.16=0.48$. Split A sends $\lbrace4+,0-\rbrace$ left and $\lbrace2+,4-\rbrace$ right: $G_L=0$, $G_R=1-(1/3)^2-(2/3)^2=1-1/9-4/9=4/9\approx0.444$, weighted impurity $\frac{4}{10}\cdot0+\frac{6}{10}\cdot0.444=0.267$, gain $0.213$. Split B sends $\lbrace3+,2-\rbrace$ and $\lbrace3+,2-\rbrace$: both children have $G=0.48$, gain 0. Split A is chosen.

Because the parent's impurity is fixed, maximizing the gain is minimizing the weighted child impurity.

### Splitting continuous features efficiently

Sort the values of one feature. A candidate split sends a row left if its value is at most the threshold. Slide the boundary from left to right. When it passes a row, increment the count for that row's class on the left and decrement the same count on the right. Only score the boundary when the next value is larger. If two rows have the same feature value, no threshold can send one left and the other right. For example, with sorted values $[0,0,2,5]$, the two admissible partitions are after the second 0 and after the 2.

Let $d$ be the number of features and $K$ the number of classes. Sorting costs $O(dn\log n)$ for $n$ rows. The straightforward sweep updates a count in constant time and scans the $K$ counts when it scores a candidate. That sweep costs $O(dnK)$ in the worst case. Gini admits a constant-time score update. If a class count moves from $c$ to $c+1$, its contribution to the sum of squared counts increases by $(c+1)^2-c^2=2c+1$. When a count falls from $c$ to $c-1$, the change is $(c-1)^2-c^2=1-2c$. Maintain those squared sums on each side and divide by the squared child sizes when computing Gini.

A midpoint is a conventional threshold, but two distinct floating-point values can be adjacent, leaving no representable value between them. The choice of comparison matters. With the rule $x\le t$, setting $t$ to the largest observed value on the left always reproduces the partition. Different thresholds in a gap can still send a *new* point down different branches. Document the convention and use it in both fitting and prediction.

### Regression trees

A regression leaf holds a numerical prediction. Start with one leaf containing $n$ targets $y_1,\ldots,y_n$. If it predicts a constant $a$, its squared error is $E(a)=\sum_i(y_i-a)^2$. Differentiating gives $E'(a)=2na-2\sum_i y_i$. The derivative vanishes at the mean $\bar y=\sum_i y_i/n$, and the second derivative is $2n>0$. This is why the mean is the best constant for squared loss.

Expand the squares and insert the mean to find the error of the leaf:

```math
\begin{aligned}
E(\bar y)&=\sum_i y_i^2-2\bar y\sum_i y_i+n\bar y^2\\
         &=\sum_i y_i^2-\frac{(\sum_i y_i)^2}{n}.
\end{aligned}
```

To score a split, subtract the errors of the two new leaves from the error of the original leaf. In sorted feature order, store two prefix sums, one of the targets and one of their squares. A prefix sum stores the total up to a boundary. The total on the left is the prefix at that boundary, and the total on the right is the full total minus the prefix. This gives both child errors in constant time per candidate after the sort. If the responses are very large relative to their spread, the two squared terms can nearly cancel. Center the targets by a common offset before accumulating these sums. The error is unaffected because shifting the targets shifts the fitted means by the same amount.

For instance, take targets $[2,4,10,12]$ in feature order. The original prediction is 7, with error $25+9+9+25=68$. Split after the second target and predict 3 and 11. Each child has error 2, so the decrease is $68-4=64$. Under absolute error, moving the prediction a little to the right increases the error for targets to its left and decreases the error for targets to its right. A median balances those counts and minimizes the total absolute error.

### Stopping, pruning, and regularization

For classification, a tree with only pure leaves has zero training error. If identical feature rows have conflicting labels, a feature-based split cannot separate them. When enough rows have distinct feature values and splitting rules permit it, a deep tree can fit each training row separately, including mislabeled rows. Trees are regularized by limiting depth, requiring a minimum number of samples per leaf or per split, requiring a minimum impurity decrease for a split, or limiting the number of leaves. Pre-pruning (stopping early) can miss splits that look useless alone but enable good splits below them; the classic example is XOR, where no single split on either feature reduces impurity but two levels of splits separate the data perfectly. Post-pruning grows a large tree and then removes subtrees. Cost-complexity pruning minimizes $R(T)+\alpha|T|$, training error plus a penalty per leaf, and the sequence of optimal subtrees as $\alpha$ increases is nested and computed efficiently; $\alpha$ is chosen by cross-validation.

### Properties of trees

**Invariance to monotone transformations.** An exact split search depends on the order of the observed values. A strictly increasing transformation preserves that order and the available training partitions. For instance, taking logs of a positive feature keeps the same groups on each side of the transformed threshold. Binning or rounding the values can merge distinct candidates, and selecting a new midpoint after transformation can change the routing of unseen values between training points. Feature scaling alone is usually unnecessary for exact search. Scaling still matters indirectly when trees are combined with other components, such as linear models in leaves or regularizers in boosting.

**Instability.** Trees have high variance. A small change in the data can change the root split, and every split below inherits the change, so the fitted tree can look entirely different. This is the motivation for averaging many trees.

**Axis alignment.** Trees approximate a diagonal boundary such as $x_1>x_2$ by a staircase, needing many splits for a boundary that a linear model represents with one weight. Rotating the data can make a tree-friendly problem hard; oblique trees and rotation forests address this at extra cost.

**No extrapolation.** A regression tree predicts constants learned from training data, so outside the training range it predicts the value of the nearest edge leaf. A tree whose leaves predict training means cannot predict above the largest training target. The same bound holds for averages of such trees with nonnegative weights summing to one. An additive boosted model can exceed that target range, yet still has a constant prediction along a direction once the input has passed all of its thresholds. A model with an explicit trend can extrapolate beyond that region.

**Missing values.** CART handles missing values with surrogate splits, alternative splits on other features that best mimic the primary split. Modern boosting libraries learn a default direction at each split: samples with the feature missing are sent to whichever child gives the larger gain.

**Categorical features.** For a categorical feature with $m$ levels there are $2^{m-1}-1$ binary partitions. For binary classification and for regression, sorting the levels by their mean target and treating the result as ordered finds the optimal partition (Fisher, 1958; Breiman et al., 1984), reducing the search to $m-1$ splits. High-cardinality categoricals overfit easily; target encoding must be done out-of-fold (Chapter 7), and libraries such as CatBoost use ordered target statistics to avoid leaking the label.

## Bagging and random forests

### Bootstrap aggregation

Start with a training set of $N$ examples. A bootstrap sample draws $N$ indices independently and uniformly with replacement. Some examples appear more than once and others do not appear at all. Bagging trains a separate model on each of $B$ such samples. For regression, suppose the predictions at a fixed input are $T_1,\ldots,T_B$. The bagged prediction is their mean. For classification we can average estimated probabilities or vote on hard labels. Those two procedures can make different decisions.

To see what averaging buys, assume each $T_i$ has variance $\sigma^2$ and each pair of distinct predictions has covariance $\rho\sigma^2$, across repetitions of the whole data collection and training procedure. In the variance of their sum, the $B$ individual variance terms contribute $B\sigma^2$. The $B(B-1)$ ordered pairs contribute $B(B-1)\rho\sigma^2$. After division by $B^2$,

```math
\mathop{\mathrm{Var}}\nolimits \left(\frac1B\sum_iT_i\right)
=\sigma^2\left(\rho+\frac{1-\rho}{B}\right).
```

If the predictions are uncorrelated, the variance is $\sigma^2/B$. Sharing the same training data makes fitted models similar even when the bootstrap draws are made independently. With positive $\rho$, adding models only reduces the second term. If the models have the same mean prediction, averaging preserves that mean. That is a statement about the ensemble and its member distribution, not a claim that one model trained directly on the original data must have the same bias.

**Quick exercise.** Each tree has prediction variance 4 and pairwise correlation $1/4$. How much variance remains with four trees? Can you reach variance $0.5$ simply by adding more trees under those assumptions?

**Solution.** The variance is $4[1/4+(3/4)/4]=1.75$. As the number grows, the variance approaches $4/4=1$. To go below $0.5$ you would need to change the individual variance or the correlation, or both.

### Random forests

A strong predictor can lead many bootstrap trees to make the same first split. A random forest samples a set of candidate features at each node, in addition to resampling the training examples for each tree. This lets some trees split first on alternatives. The feature count per split changes both the quality of an individual tree and the correlation between trees, so compare those choices on validation data. Adding trees can reduce variability of the averaged prediction, but validation accuracy need not improve at each finite increment and serving cost grows with the ensemble.

**Out-of-bag evaluation.** A particular example is absent from one bootstrap draw with probability $1-1/N$. It is absent from all $N$ draws for a tree with probability $(1-1/N)^N$, which tends to $e^{-1}\approx0.368$. For each training example, collect predictions from just the trees whose samples omitted it. Compare that average or vote with the known label and aggregate across examples. This reuses the fitted trees, but a small forest can leave some examples with no out-of-bag prediction. If users have repeated records, leaving one record out does not guarantee that the tree omitted the user. Match the resampling and evaluation units to the intended generalization.

**Inference cost.** An input visits one root-to-leaf path per tree. A balanced tree with $N$ singleton leaves has depth roughly $\log_2N$, but an unbalanced tree can have a much longer path. A deployment budget depends on the observed path lengths, representation of the nodes, and number of trees as well as how efficiently the traversals run in parallel.

### Feature importance and its pitfalls

Mean decrease in impurity (MDI) adds the impurity decreases of splits that use the feature, weighting each split by the share of training weight that reaches its node. Forest implementations typically normalize the per-tree totals and average them. It is computed on training data and is biased toward features with many possible split points, such as continuous or high-cardinality features, which can achieve impurity reductions by chance even when uninformative; a random ID column can appear important. Permutation importance measures the drop in a validation metric when one feature's values are randomly shuffled, breaking its relation to the target. It is less biased and model-agnostic, but when features are correlated, permuting one creates unrealistic combinations and its importance is shared with its correlated partners, so both can appear unimportant even if together they matter. Conditional permutation, grouped permutation, and SHAP values (Chapter 59) refine this. No importance measure is causal: an important feature may be a proxy for, or a consequence of, the target (Chapter 4).

## Boosting

Bagging fits models independently and averages them; boosting fits models sequentially, each one concentrating on what the current ensemble gets wrong. It primarily reduces bias, which is why it uses weak learners: shallow trees, sometimes stumps (depth 1).

### AdaBoost

For binary labels $y\in\lbrace-1,+1\rbrace$, AdaBoost (Freund and Schapire, 1997) maintains weights $w_i$ on the training points, initially $1/N$. At round $t$ it fits a weak classifier $h_t$ to the weighted data, computes its weighted error $\epsilon_t=\sum_iw_i\mathbf 1[h_t(x_i)\neq y_i]$, sets

```math
\alpha_t=\tfrac12\log\frac{1-\epsilon_t}{\epsilon_t},
```

and reweights $w_i\leftarrow w_i\exp(-\alpha_ty_ih_t(x_i))$, normalized to sum to one. Misclassified points gain weight, correctly classified points lose it. The final classifier is $\mathrm{sign}\big(\sum_t\alpha_th_t(x)\big)$. A learner with $\epsilon_t< \frac12$, better than chance on the weighted data, receives positive weight.

AdaBoost is stagewise minimization of the exponential loss $\sum_ie^{-y_iF(x_i)}$, where $F=\sum_t\alpha_th_t$ (Friedman, Hastie, and Tibshirani, 2000). Given the current $F$, the loss of adding $\alpha h$ is $\sum_iw_ie^{-\alpha y_ih(x_i)}$ with $w_i\propto e^{-y_iF(x_i)}$, which splits into $e^{-\alpha}(1-\epsilon)+e^{\alpha}\epsilon$ over correctly and incorrectly classified points. Setting the derivative $-e^{-\alpha}(1-\epsilon)+e^{\alpha}\epsilon$ to zero gives $e^{2\alpha}=(1-\epsilon)/\epsilon$, which is exactly $\alpha_t$ above. The training error falls exponentially: it is at most $\prod_t2\sqrt{\epsilon_t(1-\epsilon_t)}\le\exp\big(-2\sum_t\gamma_t^2\big)$ with $\gamma_t=\frac12-\epsilon_t$, the edge of round $t$.

**Worked round.** Suppose four examples have equal weights and the new stump misclassifies one. The weighted error is $1/4$. The stump receives weight $\alpha=\tfrac12\log 3$. The single mistake is multiplied by $e^\alpha=\sqrt3$, while each of the three correct examples is multiplied by $e^{-\alpha}=1/\sqrt3$. Before normalization the misclassified example and the three correct examples together therefore have equal total weight. After normalization the mistake has weight $1/2$ and each correct example has weight $1/6$. The next stump is trained on this changed distribution.

At error $1/2$, the coefficient is zero and the stump changes nothing. If no candidate beats chance, the fit can stop. At zero error, the exponential objective decreases as the coefficient goes to infinity. A simple teaching implementation can stop with that perfect learner instead of computing the logarithm at zero. If it replaces the previous ensemble with the perfect stump, its training classification is exact, but its predictions away from the training set can differ from a finite capped update. State which convention the code uses.

The exponential loss grows exponentially for misclassified points, so mislabelled examples receive ever-increasing weight and AdaBoost is sensitive to label noise; logistic-loss boosting (LogitBoost, or gradient boosting with log loss) grows only linearly and is more robust. AdaBoost's test error often keeps decreasing after the training error reaches zero, which the margin theory explains: further rounds increase the margins $y_iF(x_i)/\sum_t\alpha_t$ of the training points, and generalization bounds depend on the margin distribution rather than the number of rounds (Schapire et al., 1998; see MIT 6.867 lectures 12 to 14).

### Gradient boosting

Gradient boosting (Friedman, 2001) generalizes boosting to any differentiable loss. The model is an additive expansion $F_M(x)=F_0(x)+\sum_{m=1}^M\nu f_m(x)$, built by functional gradient descent. At stage $m$, compute for every training point the negative gradient of the loss with respect to the current prediction,

```math
r_{im}=-\frac{\partial\ell(y_i,F)}{\partial F}\Big|_{F=F_{m-1}(x_i)},
```

the pseudo-residual, fit a regression tree $f_m$ to the pairs $(x_i,r_{im})$, optionally re-optimize the leaf values for the actual loss, and update $F_m=F_{m-1}+\nu f_m$.

Why negative gradients? Treat the vector of predictions $(F(x_1),\ldots,F(x_N))$ as the parameters. Gradient descent on the training loss would move each prediction along $-\partial\ell/\partial F$. A tree fitted to these values is the best approximation of that gradient step within the class of trees, and, unlike the raw gradient vector, it generalizes to new inputs. For squared loss $\frac12(y-F)^2$, the pseudo-residual is $y-F$, the ordinary residual, so each tree fits what the ensemble has not yet explained. For absolute loss it is $\mathrm{sign}(y-F)$, which is robust to outliers. For binary log loss with $p=\sigma(F)$, it is $y-p$, the residual on the probability scale. $F_0$ is the best constant: the mean of $y$ for squared loss, the log-odds of the base rate for log loss.

**Shrinkage.** The learning rate $\nu$ (typically 0.01 to 0.3) scales each tree's contribution. Smaller $\nu$ needs more trees but generalizes better, because each tree corrects only part of the error and later trees can refine the correction; this is the boosting analogue of a small step size. The number of trees is chosen by early stopping on a validation set: boosting does eventually overfit, unlike random forests, where adding trees only reduces variance.

**Tree depth.** Shallow trees (depth 3 to 8, or a limited number of leaves) are standard. A tree of depth $D$ can represent interactions among at most $D$ features, so depth controls the interaction order of the model; stumps give an additive model with no interactions.

**Stochastic gradient boosting.** Fitting each tree on a random subsample of rows (often 50 to 80%) and of columns reduces variance and correlation between trees and speeds training, borrowing bagging's idea.

### Second-order boosting: XGBoost

XGBoost (Chen and Guestrin, 2016) approximates the loss of adding a tree $f$ by a second-order Taylor expansion around the current predictions, with gradients $g_i=\partial\ell/\partial F$ and Hessians $h_i=\partial^2\ell/\partial F^2$ at $F_{m-1}(x_i)$:

```math
\sum_i\ell(y_i,F_{m-1}(x_i)+f(x_i))\approx\text{const}+\sum_i\Big[g_if(x_i)+\tfrac12h_if(x_i)^2\Big],
```

and regularizes the tree by $\Omega(f)=\gamma T+\frac\lambda2\sum_{j=1}^Tw_j^2$, where $T$ is the number of leaves and $w_j$ the leaf values. A tree assigns value $w_j$ to all samples in leaf $j$, so with $G_j=\sum_{i\in j}g_i$ and $H_j=\sum_{i\in j}h_i$ the objective separates by leaf:

```math
\sum_{j=1}^T\Big[G_jw_j+\tfrac12(H_j+\lambda)w_j^2\Big]+\gamma T.
```

Each term is a quadratic in $w_j$, minimized at

```math
w_j^\ast=-\frac{G_j}{H_j+\lambda},
```

a Newton step for the leaf, damped by $\lambda$. Substituting back, the optimal objective value is $-\frac12\sum_j\frac{G_j^2}{H_j+\lambda}+\gamma T$, which scores a tree structure. The gain of splitting a leaf into left and right children is therefore

```math
\mathrm{Gain}=\frac12\Big[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\Big]-\gamma.
```

A split is worthwhile only if its gain exceeds $\gamma$, which acts as built-in pruning. For squared loss, $g_i=F-y_i$ and $h_i=1$, so $H_j$ counts samples and the leaf value is a shrunken mean residual. For log loss, $g_i=p_i-y_i$ and $h_i=p_i(1-p_i)$; the Hessian down-weights points whose predictions are already confident, which is why second-order steps help: they size each leaf's update by the local curvature of the loss, just as Newton's method does (Chapter 5). The parameter `min_child_weight` bounds $H_j$ from below, preventing leaves supported by too little curvature.

### Engineering for speed: histograms and leaf-wise growth

LightGBM and XGBoost's `hist` mode bucket each feature into at most a few hundred bins (by quantiles) once, before training. Split finding then accumulates $G$ and $H$ per bin in $O(n)$ per feature and scans the bins in $O(\text{bins})$, instead of sorting. The histogram of one child can be obtained by subtracting the sibling's histogram from the parent's, halving the work. Binning also regularizes slightly and enables GPU implementations. LightGBM grows trees leaf-wise, always splitting the leaf with the largest gain anywhere in the tree, rather than level by level; this reaches lower loss with the same number of leaves but can create deep, overfitting branches, so `num_leaves` and `max_depth` must be controlled. Gradient-based one-side sampling keeps all samples with large gradients and subsamples those with small ones; exclusive feature bundling merges sparse features that are rarely nonzero together. Parallelism in boosting is within a tree (across features, bins, or data shards), since trees are built sequentially.

## Bagging, boosting, and their place

Bagging reduces variance by averaging independently trained, decorrelated low-bias models; it is hard to overfit by adding models, easy to parallelize, and robust with little tuning. Boosting reduces bias by sequentially fitting residual structure with weak learners; it usually achieves higher accuracy but needs tuning of the learning rate, depth, and number of rounds, overfits if run too long, and is more sensitive to label noise.

**Why boosted trees dominate tabular data.** Tabular features are heterogeneous in type and scale, often have irregular, piecewise relationships with the target, contain missing values and uninformative features, and come in datasets of thousands to millions of rows. Trees handle all of this natively and are invariant to monotone transformations, while neural networks need careful preprocessing and are biased toward smooth functions. Benchmarks (Grinsztajn et al., 2022) found tree ensembles ahead of deep models on medium-sized tabular data. Neural networks win when the inputs have spatial, sequential, or relational structure that convolution, attention, or message passing can exploit, as in images, audio, and language, and they can win on very large tabular datasets or when combined with learned embeddings of high-cardinality categories, as in recommender systems (Chapter 54).

**Leakage in trees.** Trees are excellent at finding leaks: a target-derived feature, a timestamp that correlates with label collection, or an ID ordered by outcome will appear at the root with enormous importance. A suspiciously dominant feature is a prompt to check for leakage (Chapter 4).

### Choose a model under a serving budget

**Interview prompt.** A classifier predicts whether an order needs a manual check. At 1,000 requests per second, the application requires 99 percent of predictions to finish in 8 ms or less. On the same held-out orders, logistic regression catches 68 of 100 cases that need review. A full forest catches 76 and a smaller forest catches 73. Each queues exactly 120 orders for review. In a load test the three models have 99th-percentile latencies of 2 ms, 11 ms and 7 ms. Which model would you try?

**Worked answer.** The review volume is fixed, so compare how many of the 100 true cases each model catches. The gains over logistic regression are 8 and 5 percentage points of recall for the full and smaller forests. The full forest exceeds the tail-latency limit. The smaller forest meets it in the load test and catches five more true cases at the same queue size. That leaves 47 unnecessary reviews instead of 52. Measure the latency for the complete prediction path, including feature lookup and queueing, at the offered load. Run both feasible models on the same held-out cases so that you can check which orders changed and how uncertain the five-case gain is. If the seven-millisecond result leaves too little headroom under realistic bursts, keep the simpler model or reduce the forest again and repeat the comparison.

## Stacking and blending

**Stacking** combines several different base models (a gradient-boosted model, a linear model, a $k$-nearest-neighbour model, a neural network) by training a second-level model, the meta-learner, on their predictions. The key detail is how the meta-learner's training inputs are produced. If the base models are fitted on the full training set and their predictions on that same set are fed to the meta-learner, the meta-learner learns to trust whichever base model overfits most, because an overfitted model's in-sample predictions look perfect. The correct procedure uses **out-of-fold predictions**: split the training data into $K$ folds; for each fold, fit every base model on the other $K-1$ folds and predict the held-out fold; the concatenated out-of-fold predictions are honest estimates of how each base model behaves on unseen data, and the meta-learner is trained on them. For prediction, the base models are refitted on all the training data (or the $K$ fold models are averaged) and their test predictions go to the meta-learner. **Blending** is the simpler variant that holds out one validation split, trains base models on the rest and the meta-learner on the validation predictions; it wastes data but is easy to get right.

The meta-learner should be simple and regularised (logistic or ridge regression, often constrained to non-negative weights), because its inputs are few, highly correlated and noisy. Stacking helps when base models make different errors: two gradient-boosted models with different seeds add little, a tree ensemble and a linear model on different feature views can add a lot. With time-ordered data, the out-of-fold scheme must respect time (each fold's base models trained only on earlier data), or the stack leaks the future. The laboratory compares in-sample and out-of-fold stacking: the in-sample meta-learner puts almost all its weight on a deliberately overfitting base model (a 1-nearest-neighbour classifier, whose in-sample predictions are perfect) and generalises worse.

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score

Xs, ys = make_classification(n_samples=2000, n_features=20, n_informative=6, flip_y=0.1, random_state=3)
Xtr_s, ytr_s, Xte_s, yte_s = Xs[:1200], ys[:1200], Xs[1200:], ys[1200:]
base = [lambda: KNeighborsClassifier(1), lambda: LogisticRegression(max_iter=1000),
        lambda: RandomForestClassifier(200, min_samples_leaf=5, random_state=0)]
def stack_features(fitted, X): return np.column_stack([m.predict_proba(X)[:, 1] for m in fitted])
fitted_all = [b().fit(Xtr_s, ytr_s) for b in base]
in_sample = stack_features(fitted_all, Xtr_s)                                   # leaky meta-features
oof = np.zeros((len(ytr_s), len(base)))
for tr, va in KFold(5, shuffle=True, random_state=0).split(Xtr_s):
    oof[va] = stack_features([b().fit(Xtr_s[tr], ytr_s[tr]) for b in base], Xtr_s[va])
meta_leaky = LogisticRegression().fit(in_sample, ytr_s)
meta_oof = LogisticRegression().fit(oof, ytr_s)
test_feats = stack_features(fitted_all, Xte_s)
auc_leaky = roc_auc_score(yte_s, meta_leaky.predict_proba(test_feats)[:, 1])
auc_oof = roc_auc_score(yte_s, meta_oof.predict_proba(test_feats)[:, 1])
assert np.argmax(meta_leaky.coef_[0]) == 0                                       # trusts the 1-NN model
assert auc_oof > auc_leaky + 0.005
print("stacking AUC: in-sample meta-features %.3f, out-of-fold %.3f; weights" % (auc_leaky, auc_oof),
      np.round(meta_leaky.coef_[0], 2), np.round(meta_oof.coef_[0], 2))
```

## Tabular foundation models: prior-data fitted networks

Gradient-boosted trees remain the default for tabular data, and the boosting section above explains why. A different approach has become competitive on small tables: instead of fitting a model to the dataset, a pretrained network reads the whole training set as its input and outputs predictions for test rows in a single forward pass.

**Prior-data fitted networks.** Choose a prior over data-generating processes $\varphi$, sample many synthetic datasets $D=\lbrace(x_i,y_i)\rbrace_{i\le n}\sim p(\cdot\mid\varphi)$ together with a held-out point $(x^\ast,y^\ast)$, and train a network $q_\theta(y^\ast\mid x^\ast,D)$ to minimize $\mathbb{E}\big[-\log q_\theta(y^\ast\mid x^\ast,D)\big]$ (Müller et al., 2022). For each fixed $(x^\ast,D)$ the expected cross-entropy is minimized, over all distributions, by the true conditional of $y^\ast$ given $(x^\ast,D)$ under the joint generative process, which is the Bayesian posterior predictive

```math
p(y^\ast\mid x^\ast,D)=\int p(y^\ast\mid x^\ast,\varphi)\thinspace p(\varphi\mid D)\thinspace d\varphi .
```

The argument is the one that makes any log-loss minimizer a calibrated predictor (Chapter 3): the expected cross-entropy equals the conditional entropy plus a KL divergence that vanishes only at the true conditional. A sufficiently expressive network trained long enough on the prior therefore approximates Bayesian inference under that prior, without ever writing down the posterior. It is meta-learning in which the meta-training distribution is a designed prior rather than a collection of real tasks, the same idea as meta-learning a universal predictor in Chapter 32.

**TabPFN.** TabPFN (Hollmann et al., 2023; 2025) applies this to classification and regression on tables. Its prior generates tables from random causal structures, so that columns are causally related as in real data, with noise, irrelevant features and varied functional forms; the 2025 version was trained on about 100 million synthetic datasets. The network is a Transformer whose attention runs across rows and across features, so it is invariant to their order. The Nature paper reports that it outperforms tuned gradient-boosting baselines on datasets of up to 10,000 samples, with a single forward pass replacing hours of tuning. Its limits follow from the construction: the training set must fit in the context, so cost grows with the number of rows and very large tables are out of reach without subsampling or retrieval; predictions are only as good as the match between the prior and the real data; and there is no fitted model to inspect, only predictions, although sensitivity analyses can be run.

**A miniature PFN.** The laboratory trains a DeepSets network, which sums an embedding of each $(x_i,y_i)$ pair, on datasets of 1 to 16 points drawn from a Bayesian linear-regression prior (slope and intercept with standard deviation 1, noise standard deviation 0.3). On 20,000 fresh test datasets its predictive mean differs from the exact posterior predictive mean by 0.055 on average, against a spread of 1.51 in the exact means, and its negative log-likelihood is 0.464 against 0.444 for the exact posterior predictive. The network was never told the model was linear; it learned the posterior from samples of the prior.

### Executable PFN check

```python
# A prior-data fitted network (PFN) in miniature: train a set network on datasets drawn from a
# Bayesian linear-regression prior and compare its predictions with the exact posterior predictive.
import numpy as np, torch, torch.nn as nn
torch.manual_seed(0)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
sigma, tau = 0.3, 1.0                                   # noise std, prior std of slope and intercept
def sample_batch(B, n_max=16):
    n = torch.randint(1, n_max + 1, (B,), device=dev)
    w = tau * torch.randn(B, 2, device=dev)             # slope, intercept
    x = torch.rand(B, n_max + 1, device=dev) * 4 - 2
    y = w[:, :1] * x + w[:, 1:] + sigma * torch.randn(B, n_max + 1, device=dev)
    mask = (torch.arange(n_max, device=dev)[None] < n[:, None]).float()   # which context points exist
    return x[:, :n_max], y[:, :n_max], mask, x[:, n_max], y[:, n_max]
class PFN(nn.Module):                                   # DeepSets: sum-pool an embedding of each (x, y) pair
    def __init__(self, h=128):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(2, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, h))
        self.rho = nn.Sequential(nn.Linear(h + 1, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 2))
    def forward(self, xc, yc, mask, xq):
        e = (self.phi(torch.stack([xc, yc], -1)) * mask[..., None]).sum(1) / 16
        out = self.rho(torch.cat([e, xq[:, None]], -1)); return out[:, 0], out[:, 1]
def exact(xc, yc, mask, xq):                            # Bayesian linear regression posterior predictive
    Phi = torch.stack([xc, torch.ones_like(xc)], -1) * mask[..., None]
    A = Phi.transpose(1, 2) @ Phi / sigma ** 2 + torch.eye(2, device=dev) / tau ** 2
    m = torch.linalg.solve(A, Phi.transpose(1, 2) @ (yc * mask)[..., None] / sigma ** 2)[..., 0]
    fq = torch.stack([xq, torch.ones_like(xq)], -1)
    var = sigma ** 2 + (fq[:, None] @ torch.linalg.solve(A, fq[..., None]))[:, 0, 0]
    return (fq * m).sum(-1), var
model = PFN().to(dev); opt = torch.optim.Adam(model.parameters(), 1e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 6000)
for step in range(6000):
    xc, yc, mask, xq, yq = sample_batch(512)
    mu, logvar = model(xc, yc, mask, xq)
    loss = (0.5 * logvar + 0.5 * (yq - mu) ** 2 / logvar.exp()).mean()     # Gaussian NLL of the held-out target
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
with torch.no_grad():
    xc, yc, mask, xq, yq = sample_batch(20000)
    mu, logvar = model(xc, yc, mask, xq); m_ex, v_ex = exact(xc, yc, mask, xq)
    nll = lambda m, v: (0.5 * torch.log(2 * np.pi * v) + 0.5 * (yq - m) ** 2 / v).mean().item()
    err = (mu - m_ex).abs().mean().item(); spread = m_ex.std().item()
    print(f"PFN vs exact posterior predictive: mean |difference of means| {err:.3f} (spread of exact means {spread:.2f}); "
          f"NLL PFN {nll(mu, logvar.exp()):.3f}, exact {nll(m_ex, v_ex):.3f}")
    assert err < 0.1 * spread and nll(mu, logvar.exp()) < nll(m_ex, v_ex) + 0.05
```

## Why ensembles work: proofs and mechanisms

The chapter states the bagging variance formula, AdaBoost's update and its exponential-loss interpretation, the bias of impurity importance, and the empirical advantage of trees on tabular data. An expert interview asks for the arguments: why the variance formula holds and what it implies for feature subsampling; why AdaBoost's training error falls exponentially and what the margin explanation does and does not show; why impurity importance prefers high-cardinality features; and what precisely about trees makes them strong on tabular data. This section gives each argument with a laboratory, and states what is known about the consistency of forests.

### The variance of an average of correlated learners

Let $T_1,\ldots,T_B$ be predictions at a fixed input, identically distributed with variance $\sigma^2$ and pairwise correlation $\rho$ (over both the training sample and the randomisation). Then

```math
\mathrm{Var}\Big(\frac1B\sum_bT_b\Big)=\frac1{B^2}\Big(B\sigma^2+B(B-1)\rho\sigma^2\Big)=\rho\sigma^2+\frac{1-\rho}B\sigma^2.
```

The derivation is one line, and its consequences are what matter. The second term vanishes as $B$ grows, so the modeled variance is nonincreasing and the change from adding more trees becomes small; the floor $\rho\sigma^2$ is set by how similar the trees are. Bootstrap resampling alone leaves $\rho$ high, because every tree sees most of the same data and the same dominant features. Random feature subsampling at each split lowers $\rho$ but raises $\sigma^2$, because each tree is a worse fit; the forest wins when the product $\rho\sigma^2$ falls, which is why the subsample size $m$ is a tuning parameter with an interior optimum rather than "smaller is better". The bias of the average equals the bias of one tree, so bagging helps low-bias, high-variance learners (deep trees) and does almost nothing for stable ones (linear models, $k$-NN with large $k$); Breiman (1996) called the property that bagging exploits **instability**. Because the out-of-bag prediction for each training point averages only the trees that did not see it, it estimates the test error of a forest of about $0.368B$ trees, slightly pessimistic for the full forest.

```python
import numpy as np, math
from threadpoolctl import threadpool_limits
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier

# Bagging variance: rho * sigma^2 + (1 - rho) sigma^2 / B, with rho lowered by feature subsampling.
def en_bagging(seed=901, n=300, d=10, reps=100, B=30):
    g = np.random.default_rng(seed)
    f = lambda X: 2 * X[:, 0] + np.sin(3 * X[:, 1]) + X[:, 2] * X[:, 3]
    x0 = np.full((1, d), 0.3)
    for mf in (d, 3):
        preds = np.zeros((reps, B))
        for r in range(reps):
            X = g.uniform(-1, 1, (n, d)); y = f(X) + 0.5 * g.standard_normal(n)
            for b in range(B):
                idx = g.integers(0, n, n)
                t = DecisionTreeRegressor(max_features=mf, random_state=int(g.integers(1 << 30))).fit(X[idx], y[idx])
                preds[r, b] = t.predict(x0)[0]
        s2 = preds.var(axis=0).mean()                                  # variance of one tree across data sets
        C = np.cov(preds.T); rho = (C.sum() - np.trace(C)) / (B * (B - 1)) / s2
        pred_var = rho * s2 + (1 - rho) * s2 / B
        print(f'max_features={mf:2d}: single-tree variance {s2:.4f}, correlation {rho:.3f}; ensemble variance '
              f'{preds.mean(axis=1).var():.4f}, formula {pred_var:.4f}')
with threadpool_limits(1):
    en_bagging()
```

For a fixed query point and 100 independent training sets, fully grown trees using all 10 features have variance 0.3778 across training sets and pairwise correlation 0.126 within a bag of 30; restricting each split to 3 random features raises the single-tree variance to 0.6844 but lowers the correlation to 0.053. The ensemble variances are 0.0581 and 0.0574, matching the formula's 0.0586 and 0.0578: here the decorrelation almost exactly pays for the weaker trees.

### AdaBoost's training error, proved, and the margin explanation

**Theorem (Freund and Schapire 1997).** If the weak learner at round $t$ has weighted error $\epsilon_t=\tfrac12-\gamma_t$, the training error of the final classifier $H=\mathrm{sign}(F)$, $F=\sum_t\alpha_th_t$, satisfies

```math
\frac1n\sum_i\mathbf 1[H(x_i)\ne y_i]\le\prod_{t=1}^T2\sqrt{\epsilon_t(1-\epsilon_t)}=\prod_t\sqrt{1-4\gamma_t^2}\le\exp\Big(-2\sum_t\gamma_t^2\Big).
```

*Proof.* Let $Z_t=\sum_iw_i^{(t)}e^{-\alpha_ty_ih_t(x_i)}$ be the normaliser at round $t$. Unrolling the weight update from $w_i^{(1)}=1/n$ gives $w_i^{(T+1)}=e^{-y_iF(x_i)}/(n\prod_tZ_t)$, and since the final weights sum to one, $\frac1n\sum_ie^{-y_iF(x_i)}=\prod_tZ_t$. A misclassified point has $y_iF(x_i)\le0$, so $\mathbf 1[H(x_i)\ne y_i]\le e^{-y_iF(x_i)}$, and the training error is at most $\prod_tZ_t$. Finally $Z_t=(1-\epsilon_t)e^{-\alpha_t}+\epsilon_te^{\alpha_t}$, minimised by the AdaBoost choice $\alpha_t=\frac12\log\frac{1-\epsilon_t}{\epsilon_t}$ with value $2\sqrt{\epsilon_t(1-\epsilon_t)}$; the last inequality is $1-x\le e^{-x}$. $\square$ The proof is the exponential-loss view of the chapter in another form: AdaBoost greedily minimises an upper bound on the training error, and any edge $\gamma_t\ge\gamma>0$ makes it fall like $e^{-2\gamma^2T}$. This is also why the weak-learning assumption is a strong one: on noisy data the reweighting eventually concentrates on points no weak learner can classify, $\gamma_t\to0$, and the bound stalls.

The training-error theorem does not explain why test error often keeps improving after training error reaches zero. Schapire, Freund, Bartlett and Lee (1998) bound the test error by the fraction of training points with **normalised margin** $y_iF(x_i)/\sum_t\alpha_t$ below $\theta$, plus a term of order $\sqrt{d\log^2n/(n\theta^2)}$ that does not depend on $T$, where $d$ is the weak learners' VC dimension (Chapter 12). Boosting keeps increasing the margins after the training error is zero, because the exponential loss still rewards larger $y_iF(x_i)$, so the bound improves with $T$ even though the number of parameters grows. The explanation is incomplete: Breiman's arc-gv (1999) produced larger minimum margins than AdaBoost and worse test error, which showed that the minimum margin alone is not the right quantity; later work refined the argument to the margin distribution (Gao and Zhou 2013). An expert answer presents margins as a partial, not a complete, explanation, and adds that with label noise AdaBoost does overfit, which is why logistic-loss boosting and early stopping are the practical defaults.

```python
# AdaBoost with stumps: the training-error bound, and margins that keep growing after zero training error.
def en_adaboost(seed=902, n=400, T=1000):
    g = np.random.default_rng(seed)
    def data(m):
        X = g.uniform(-1, 1, (m, 2)); return X, np.where(X[:, 0] ** 2 + X[:, 1] ** 2 < 0.5, 1, -1)
    X, y = data(n); Xt, yt = data(5000)
    w = np.ones(n) / n; F = np.zeros(n); Ft = np.zeros(len(Xt)); bound = 1.0; alphas = 0.0
    for t in range(1, T + 1):
        h = DecisionTreeClassifier(max_depth=1).fit(X, y, sample_weight=w)
        p = h.predict(X); eps = w[p != y].sum()
        a = 0.5 * math.log((1 - eps) / eps); bound *= 2 * math.sqrt(eps * (1 - eps)); alphas += a
        F += a * p; Ft += a * h.predict(Xt)
        w *= np.exp(-a * y * p); w /= w.sum()
        if t in (10, 100, 200, 400, 1000):
            m = y * F / alphas
            print(f'T={t:3d}: train error {np.mean(np.sign(F) != y):.4f} (bound {bound:.4f}); test error '
                  f'{np.mean(np.sign(Ft) != yt):.4f}; normalised margins: min {m.min():+.4f}, 5th percentile {np.quantile(m, 0.05):+.4f}')
with threadpool_limits(1):
    en_adaboost()
```

With decision stumps on a circular boundary, the training error falls from 0.0575 after 10 rounds to 0.0025 after 200 and to zero by 400, always under the product bound (0.6508, 0.0634, 0.0207); after 1,000 rounds the bound is 0.0023. The smallest normalised margin keeps growing after the training error is zero, from $+0.0178$ at 400 rounds to $+0.0297$ at 1,000, and the 5th percentile from $+0.0424$ to $+0.0452$. The test error falls from 0.0738 to 0.0252 by round 400 and is 0.0262 at round 1,000: in this run the margins kept improving but the test error had already plateaued, which is consistent with the margin bound being an upper bound rather than a prediction.

### Why impurity importance prefers many-valued features

The mean decrease in impurity credits a feature with the impurity reduction of every split on it, measured on the training data. A tree chooses, at each node, the best of all candidate thresholds of all features. An uninformative feature with $K$ distinct values offers $K-1$ candidate splits, and the best impurity reduction among $K-1$ random splits grows with $K$, roughly like the expected maximum of $K-1$ noisy statistics, which by Chapter 3's maximal inequality grows like $\sqrt{2\log K}$ standard errors. A continuous noise feature therefore wins splits deep in the tree, where nodes are small and the noise is large, and accumulates importance it does not deserve; an identifier column with $n$ distinct values is the extreme case (Strobl et al. 2007). Two remedies are standard. Permutation importance on **held-out** data measures the loss in accuracy when a feature's values are shuffled, which is near zero for a feature the model does not use to generalise. It has its own failure mode: with correlated features, permuting one creates unrealistic inputs and a second, correlated feature can substitute for it, so both appear unimportant; conditional permutation or dropping the feature and refitting address that at higher cost. Shapley-value attributions for trees (TreeSHAP, Chapter 59) distribute a prediction among features under a model of feature dependence and inherit the same question of what "removing" a feature means.

```python
# Impurity importance is biased toward high-cardinality noise; permutation importance on held-out data is not.
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
def en_importance(seed=903, n=2000):
    g = np.random.default_rng(seed)
    x_sig = g.integers(0, 2, n)                                             # the only informative feature (binary)
    noise = [g.integers(0, k, n) for k in (2, 10, 100, n)]                   # uninformative, cardinality 2..n
    X = np.column_stack([x_sig] + noise).astype(float)
    y = np.where(g.uniform(size=n) < 0.15, 1 - x_sig, x_sig)
    tr, te = slice(0, n // 2), slice(n // 2, n)
    rf = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=1).fit(X[tr], y[tr])
    pi = permutation_importance(rf, X[te], y[te], n_repeats=10, random_state=0).importances_mean
    names = ['signal (2 values)', 'noise, 2 values', 'noise, 10 values', 'noise, 100 values', f'noise, {n} values']
    for nm, a, b in zip(names, rf.feature_importances_, pi):
        print(f'{nm:20s}: impurity importance {a:.3f}; held-out permutation importance {b:+.4f}')

with threadpool_limits(1):
    en_importance()
```

With one informative binary feature and four pure-noise features of cardinality 2, 10, 100 and 2,000, a 200-tree random forest assigns impurity importances of 0.457 to the signal and 0.019, 0.083, 0.196 and 0.245 to the noise features: the noise features with many values together receive more importance than the signal. Held-out permutation importance gives $+0.3472$ to the signal and between $-0.0013$ and $+0.0028$ to every noise feature.

### What makes trees strong on tabular data

Grinsztajn, Oyallon and Varoquaux (2022; summarised in this chapter's Q9) attribute the advantage of tree ensembles on medium-sized tabular benchmarks to three properties, each checked by a controlled transformation of the data: tabular targets are often irregular functions of the features, which smooth neural networks fit poorly; tabular data contain uninformative features, which hurt neural networks more; and tabular features carry meaning in their individual coordinates, which trees exploit because their splits are axis-aligned, while standard neural networks trained by gradient descent are **rotationally invariant** learners. The last property has a theorem behind it. Ng (2004) showed that any rotationally invariant learning algorithm, one whose output is unchanged when the training inputs are multiplied by an orthogonal matrix and test inputs likewise, needs a number of samples that grows at least linearly in the dimension to learn some sparse targets, while $\ell_1$-regularised methods, and trees, need only logarithmically many. Logistic regression with an $\ell_2$ penalty and fully connected networks with rotation-invariant initialisation are rotationally invariant in this sense; trees are not, because a split on one coordinate becomes a split on a dense linear combination after rotation. Where the coordinates carry meaning, this is an advantage of trees; where they do not (pixels, embeddings), it is irrelevant or a disadvantage. On the theory side, random forests are consistent under conditions on the tree construction (Scornet, Biau and Vert 2015, for Breiman's original algorithm under an additive regression model), but a complete theory of their adaptivity remains open.

```python
# Trees exploit axis-aligned structure; a random rotation of the features destroys it.
def en_rotation(seed=904, n=3000, d=30):
    g = np.random.default_rng(seed)
    X = g.standard_normal((2 * n, d)); y = ((X[:, 0] > 0.3) ^ (X[:, 1] > -0.2)).astype(int)
    R, _ = np.linalg.qr(g.standard_normal((d, d)))
    for name, Z in (('original axes', X), ('randomly rotated', X @ R)):
        m = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(Z[:n], y[:n])
        print(f'gradient boosting, {name:16s}: test accuracy {m.score(Z[n:], y[n:]):.4f}')
with threadpool_limits(1):
    en_rotation()
```

On a target that depends on the signs of two of 30 coordinates, gradient boosting reaches test accuracy 0.9973 on the original features and 0.6567 after a random rotation of the features, although the rotated problem contains exactly the same information.

**Exercise 9.T1.** A forest of 500 trees has the same validation error as one of 2,000 trees. A colleague suggests lowering `max_features` to decorrelate the trees further. What does the variance formula predict? **Solution.** With $B=500$ the $(1-\rho)\sigma^2/B$ term is already negligible, so the error is at the floor $\rho\sigma^2$ plus bias. Lowering `max_features` lowers $\rho$ but raises $\sigma^2$ and the bias of each tree; whether $\rho\sigma^2$ plus bias falls is an empirical question with an interior optimum, to be answered by cross-validating `max_features`, not by adding trees.

**Exercise 9.T2.** Boosting with stumps achieves weighted errors $\epsilon_t=0.4$ every round. How many rounds guarantee zero training error on 10,000 points? **Solution.** The bound gives training error at most $(2\sqrt{0.24})^T=0.9798^T$, and the error is a multiple of $10^{-4}$, so it is zero once the bound is below $10^{-4}$: $T>\ln10^4/(-\ln0.9798)\approx452$ rounds, assuming the weak learner keeps an edge of 0.1 on every reweighting, which on noisy data it will not.

**Exercise 9.T3.** A fraud model's most important feature by impurity importance is `merchant_id`, with 40,000 values. What would you check before reporting it? **Solution.** Impurity importance is biased toward high-cardinality features, so compute held-out permutation importance (or drop the feature and refit) and compare with a random-noise column of equal cardinality. If `merchant_id` still matters on held-out data, check that the gain is not leakage through merchants that appear in both training and validation splits, and consider grouped splitting by merchant.

## Implementation laboratory

```python
import numpy as np
rng = np.random.default_rng(0)

def gini(y):
    if len(y) == 0: return 0.0
    p = np.bincount(y) / len(y)
    return 1.0 - (p ** 2).sum()

def best_split(X, y):
    """Return weighted Gini gain, feature, and <= threshold for finite data."""
    n, d = X.shape
    if len(y) != n:
        raise ValueError("one label is required per row")
    best = (0.0, None, None)
    if n < 2:
        return best
    if not np.all(np.isfinite(X)):
        raise ValueError("this split search requires finite feature values")
    K = y.max() + 1
    parent = gini(y)
    for j in range(d):
        order = np.argsort(X[:, j])
        xs, ys = X[order, j], y[order]
        left = np.zeros(K)
        right = np.bincount(ys, minlength=K).astype(float)
        for i in range(n - 1):
            left[ys[i]] += 1
            right[ys[i]] -= 1
            if xs[i] == xs[i + 1]:
                continue
            nl, nr = i + 1, n - i - 1
            weighted_left = nl / n * (1 - ((left / nl)**2).sum())
            weighted_right = nr / n * (1 - ((right / nr)**2).sum())
            gain = parent - weighted_left - weighted_right
            if gain > best[0]:
                # With <=, the greatest observed value on the left suffices.
                best = (gain, j, xs[i])
    return best

# Six positives then four negatives along one feature: a perfect split exists.
yA = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0])
xA = np.arange(10, dtype=float)[:, None]
print(best_split(xA, yA))  # (0.48, 0, 5.0)
assert best_split(np.empty((0, 1)), np.array([], dtype=int)) == (0.0, None, None)
boundary = np.array([1.e308, np.nextafter(1.e308, np.inf)])[:, None]
gain, feature, threshold = best_split(boundary, np.array([0, 1]))
assert gain == 0.5
assert (boundary[:, feature] <= threshold).tolist() == [True, False]

# Gradient boosting for squared loss with depth-1 regression trees (stumps).
def fit_stump(x, r):
    order = np.argsort(x); xs, rs = x[order], r[order]
    offset = rs.mean()
    cs = np.cumsum(rs - offset)
    total, n = cs[-1], len(x)
    best = (np.inf, None, None, None)
    for i in range(1, n):
        if xs[i - 1] == xs[i]: continue
        lm, rm = cs[i - 1] / i, (total - cs[i - 1]) / (n - i)
        sse = -(cs[i - 1] ** 2) / i - ((total - cs[i - 1]) ** 2) / (n - i)   # SSE up to a constant
        if sse < best[0]: best = (sse, xs[i - 1], lm, rm)
    _, t, lm, rm = best
    if t is None:
        return lambda z: np.full(np.shape(z), offset + total / n)
    return lambda z: offset + np.where(z <= t, lm, rm)

assert fit_stump(np.ones(3), np.array([2., 4., 9.]))(np.ones(2)).tolist() == [5., 5.]

x = rng.uniform(0, 6, 500); y = np.sin(x) + 0.2 * rng.standard_normal(500)
xv = rng.uniform(0, 6, 500); yv = np.sin(xv) + 0.2 * rng.standard_normal(500)
F, Fv, nu = np.full(500, y.mean()), np.full(500, y.mean()), 0.1
for m in range(300):
    stump = fit_stump(x, y - F)                    # pseudo-residuals for squared loss
    F += nu * stump(x); Fv += nu * stump(xv)
    if m in (0, 9, 49, 299):
        print(m + 1, "train MSE", round(((y - F) ** 2).mean(), 4), "val MSE", round(((yv - Fv) ** 2).mean(), 4))

# XGBoost leaf value and split gain for log loss, from gradients and Hessians.
p = np.array([0.5, 0.5, 0.5, 0.5]); yb = np.array([1, 1, 0, 0]); lam = 1.0
g, h = p - yb, p * (1 - p)
G, H = g.sum(), h.sum()
GL, HL, GR, HR = g[:2].sum(), h[:2].sum(), g[2:].sum(), h[2:].sum()
gain = 0.5 * (GL**2 / (HL + lam) + GR**2 / (HR + lam) - G**2 / (H + lam))
print("leaf values:", -GL / (HL + lam), -GR / (HR + lam), " gain:", gain)

# Out-of-bag fraction tends to 1/e.
N = 10_000
print("OOB fraction:", 1 - len(np.unique(rng.integers(0, N, N))) / N, "vs", np.exp(-1))
```

### Fit a weighted classification stump

The split with the largest Gini improvement need not minimize the weighted classification error. To fit one AdaBoost learner, try each admissible feature boundary and both **polarities**, or assignments of labels to the two sides. With positive on the left and negative on the right, the error is the sum of negative weight on the left and positive weight on the right. Reverse the labels to get the other candidate. Also consider constant predictions, which matter on a constant feature or when one label has most of the weight.

Suppose two positive examples share feature value 0 and a negative example has feature value 1. Predicting positive on the left gives zero weighted error. Flipping the polarity gives error 1 when the weights sum to one. The equal features must move together. The implementation sweeps the sorted rows and uses the running weight of each label, so no candidate needs a new prediction pass over the whole sample.

```python
def train_weighted_stump(X, y, weights):
    X, y = np.asarray(X), np.asarray(y)
    weights = np.asarray(weights, dtype=float)
    if X.ndim != 2 or not len(X) or not np.isfinite(X).all():
        raise ValueError("use a nonempty finite feature matrix")
    if y.shape != (len(X),) or not np.isin(y, [-1, 1]).all():
        raise ValueError("use one -1 or +1 label per row")
    if weights.shape != y.shape or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("use one finite nonnegative weight per row")
    if not weights.sum() > 0:
        raise ValueError("use a positive total weight")

    positive = weights[y == 1].sum()
    negative = weights[y == -1].sum()
    constant = 1 if positive >= negative else -1
    best_error = min(positive, negative)
    rule = None

    for feature in range(X.shape[1]):
        order = np.argsort(X[:, feature], kind="stable")
        values = X[order, feature]
        is_positive = y[order] == 1
        left_pos = np.cumsum(np.where(is_positive, weights[order], 0))
        left_neg = np.cumsum(np.where(is_positive, 0, weights[order]))
        for i in np.flatnonzero(values[1:] != values[:-1]):
            error_left_positive = left_neg[i] + positive - left_pos[i]
            error_left_negative = left_pos[i] + negative - left_neg[i]
            if error_left_positive <= error_left_negative:
                error, left_label = error_left_positive, 1
            else:
                error, left_label = error_left_negative, -1
            if error < best_error:
                best_error = error
                rule = feature, values[i], left_label

    if rule is None:
        return lambda rows: np.full(len(rows), constant)
    feature, threshold, left_label = rule
    return lambda rows: np.where(np.asarray(rows)[:, feature] <= threshold, left_label, -left_label)

stump_x = np.array([[0.], [0.], [1.]])
stump_y = np.array([1, 1, -1])
stump_w = np.array([0.1, 0.2, 0.7])
assert np.array_equal(train_weighted_stump(stump_x, stump_y, stump_w)(stump_x), stump_y)
assert np.all(train_weighted_stump(np.ones_like(stump_x), stump_y, stump_w)(stump_x) == -1)
```

## Practice with the first and last rounds of AdaBoost

In binary AdaBoost, train a weak classifier using the current example weights. Let $q$ be the sum of the weights it misclassifies, with all weights normalized to sum to one. A positive vote $\alpha$ multiplies the weight of each correctly classified example by $\exp(-\alpha)$, and each incorrect example by $\exp(\alpha)$. Before renormalizing, the new total is $(1-q)\exp(-\alpha)+q\exp(\alpha)$. The derivative with respect to the vote is $-(1-q)\exp(-\alpha)+q\exp(\alpha)$. Setting it to zero gives $\exp(2\alpha)=(1-q)/q$. Hence $\alpha=\tfrac12\log((1-q)/q)$. For $0< q<1$, the second derivative of the total is positive, so this stationary point is the unique minimum.

When $q=1/2$, the vote is zero and this weak learner does not advance the ensemble. The implementation stops if $q\ge1/2$. It could instead search for a different learner. If $q=0$, the formal vote tends to infinity. In this implementation the perfect-on-training classifier becomes the returned classifier, corresponding to that vote dominating every prior finite vote. If no learner is accepted, the zero model score resolves to the positive class by convention. A perfect fit on the training set says nothing by itself about unseen inputs. [Freund and Schapire, A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting](https://cseweb.ucsd.edu/~yfreund/papers/adaboost.pdf).

```python
import numpy as np

def adaboost_binary(X, y, train_weak, rounds):
    weights = np.full(len(y), 1.0 / len(y))
    learners = []
    for _ in range(rounds):
        weak = train_weak(X, y, weights)
        prediction = weak(X)
        wrong = prediction != y
        error = float(weights[wrong].sum())
        if not wrong.any():
            return weak
        if error >= 0.5:
            break
        vote = 0.5 * (np.log1p(-error) - np.log(error))
        learners.append((weak, vote))
        weights *= np.exp(-vote * y * prediction)
        weights /= weights.sum()

    def predict(examples):
        score = np.zeros(len(examples))
        for weak, vote in learners:
            score += vote * weak(examples)
        return np.where(score >= 0, 1, -1)

    return predict

toy_x = np.array([[0], [1], [2], [3]])
toy_y = np.array([-1, -1, 1, 1])

def perfect_weak(examples, labels, weights):
    return lambda rows: np.where(rows[:, 0] >= 2, 1, -1)

def chance_weak(examples, labels, weights):
    return lambda rows: np.full(len(rows), -1)

assert np.array_equal(adaboost_binary(toy_x, toy_y, perfect_weak, 3)(toy_x), toy_y)
assert np.array_equal(adaboost_binary(toy_x, toy_y, chance_weak, 3)(toy_x), [1, 1, 1, 1])

weight_trace = []
def partly_correct(examples, labels, weights):
    weight_trace.append(weights.copy())
    return lambda rows: np.where(rows[:, 0] >= 1, 1, -1)

assert np.array_equal(adaboost_binary(toy_x, toy_y, partly_correct, 2)(toy_x), [-1, 1, 1, 1])
assert np.isclose(weight_trace[1][1], 0.5)
assert np.array_equal(adaboost_binary(toy_x, toy_y, train_weighted_stump, 3)(toy_x), toy_y)
assert np.array_equal(adaboost_binary(toy_x, -toy_y, train_weighted_stump, 3)(toy_x), -toy_y)
```

### Check Gini gain by hand before scanning thresholds

A node contains six positive and four negative cases. Its Gini impurity is $1-0.6^2-0.4^2=0.48$. A trial split puts four positives on the left. The other six cases, two positives and four negatives, go right. The left child is pure. The right child's impurity is $1-(2/6)^2-(4/6)^2=4/9$. Weighting by child sizes leaves impurity $(4/10)0+(6/10)(4/9)=4/15\approx0.2667$. The gain is about 0.2133. The parent still has the same class counts after splitting. The reduction measures how much knowing the branch helps predict which class a row belongs to.

Weights by child size matter. An unweighted average would give the pure four-row child the same influence as the less pure six-row child. The fixture puts all rows at only two distinct feature values, so the advertised split is the only threshold partition that can separate rows.

```python
gini_features = np.array([[0.0]] * 4 + [[1.0]] * 6)
gini_classes = np.array([1] * 6 + [0] * 4)
gini_gain, gini_column, gini_threshold = best_split(gini_features, gini_classes)
assert gini_column == 0 and gini_threshold == 0.0
assert np.isclose(gini_gain, 0.48 - 4 / 15)
assert best_split(np.zeros((10, 1)), gini_classes) == (0.0, None, None)
```

## Interview questions with model answers

**"How does a decision tree choose a split?"** For each feature and candidate threshold, compute the impurity decrease, parent impurity minus the size-weighted impurities of the children (Gini or entropy for classification, sum of squares for regression), and take the best. Sorting each feature lets all thresholds be evaluated in one sweep with incremental counts.

**"Why is a random forest better than one deep tree?"** A deep tree has low bias and high variance. Averaging many trees trained on bootstrap samples with random feature subsets reduces variance by roughly $\rho\sigma^2+(1-\rho)\sigma^2/B$; feature subsampling lowers the correlation $\rho$ that otherwise limits the benefit.

**"Bagging versus boosting?"** Bagging averages independently trained high-variance models to reduce variance and is hard to overfit by adding models. Boosting adds weak learners sequentially to reduce bias, each fitted to the negative gradient of the loss at the current predictions, and must be regularized by shrinkage, depth limits, subsampling, and early stopping.

**"Derive the XGBoost leaf weight."** With a second-order expansion and an $\ell_2$ penalty on leaf values, each leaf's objective is $G_jw+\frac12(H_j+\lambda)w^2$, minimized at $w^\ast=-G_j/(H_j+\lambda)$, a damped Newton step; substituting gives the structure score and the split gain.

**"Why can't a tree-based model extrapolate a trend?"** It predicts piecewise constants learned from the training range; beyond it, the prediction stays at the edge leaf's value.

**"Is impurity-based feature importance reliable?"** No: it is computed on training data and biased toward continuous and high-cardinality features. Prefer permutation importance on held-out data or SHAP, and remember that correlated features share importance and that importance is not causal.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Tree ensembles dominate tabular problems in industry, so applied-scientist and quantitative-research interviews probe them in detail: the mathematics of boosting, the statistics of bagging, and the pitfalls of importance measures.

**Q1 (math). "Why does a random forest reduce variance, and why does it sample features at each split?"** Let each tree's prediction at a point have variance $\sigma^2$ and pairwise correlation $\rho$ between trees. The average of $B$ trees has variance

```math
\mathrm{Var}\left(\frac1B\sum_bT_b\right)=\rho\sigma^2+\frac{1-\rho}{B}\sigma^2 .
```

As $B\to\infty$ the second term vanishes but the first remains, so averaging alone cannot remove variance shared between trees. Bootstrap resampling makes trees differ somewhat, but with a few dominant features all trees choose the same top splits and $\rho$ stays high. Restricting each split to a random subset of $m$ features (typically $\sqrt d$ for classification, $d/3$ for regression) decorrelates the trees, lowering $\rho$ at the price of a slightly higher individual-tree bias and variance. This formula also answers the follow-up "can adding trees overfit?": no, the variance decreases monotonically in $B$ and the test error converges; overfitting in a random forest comes from tree depth and leaf size, not from the number of trees.

**Q2 (stats). "What fraction of the training set does each bootstrap sample miss, and what is the out-of-bag error?"** Each of $n$ draws misses a given point with probability $1-1/n$, so the point is absent from the bootstrap sample with probability $(1-1/n)^n\to e^{-1}\approx0.368$. Each tree is therefore trained on about 63.2% of the distinct points. The out-of-bag prediction for a point averages only the trees that did not see it, about 37% of the forest, and the OOB error is an almost free estimate of generalization error, close to leave-one-out cross-validation in spirit. It is slightly pessimistic because each OOB prediction uses only about a third of the trees. It is invalid in the same situations as random cross-validation: grouped or temporal data, where near-duplicate rows of the same group are in-bag for the trees that predict them.

**Q3 (math). "Explain gradient boosting as gradient descent in function space. What are the pseudo-residuals for squared loss and for log loss?"** Boosting builds $F_M(x)=\sum_mf_m(x)$ by adding, at each stage, a weak learner that approximates the negative gradient of the loss with respect to the current predictions: $r_{im}=-\partial\ell(y_i,F)/\partial F$ evaluated at $F_{m-1}(x_i)$. A regression tree is fitted to $(x_i,r_{im})$, its leaf values are then optimized for the actual loss (a line search per leaf), and the result is added with a learning rate $\nu$. For squared loss $\tfrac12(y-F)^2$, the pseudo-residual is $y_i-F_{m-1}(x_i)$, the ordinary residual, so boosting fits the residuals repeatedly. For the logistic loss with $F$ a logit, it is $y_i-p_i$ with $p_i=\sigma(F_{m-1}(x_i))$. For absolute loss it is $\mathrm{sign}(y_i-F)$, which makes the method robust to outliers. The view generalizes boosting to any differentiable loss, including ranking and survival losses.

**Q4 (math). "Derive the split gain used by XGBoost."** XGBoost approximates the loss around the current predictions by a second-order expansion: for a new tree $f$, $\sum_i[g_if(x_i)+\tfrac12h_if(x_i)^2]+\gamma T+\tfrac12\lambda\sum_jw_j^2$, where $g_i$ and $h_i$ are the first and second derivatives of the loss at the current prediction, $T$ is the number of leaves, and $w_j$ the leaf values. For a fixed tree structure the objective separates by leaf: with $G_j=\sum_{i\in j}g_i$ and $H_j=\sum_{i\in j}h_i$, leaf $j$ contributes $G_jw_j+\tfrac12(H_j+\lambda)w_j^2$, minimized at $w_j^\ast=-G_j/(H_j+\lambda)$ with value $-\tfrac12G_j^2/(H_j+\lambda)$. Splitting a leaf into left and right parts therefore changes the objective by

```math
\mathrm{Gain}=\frac12\left[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right]-\gamma ,
```

and a split is made only if the gain is positive. The parameter $\gamma$ is a minimum gain per added leaf (pruning), $\lambda$ shrinks leaf values, and for log loss $h_i=p_i(1-p_i)$, so the `min_child_weight` constraint on $H$ prevents leaves dominated by confidently classified points.

**Q5 (depth). "How do learning rate and number of trees interact in boosting?"** Smaller learning rates $\nu$ need proportionally more trees and usually reach a lower test error, because each step makes a small move along the functional gradient and the ensemble averages over many slightly different trees, a regularization effect known as shrinkage. Friedman found that $\nu\le0.1$ almost always improves on $\nu=1$. Unlike a random forest, boosting can overfit as trees are added, since each tree fits remaining residuals, which eventually are noise; the number of trees must be chosen by early stopping on a validation set. Subsampling rows (stochastic gradient boosting) and columns further regularizes and speeds training. A practical recipe is to fix a small learning rate such as $0.05$, set a large maximum number of trees, and stop when the validation loss has not improved for some number of rounds; then tune depth, leaf constraints, and subsampling.

**Q6 (depth). "How do gradient-boosting libraries handle categorical features and missing values?"** One-hot encoding a high-cardinality categorical feature creates many sparse binary columns, and each split isolates one category, which is inefficient. Ordering categories by their mean gradient statistic and then splitting as if ordinal finds the optimal binary partition for a single split (this is exact for squared loss and binary classification); LightGBM does this. Target encoding replaces a category by the mean target in that category, which leaks the label: the model sees each row's own target in its feature. Remedies are out-of-fold encoding, smoothing towards the global mean, or CatBoost's ordered target statistics, which compute each row's encoding from preceding rows in a random permutation only. For missing values, XGBoost and LightGBM learn a default direction at each split: they evaluate the gain with missing rows sent left and sent right and keep the better, so missingness itself can be informative.

**Q7 (stats). "Your most important feature by impurity-based importance is a customer ID. What is happening, and what do you use instead?"** Impurity (mean decrease in impurity) importance favours features with many possible split points, such as continuous variables and high-cardinality identifiers, because with many candidate thresholds some split will reduce training impurity by chance; and it is computed on training data, so it rewards memorization. In the laboratory, a random identifier and a pure-noise feature each receive about 4% of a random forest's impurity importance, while their permutation importance on test data is essentially zero. Permutation importance on held-out data measures the drop in validation performance when a feature's values are shuffled, which does not reward noise features. Permutation importance has its own failure: with two highly correlated features, permuting one leaves the information in the other, so both look unimportant; and shuffling creates unrealistic combinations of feature values. Group permutation (shuffling correlated features together), drop-column importance (refitting without the feature), or SHAP values (TreeSHAP computes exact Shapley values for trees in polynomial time; Chapter 59) are used depending on whether the question is about the model or about the data.

**Q8 (stats). "Why can AdaBoost be badly hurt by label noise?"** AdaBoost minimizes the exponential loss $e^{-yF(x)}$ stagewise. Its example weights are proportional to $e^{-y_iF(x_i)}$, so a mislabeled point that the ensemble classifies "correctly" according to the true pattern has a large negative margin and an exponentially growing weight. Later learners concentrate on fitting such points, distorting the decision boundary. Logistic loss grows only linearly for large negative margins, so gradient boosting with log loss (sometimes called LogitBoost) is much more robust, and robust losses such as the truncated or Savage losses go further by bounding the influence of any point. The broader lesson is that the convex surrogate's tail behaviour determines robustness to outliers, which is why exponential and squared hinge losses are rarely used with noisy labels.

**Q9 (breadth). "Why do tree ensembles still beat neural networks on many tabular datasets?"** A benchmark study by Grinsztajn, Oyallon, and Varoquaux (2022) on medium-sized tabular datasets (about ten thousand rows) found tree-based models ahead and identified three reasons by controlled transformations of the data. Neural networks are biased towards smooth functions, while tabular targets are often irregular, with sharp thresholds; trees represent step functions naturally. Neural networks are hurt more by uninformative features. And tabular features have individual meanings, so a model that is not invariant to rotations of the feature space (as trees are not) is the better inductive bias, whereas an MLP is rotation-invariant and must learn the axis alignment. In addition, trees need no feature scaling, handle missing values and categorical variables directly, and train in minutes. Neural approaches become competitive with large datasets, with good embeddings for categorical features, with very heterogeneous inputs (text, images plus tables), or when combined with trees in ensembles.

**Q10 (breadth). "What are histogram binning and leaf-wise growth, and why do they make LightGBM fast?"** Exact split finding sorts every feature at every node, costing $O(n\log n)$ per feature. Histogram methods bucket each feature into at most $k$ bins (default 255) once, then at each node accumulate gradient and Hessian sums per bin in $O(n)$ and evaluate only $k$ thresholds; in addition, a child's histogram can be computed as the parent's minus its sibling's, so only the smaller child needs a pass over data. Leaf-wise (best-first) growth splits the leaf with the largest gain anywhere in the tree, rather than splitting all leaves at the current depth. For the same number of leaves it reduces the loss more, but it grows deep, unbalanced trees that can overfit small datasets, so it is constrained by `num_leaves`, `max_depth`, and minimum leaf sizes. Gradient-based one-side sampling, which keeps examples with large gradients and subsamples the rest with reweighting, and exclusive feature bundling of sparse features further reduce the work.

**Q11 (depth). "A business partner requires that predicted risk never decreases as income decreases. How do you enforce this in a boosted model?"** With monotone constraints, supported by XGBoost, LightGBM, and CatBoost. During split finding, a split on the constrained feature is accepted only if the left and right leaf values respect the required order, and bounds are propagated to descendants so that the constraint holds for the whole tree, and therefore for the sum of trees. The cost is a small loss of fit when the true relation is not monotone over the full range. This is preferable to post-hoc fixes such as sorting predictions, and it is a common requirement in credit scoring and pricing, where regulators or users expect monotone behaviour. The interview follow-up is that monotonicity in one feature does not imply monotonicity of partial dependence when features are correlated, so the constraint should be explained as "holding all other inputs fixed."

```python
# Checks for the interview answers of this section.
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
rng = np.random.default_rng(0)

# Q1: variance of an average of correlated predictors.
sigma2, rho, B = 1.0, 0.3, 50
C = sigma2 * (rho * np.ones((B, B)) + (1 - rho) * np.eye(B)); T = rng.multivariate_normal(np.zeros(B), C, size=200_000)
print("Q1 variance of the average:", round(T.mean(1).var(), 4), " formula:", rho * sigma2 + (1 - rho) * sigma2 / B)

# Q2: out-of-bag fraction.
n = 1000; oob = np.mean([np.setdiff1d(np.arange(n), rng.integers(0, n, n)).size / n for _ in range(500)])
print("Q2 OOB fraction:", round(oob, 4), " e^-1 =", round(np.exp(-1), 4))

# Q3: gradient boosting with squared loss = repeatedly fitting residuals; matches sklearn.
X = rng.uniform(-3, 3, (500, 2)); y = np.sin(X[:, 0]) + 0.3 * X[:, 1] ** 2 + 0.2 * rng.standard_normal(500)
F = np.full(500, y.mean()); nu = 0.1
for m in range(100):
    tree = DecisionTreeRegressor(max_depth=3, random_state=m).fit(X, y - F); F += nu * tree.predict(X)
sk = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=0).fit(X, y)
print("Q3 training MSE, manual vs sklearn:", round(np.mean((y - F) ** 2), 4), round(np.mean((y - sk.predict(X)) ** 2), 4))

# Q4: XGBoost leaf weight and gain for squared loss (g = F - y, h = 1) agree with brute force.
yy = rng.standard_normal(40); Fc = np.zeros(40); g = Fc - yy; h = np.ones(40); lam = 1.0; left = np.arange(40) < 15
def leaf_obj(idx):
    w = -g[idx].sum() / (h[idx].sum() + lam); return g[idx].sum() * w + 0.5 * (h[idx].sum() + lam) * w ** 2
gain_formula = 0.5 * (g[left].sum() ** 2 / (h[left].sum() + lam) + g[~left].sum() ** 2 / (h[~left].sum() + lam) - g.sum() ** 2 / (h.sum() + lam))
print("Q4 gain formula vs objective difference:", round(gain_formula, 6), round(leaf_obj(np.arange(40)) - leaf_obj(np.where(left)[0]) - leaf_obj(np.where(~left)[0]), 6))

# Q5: smaller learning rate with more trees reaches a lower test error (with early stopping).
Xtr, Xte, ytr, yte = train_test_split(X, y, random_state=0)
for lr in (1.0, 0.3, 0.05):
    gb = GradientBoostingRegressor(n_estimators=3000, learning_rate=lr, max_depth=3, random_state=0).fit(Xtr, ytr)
    errs = [np.mean((yte - p) ** 2) for p in gb.staged_predict(Xte)]
    print(f"Q5 lr={lr}: best test MSE {min(errs):.4f} at {int(np.argmin(errs)) + 1} trees")

# Q7: impurity importance rewards a high-cardinality noise feature; permutation importance does not.
n7 = 2000; xs = rng.standard_normal((n7, 3)); ident = rng.permutation(n7).astype(float)
y7 = xs[:, 0] + 0.5 * xs[:, 1] + 0.5 * rng.standard_normal(n7); X7 = np.column_stack([xs, ident])
Xa, Xb, ya, yb = train_test_split(X7, y7, random_state=0)
rf = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=-1).fit(Xa, ya)
print("Q7 impurity importance (x0, x1, x2 noise, ID):", np.round(rf.feature_importances_, 3))
print("Q7 permutation importance on test:", np.round(permutation_importance(rf, Xb, yb, n_repeats=5, random_state=0).importances_mean, 3))

# Q8: exponential-loss weight of a mislabeled point grows exponentially with the margin; logistic gradient is bounded.
margins = np.array([-1.0, -3.0, -6.0])
print("Q8 exponential weights:", np.round(np.exp(-margins), 1), " logistic gradient magnitudes:", np.round(1 / (1 + np.exp(margins)), 3))
```

## Exercises

**Exercise 9.1.** A node has 50 samples of class A and 50 of class B. Split 1 gives children (40 A, 10 B) and (10 A, 40 B); split 2 gives (50 A, 30 B) and (0 A, 20 B). Compare the Gini gains.

*Solution.* Parent $G=0.5$. Split 1: each child has $G=1-0.8^2-0.2^2=0.32$, weighted $0.32$, gain $0.18$. Split 2: left $G=1-(5/8)^2-(3/8)^2=0.46875$, right $0$, weighted $0.8\cdot0.46875=0.375$, gain $0.125$. Split 1 is better.

**Exercise 9.2.** Show that the misclassification error gives zero gain for a split where both children have the same majority class as the parent, even if their purity improves.

*Solution.* With a common majority class, the number of misclassified samples (the minority count) in the parent equals the sum over the children, so the weighted error is unchanged. Gini registers the improvement because it is strictly concave in the class proportions.

**Exercise 9.3.** Derive the AdaBoost weight $\alpha_t$ by minimizing the exponential loss over $\alpha$.

*Solution.* In the text: minimize $e^{-\alpha}(1-\epsilon)+e^{\alpha}\epsilon$; the derivative vanishes at $e^{2\alpha}=(1-\epsilon)/\epsilon$.

**Exercise 9.4.** For gradient boosting with log loss, what are the pseudo-residuals and the XGBoost Hessians, and what happens to the Hessian for a point predicted with probability 0.999?

*Solution.* Pseudo-residuals $y_i-p_i$; Hessians $p_i(1-p_i)$, which is about $0.001$ at $p=0.999$. Confident points contribute little curvature, so leaves dominated by them get large Newton steps unless $\lambda$ or `min_child_weight` limits them.

**Exercise 9.5.** A random forest with 500 trees has each tree's variance 1 and pairwise correlation 0.3. What is the variance of the forest's prediction, and how much would 5,000 trees help?

*Solution.* $0.3+0.7/500=0.3014$; with 5,000 trees, $0.30014$. The correlation term dominates; reducing $\rho$ (smaller `max_features`) matters more than adding trees.

**Exercise 9.6.** Why might a gradient-boosted model's validation loss rise after many rounds while a random forest's does not?

*Solution.* Each boosting round fits the current residuals, which eventually consist of noise, so later trees reduce training loss by fitting noise and increase variance. Adding trees to a random forest only averages more independent fits of the same target and can only reduce the variance term.

**Exercise 9.7.** Show that, for a fixed context $(x^\ast,D)$, the expected log-loss $`\mathbb{E}_{y^\ast}[-\log q(y^\ast)]`$ under the joint generative process is minimized by the posterior predictive, and state what a PFN learns if its prior assigns zero probability to the true data-generating process.

*Solution.* $`\mathbb{E}_{p}[-\log q]=H(p)+D_{\mathrm{KL}}(p\Vert q)`$ with $p=p(y^\ast\mid x^\ast,D)$, minimized exactly at $q=p$. If the prior excludes the true process, the network still approximates the posterior predictive under the prior, which is the best Bayesian answer for a wrong model class: it may be well calibrated on synthetic data and miscalibrated on the real data, so a PFN must be validated on held-out real tables like any other model.

## Fundamentals and follow-up

### Tree splits and leaf purity

**Fundamentals.** A node has four observations, two positive and two negative. Gini impurity is $1-\sum_j p_j^2$, where $p_j$ is the fraction in class $j$. Compute the node's impurity.

**Follow-up.** A split sends one positive example left and all three remaining examples right. Find its Gini gain and compare it with a split that separates the two classes.

### Worked solutions

**Fundamentals.** Both class fractions are $1/2$. Substitution gives $1-1/4-1/4=1/2$.

**Follow-up.** The left impurity is zero. The right impurity is $1-(1/3)^2-(2/3)^2=4/9$. Weighting by child size yields $0+(3/4)(4/9)=1/3$, so gain is $1/2-1/3=1/6$. A class-separating split makes both children pure and gains the full $1/2$.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS229 (2026)](source:C01). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

MIT 6.867 lectures 12 to 14 ([M12](source:M12), [M13](source:M13), [M14](source:M14)) derive boosting, its relation to margins, and generalization. *The Elements of Statistical Learning*, chapters 9, 10, 15, and 16, covers trees, boosting, random forests, and ensembles in depth. Primary sources: Breiman et al., *Classification and Regression Trees* (1984); Breiman, "Random forests" (Machine Learning, 2001); Freund and Schapire (1997) for AdaBoost; Friedman, "Greedy function approximation: a gradient boosting machine" (Annals of Statistics, 2001); Chen and Guestrin, "XGBoost" (KDD 2016); Ke et al., "LightGBM" (NeurIPS 2017); Strobl et al. (2007) on the bias of impurity importance; and Grinsztajn, Oyallon, and Varoquaux, "Why do tree-based models still outperform deep learning on tabular data?" (NeurIPS 2022). Tabular foundation models: Müller et al., "Transformers can do Bayesian inference" (ICLR 2022); Hollmann et al., "TabPFN: a Transformer that solves small tabular classification problems in a second" (ICLR 2023); Hollmann et al., "Accurate predictions on small data with a tabular foundation model" (Nature 2025).
