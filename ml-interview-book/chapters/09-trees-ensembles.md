# Decision trees and ensembles

Suppose you want to predict whether someone will renew a membership. You might first ask whether they used the service in the last month. Among those who did, you might next ask how many times they used it. Among those who did not, a different question might help. A decision tree builds this sequence of tests from examples. Each test is chosen using only the examples that reach that point.

A small change to the training set can change the first test and, with it, much of the tree below. Averaging a collection of trees is one way to reduce this sensitivity. Building trees in sequence to improve the current prediction is another. We start by asking what makes one split better than another.

The chapter follows that order. The first part builds one tree by hand and explains its strengths and weaknesses. The second part averages many trees (bagging and random forests). The third part adds trees one after another (AdaBoost, gradient boosting, XGBoost, LightGBM and CatBoost). The remaining parts compare the methods, prove the main claims, and give code, interview answers and graded practice. You need only fractions, averages, logarithms and the derivative of a square to follow the first two parts.

![Weight each child impurity by its sample share before computing the split gain.](../diagrams/foundation-tree-split.svg)

## Decision trees

### A tree is a sequence of questions

Take this small tree for the membership problem. The first question is "visits in the last month at most 3?". If the answer is yes, the tree asks "member for at most 12 months?". If the answer to the first question is no, it stops and predicts "renews".

| Path of answers | Prediction |
|---|---|
| visits at most 3, member at most 12 months | does not renew |
| visits at most 3, member more than 12 months | renews |
| visits more than 3 | renews |

Each question sits in an **internal node**. The first one is the **root**. Each final prediction sits in a **leaf**. To predict for a new person, start at the root, answer each question, and follow the matching branch until you reach a leaf. The number of questions on the longest path is the **depth**, here 2. A tree of depth $D$ with two branches per question has at most $2^D$ leaves, because each extra level can at most double their number. A tree with a single question is called a **stump**.

A question about a number has the form $x_j\le t$: is feature $j$ at most the **threshold** $t$? Such a question cuts the input space with a line perpendicular to one axis. Several of them cut the space into rectangles whose sides are parallel to the axes. Every point in one rectangle gets the same prediction. So we can write any tree with $M$ leaves as

```math
f(x)=\sum_{m=1}^{M}c_m\,\mathbf 1[x\in R_m].
```

Here $R_m$ is the rectangle of leaf $m$, $c_m$ is the constant predicted there, and $\mathbf 1[\cdot]$ is 1 when the statement in brackets is true and 0 otherwise. Each input lies in exactly one rectangle, so exactly one term of the sum is not zero. The constant is usually the average target in the leaf (regression) or the class fractions in the leaf (classification).

This form shows two things. First, a tree is a **piecewise constant** function: flat inside each rectangle, with jumps at the borders. Second, a tree can represent **interactions**, which means that the effect of one feature depends on another. In the table above, the length of membership matters only for people with at most 3 visits.

### Why the tree is grown greedily

How do we find good questions? Ideally we would compare all trees and keep the best one. There are far too many. Finding the smallest tree that classifies the training data correctly is an NP-hard problem (Hyafil and Rivest, 1976), so no fast method is known that always solves it.

The standard answer is to grow the tree **greedily**: make the best single choice now, without checking whether it is best for later choices. The steps are as follows. Put all training rows in the root. Score every possible question. Keep the question with the best score and send each row to the matching child. Repeat inside each child, using only its rows. Stop when a rule says so, for example when the child is too small. This is the CART algorithm (Breiman et al., 1984), whose name stands for classification and regression trees. CART always uses two branches per question.

We now need the score. It should be good when each child contains mostly one class.

### Gini impurity: how mixed is a node?

An **impurity** measure is a number that is 0 when a node contains one class and large when classes are mixed. Let $p_k$ be the fraction of rows of class $k$ in the node. The **Gini impurity** is

```math
G=\sum_kp_k(1-p_k)=1-\sum_kp_k^2.
```

The two forms are equal because the fractions sum to one: $\sum_kp_k(1-p_k)=\sum_kp_k-\sum_kp_k^2=1-\sum_kp_k^2$.

The formula has a simple meaning. Draw one row at random from the node, put it back, and draw again. Both rows have class $k$ with probability $p_k^2$, so $\sum_kp_k^2$ is the probability that the two labels agree. The Gini impurity is therefore the probability that they differ.

Take a node with 6 positive and 4 negative rows. The fractions are 0.6 and 0.4, so $G=1-0.36-0.16=0.48$. A node with 10 positive rows has $G=1-1=0$. With two classes, writing $p$ for the positive fraction, the formula becomes $G=2p(1-p)$, which is largest at $p=1/2$, where it equals $1/2$. With $K$ equally frequent classes, $G=1-K\cdot(1/K)^2=1-1/K$, and this is the largest value possible.

### Entropy: how uncertain is the label?

**Entropy** is another impurity measure:

```math
H=-\sum_k p_k\log_2 p_k .
```

It measures uncertainty about the label in bits. A class with $p_k=0$ contributes 0, because $p\log_2p$ goes to 0 as $p$ goes to 0. A pure node has $H=0$, since $\log_21=0$. For $K$ equally frequent classes, each term $-\log_2(1/K)$ equals $\log_2K$, so the average is also $\log_2K$; for two classes this is 1 bit.

For the node with fractions 0.6 and 0.4, $\log_20.6=-0.737$ and $\log_20.4=-1.322$. So $H=0.6\cdot0.737+0.4\cdot1.322=0.971$ bits. That is close to 1 bit: knowing that 60 percent are positive helps only a little. With fractions 0.9 and 0.1 the entropy falls to 0.469 bits.

Gini and entropy usually choose the same or very similar splits. Gini needs no logarithm, so it is slightly cheaper. In most projects this choice matters much less than the depth or the leaf size.

### The gain of a split

A split sends $n_L$ of the node's $n$ rows to the left child and $n_R$ to the right child. Let $I$ be the chosen impurity. The **gain** is the impurity before the split minus the average impurity after it, where each child counts in proportion to its number of rows:

```math
\Delta=I(\text{parent})-\frac{n_L}{n}I(L)-\frac{n_R}{n}I(R).
```

Try two splits of the node with 6 positive and 4 negative rows.

| | Left child | Right child | Left Gini | Right Gini | Weighted Gini | Gain |
|---|---|---|---:|---:|---:|---:|
| Split A | 4 positive, 0 negative | 2 positive, 4 negative | 0 | 0.444 | 0.267 | 0.213 |
| Split B | 3 positive, 2 negative | 3 positive, 2 negative | 0.48 | 0.48 | 0.48 | 0 |

For split A, the right child has fractions $1/3$ and $2/3$, so its Gini is $1-1/9-4/9=4/9\approx0.444$. The weighted value is $0.4\cdot0+0.6\cdot0.444=0.267$, and the gain is $0.48-0.267=0.213$. Split B leaves both children exactly as mixed as the parent, so it teaches us nothing and has gain 0. The tree chooses split A. The impurity of the parent is the same for every candidate, so choosing the largest gain is the same as choosing the smallest weighted child impurity.

**Why weight by size?** Imagine 1,000 rows, half of each class. A split removes a single row into its own child. That child is pure and has impurity 0. An unweighted average would give about $(0+0.5)/2=0.25$ and would call this an excellent split, although 999 rows are as mixed as before. With weights the average is about $0.4995$, and the gain is almost 0, as it should be.

When the impurity is entropy, the gain is called **information gain**. It is the average number of bits we learn about the label by knowing which child a row entered. For split A the right child has entropy 0.918, so the weighted entropy is $0.6\cdot0.918=0.551$ and the information gain is $0.971-0.551=0.420$ bits.

For two classes, the Gini gain has a form that is easy to read. Let $a=n_L/n$ and $b=n_R/n$ be the two shares, and $p_L$, $p_R$ the positive fractions of the children. Then

```math
\Delta_{\mathrm{Gini}}=2\,a\,b\,(p_L-p_R)^2 .
```

To see why, use $p=ap_L+bp_R$ and $G=2(p-p^2)$. The terms without squares cancel, which leaves $\Delta=2(ap_L^2+bp_R^2-p^2)$. Expanding $p^2$ and using $a+b=1$ gives $ap_L^2+bp_R^2-p^2=ab(p_L-p_R)^2$. For split A this is $2\cdot0.4\cdot0.6\cdot(1-1/3)^2=0.213$, as before. The formula says that a good split does two things at once: it separates the positive fractions, and it does not make one child tiny. It also shows that the gain is never negative and is zero only when both children have the same fractions.

### Why not use the classification error?

The **misclassification error** of a node is $1-\max_kp_k$: the fraction of rows that the majority label gets wrong. It seems the natural score, since we care about mistakes. But it often cannot see useful progress.

Take a node with 400 positive and 400 negative rows and two possible splits.

| | Left child | Right child | Weighted error | Weighted Gini |
|---|---|---|---:|---:|
| Split 1 | 300 positive, 100 negative | 100 positive, 300 negative | 0.25 | 0.375 |
| Split 2 | 200 positive, 400 negative | 200 positive, 0 negative | 0.25 | 0.333 |

Both splits leave 200 mistakes in 800 rows, so the error cannot choose between them. Gini prefers split 2, which has already finished one child completely. This is usually the better start, because only the other child needs more work.

There is a more extreme case. If both children keep the same majority class as the parent, the number of mistakes does not change at all, and the error reports a gain of exactly 0, even when the children have become purer. The reason is geometric. As a function of the positive fraction $p$, the error is made of two straight lines. On a straight line, the average of two points lies on the line, so moving the children apart changes nothing. Gini and entropy are **strictly concave**, which means that the curve lies strictly above every chord between two of its points. The average over two different children is therefore always strictly below the parent. This is why Gini or entropy is used to grow the tree. The error is still a sensible measure for deciding later which branches to remove.

### Many-valued features and the gain ratio

Older algorithms such as ID3 and C4.5 (Quinlan, 1986 and 1993) can create one child for every value of a categorical feature. Then information gain has a serious weakness: it favours features with many values.

Give each of our 10 rows its own customer number and split on it. Every child contains one row and is pure, so the weighted entropy is 0 and the information gain is the full 0.971 bits. That beats split A, with 0.420 bits. Yet the split is useless, because a new customer has a new number.

C4.5 divides by a penalty, the **split information**. This is the entropy of the child sizes themselves and ignores the labels:

```math
\text{split information}=-\sum_{c}\frac{n_c}{n}\log_2\frac{n_c}{n},
\qquad
\text{gain ratio}=\frac{\text{information gain}}{\text{split information}} .
```

Here $n_c$ is the number of rows in child $c$. Ten children of one row have split information $\log_210=3.322$. Split A has shares 0.4 and 0.6, so its split information is 0.971.

| Split | Information gain | Split information | Gain ratio |
|---|---:|---:|---:|
| Customer number, 10 children | 0.971 | 3.322 | 0.292 |
| Split A, 2 children | 0.420 | 0.971 | 0.433 |

The gain ratio prefers split A. It has its own weakness: a very unequal split has split information near 0, and dividing by a small number can make a poor split look good. C4.5 therefore considers only splits whose information gain is at least average.

CART avoids the many-children problem by using two children always. It does not remove the bias completely, because a feature with many values still offers many thresholds to try, and the best of many tries can look good by luck. We measure this effect later in the chapter.

### Finding the best threshold quickly

How many thresholds must we try for one numeric feature? Only the positions between two different neighbouring values matter. Any threshold between 2 and 5 separates the values $0,0,2,5$ in the same way. There are two useful cuts here: after the second 0 and after the 2. No threshold can separate the two zeros from each other.

The direct method tries each of up to $N-1$ cuts and recounts all $N$ rows every time. For $d$ features this costs about $dN^2$ steps. With $N=100{,}000$ rows that is $10^{10}$ steps per feature.

A better method sorts once and then sweeps. Sort the rows by the feature. Start with every row on the right. Move one row at a time to the left, add 1 to the left count of its class, and subtract 1 from the right count. Compute the gain only when the next value is larger. Each move changes two counters, so no recount is needed. The example below has six rows; the parent has 3 rows of each class and Gini 0.5.

| Cut after value | Left counts | Right counts | Weighted Gini | Gain |
|---:|---|---|---:|---:|
| 1 | 1 positive, 0 negative | 2 positive, 3 negative | 0.400 | 0.100 |
| 2 | 2 positive, 0 negative | 1 positive, 3 negative | 0.250 | 0.250 |
| 3 | 2 positive, 1 negative | 1 positive, 2 negative | 0.444 | 0.056 |
| 4 | 3 positive, 1 negative | 0 positive, 2 negative | 0.250 | 0.250 |
| 5 | 3 positive, 2 negative | 0 positive, 1 negative | 0.400 | 0.100 |

The labels in sorted order are positive, positive, negative, positive, negative, negative. Two cuts tie with gain 0.25, so the code needs a rule for ties, for example "keep the first".

Sorting costs about $N\log_2N$ steps, or $1.7$ million for 100,000 rows, and the sweep is linear. In total the search costs $O(dN\log N)$ for sorting plus $O(dNK)$ for the sweep when all $K$ class counts are read at each cut.

The factor $K$ can also be removed. Gini needs only the sum of squared counts. When a count rises from $c$ to $c+1$, its square rises by $(c+1)^2-c^2=2c+1$. When it falls from $c$ to $c-1$, its square changes by $(c-1)^2-c^2=1-2c$. For example, from 3 to 4 the square goes from 9 to 16, a change of $7=2\cdot3+1$. So each move updates the score in constant time, for any number of classes.

One detail matters in code. Many programs place the threshold at the midpoint of the two neighbouring values. Two different floating-point numbers can be so close that no number exists between them, and then the rounded midpoint equals one of the two. With the rule $x\le t$, using the largest value on the left as $t$ always reproduces the split. A midpoint and a left value can still send a new point that falls in the gap to different sides. Choose one convention and use it in both training and prediction.

### Regression trees

When the target is a number, a leaf predicts a number. Which one? Suppose a leaf holds the targets $y_1,\ldots,y_n$ and predicts the constant $a$. Its squared error is $E(a)=\sum_i(y_i-a)^2$. The derivative is

```math
E'(a)=-2\sum_i(y_i-a)=2na-2\sum_iy_i .
```

It is zero when $a=\sum_iy_i/n$, which is the mean $\bar y$. The second derivative is $2n>0$, so this point is the minimum. The best constant for squared error is the mean.

The score of a split is the fall in squared error. Take the targets $2,4,10,12$, already sorted by the feature. One leaf predicts 7 and has error $25+9+9+25=68$. Cut after the second row. The left leaf predicts 3 with error $1+1=2$, and the right leaf predicts 11 with error 2. The error falls by $68-4=64$.

To sweep all cuts quickly we need the error of a group without adding up its rows again. Expand the square and insert the mean:

```math
\sum_i(y_i-\bar y)^2=\sum_iy_i^2-2\bar y\sum_iy_i+n\bar y^2=\sum_iy_i^2-\frac{(\sum_iy_i)^2}{n}.
```

The last step uses $\sum_iy_i=n\bar y$, so the two final terms combine to $-n\bar y^2$. Only the sum of the targets and the sum of their squares are needed. Keep running totals of both from left to right. The totals of the right group are the full totals minus those of the left group. Each cut then takes constant time.

Subtracting the children from the parent gives a formula as simple as the Gini one:

```math
\text{decrease in error}=\frac{n_Ln_R}{n}(\bar y_L-\bar y_R)^2 .
```

In the example, $\frac{2\cdot2}{4}(3-11)^2=64$. A good regression split separates the two means and keeps both groups large.

There is a numerical warning. If the targets are near one million and differ by one, the two terms in the expanded formula are huge and almost equal, and rounding destroys their difference. Subtract a common value, such as the overall mean, from all targets first. This moves every leaf mean by the same amount and leaves the errors unchanged.

If we use the absolute error $\sum_i|y_i-a|$ instead, the best constant is the **median**. Move $a$ slightly to the right: the error grows by one unit of distance for each target on its left and falls by one for each target on its right. The balance is reached when both sides have equally many targets. The median is not pulled by one extreme value, so it is useful when some targets are wildly wrong.

### Leaf probabilities and rare classes

A classification leaf can return more than a label. If it contains 80 positive rows among 100, it returns the probability 0.8. If the costs of the two mistakes differ, we can then choose a decision threshold other than 0.5.

Be careful with small leaves. A leaf with 2 positive rows out of 2 returns 1.0, which claims certainty from two examples. A simple repair is **Laplace smoothing**: add one imaginary row of each class. The leaf then gives $(2+1)/(2+2)=0.75$, while the leaf with 80 of 100 gives $81/102=0.794$ and hardly moves. A larger minimum leaf size also helps. Whether the returned numbers match the observed frequencies is called **calibration** (Chapter 11), and it must be checked on data not used to grow the tree.

Rare classes need thought too. Suppose 1 percent of payments are fraudulent. A split can be useful and still leave "not fraud" as the majority in every leaf. The tree then never predicts fraud at threshold 0.5. This is not a failure of the tree: its probabilities may rank the payments well, and the threshold should be lower.

A second option is to weight the rows. With **class weights**, each positive row counts as $w$ rows when impurities and leaf fractions are computed. This changes the meaning of the output. Take a leaf with 5 positive and 95 negative rows and $w=19$. The weighted positive count is $5\cdot19=95$, so the leaf reports 0.5, although the real fraction is 0.05. If $q$ is the weighted output, the original fraction is

```math
p=\frac{q}{q+w(1-q)} .
```

For $q=0.5$ and $w=19$ this gives $0.5/(0.5+9.5)=0.05$, as it should. Sampling fewer negative rows has the same effect, so its output needs the same correction (Chapter 72). A **balanced forest** draws an equal number of rows from each class for each tree and needs this care as well.

### Stopping and pruning

If the splits go on until every leaf is pure, a tree can reach zero training error, even on wrong labels. The only obstacle is a group of rows with identical features and different labels, which no question can separate. Zero training error is therefore no evidence of a good tree.

**Stopping early**, also called pre-pruning, sets limits during growth: a maximum depth, a minimum number of rows per leaf, a maximum number of leaves, or a minimum gain per split. It is simple and fast. Its risk is that it judges each split alone. The classic example is **XOR**, "exactly one of the two is true":

| $x_1$ | $x_2$ | Label |
|---:|---:|---:|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

Split on $x_1$ alone. Each child contains one row of each label, so the gain is 0. The same is true for $x_2$. A rule that demands positive gain stops at the root with 50 percent error. Two levels of questions give a perfect tree. The first split has no value alone, but it makes the second split valuable.

**Pruning after growth**, or post-pruning, avoids this. Grow a large tree, then cut back branches that do not justify their size. **Cost-complexity pruning** scores a tree $T$ with $|T|$ leaves by

```math
R_\alpha(T)=R(T)+\alpha|T| ,
```

where $R(T)$ is its training error and $\alpha\ge0$ is the price of one leaf. Suppose a branch has 4 leaves and makes 2 errors, and replacing it by a single leaf gives 8 errors. Keeping the branch saves 6 errors and costs 3 extra leaves. So each extra leaf saves $6/3=2$ errors, and we cut the branch as soon as $\alpha$ is above 2. In general, for a node $t$ with branch $T_t$, the critical price is

```math
g(t)=\frac{R(t)-R(T_t)}{|T_t|-1} ,
```

the errors saved per extra leaf. The method always removes the branch with the smallest critical price, called the **weakest link**, and repeats. This gives a sequence of smaller and smaller trees, each contained in the previous one. Cross-validation then chooses $\alpha$, because training error alone would always choose $\alpha=0$. Chapter 148 builds this in code.

### What trees do well and badly

**Changing the scale of a feature changes nothing.** The split search uses only the order of the values. Taking the logarithm of a positive feature, or multiplying it by 1,000, keeps the order, so exactly the same groups of training rows are possible. This is why trees need no feature scaling. Two small exceptions exist. Grouping values into bins can merge values that were different. And a midpoint computed after the logarithm is not the logarithm of the old midpoint, so a new value inside the gap can go to the other side.

**A small change in the data can change the whole tree.** Suppose two features give root gains of 0.213 and 0.212. Removing one row can reverse their order. Then the root changes, and with it the rows seen by every node below. We say that trees are **unstable**, or that they have high variance. This weakness is the reason for averaging many trees.

**Slanted borders are expensive.** The border $x_1=x_2$ is one diagonal line. A linear model describes it with two weights. A tree can only use horizontal and vertical cuts, so it builds a staircase and needs many splits for a good approximation. If you know that the difference $x_1-x_2$ matters, give it to the tree as a feature. One split then suffices.

**Trees cannot continue a trend.** Train a tree on $y=3x$ for $x$ between 0 and 10. The largest target is 30. Every leaf predicts an average of training targets, so no prediction can exceed 30. At $x=100$ the true value is 300, but the tree returns its last leaf, at most 30. An average of trees has the same limit. A boosted model adds corrections, so its sum can pass the largest target slightly, but it is still constant once $x$ is beyond the last threshold. If future values can leave the training range, for example with growing sales, give the trend to another model and let the trees learn what remains, or predict a change or ratio in place of the level.

**The output has jumps.** The question $x_j\le t$ gives 0 or 1, and its derivative is zero wherever it exists. So we cannot train the thresholds with the gradient methods used for neural networks. A **soft tree** replaces the question by a sigmoid such as $\sigma((t-x_j)/s)$, which sends a fraction of the row to each side. The number $s$ controls how smooth the switch is. Soft trees can be trained by gradient descent, but every row then visits every branch.

**Missing values can be handled inside the tree.** CART learns **surrogate splits**: extra questions on other features that imitate the main question and replace it when the value is missing. Boosting libraries learn a **default direction** instead, explained below with numbers. Not every tree implementation accepts missing values, so check the library.

### Splitting on categories

Suppose a feature is a city with $m$ possible values. A two-way split puts some cities on the left and the rest on the right. Each city can go to either side, which gives $2^m$ choices. Swapping left and right changes nothing, and one side may not be empty, so $2^{m-1}-1$ different splits remain. For 3 cities this is 3. For 30 cities it is already more than 500 million.

There is a shortcut for regression and for two classes. Sort the cities by their average target and try only cuts in this order. With averages A 0.2, B 0.8 and C 0.3, the order is A, C, B, and only two cuts are left: A against C and B, or A and C against B. The split "C against A and B" need not be tried.

Why is nothing lost? Suppose the best split predicts $c_1$ on one side and $c_2$ on the other, with $c_1< c_2$. City $k$ with $n_k$ rows and average $\bar y_k$ adds the error $n_k(\bar y_k-c)^2$ plus a part that does not depend on $c$. So each city prefers the side whose prediction is closer to its own average. That means: averages below the midpoint $(c_1+c_2)/2$ go to one side, and averages above it go to the other side. The best split is a cut in the sorted order. This proof uses squared error. It also covers Gini with two classes, because for labels 0 and 1 the squared error of a leaf is $np(1-p)$, which is half of $n$ times the Gini impurity. With more than two classes the shortcut is not guaranteed to be exact.

Features with thousands of values, such as postal codes, need care even with the shortcut. Many categories have few rows, and their averages are mostly noise. Replacing a category by its average target also lets a row's own label enter its features. Chapter 73 explains this leak, and the CatBoost section below shows one remedy. A pure identifier, such as a customer number, should usually be removed. If the same customer returns, a feature computed from that customer's past is more useful than the number itself.

## Bagging and random forests

### Bootstrap aggregation

One tree is unstable. If we could collect many training sets and train one tree on each, we could average their predictions, and much of the instability would cancel. In practice there is one training set. The **bootstrap** imitates new training sets by sampling from the one we have.

From $N$ rows, draw $N$ row numbers at random **with replacement**, which means that a row may be drawn again. From rows 1 to 5, one draw might be $2,5,2,1,4$: row 2 appears twice and row 3 not at all. Train one tree on this sample. Repeat $B$ times and combine the $B$ predictions. This is **bagging**, short for bootstrap aggregation (Breiman, 1996).

For regression, average the predictions. For classification there are two choices that can disagree. Suppose three trees give the positive class probabilities 0.9, 0.4 and 0.4. The average is 0.567, so the average predicts positive. Counting votes at threshold 0.5 gives one vote for positive and two for negative. Averaging keeps the information about confidence, and scikit-learn forests use it.

### What averaging buys, and where it stops

Fix one input. Let $T_1,\ldots,T_B$ be the predictions of the trees there. They are random, because the training set and the resampling are random. Assume that each has variance $\sigma^2$ and that each pair has **correlation** $\rho$, so their covariance is $\rho\sigma^2$.

The variance of a sum is the sum of all variances and all covariances. There are $B$ variances, which add up to $B\sigma^2$. There are $B(B-1)$ ordered pairs of different trees, which add up to $B(B-1)\rho\sigma^2$. Dividing a sum by $B$ divides its variance by $B^2$. Therefore

```math
\mathrm{Var}\Big(\frac1B\sum_{b=1}^BT_b\Big)
=\frac{B\sigma^2+B(B-1)\rho\sigma^2}{B^2}
=\rho\sigma^2+\frac{1-\rho}{B}\sigma^2 .
```

The second term shrinks as we add trees. The first does not. With $\sigma^2=1$:

| Correlation | $B=1$ | $B=10$ | $B=100$ | Limit |
|---:|---:|---:|---:|---:|
| 0 | 1 | 0.100 | 0.010 | 0 |
| 0.3 | 1 | 0.370 | 0.307 | 0.300 |
| 0.9 | 1 | 0.910 | 0.901 | 0.900 |

Trees that make independent errors cancel each other well. Trees that make the same errors do not, however many we add. The trees share one original training set, so their correlation is usually positive.

What about **bias**, the error that remains on average over training sets? If all trees have the same expected prediction, their average has that same expected prediction. So averaging does not reduce bias. This is why bagging uses deep trees: they have low bias and high variance, and averaging attacks the variance.

**Quick exercise.** Each tree has prediction variance 4 and pairwise correlation $1/4$. How much variance remains with four trees? Can you reach variance $0.5$ simply by adding more trees under those assumptions?

**Solution.** The variance is $4[1/4+(3/4)/4]=1.75$. As the number grows, the variance approaches $4/4=1$. To go below $0.5$ you would need to change the individual variance or the correlation, or both.

### Random forests

Suppose one feature is much stronger than the others. Almost every bootstrap tree will use it at the root, so the trees look alike and $\rho$ stays high. A **random forest** (Breiman, 2001) adds a second source of randomness: at every node, it draws $m$ of the $d$ features at random and searches the best split only among them.

With $d=10$ and $m=3$, the strong feature is available at a given node with probability $3/10$. In 7 of 10 trees, on average, the root must use something else. The trees become more different, so $\rho$ falls. There is a price. Each tree is sometimes forced to use a worse split, so a single tree becomes less accurate. The best $m$ balances the two effects and must be chosen on validation data. Common starting points are $\sqrt d$ for classification and $d/3$ for regression. Library defaults differ: scikit-learn uses $\sqrt d$ for classification, but all features for regression.

Can a forest have too many trees? The variance formula says that more trees never increase the variance of the prediction. The validation error settles at a limit, with small random movements on the way. So more trees do not cause overfitting; they cost memory and time. A forest can still overfit in another way, when its individual trees are too deep for noisy data. The controls for that are the leaf size and the depth.

### Out-of-bag evaluation

A row is missed by one draw with probability $1-1/N$. The $N$ draws are independent, so the row is absent from a tree's sample with probability

```math
\Big(1-\frac1N\Big)^N\longrightarrow e^{-1}\approx0.368 .
```

For the limit, take the logarithm: $N\log(1-1/N)$ is close to $N\cdot(-1/N)=-1$ for large $N$. For $N=5$ the exact value is 0.328, for $N=10$ it is 0.349 and for $N=1000$ it is 0.368. So each tree does not see about 37 percent of the rows. These are its **out-of-bag** rows.

This gives a nearly free test. For each training row, combine only the trees that did not see it and compare the result with the true label. Averaged over all rows, this is the out-of-bag error. No separate validation set is needed.

Three limits matter. First, each row is judged by about $0.368B$ trees, not by all $B$. The estimate is therefore a little pessimistic when $B$ is small, and the difference fades as $B$ grows. Second, a very small forest can leave a row without any judge. With 10 trees this happens with probability about $0.632^{10}\approx0.01$, or roughly 1 row in 100. Third, rows must be independent. If a user has 20 similar rows, leaving out one of them does not hide that user from the tree. Then sample and evaluate by user.

### Extremely randomised trees

**Extra-Trees** (Geurts, Ernst and Wehenkel, 2006) add still more randomness. For each candidate feature, a random forest searches the best threshold. Extra-Trees draw one threshold at random between the smallest and the largest value in the node, and keep the best of these few random splits. In the original method each tree also uses the full training set, without a bootstrap.

For example, a feature in a node ranges from 0 to 8. A forest sorts its values and may find that 3.1 is best. An Extra-Tree may draw 5.6, and another tree may draw 2.4. The single trees are weaker, but their errors are less similar, and averaging many random steps gives a smoother function. No sorting is needed, so training is faster. The cost is some extra bias, and useless features hurt more, because the randomly chosen candidates may all be useless. Since full samples are used, there is no out-of-bag estimate unless the bootstrap is switched on.

Random splits have a second use. An **isolation forest** has no target at all: it measures how few random cuts are needed to separate a row from the others, and unusual rows are separated quickly (Chapter 10).

### Cost of using a forest

One prediction follows one path in each tree. With 500 trees of depth 12 this is up to 6,000 questions. Each question is cheap, but the nodes are spread over memory, so reading them can take longer than comparing them. A balanced tree with $N$ leaves has depth about $\log_2N$, but a real tree may be unbalanced and have much longer paths. Measure the latency on the real hardware. The trees do not depend on each other, so they can be trained and evaluated in parallel.

### Which features matter?

**Mean decrease in impurity** adds up the gains of all splits that use a feature. Each gain is multiplied by the share of training rows that reach the node. Suppose the root uses "visits" with gain 0.213 for all 10 rows, and a child with 6 of the 10 rows uses "age" with gain 0.444. Then "visits" gets $1\cdot0.213=0.213$ and "age" gets $0.6\cdot0.444=0.267$. The totals are averaged over trees and scaled to sum to one.

This score is cheap, but it has two defects. It is computed on training data, so it also rewards splits that only memorise. And it favours features with many possible thresholds, because more tries give more lucky splits. A random identifier can look important.

**Permutation importance** asks a more direct question. Measure the model's score on held-out data. Then shuffle the values of one feature among the rows, which breaks its link to the target, and measure again. The fall is the importance. If accuracy goes from 0.90 to 0.75, the importance is 0.15.

This method fails when two features carry the same information. If income in euros and income in dollars are both in the table, shuffling one leaves the other, the score hardly falls, and both can look useless. Shuffling can also create impossible rows, such as a 5-year-old with 30 years of work. Two repairs are to shuffle related features together, and to remove a feature and train again. **SHAP values** (Chapter 59) instead divide each single prediction among the features.

None of these numbers is causal. An important feature may stand in for the true cause, or may even be a consequence of the target. The number of prescribed drugs predicts illness, but removing the drugs would not cure anyone (Chapter 4 treats causal questions).

## Boosting

Bagging trains its trees independently and averages them. **Boosting** trains them one after another, and each new tree works on what the current model still gets wrong. It starts with trees that are too simple, called **weak learners**, such as stumps or trees of depth 3 to 6. One such tree has high bias. Adding many corrections lowers the bias step by step. The danger is also clear: after the real pattern is learned, the remaining mistakes are noise, and the next trees will learn that noise.

### AdaBoost: give mistakes more weight

**AdaBoost** (Freund and Schapire, 1997) is the first widely used boosting method. Labels are $-1$ and $+1$. Every training row $i$ has a weight $w_i$, equal to $1/N$ at the start. Each round $t$ has four steps.

First, train a weak classifier $h_t$ that tries to make the weighted error small. Second, compute that error, which is the total weight of its mistakes: $`\epsilon_t=\sum_iw_i\mathbf 1[h_t(x_i)\neq y_i]`$. Third, give the classifier a vote

```math
\alpha_t=\tfrac12\log\frac{1-\epsilon_t}{\epsilon_t}.
```

Fourth, multiply each weight by $e^{-\alpha_ty_ih_t(x_i)}$ and divide all weights by their sum, so that they add to one again. The product $y_ih_t(x_i)$ is $+1$ for a correct answer and $-1$ for a mistake. So correct rows are multiplied by $e^{-\alpha_t}$ and become lighter, and mistakes are multiplied by $e^{\alpha_t}$ and become heavier. The final model adds the votes, $F(x)=\sum_t\alpha_th_t(x)$, and predicts the sign of $F(x)$.

The vote has sensible values. At error $0.1$ it is $\frac12\log9=1.10$. At error $0.4$ it is $0.20$. At error $0.5$, no better than guessing, it is 0.

**One round by hand.** Four rows have weight $1/4$ each, and the stump gets one of them wrong. The error is $1/4$ and the vote is $\frac12\log3=0.549$. The mistake is multiplied by $e^{0.549}=\sqrt3$ and each correct row by $1/\sqrt3$. The four weights become $\sqrt3/4=0.433$ once and $1/(4\sqrt3)=0.144$ three times. Their sum is $0.866$. After division, the mistake has weight $1/2$ and each correct row has weight $1/6$.

Notice that the mistake now carries half of the total weight. This happens in every round: after the update, the last classifier has weighted error exactly $1/2$. It is useless on the new weights, so the next classifier must find something different.

### Where the vote comes from

AdaBoost can be derived from one loss function (Friedman, Hastie and Tibshirani, 2000). Define the **margin** of a row as $y_iF(x_i)$. It is positive when the sign is correct, and large when the model is confident. The **exponential loss** is $\sum_ie^{-y_iF(x_i)}$, which is small when all margins are large.

Suppose the current model $F$ is fixed and we add $\alpha h$. The new loss is

```math
\sum_ie^{-y_i(F(x_i)+\alpha h(x_i))}=\sum_i\underbrace{e^{-y_iF(x_i)}}_{\text{old loss of row }i}\,e^{-\alpha y_ih(x_i)} .
```

The old loss of each row does not depend on $\alpha$ or $h$, so it acts as a weight. After scaling these weights to sum to one, they are exactly the AdaBoost weights $w_i$. Now separate correct rows, with total weight $1-\epsilon$, from mistakes, with total weight $\epsilon$. Up to a constant factor, the loss is

```math
Z(\alpha)=(1-\epsilon)e^{-\alpha}+\epsilon e^{\alpha}.
```

Take the derivative and set it to zero: $-(1-\epsilon)e^{-\alpha}+\epsilon e^{\alpha}=0$. Move the first term to the other side and multiply by $e^\alpha/\epsilon$. This gives $e^{2\alpha}=(1-\epsilon)/\epsilon$, and taking logarithms gives the vote above. The second derivative is $Z(\alpha)$ itself, which is positive, so the point is a minimum. For a fixed positive $\alpha$, $Z$ grows with $\epsilon$, so the best $h$ is the one with the smallest weighted error. Both steps of AdaBoost follow from the same loss.

**Why wrong labels hurt.** The loss $e^{-m}$ grows very fast when the margin $m$ is negative. The **logistic loss** $\log(1+e^{-m})$ grows only like $-m$. The influence of a row is the size of the derivative of its loss.

| Margin of a row | Influence, exponential loss | Influence, logistic loss |
|---:|---:|---:|
| $-1$ | 2.7 | 0.73 |
| $-3$ | 20.1 | 0.95 |
| $-6$ | 403.4 | 0.998 |

A row with a wrong label gets a more and more negative margin as the model learns the true pattern. Under the exponential loss its weight explodes, and later classifiers spend their effort on it. Under the logistic loss no row has influence above 1. **LogitBoost** is the method that fits the logistic loss with Newton steps, and gradient boosting with log loss, described next, uses the same loss.

### Gradient boosting: fit the errors

Gradient boosting (Friedman, 2001) works for any loss that we can differentiate. Squared error shows the idea.

Four rows, sorted by one feature, have targets $2,4,10,12$. Start with a constant prediction, the mean 7. The **residuals**, target minus prediction, are $-5,-3,3,5$. Train a stump on the residuals. The best cut is in the middle, and the leaves predict the mean residuals $-4$ and $+4$. We could add the whole stump, but we add only half of it, with **learning rate** $\nu=0.5$.

| Row | Target | Start | Residual | Stump | New prediction | New residual |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 7 | $-5$ | $-4$ | 5 | $-3$ |
| 2 | 4 | 7 | $-3$ | $-4$ | 5 | $-1$ |
| 3 | 10 | 7 | 3 | 4 | 9 | 1 |
| 4 | 12 | 7 | 5 | 4 | 9 | 3 |

The mean squared error falls from $68/4=17$ to $20/4=5$. The next stump is trained on the new residuals, and so on. The final model is the starting constant plus the sum of all scaled trees:

```math
F_M(x)=F_0(x)+\nu\sum_{m=1}^Mf_m(x).
```

### Why it is called gradient boosting

Replace the squared error by a general loss $\ell(y,F)$, where $F$ is the prediction. Think of the predictions $F(x_1),\ldots,F(x_N)$ as $N$ numbers that we may change freely. Gradient descent would move each number a small step against its derivative. So compute for every row

```math
r_{im}=-\frac{\partial\ell(y_i,F)}{\partial F}\Big|_{F=F_{m-1}(x_i)} .
```

This negative derivative is called the **pseudo-residual**. It says in which direction, and how strongly, the prediction of row $i$ should move.

These $N$ numbers exist only for the training rows. A new input has none. So we train a regression tree on the pairs $(x_i,r_{im})$. The tree is an approximation of the desired step that is defined for every input. We then add $\nu$ times this tree. This is gradient descent on the predictions, with a tree in place of each exact step.

| Loss | $\ell(y,F)$ | Pseudo-residual | Start value $F_0$ |
|---|---|---|---|
| Squared | $\frac12(y-F)^2$ | $y-F$ | mean |
| Absolute | $\lvert y-F\rvert$ | $+1$ if $y>F$, $-1$ if $y< F$ | median |
| Log loss, $p=\sigma(F)$ | $-y\log p-(1-y)\log(1-p)$ | $y-p$ | log-odds of the base rate |
| Quantile $\tau$ | $\tau(y-F)$ if $y>F$, else $(1-\tau)(F-y)$ | $\tau$ if $y>F$, else $\tau-1$ | $\tau$ quantile |

For log loss, $\sigma(F)=1/(1+e^{-F})$ turns the score $F$ into a probability and $y$ is 0 or 1. If 3 of 4 rows are positive, the start is $F_0=\log(0.75/0.25)=1.099$, so every $p$ is 0.75. The pseudo-residuals are $0.25$ for positive rows and $-0.75$ for negative ones. For the absolute loss, a target that is wrong by one million has the same pseudo-residual as one that is wrong by 1. That makes the method robust to outliers.

**Correcting the leaves.** The tree is trained with squared error on the pseudo-residuals, so its leaves hold their means. These are not the best leaf values for another loss. After the tree has chosen its rectangles, many implementations compute each leaf value again. For log loss they take one Newton step, $\sum r_i/\sum p_i(1-p_i)$ over the rows of the leaf. For the absolute loss they take the median of the true residuals $y_i-F(x_i)$. The next section derives the Newton step.

**More than two classes.** With $K$ classes, the model keeps one score per class, and the softmax function (Chapter 3) turns the scores into probabilities $p_1,\ldots,p_K$. The pseudo-residual for class $k$ is $1-p_k$ for the true class and $-p_k$ for the others. Suppose the probabilities are $0.5,0.3,0.2$ and the second class is true. The pseudo-residuals are $-0.5,0.7,-0.2$. Libraries usually train one tree per class in every round, so 100 rounds with 10 classes give 1,000 trees.

### The controls of gradient boosting

**Learning rate and number of trees.** Suppose each tree could fit the residuals perfectly. With learning rate $\nu$ a fraction $1-\nu$ of the residual is left after one tree, and $(1-\nu)^M$ after $M$ trees. To go below 10 percent takes 7 trees at $\nu=0.3$, since $0.7^7=0.082$, and 22 trees at $\nu=0.1$, since $0.9^{22}=0.098$. So a smaller rate needs more trees. It often gives a better model, because no single tree, with its accidental choices, has much influence. This is called **shrinkage**.

Boosting can overfit when $M$ is large. Use **early stopping**: set a small rate, allow many trees, and stop when the validation loss has not improved for a fixed number of rounds, for example 50. The validation rows then helped to choose the model, so the final quality must be measured on other rows.

**Depth.** A path in a tree of depth $D$ asks about at most $D$ features. So such a tree can represent interactions among at most $D$ features. A sum of stumps has no interactions: it is a sum of functions of one feature each. Depth 3 to 8 is common.

**Random rows and columns.** **Stochastic gradient boosting** trains each tree on a random part of the rows, often 50 to 80 percent. Libraries can also draw random features per tree, per level or per split. As in a random forest, this makes the trees less similar and often reduces the error on new data. It also reduces the work.

**DART: dropping trees.** In boosting, the first trees make large corrections and later trees only small ones for a few rows. DART (Rashmi and Gilad-Bachrach, 2015) uses dropout to balance them. In each round it ignores a random set of $k$ earlier trees, computes the residuals without them, and trains the new tree on those. The new tree and the dropped ones now correct the same error, so adding both would go too far. DART multiplies the new tree by $1/(k+1)$ and the dropped trees by $k/(k+1)$.

For example, the target is 10, and two trees predict 4 each, so the sum is 8. Drop one of them. The rest predicts 4, and the residual is 6. A new tree predicts 6. Simply putting the dropped tree back gives $4+4+6=14$, which is too much. With $k=1$ both are halved: $4+2+3=9$. This is closer to 10 than 8 was. The cost is that earlier trees keep changing, so early stopping and cached predictions become harder.

### XGBoost: use the curvature too

A gradient tells us the direction but not how far to go. The second derivative gives a step size. XGBoost (Chen and Guestrin, 2016) uses both, together with an explicit penalty on the tree. We derive its two formulas in four steps.

**Step 1: approximate the loss.** For row $i$, let $g_i$ be the first and $h_i$ the second derivative of the loss with respect to the prediction, both at the current prediction. Adding a tree $f$ changes the prediction by $f(x_i)$. The second-order Taylor formula (Chapter 2) gives

```math
\ell(y_i,F(x_i)+f(x_i))\approx\ell(y_i,F(x_i))+g_if(x_i)+\tfrac12h_if(x_i)^2 .
```

The first term does not depend on the new tree, so we drop it. For squared loss $\frac12(y-F)^2$, $g_i=F(x_i)-y_i$ and $h_i=1$. For log loss, $g_i=p_i-y_i$ and $h_i=p_i(1-p_i)$. Note the sign: $g_i$ is the negative of the pseudo-residual.

**Step 2: add a penalty.** Let the tree have $T$ leaves with values $w_1,\ldots,w_T$. The penalty is $\gamma T+\frac\lambda2\sum_jw_j^2$. The number $\gamma$ is a price per leaf, and $\lambda$ makes large leaf values expensive.

**Step 3: solve one leaf.** All rows in leaf $j$ receive the same value $w_j$. Let $G_j$ be the sum of $g_i$ over these rows and $H_j$ the sum of $h_i$. The objective then becomes a sum of separate problems, one per leaf:

```math
\sum_{j=1}^T\Big[G_jw_j+\tfrac12(H_j+\lambda)w_j^2\Big]+\gamma T .
```

The derivative for one leaf is $G_j+(H_j+\lambda)w_j$. It is zero at

```math
w_j^\ast=-\frac{G_j}{H_j+\lambda} .
```

For $H_j+\lambda>0$ this is the minimum. Without $\lambda$ it is exactly Newton's step, "gradient divided by curvature" (Chapter 5). The number $\lambda$ makes the step shorter. For squared loss, $H_j$ is the number of rows, so $w_j^\ast$ is the sum of the residuals divided by $n_j+\lambda$: a mean pulled toward zero.

**Step 4: score a split.** Insert $w_j^\ast$ into the leaf's objective. The first part gives $-G_j^2/(H_j+\lambda)$ and the second gives $+\frac12G_j^2/(H_j+\lambda)$. Together a leaf contributes $-\frac12G_j^2/(H_j+\lambda)$, plus $\gamma$ for its existence. A split replaces one leaf by two. The objective falls by

```math
\mathrm{Gain}=\frac12\Big[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\Big]-\gamma .
```

A split is useful only when this is positive. So $\gamma$ is a minimum improvement that each split must reach.

**Numbers.** Four rows have labels $1,1,0,0$ and current probability 0.5. Each $h_i$ is $0.25$. The gradients are $-0.5,-0.5,0.5,0.5$. Cut in the middle with $\lambda=1$. On the left $G_L=-1$ and $H_L=0.5$, so $w=1/1.5=0.667$. On the right the value is $-0.667$. The total gradient is 0, so the parent contributes nothing, and the gain is $\frac12[1/1.5+1/1.5-0]=0.667$ before subtracting $\gamma$. With $\gamma=0.5$ the split is kept, and with $\gamma=1$ it is not. Without $\lambda$ the leaf values would be $\pm2$, so $\lambda$ made the step three times smaller.

XGBoost grows the tree to its maximum depth first and then removes splits with negative gain from the bottom. A weak split can therefore survive if a strong one lies below it, which helps with problems such as XOR.

**Leaves with little curvature.** For log loss, a very confident row has a small $h_i$. At $p=0.999$ it is $0.000999$. Take a leaf with a single such row and $\lambda=0$. If the label is 1, the gradient is only $-0.001$, but the step is $0.001/0.000999\approx1$: a full unit of log-odds for a row that was already right. If the label is 0, the step is $-0.999/0.000999=-1000$, which is absurd. With $\lambda=1$ the two steps are $0.001$ and $-0.998$. The parameter `min_child_weight` gives a second protection: it forbids leaves whose $H_j$ is below a limit. For squared loss this is simply a minimum number of rows.

### Missing values: learn a default direction

XGBoost and LightGBM need no imputed values. At each candidate split they try both options: all rows with a missing value go left, or all go right. The option with the larger gain is stored in the node as its default direction.

Take squared loss and $\lambda=0$, so $H$ counts rows. The rows with known values give $G_L=-4$, $H_L=4$ on the left and $G_R=4$, $H_R=4$ on the right. Two rows with a missing value have $G=-2$ and $H=2$. The parent has $G=-2$ and $H=10$, so its term is $4/10$.

| Missing rows go | Left term | Right term | Gain |
|---|---:|---:|---:|
| left | $36/6=6$ | $16/4=4$ | $\frac12(6+4-0.4)=4.8$ |
| right | $16/4=4$ | $4/6=0.667$ | $\frac12(4+0.667-0.4)=2.13$ |

The missing rows behave like the left group, so left becomes the default. The model can thus learn from the fact that a value is missing. That is useful only if values will be missing for the same reasons later. If a broken sensor caused the gaps in training and is repaired, the rule learned is wrong.

### LightGBM: faster search with histograms

**Bins in place of sorted values.** With a million rows, a feature may have a million different values, and trying all cuts is wasteful. **Histogram methods** first divide each feature into a small number of bins, such as 255, using its quantiles. This happens once, before training. At each node, one pass over the rows adds $g_i$ and $h_i$ to the bins, and only the borders between bins are tried. Here is a feature with three bins, squared loss and $\lambda=0$:

| Bin | Sum of $g$ | Rows ($H$) |
|---:|---:|---:|
| 1 | $-6$ | 3 |
| 2 | $-1$ | 1 |
| 3 | 7 | 4 |

There are only two cuts to test. After bin 2, the left side has $G=-7$ and $H=4$, the right side has $G=7$ and $H=4$, and the total is 0. The gain is $\frac12(49/4+49/4)=12.25$. After bin 1 it is $\frac12(36/3+36/5)=9.6$. The cut after bin 2 wins.

A second saving is **subtraction**. The histogram of a parent is the sum of those of its children. After building the histogram of the smaller child, the other one follows by subtracting it from the parent, bin by bin. The larger group of rows need not be read. XGBoost offers histogram training too.

**Leaf-wise growth.** Level-wise growth splits all leaves at one depth before going deeper. LightGBM grows **leaf-wise**: it always splits the leaf with the largest gain in the whole tree. Suppose two leaves offer gains 10 and 1, and after the first split a new leaf offers gain 6. Two leaf-wise splits collect $10+6=16$. Level-wise growth collects $10+1=11$. For the same number of leaves the training loss is usually lower. But the tree may become deep on one side and fit a few unusual rows, so limit `num_leaves`, the depth and the rows per leaf. On small data this matters most.

**Gradient-based one-side sampling (GOSS).** Rows with small gradients are already predicted well and influence the split less. GOSS keeps the fraction $a$ of rows with the largest absolute gradients and draws a further fraction $b$ of all rows at random from the rest. To correct for the missing rows, it multiplies the drawn ones by $(1-a)/b$. With $a=0.2$ and $b=0.1$, it uses 30 percent of the rows, and each small-gradient row counts 8 times, because 10 percent must represent 80 percent. Dropping the small-gradient rows without this factor would change the data distribution.

**Exclusive feature bundling (EFB).** Wide tables often have many features that are almost always zero, such as one-hot columns. If two features are never nonzero in the same row, they can share one column. Let feature A use bins 1 to 10 and feature B bins 1 to 20. Store A as it is and B shifted by 10, so B uses bins 11 to 30, while 0 means that both are zero. A split can still tell them apart, and one histogram replaces two.

### CatBoost: do not let a row see its own label

**Target statistics.** A common way to use a category is to replace it by the average target of its rows. In the simple version, a row's own label is part of that average. Take a feature with a different value for every row. The "average" of each category is then the row's own label. Training looks perfect, and the feature is worthless for new rows. Leaving out the row itself is not enough. Suppose all $n$ rows share one category, and $S$ of them are positive. A positive row gets $(S-1)/(n-1)$ and a negative row gets $S/(n-1)$. One threshold between these two values reveals every label, although the feature is constant.

CatBoost (Prokhorenkova et al., 2018) uses **ordered target statistics**. Put the rows in a random order. For each row, use only the rows of the same category that came before it:

```math
\text{encoding of a row}=\frac{\text{sum of earlier labels in its category}+a\,P}{\text{number of earlier rows in its category}+a} .
```

The number $P$ is a prior, such as the overall mean, and $a$ says how many rows the prior is worth. Take $P=0.5$, $a=1$, and three rows of one city with labels $1,0,1$ in the random order. The first row has no earlier rows and gets $0.5$. The second gets $(1+0.5)/(1+1)=0.75$. The third gets $(1+0+0.5)/(2+1)=0.5$. No row uses its own label. Early rows have noisy values, so CatBoost uses several random orders. For a new row at prediction time, all training rows of the category are used.

**Ordered boosting.** The same problem hides in the residuals. The model that computes the residual of row $i$ was trained on row $i$, so the residual is too small compared with a new row. In the extreme case, one deep tree fits the training rows exactly. All residuals are 0, although new rows are predicted badly. The paper calls this difference **prediction shift**. Ordered boosting computes the residual of a row with a model trained only on rows that come earlier in the random order. This helps most on small data and costs more time.

**Symmetric trees.** CatBoost normally uses the same question for all nodes of one level. A tree of depth 6 then has only 6 questions. The six yes-or-no answers form a 6-bit number that is directly the index of one of 64 leaves. This is very fast at prediction time, and the simple form also limits overfitting.

### Comparing the libraries

| | XGBoost | LightGBM | CatBoost |
|---|---|---|---|
| Typical growth | level by level | best leaf first | symmetric trees |
| Main idea | Newton leaves with penalties $\lambda$ and $\gamma$ | histograms, GOSS, EFB for speed | ordered statistics against label leakage |
| Categories | supported in newer versions, or encode them yourself | native, sorted by gradient statistics | native, ordered target statistics |
| Missing values | learned default direction | learned default direction | treated as below or above all other values |
| Main controls | depth, `min_child_weight`, $\lambda$, $\gamma$ | `num_leaves`, rows per leaf | depth, learning rate, number of trees |

The table shows typical defaults, and all three can change them. The accuracy of the three is often close when each is tuned with the same care. Choose by experiment on your data, and also consider training time, the kind of features, prediction latency and the tools your team already runs.

All three train trees in sequence, because each tree needs the residuals of the previous one. Their parallelism is inside one tree: different features, bins or blocks of rows are handled at the same time. A random forest can also train whole trees in parallel.

## Bagging, boosting, and their place

| | Random forest | Boosted trees |
|---|---|---|
| How trees are trained | independently | one after another, each on the current errors |
| Typical single tree | deep: low bias, high variance | shallow: high bias, low variance |
| What the combination improves | variance | mainly bias |
| More trees | the error settles at a level | the error can rise again |
| Main controls | features per split, leaf size | learning rate, number of trees, depth |
| Wrong labels | fairly robust, since each tree votes once | more sensitive, since errors are chased |
| Work with little tuning | usually good | less so |

A good first plan is a linear model as a baseline, then a random forest with default settings, then boosted trees with early stopping. Keep the more complex model only if its gain on held-out data matters for the task.

**Why trees do well on tables.** A **tabular** dataset has one row per case and one column per feature, such as age, income and city. Columns have different units, some values are missing, some columns are useless, and the target may jump at a threshold. Trees handle all of this directly. A split only uses the order of the values, so units do not matter, and a jump is exactly what a split describes. Grinsztajn, Oyallon and Varoquaux (2022) compared tuned models on 45 datasets, mostly with about 10,000 training rows, and found tree ensembles ahead of the neural networks they tested.

**When neural networks do well.** In an image, the meaning of a pixel depends on its neighbours. In a sentence, the meaning of a word depends on the other words. Convolutions and attention use this structure, and trees do not. Networks are also a natural choice when text or images accompany the table, when several tasks share one representation, or when categories have millions of values and enough data to learn an embedding for each, as in recommender systems (Chapter 54). This is a guide, not a law. On a new table, test both with the same tuning effort.

**Trees find leaks.** Suppose a table for predicting hospital readmission contains the column "number of follow-up calls after readmission". It is nonzero only for readmitted patients, so it will be the first question of the tree, with nearly perfect accuracy. When one feature is far more important than all others, ask when its value becomes known. If that is after the moment of prediction, remove it (Chapters 4 and 72).

**One large model or several small ones?** An ensemble needs the time and memory of all its members, though they can often run in parallel. It helps when their errors differ. If one model fits the budget and matches the ensemble's quality, it is simpler to operate. A middle way is **distillation**: train one small model to imitate the ensemble's predictions (Chapter 45). Another option is a set of specialists, for example one model per country, with a rule that chooses which one to use. Each specialist then sees less data, so compare with one shared model that has the country as a feature. Finally, a rule that must always hold, such as "never approve a blocked account", belongs outside the vote. Inside an ensemble the other members could outvote it.

### Choose a model under a serving budget

**Interview prompt.** A classifier predicts whether an order needs a manual check. At 1,000 requests per second, the application requires 99 percent of predictions to finish in 8 ms or less. On the same held-out orders, logistic regression catches 68 of 100 cases that need review. A full forest catches 76 and a smaller forest catches 73. Each queues exactly 120 orders for review. In a load test the three models have 99th-percentile latencies of 2 ms, 11 ms and 7 ms. Which model would you try?

**Worked answer.** The review volume is fixed, so compare how many of the 100 true cases each model catches. The gains over logistic regression are 8 and 5 percentage points of recall for the full and smaller forests. The full forest exceeds the tail-latency limit. The smaller forest meets it in the load test and catches five more true cases at the same queue size. That leaves 47 unnecessary reviews instead of 52. Measure the latency for the complete prediction path, including feature lookup and queueing, at the offered load. Run both feasible models on the same held-out cases so that you can check which orders changed and how uncertain the five-case gain is. If the seven-millisecond result leaves too little headroom under realistic bursts, keep the simpler model or reduce the forest again and repeat the comparison.

## Stacking and blending

A forest combines many models of the same kind with equal weights. **Stacking** combines different kinds, such as a boosted model, a linear model and a nearest-neighbour model, and learns how much to trust each. The first models are called **base models**. A second model, the **meta-learner**, takes their predictions as its input features and predicts the target.

The difficult question is which predictions the meta-learner should be trained on. Consider a one-nearest-neighbour classifier. On a training row, the nearest training row is the row itself, so the prediction is always right. If the meta-learner is trained on these predictions, it concludes that this model is perfect and ignores the others. On new rows the model is much weaker, and the trust was misplaced.

The solution is to give the meta-learner only **out-of-fold predictions**, which means predictions for rows that the base model did not see. With 5 folds, the steps are these. Train each base model on folds 2 to 5 and predict fold 1. Train it again on folds 1, 3, 4 and 5 and predict fold 2. Continue until every row has a prediction from a model that never saw it. Train the meta-learner on these predictions. Finally, train the base models again on all training rows, and use those for new data. With three base models and 5 folds this takes $3\times5+3=18$ training runs.

**Blending** is simpler. Set aside one part of the training data, for example 20 percent. Train the base models on the other 80 percent and the meta-learner on the predictions for the part set aside. It takes fewer runs but uses the data less well.

Three rules avoid most problems. Keep the meta-learner simple, for example a regularised logistic regression, because its few inputs are strongly correlated. Combine models that make different mistakes: two boosted models with different random seeds add little. And use folds that match the real task. If the model will predict the future, each base model must be trained only on data earlier than the rows it predicts. The final quality must still be measured on data that no step has used.

The program compares the wrong and the right way. The base models are one-nearest-neighbour, logistic regression and a random forest. Quality is the AUC, the probability that a random positive row gets a higher score than a random negative one (Chapter 11).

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

| Meta-learner trained on | Weight of 1-NN | Weight of logistic regression | Weight of forest | Test AUC |
|---|---:|---:|---:|---:|
| predictions for seen rows | 7.14 | 0.87 | 2.74 | 0.929 |
| out-of-fold predictions | 1.07 | 1.09 | 4.99 | 0.938 |

As expected, the wrong way trusts the nearest-neighbour model most. This is one dataset and one split, so the size of the difference is only an example.

## Tabular foundation models: prior-data fitted networks

Usually we take one dataset and train a model on it. A **prior-data fitted network**, or **PFN** (Müller et al., 2022), works differently. One network is trained once, on millions of artificial datasets. Later it receives a whole new training table as its *input*, together with a test row, and returns the prediction in one forward pass. No weight changes for the new table.

**A tiny example.** Suppose there are two kinds of coin, equally common. One shows heads with probability 0.9, the other with probability 0.1. We pick a coin at random and toss it twice, and we repeat this millions of times. Look only at the cases where the first toss is heads. How often is the second toss heads? After one head, the coin is of the first kind with probability $0.5\cdot0.9/(0.5\cdot0.9+0.5\cdot0.1)=0.9$. So the second toss is heads with probability $0.9\cdot0.9+0.1\cdot0.1=0.82$.

A network that sees the first toss and must predict the second, trained with log loss on these cases, does best by answering 0.82. Nobody told it about the two coins or about Bayes' rule. It learned the Bayesian answer because the data were generated in this way.

**The general argument.** The choice of a coin becomes the choice of a random process $\varphi$ that generates tables. The distribution $p(\varphi)$ from which we draw is the **prior**. From each process draw a training set $D$ and one more pair $(x^\ast,y^\ast)$. Train the network $q_\theta(y^\ast\mid x^\ast,D)$ to make $-\log q_\theta(y^\ast\mid x^\ast,D)$ small on average. For fixed $x^\ast$ and $D$, the average log loss of any answer $q$ is the entropy of the true distribution $p$ plus the KL divergence from $p$ to $q$ (Chapter 3). The entropy does not depend on $q$, and the divergence is zero only for $q=p$. So the best answer is the true conditional distribution of $y^\ast$, called the **posterior predictive**:

```math
p(y^\ast\mid x^\ast,D)=\int p(y^\ast\mid x^\ast,\varphi)\,p(\varphi\mid D)\,d\varphi .
```

In words: average the predictions of all processes, and weight each process by how plausible it is after seeing $D$. In the coin example the integral is the sum $0.9\cdot0.9+0.1\cdot0.1$. A real network only comes close to this answer, because its size and training are limited. The idea is a form of meta-learning, or learning across tasks, with artificial tasks (Chapters 32 and 58).

**TabPFN** (Hollmann et al., 2023 and 2025) uses a rich prior: random cause-and-effect graphs that produce tables with noise, useless columns and many shapes of functions. The network is a Transformer. The 2025 paper reports better results than tuned boosted trees on datasets of up to 10,000 rows, in far less total time. Those are the authors' results on their benchmarks, so test on your own table.

The limits follow from the design. The training table is part of the input, so memory and time grow with its size, and each prediction is more expensive than with a small tree model. The answer is good only if the real table resembles tables from the prior. There is also no fitted model with rules to read. For large tables, boosted trees remain the usual choice.

### Executable PFN check

The program trains a small PFN on straight lines. Each artificial dataset has a random slope and intercept, both with standard deviation 1, and 1 to 16 points with noise of standard deviation 0.3. The network turns each point $(x_i,y_i)$ into a vector, adds the vectors, and computes a mean and a variance for the query from the sum. For this simple prior the exact Bayesian answer has a formula, Bayesian linear regression (Chapter 55), so we can compare.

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

On 20,000 new datasets, the predicted mean differs from the exact one by 0.055 on average. The exact means themselves have a standard deviation of 1.51, so the error is small. The average negative log-likelihood is 0.464 for the network and 0.444 for the exact answer. No method can do better than the exact answer on average, and the network comes close.

## Why ensembles work: proofs and mechanisms

The earlier sections used four claims: averaging helps until correlation stops it, AdaBoost's training error falls quickly, impurity importance favours features with many values, and trees use the meaning of single columns. Interviewers often ask why these are true. This part gives the reasons and one experiment for each.

### The variance of an average of correlated learners

The second part of the chapter derived the formula by adding variances and covariances. For $B$ trees, each with variance $\sigma^2$, and correlation $\rho$ between each pair,

```math
\mathrm{Var}\Big(\frac1B\sum_{b=1}^BT_b\Big)=\rho\sigma^2+\frac{1-\rho}{B}\sigma^2 .
```

Two quick checks: with $B=1$ the result is $\sigma^2$, and with $\rho=0$ it is $\sigma^2/B$. Both are as they should be. Here the variance is over training sets and over the random choices of the algorithm.

Three conclusions follow. First, more trees remove only the second term. The first term, $\rho\sigma^2$, is a floor. Second, trying fewer features per split lowers $\rho$ but usually makes each tree worse, so $\sigma^2$ or the bias grows. A middle value is normally best, and it must be found by validation. Third, averaging does not change the expected prediction, so the bias stays that of a single bagged tree. Bagging therefore helps models whose predictions change much when the data change. Breiman (1996) called them **unstable**. Deep trees are unstable. Linear regression with many rows is not, so bagging it changes little.

The program checks the formula. It draws 100 training sets, trains 30 trees on each, and looks at the predictions for one fixed input. It does this once with all 10 features available at each split and once with 3.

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

| Features per split | Variance of one tree | Correlation | Variance of the forest, measured | Formula |
|---:|---:|---:|---:|---:|
| 10 | 0.3778 | 0.126 | 0.0581 | 0.0586 |
| 3 | 0.6844 | 0.053 | 0.0574 | 0.0578 |

With 3 features each tree is much noisier, but the trees are less alike, and the two effects almost cancel. The formula agrees with the measurement. The experiment covers variance only, at one input, so it does not say which forest has the smaller total error.

### AdaBoost's training error, proved, and the margin explanation

**Theorem (Freund and Schapire, 1997).** Let the classifier of round $t$ have weighted error $\epsilon_t=\frac12-\gamma_t$, where the **edge** $\gamma_t>0$ says how much better than guessing it is. After $T$ rounds, the share of training rows that AdaBoost gets wrong is at most

```math
\prod_{t=1}^T2\sqrt{\epsilon_t(1-\epsilon_t)}\;\le\;\exp\Big(-2\sum_{t=1}^T\gamma_t^2\Big).
```

The proof has four steps.

*Step 1: follow the weights.* Let $Z_t$ be the sum of the weights just before they are divided by it in round $t$. A row starts with weight $1/n$. Each round multiplies it by $e^{-\alpha_ty_ih_t(x_i)}$ and divides by $Z_t$. After $T$ rounds the factors multiply, the exponents add to $-y_iF(x_i)$, and the weight is

```math
\frac{e^{-y_iF(x_i)}}{n\,Z_1Z_2\cdots Z_T} .
```

*Step 2: use that weights sum to one.* Add over all rows, set the sum to 1, and multiply by the product of the $Z_t$. This gives $\frac1n\sum_ie^{-y_iF(x_i)}=Z_1Z_2\cdots Z_T$.

*Step 3: compare with the number of mistakes.* If row $i$ is wrong, then $y_iF(x_i)\le0$ and its exponential is at least 1. If it is right, the exponential is still positive. So each exponential is at least as large as the indicator of a mistake, which is 1 or 0. The share of mistakes is at most $Z_1Z_2\cdots Z_T$.

*Step 4: compute each factor.* We saw that $Z_t=(1-\epsilon_t)e^{-\alpha_t}+\epsilon_te^{\alpha_t}$. The vote satisfies $e^{\alpha_t}=\sqrt{(1-\epsilon_t)/\epsilon_t}$. Both terms then become $\sqrt{\epsilon_t(1-\epsilon_t)}$, so $Z_t=2\sqrt{\epsilon_t(1-\epsilon_t)}$. Insert $\epsilon_t=\frac12-\gamma_t$: the product $\epsilon_t(1-\epsilon_t)$ is $\frac14-\gamma_t^2$, and $Z_t=\sqrt{1-4\gamma_t^2}$. Since $1-x\le e^{-x}$ for every $x$, this is at most $\sqrt{e^{-4\gamma_t^2}}=e^{-2\gamma_t^2}$. Multiplying over the rounds finishes the proof. $\square$

For example, if every round has error 0.4, each factor is $2\sqrt{0.24}=0.98$. After 100 rounds the bound is 0.13, and after 452 rounds it is below $0.0001$. The theorem needs an edge in every round. On noisy data the weights move to rows that no stump gets right, the edge shrinks, and the bound almost stops falling. The theorem also says nothing about new data.

**Margins.** In many experiments, the test error of AdaBoost keeps falling after the training error is zero, although the model still grows. Counting parameters does not explain this. Schapire, Freund, Bartlett and Lee (1998) looked at the **normalised margin** $y_iF(x_i)/\sum_t\alpha_t$. It lies between $-1$ and $1$. If three classifiers have votes $0.5$, $0.3$ and $0.2$ and only the last is wrong, the margin is $0.5+0.3-0.2=0.6$. If only the first is wrong, it is $0.3+0.2-0.5=0$, a tie.

Their theorem bounds the test error by the share of training rows with margin below a chosen level $\theta$, plus a term of order $\sqrt{d/n}/\theta$, up to logarithms. Here $n$ is the number of rows and $d$ is the VC dimension of the weak classifiers, a measure of how flexible they are (Chapter 12). The number of rounds does not appear. After all training rows are right, boosting often still increases the small margins, and the bound improves.

This explanation is only partial. Breiman (1999) built a method, arc-gv, that reached larger minimum margins than AdaBoost and yet had a higher test error. So the smallest margin alone does not decide. Later work studied the whole distribution of margins (Gao and Zhou, 2013). And with wrong labels AdaBoost does overfit.

The program runs AdaBoost with stumps on 400 points. The positive class is a disc, which no single stump can describe.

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

| Rounds | Training error | Bound | Test error | Smallest margin | 5th percentile of margins |
|---:|---:|---:|---:|---:|---:|
| 10 | 0.0575 | 0.6508 | 0.0738 | $-0.1618$ | $-0.0669$ |
| 100 | 0.0125 | 0.1315 | 0.0382 | $-0.0254$ | $+0.0349$ |
| 200 | 0.0025 | 0.0634 | 0.0330 | $-0.0008$ | $+0.0401$ |
| 400 | 0 | 0.0207 | 0.0252 | $+0.0178$ | $+0.0424$ |
| 1,000 | 0 | 0.0023 | 0.0262 | $+0.0297$ | $+0.0452$ |

The training error is always below the bound, as the theorem requires. Between 200 and 400 rounds it falls by a single row, and the test error still improves. From 400 to 1,000 rounds the margins grow further, but the test error no longer improves. Larger margins did not guarantee a better result here.

### Why impurity importance prefers many-valued features

At each node, a tree chooses the best of all thresholds of all features. A useless feature with $K$ different values has $K-1$ thresholds, and each is another chance to look good by luck.

Suppose a useless threshold looks good by luck with probability 0.05. A feature with one threshold is lucky with probability 0.05. If a feature had 100 independent thresholds, at least one would be lucky with probability $1-0.95^{100}=0.994$. Real thresholds on one feature are related, because neighbouring cuts move only a few rows, so the effect is weaker. The direction is the same: the maximum over more candidates is larger. Luck plays the largest role deep in the tree, where nodes have few rows.

Impurity importance adds up these gains on the training data, so lucky gains count as real ones. Strobl et al. (2007) studied this bias. An identifier with a different value in each row is the extreme case.

Permutation importance on held-out rows avoids this, because luck in the training data does not repeat on new rows. It has another weakness, seen earlier: two correlated features can replace each other, so both may look unimportant.

The program creates one useful feature with two values and four useless ones with more and more values. The label equals the useful feature, except that 15 percent of labels are flipped.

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

| Feature | Impurity importance | Permutation importance, held-out rows |
|---|---:|---:|
| useful, 2 values | 0.457 | $+0.3472$ |
| useless, 2 values | 0.019 | $+0.0024$ |
| useless, 10 values | 0.083 | $-0.0013$ |
| useless, 100 values | 0.196 | $+0.0008$ |
| useless, 2,000 possible values | 0.245 | $+0.0028$ |

Together the useless features receive 0.543 of the impurity importance, more than the useful one. Permutation importance is close to zero for all of them. Small values on both sides of zero are what we expect from chance.

### What makes trees strong on tabular data

Grinsztajn and colleagues changed their datasets in controlled ways and suggest three reasons for the lead of trees.

First, targets in tables can be irregular functions, with jumps, and the networks they tested preferred smooth ones. Second, useless columns hurt those networks more, while a tree can simply not split on a column. Third, single columns have a meaning. A tree asks about one column at a time, so it can use that meaning directly.

The third reason concerns **rotation**. Rotating the data means replacing the columns by weighted sums of all columns, without losing information. Think of a table with height and weight that is replaced by two mixtures of them. Some learning methods give the same predictions before and after: they are **rotationally invariant**. Logistic regression with an $\ell_2$ penalty is one, because it can rotate its weights in the same way and the penalty does not change. A fully connected network trained by plain gradient descent is another, if its starting weights are drawn from a distribution that rotation does not change. Such a method has no way to know that the original columns were special.

Ng (2004) proved that this has a price. If the target depends on only one of $d$ columns, any rotationally invariant method needs, in the worst case, a number of rows that grows in proportion to $d$. Logistic regression with an $\ell_1$ penalty, which is not invariant, needs a number that grows only with $\log d$. Trees are not covered by that second result, but they are also not invariant. For pixels or embeddings, where single coordinates have little meaning, this advantage disappears.

The program makes a target from 2 of 30 columns: it is 1 when exactly one of the two conditions $x_1>0.3$ and $x_2>-0.2$ holds. The same boosted trees are trained on the original columns and on a random rotation.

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

The test accuracy is 0.9973 on the original columns and 0.6567 after rotation. Both versions contain the same information. After rotation, one simple cut becomes a condition on a mixture of 30 columns, which a tree can only approximate with many small steps.

What about theory for forests? Scornet, Biau and Vert (2015) proved that Breiman's random forests are **consistent**, meaning that the error approaches the best possible one as data grow, when the true function is a sum of functions of single features and under conditions on the size of the trees. A complete theory for general functions is still missing.

**Exercise 9.T1.** A forest of 500 trees has the same validation error as one of 2,000. A colleague suggests trying fewer features per split to make the trees less alike. What does the variance formula predict?

*Solution.* With 500 trees, the term $(1-\rho)\sigma^2/B$ is at most $\sigma^2/500$, so more trees cannot help much. What remains is the floor $\rho\sigma^2$, the bias and the noise in the data. Fewer features per split will lower $\rho$, but may raise $\sigma^2$ and the bias. The formula does not say which effect wins. Compare several values by validation or by the out-of-bag error.

**Exercise 9.T2.** AdaBoost reaches weighted error 0.4 in every round. How many rounds guarantee zero training error on 10,000 rows?

*Solution.* Each round multiplies the bound by $2\sqrt{0.4\cdot0.6}=0.9798$. The training error is a whole number of rows divided by 10,000. If it is below $1/10{,}000$, it must be zero. So we need $0.9798^T< 10^{-4}$. Taking logarithms gives $T>\log(10^4)/(-\log0.9798)=9.210/0.02041\approx451.2$, so 452 rounds are enough. This assumes that the edge 0.1 is available in all rounds, which is unlikely when labels are noisy.

**Exercise 9.T3.** The most important feature of a fraud model, by impurity importance, is `merchant_id`, with 40,000 values. What would you check before reporting this?

*Solution.* First check for the bias toward many values: add a random column with 40,000 values, train again and compare. Then compute permutation importance on held-out rows, or train without `merchant_id` and compare the quality. If it still matters, ask what the model has learned. If the same merchants are in the training and the test data, it may have memorised which ones had fraud. Test on merchants that are not in the training data, if new merchants matter in practice. If the application sees mostly known merchants, use a split by time.

## Implementation laboratory

The first program contains three building blocks. `best_split` finds the best Gini split with the sweep of the first section: sort one feature, move rows one at a time from right to left, and update the class counts. `fit_stump` does the same for squared error, and a short loop turns it into gradient boosting. The last lines repeat the XGBoost numbers computed by hand and measure the out-of-bag share.

One detail in `fit_stump` deserves an explanation. For a group with $n$ residuals and sum $S$, the squared error around the mean is $\sum r^2-S^2/n$. The sum $\sum r^2$ is the same for every cut. So it is enough to minimise $-S_L^2/n_L-S_R^2/n_R$, which needs only running sums. The code first subtracts the mean of all residuals to keep the numbers small.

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

`best_split` finds gain 0.48 at the threshold 5, which separates the classes perfectly. The boosting loop, with learning rate 0.1 and targets $\sin x$ plus noise of standard deviation 0.2, gives these errors:

| Trees | Training error (MSE) | Validation error (MSE) |
|---:|---:|---:|
| 1 | 0.4582 | 0.4846 |
| 10 | 0.1506 | 0.1715 |
| 50 | 0.0563 | 0.0715 |
| 300 | 0.0291 | 0.0455 |

The noise has variance 0.04, so no model can have an expected validation error below 0.04. The training error at 300 trees is below that value: the model has started to fit noise. The leaf values are $\pm0.667$ with gain 0.667, as computed by hand. The measured out-of-bag share is 0.372, close to $e^{-1}=0.368$.

### Fit a weighted classification stump

AdaBoost needs a weak learner that accepts weights and minimises the weighted number of mistakes. This is not the same as the largest Gini gain, so `best_split` is not enough.

A stump has a feature, a threshold and a **polarity**, which says whether the left side is predicted positive or negative. If the left side is positive, the mistakes are the negatives on the left and the positives on the right. The other polarity makes exactly the opposite mistakes, so the two errors add to the total weight. One sweep with running sums of positive and negative weight on the left gives both errors for every threshold.

For example, two positive rows with weights 0.1 and 0.2 have feature value 0, and one negative row with weight 0.7 has value 1. The only cut lies between 0 and 1. With the left side positive the error is 0, and with the left side negative it is 1. The two equal values must stay together, because no threshold separates them. The function also considers predicting one class for all rows. That is the only option when a feature is constant. In the example with a constant feature it predicts negative, since 0.7 is more than 0.3.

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

The full algorithm is short once the weak learner exists. The special cases need care. Let $\epsilon$ be the weighted error of the new classifier.

If $\epsilon\ge1/2$, the vote would be zero or negative, and the program stops. If the weak learner can also return the flipped classifier, an error above $1/2$ never occurs, because the flipped one has error $1-\epsilon$.

If $\epsilon=0$, the formula gives an infinite vote. A classifier that is perfect on all weighted rows would dominate all others, so the program returns it alone. Being perfect on the training rows is no promise about new ones. Other implementations limit the vote to a large finite number.

If the first classifier is already no better than chance, the model has no members. The score is then 0 for every row, and the program predicts positive by convention.

The algorithm is described in [Freund and Schapire, A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting](https://cseweb.ucsd.edu/~yfreund/papers/adaboost.pdf). The tests check the special cases and also the fact found by hand earlier: with one mistake among four rows, that row has weight $1/2$ in the next round.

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

A function that searches thresholds should be tested on a case that you have solved by hand. The first section did one: a node with 6 positives and 4 negatives has Gini impurity 0.48. A cut puts 4 positives on the left and the other 6 rows on the right, with impurity $4/9$. The weighted impurity is $\frac{6}{10}\cdot\frac49=\frac{4}{15}$, and the gain is $0.48-0.267=0.213$.

To test the code, give the four left rows the feature value 0 and the six right rows the value 1. Then only one cut exists and the function must return exactly this gain. The second test gives all rows the same value. No cut exists, and the function must report that.

```python
gini_features = np.array([[0.0]] * 4 + [[1.0]] * 6)
gini_classes = np.array([1] * 6 + [0] * 4)
gini_gain, gini_column, gini_threshold = best_split(gini_features, gini_classes)
assert gini_column == 0 and gini_threshold == 0.0
assert np.isclose(gini_gain, 0.48 - 4 / 15)
assert best_split(np.zeros((10, 1)), gini_classes) == (0.0, None, None)
```

## Interview questions with model answers

**"How does a decision tree choose a split?"** It tries every feature and every threshold between two neighbouring values. For each, it computes how much the impurity falls: the impurity of the node minus the average impurity of the two children, weighted by their sizes. Gini or entropy is used for classes and squared error for numbers. Sorting a feature once lets the algorithm test all its thresholds in one pass.

**"Why is a random forest better than one deep tree?"** A deep tree fits the training data closely, but changes a lot when the data change: low bias, high variance. A forest averages many such trees, which removes much of the variance. Each tree sees a different bootstrap sample, and each split sees only some features. This makes the trees less alike, so the average helps more.

**"Bagging or boosting: what is the difference?"** Bagging trains strong but unstable models independently and averages them to reduce variance. Boosting trains weak models in sequence, each correcting the current errors, and mainly reduces bias. More trees do not make a forest overfit more, but they can do so in boosting, which therefore needs early stopping and a small learning rate.

**"Derive the XGBoost leaf weight."** Approximate the loss to second order. In one leaf with value $w$, the change is $Gw+\frac12Hw^2$, where $G$ and $H$ sum the first and second derivatives over the leaf's rows. Add the penalty $\frac12\lambda w^2$. The derivative $G+(H+\lambda)w$ is zero at $w=-G/(H+\lambda)$.

**"Why can't a tree-based model extrapolate a trend?"** A leaf predicts a constant made from training rows. Every input beyond the training range falls into an edge leaf and gets its constant. If sales grew from 100 to 200 in the training years, a forest will not predict 220 for next year. Predict the change instead of the level, or let a linear model handle the trend and trees the rest.

**"Is impurity-based feature importance reliable?"** Not on its own. It is computed on the training data and favours features with many values. Use permutation importance on held-out data, or Shapley values (Chapter 59). Correlated features share or hide importance in all these methods, and none of them shows cause and effect.

## Hard interview questions with worked answers

Each answer gives the main point first and then the reasons, as in a good spoken answer.

**Q1 (math). "Why does a random forest reduce variance, and why does it sample features at each split?"** If each tree has variance $\sigma^2$ and each pair has correlation $\rho$, the average of $B$ trees has variance

```math
\rho\sigma^2+\frac{1-\rho}{B}\sigma^2 .
```

More trees shrink only the second term. With $\sigma^2=1$, $\rho=0.3$ and $B=50$ the variance is $0.314$, and it can never go below $0.3$. To lower that floor, the trees must be less alike. Bootstrap samples alone are not enough: if one feature is very strong, almost every tree uses it first. Offering only a random part of the features at each split forces some trees to start differently. Each tree becomes a little worse, so the number of features is a compromise. Common starting values are $\sqrt d$ for classification and $d/3$ for regression.

A follow-up is "Can adding trees overfit?". The variance term falls with $B$ and the bias does not change, so the expected squared error does not grow with $B$. The error on one validation set can still move up and down a little by chance. A forest can overfit in another way, through trees that are too deep for noisy data.

**Q2 (stats). "What fraction of the training set does each bootstrap sample miss, and what is the out-of-bag error?"** One draw misses a given row with probability $1-1/n$. All $n$ draws miss it with probability $(1-1/n)^n$, which approaches $e^{-1}\approx0.368$. So each tree has not seen about 37 percent of the rows. The out-of-bag prediction of a row uses only the trees that did not see it, and the out-of-bag error compares these predictions with the true labels. It is a validation estimate with no extra training.

In a forest with $B$ trees, each such prediction averages only about $0.37B$ trees. When $B$ is small, this makes the estimate slightly too high. With several hundred trees the effect is small. The method fails where random cross-validation fails. If one patient has ten rows, some will be in the bootstrap sample when another is out of it, and the estimate is too good. With data ordered in time, it uses the future to predict the past.

**Q3 (math). "Explain gradient boosting as gradient descent in function space. What are the pseudo-residuals for squared loss and for log loss?"** Treat the predictions for the $N$ training rows as $N$ free numbers. Gradient descent changes each one by a small step along $r_i=-\partial\ell(y_i,F)/\partial F$. We need a step also for new inputs, so we fit a tree to the pairs $(x_i,r_i)$ and add a small multiple of it. For $\frac12(y-F)^2$ the pseudo-residual is $y_i-F(x_i)$, the ordinary residual. For log loss with $p_i=\sigma(F(x_i))$ it is $y_i-p_i$. For the absolute loss it is the sign of $y_i-F(x_i)$, so outliers do not dominate.

After the tree is built, its leaf values can be computed again for the true loss. The same recipe works for other losses with a derivative, for example for ranking (Chapters 34 and 79).

**Q4 (math). "Derive the split gain used by XGBoost."** Start from the second-order approximation, with penalty $\gamma$ per leaf and $\frac\lambda2w^2$ per leaf value. One leaf contributes $Gw+\frac12(H+\lambda)w^2+\gamma$. The best value is $w=-G/(H+\lambda)$, and inserting it gives $-\frac12G^2/(H+\lambda)+\gamma$. Before a split there is one leaf with $G=G_L+G_R$ and $H=H_L+H_R$. After it there are two. The old objective minus the new one is

```math
\mathrm{Gain}=\frac12\left[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right]-\gamma .
```

The term $-\gamma$ appears because the split adds one leaf. So $\gamma$ is the least improvement that pays for a split, and $\lambda$ makes leaf values smaller. A good check is to choose $G_L=-1$, $G_R=1$, $H_L=H_R=0.5$ and $\lambda=1$: the gain is $0.667-\gamma$.

**Q5 (depth). "How do learning rate and number of trees interact in boosting?"** A smaller rate needs more trees, very roughly in inverse proportion. It often gives a lower error, because no single tree has much influence. The number of trees should be chosen by early stopping, since too many trees fit noise. In practice, fix a rate such as 0.05, allow many trees, stop when the validation loss no longer improves, and then tune depth, leaf size and sampling.

The program below shows this on one small dataset. The best error is 0.112 with rate 1.0 after 6 trees, 0.058 with rate 0.3 after 25, and 0.056 with rate 0.05 after 161. The step from 1.0 to 0.3 matters much more than the step to 0.05. The code picks the best number of trees on the test rows themselves, which is acceptable to show the curve but not to report final quality.

**Q6 (depth). "How do gradient-boosting libraries handle categorical features and missing values?"** One-hot columns let each split separate only one category, which is slow for many categories. LightGBM sorts the categories at each node by their gradient statistics, sum of $g$ over sum of $h$, and then cuts the sorted list. For squared loss this finds the best two-group split without trying all of them. For other losses it is exact for the second-order approximation, apart from regularisation details.

Another way is to replace a category by the mean target of its rows. A row's own label must not be used, or the label leaks. Use out-of-fold means, or CatBoost's ordered statistics, which use only rows earlier in a random order. Also pull the means of rare categories toward the overall mean.

For missing values, XGBoost and LightGBM try sending all of them left and all of them right, and store the better choice at each split. This lets the model learn from missingness, which is risky if the reason for missing values changes.

**Q7 (stats). "Your most important feature by impurity-based importance is a customer ID. What is happening, and what do you use instead?"** A column with a different value in each row offers a very large number of thresholds. Some reduce the training impurity by luck, and impurity importance counts this as useful. In the program below, a random identifier and a pure noise column each get about 4 percent of the importance, although neither has any effect on the target. Their permutation importance on test rows is about zero.

So first use permutation importance on held-out data. Its weakness is correlated features: if A and B carry the same information, shuffling A changes little, because the model can still use B. Then shuffle both together, or train again without them. An identifier can also be truly predictive, if numbers were given in order of time or by region. In that case find the real cause and use it directly.

**Q8 (stats). "Why can AdaBoost be badly hurt by label noise?"** Its row weights are proportional to $e^{-yF(x)}$. Take a row with a wrong label. The better the model learns the true pattern, the more negative the margin $yF(x)$ becomes, and the weight grows exponentially. At margin $-6$ it is 403 times the weight at margin 0. Later classifiers then work mostly for that row and bend the boundary around it.

With the logistic loss, the influence of a row is at most 1, whatever its margin. This is the loss used by LogitBoost and by gradient boosting with log loss. The two differ in their steps, not in their loss. Limiting the influence helps but does not make the model immune: a wrong label still pulls. More rows per leaf, early stopping and a review of the rows with the largest loss help further.

**Q9 (breadth). "Why do tree ensembles still beat neural networks on many tabular datasets?"** One controlled study (Grinsztajn, Oyallon and Varoquaux, 2022), with training sets of about 10,000 rows, points to three reasons. Table targets often jump, and a split is a jump, while the tested networks preferred smooth functions. Useless columns hurt the networks more. And single columns have meaning, which trees use by asking about one at a time, while a plain fully connected network does not know which directions are special.

There are practical reasons too: trees need no scaling, accept missing values, and train in minutes. Networks are a better choice when text or images are part of the input, when large category embeddings can be learned, or when the data are very large. Pretrained tabular networks such as TabPFN also compete on small tables. The honest answer ends with "I would test both".

**Q10 (breadth). "What are histogram binning and leaf-wise growth, and why do they make LightGBM fast?"** Binning divides each feature once into at most about 255 bins. At a node, one pass adds the gradients into the bins, and only the bin borders are tested. With one million rows there are about 254 candidates per feature, not up to 999,999, and no sorting is needed at the nodes. The histogram of the larger child is the parent's minus that of the smaller child.

Leaf-wise growth always splits the leaf with the largest gain. It is about quality per leaf more than about speed: with the same number of leaves it usually reaches a lower training loss. The tree can become deep and narrow, so limit the number of leaves and set a minimum of rows per leaf. GOSS (fewer rows with small gradients) and EFB (fewer columns) save more work.

**Q11 (depth). "A business partner requires that predicted risk never decreases as income decreases. How do you enforce this in a boosted model?"** Use a monotone constraint, which XGBoost, LightGBM and CatBoost support. When a split on income is tested, it is accepted only if the leaf with lower income has the higher or equal risk value. The values of all later leaves below must respect the same order, so the libraries pass bounds down the tree. Each tree is then monotone in income, and so is their sum. For a probability, the sigmoid keeps the order.

State what is guaranteed: with all *other* inputs fixed, lower income never gives lower risk. This does not mean that people with lower income have higher predicted risk on average, because their other features differ too. The constraint costs some accuracy if the true relation is not monotone. If it is monotone, the constraint can even help, because it removes noise.

**Q12 (depth). "You have 20,000 rows, about 10 percent of labels are wrong, and one week. Random forest or boosted trees?"** Start with the random forest. It needs little tuning, and a wrong label affects only the leaves it falls in, with one vote per tree. Boosting works on the largest errors, and wrong labels are among them. Set a larger minimum leaf size, because fully grown trees store wrong labels.

Then try boosting with log loss, shallow trees, a small rate and early stopping, and compare on rows whose labels were checked by hand. If the validation labels are also wrong, the measured accuracy is misleading: with 10 percent random errors in binary labels, even a perfect model would score about 90 percent. Spending two days of the week on correcting labels may help more than any choice of model.

**Q13 (depth). "How would you make a boosted model of 2,000 trees fast enough for a 5 ms budget?"** Measure first, because looking up features often takes longer than the trees. Then reduce the work. Early stopping with a somewhat larger learning rate may need 500 trees with almost the same quality. Shallower trees shorten each path. CatBoost's symmetric trees and compiled tree libraries evaluate faster. Score rows in batches where the application permits. A cheap first model can also remove easy cases, or a small model can be distilled from the large one. After each change, compare the quality on the same held-out rows and the 99th percentile of the latency under realistic load (Chapter 76).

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

**Exercise 9.1.** A node has 50 samples of class A and 50 of class B. Split 1 gives children (40 A, 10 B) and (10 A, 40 B). Split 2 gives (50 A, 30 B) and (0 A, 20 B). Compare the Gini gains.

*Solution.* The parent has Gini impurity $1-0.5^2-0.5^2=0.5$. In split 1 each child has $1-0.8^2-0.2^2=0.32$. The weighted average is also $0.32$, so the gain is $0.18$. In split 2 the left child has 80 rows with shares $5/8$ and $3/8$, so its impurity is $1-0.391-0.141=0.469$. The right child is pure. The weighted average is $0.8\cdot0.469=0.375$, and the gain is $0.125$. Split 1 is better by Gini, although split 2 has a pure child.

**Exercise 9.2.** Show that the classification error does not fall when both children have the same majority class as the parent, even if the children look purer on average.

*Solution.* Let A be the majority class everywhere. The parent predicts A, so its mistakes are all rows that are not A. Each child also predicts A, so its mistakes are its rows that are not A. Every such row is in exactly one child, so the total number of mistakes stays the same and the gain is zero. The Gini impurity does fall if the class shares differ between the children, because its curve bends downward (it is strictly concave), so the average of two points on the curve lies below the curve.

**Exercise 9.3.** Derive the AdaBoost vote $\alpha_t$ by minimising the exponential loss over $\alpha$.

*Solution.* Correct rows have total weight $1-\epsilon$ and are multiplied by $e^{-\alpha}$. Mistakes have total weight $\epsilon$ and are multiplied by $e^\alpha$. Minimise $Z(\alpha)=(1-\epsilon)e^{-\alpha}+\epsilon e^\alpha$. The derivative is $-(1-\epsilon)e^{-\alpha}+\epsilon e^\alpha$. Set it to zero and multiply by $e^\alpha$: $\epsilon e^{2\alpha}=1-\epsilon$. So $\alpha=\frac12\log\frac{1-\epsilon}{\epsilon}$. The second derivative is $Z(\alpha)$ itself, which is positive, so this is the minimum.

**Exercise 9.4.** For gradient boosting with log loss, what are the pseudo-residuals and the second derivatives? What happens in a leaf that contains one row predicted with probability 0.999?

*Solution.* The pseudo-residual is $y-p$ and the second derivative is $p(1-p)$, here $0.000999$. Without a penalty the leaf value is their ratio. If the label is 1, it is $0.001/0.000999\approx1.001$. If the label is 0, it is $-0.999/0.000999=-1000$. Both steps are too long, and the second is absurd. The second-order approximation is only good near the current prediction, and here the curvature is tiny. With $\lambda=1$ the denominators become $1.000999$, and the steps are $0.001$ and $-0.998$. The setting `min_child_weight` would forbid the leaf altogether if its limit is above $0.000999$.

**Exercise 9.5.** In a random forest with 500 trees, each tree has variance 1 and each pair has correlation 0.3. What is the variance of the forest, and how much would 5,000 trees help?

*Solution.* It is $0.3+0.7/500=0.3014$. With 5,000 trees it is $0.3+0.7/5000=0.30014$. Ten times the cost reduces the variance by less than half a percent. If the correlation could be lowered to 0.2 at the same variance per tree, the result would be $0.2016$, a much larger gain.

**Exercise 9.6.** Why can the validation loss of a boosted model rise after many rounds, while that of a random forest normally does not?

*Solution.* Each boosting round changes the function that is being built. After the real pattern has been learned, the remaining residuals are mostly noise, and the next trees add this noise to the model. In a forest, every new tree is another draw of the same kind, and the average moves toward a fixed limit. The expected squared error therefore does not grow with the number of trees. The loss on one particular validation set can still vary slightly while the average settles.

**Exercise 9.7.** Fix $x^\ast$ and $D$. Show that the expected log loss of an answer $q$ for $y^\ast$ is smallest when $q$ is the posterior predictive. What does a PFN learn if its prior gives zero probability to the true process?

*Solution.* Let $p$ be the true distribution of $y^\ast$ given $x^\ast$ and $D$. Add and subtract $\log p$ inside the expectation:

```math
\mathbb E_p[-\log q]=\mathbb E_p[-\log p]+\mathbb E_p\Big[\log\frac pq\Big]=H(p)+D_{\mathrm{KL}}(p\,\Vert\,q).
```

The first term does not depend on $q$. The second is never negative and is zero only for $q=p$. So $q=p$ is best.

If the true process is outside the prior, the network still learns the posterior predictive *under the prior*. That is the right answer to the wrong question. Its probabilities may be well calibrated on artificial tables and badly calibrated on the real one. A PFN must be checked on held-out real data like any other model.

## Graded practice: from one split to a system decision

These exercises follow the kinds of questions that public interview guides list for tree models: choosing a split, forest against boosting, missing values, overfitting, and writing a tree from scratch. We could not confirm which company asked which question, so none is named. Try each one before you read the solution.

### Warm-up

**Exercise 9.8.** A leaf contains 7 positive and 3 negative training rows. What class does it predict, what probability, and what is its Gini impurity? What probability does Laplace smoothing give?

*Solution.* It predicts positive, with probability $7/10=0.7$. The impurity is $1-0.7^2-0.3^2=0.42$. Laplace smoothing adds one row to each class: $(7+1)/(10+2)=0.667$, slightly closer to one half.

**Exercise 9.9.** You multiply a feature by 1,000, and then you replace another positive feature by its logarithm. How does a decision tree change?

*Solution.* Both changes keep the order of the values, so the same groups of rows can be formed by thresholds. The tree makes the same splits of the training rows, with thresholds on the new scale. Predictions on new rows can differ slightly after the logarithm, if the threshold is placed halfway between two values: the middle of 1 and 100 is 50.5, but the middle of their logarithms corresponds to 10. A nearest-neighbour model or a regularised linear model would change much more.

**Exercise 9.10.** Four training rows have targets 3, 5, 10 and 14, in the order of the only feature. Which first cut does a regression tree choose?

*Solution.* The mean is 8 and the total squared error is $25+9+4+36=74$. Cutting after the first row leaves $0$ on the left. On the right, the mean of 5, 10, 14 is $9.667$ and the error is $40.67$. Cutting after the second row gives means 4 and 12, with errors 2 and 8, so 10 in total. Cutting after the third gives mean 6 on the left with error $9+1+16=26$, and 0 on the right. The middle cut is best, and the error falls from 74 to 10.

**Exercise 9.11.** A boosted model starts from the mean 20 of the targets. The first tree predicts $+6$ for a row, the second $+4$. The learning rate is 0.1. What is the prediction for this row after two trees?

*Solution.* It is $20+0.1\cdot6+0.1\cdot4=21$. A common mistake is to average the trees, as in a forest. In boosting the trees are corrections, so they are added.

**Exercise 9.12.** A depth-3 tree and a stump are used as the weak learners. The target is $x_1x_2$ with both features equal to $-1$ or $+1$, all four combinations equally common. Which can boosting use?

*Solution.* Boosted stumps give a sum $a(x_1)+b(x_2)$. For $x_1=1$ the target is $+1$ or $-1$ depending on $x_2$, and for $x_1=-1$ the signs are reversed. A sum cannot do this: the best stump has gain zero, so the model stays at 0. A tree with two levels can ask about $x_1$ and then $x_2$ and represent the product. Note that a greedy tree sees gain zero at the first split. It succeeds only if it is allowed to make that split, or if small imbalances in real data give it a tiny gain.

**Exercise 9.13.** An AdaBoost round has weighted error 0.2. By which factors do the weights change after normalisation, and what total weight do the mistakes have?

*Solution.* The vote is $\frac12\log4=0.693$, so $e^\alpha=2$. Mistakes are multiplied by 2 and correct rows by $1/2$. The sum is $0.8\cdot\frac12+0.2\cdot2=0.8$. After dividing by $0.8$, the factors are $2.5$ and $0.625$. The mistakes now have weight $0.2\cdot2.5=0.5$, half of the total, as after every round.

### Interview level

**Exercise 9.14.** Training accuracy is 100 percent and test accuracy is 82 percent for a random forest of fully grown trees. Is this overfitting that must be fixed?

*Solution.* Not necessarily. A row is in the bootstrap sample of about 63 percent of the trees. In each of them it usually lies in a pure leaf, so these trees return its own label and win the vote. Training accuracy near 100 percent is therefore normal and says little. Look at the out-of-bag or validation score instead. Then test larger leaves or fewer features per split. If the validation score does not improve, the gap by itself is no problem.

**Exercise 9.15.** For one feature, a node has 6 rows with known values and 2 rows without. With squared loss, $\lambda=1$ and a given threshold, the left side has $G=-6$, $H=3$, the right side has $G=3$, $H=3$, and the missing rows have $G=2$, $H=2$. Which default direction is chosen?

*Solution.* The parent has $G=-1$, $H=8$ and term $1/9=0.111$. With missing rows on the left, the terms are $16/6=2.667$ and $9/4=2.25$, and the gain is $\frac12(2.667+2.25-0.111)=2.403$. With missing rows on the right, they are $36/4=9$ and $25/6=4.167$, and the gain is $\frac12(9+4.167-0.111)=6.528$. Right is the default: the missing rows have positive gradients, like the rows on the right.

**Exercise 9.16.** A boosted model has training log loss 0.10 and validation log loss 0.45. The best validation value was 0.38 at round 120 of 1,000. Name the changes you would try, in order, and explain each.

*Solution.* First use the model from round 120, since later rounds only made validation worse. This costs nothing. Then lower the learning rate, for example from 0.3 to 0.05, and search for the best round again. Next make each tree simpler: smaller depth, more rows per leaf or a larger `min_child_weight`. Then sample rows and columns for each tree. Finally try larger $\lambda$ and $\gamma$. If nothing helps, the cause may be the data: too few rows, wrong labels, or a validation set from a different period. Tuning on the same validation set many times makes its result too good, so keep a separate test set.

**Exercise 9.17.** Rows are sales in 50 shops over two years. A forest has out-of-bag $R^2$ of 0.93, but the predictions for the next month have $R^2$ of 0.60. Give two explanations and a better evaluation.

*Solution.* Here $R^2$ is the share of the target's variance that the model explains. First, neighbouring days of one shop are similar. When a day is out of the bag, the days before and after are usually in it, so the tree has almost seen the answer. In the real task no later day is known. Second, sales may follow a trend, and trees cannot predict beyond the range of the training targets. Evaluate by time: train on the past, predict the following month, move forward and repeat. For the trend, predict the change from last year or last month, or add a linear trend model and let trees learn the remainder.

**Exercise 9.18.** A colleague encodes a `city` column by the average target of each city, computed on all training rows, and then runs cross-validation. The validation score is excellent and production is poor. Explain why, with an example, and correct it.

*Solution.* Take a city with one row in the table and label 1. Its encoding is exactly 1, the label itself. The average was computed before the folds were made, so rows in the validation fold also carry their own labels in the feature. Cross-validation cannot notice this. In production, the encoding cannot contain the unknown label. Correct it by computing the averages inside each training fold only. Within the training fold, use out-of-fold or ordered averages, so that the trees do not learn to trust the leak. Pull rare cities toward the overall mean, and use the overall mean for new cities.

**Exercise 9.19.** Compute how much memory and time a histogram saves. A node has 1,000,000 rows and 100 features, with 255 bins per feature. A bin stores two numbers of 8 bytes. How large are the histograms of a node, and how many candidate cuts are there?

*Solution.* The histograms take $100\cdot255\cdot16=408{,}000$ bytes, about 0.4 MB. There are $100\cdot254=25{,}400$ cuts, against up to $100\cdot999{,}999$, about 100 million, without bins. The pass over the rows remains: 100 million bin additions at the root. A bin number fits in one byte, so the table takes 100 MB, not 800 MB with 8-byte values. If the node is split into 200,000 and 800,000 rows, subtraction needs a pass over only the 200,000 rows of the smaller child.

**Exercise 9.20.** Two features are exact copies of each other. What happens to the predictions, the impurity importance and the permutation importance of a random forest?

*Solution.* Predictions change little, because both copies offer the same cuts. The chance that at least one copy is offered at a split is higher, so the feature is used a little more. The impurity importance is split between them, about half each, so an important feature may fall in the ranking. In permutation importance, shuffling one copy leaves the trees that use the other one intact, so each looks less important than the original. Shuffle both together, or keep only one.

**Exercise 9.21 (coding).** Write a decision tree classifier from scratch. It should use the Gini impurity, a maximum depth and a minimum number of rows per leaf, and return class probabilities.

*Solution.* Clarify first: numeric features without missing values, integer classes from 0. A recursive function stops if the node is pure, too deep or too small. Otherwise it searches the best cut, splits the rows and calls itself on both parts. Sorting once per feature and using cumulative class counts evaluates all cuts of a feature without a new pass. A leaf stores the class shares.

```python
import numpy as np

def g9_build(X, y, classes, depth, min_leaf):
    counts = np.bincount(y, minlength=classes)
    leaf = {"p": counts / len(y)}
    if depth == 0 or len(y) < 2 * min_leaf or counts.max() == len(y):
        return leaf
    n, best = len(y), (1e-12, None, None)
    parent = 1 - ((counts / n) ** 2).sum()
    onehot = np.eye(classes)[y]
    for j in range(X.shape[1]):
        order = np.argsort(X[:, j], kind="stable")
        v = X[order, j]
        left = np.cumsum(onehot[order], axis=0)[:-1]          # class counts left of each cut
        right = counts - left
        nl = np.arange(1, n); nr = n - nl
        child = (nl - (left ** 2).sum(1) / nl + nr - (right ** 2).sum(1) / nr) / n
        gain = np.where((v[1:] > v[:-1]) & (nl >= min_leaf) & (nr >= min_leaf), parent - child, -np.inf)
        i = int(gain.argmax())
        if gain[i] > best[0]:
            best = (gain[i], j, v[i])
    if best[1] is None:
        return leaf
    go_left = X[:, best[1]] <= best[2]
    return {"j": best[1], "t": best[2],
            "l": g9_build(X[go_left], y[go_left], classes, depth - 1, min_leaf),
            "r": g9_build(X[~go_left], y[~go_left], classes, depth - 1, min_leaf)}

def g9_proba(node, X):
    if "p" in node:
        return np.tile(node["p"], (len(X), 1))
    out = np.empty((len(X), len(g9_first_leaf(node))))
    go_left = X[:, node["j"]] <= node["t"]
    out[go_left] = g9_proba(node["l"], X[go_left])
    out[~go_left] = g9_proba(node["r"], X[~go_left])
    return out

def g9_first_leaf(node):
    while "p" not in node:
        node = node["l"]
    return node["p"]

from sklearn.tree import DecisionTreeClassifier
g9_rng = np.random.default_rng(9)
g9_X = g9_rng.uniform(-1, 1, (600, 4))
g9_y = (g9_X[:, 0] > 0.2).astype(int) + (g9_X[:, 1] > 0).astype(int)      # three classes
g9_tree = g9_build(g9_X[:300], g9_y[:300], 3, 4, 3)
g9_acc = (g9_proba(g9_tree, g9_X[300:]).argmax(1) == g9_y[300:]).mean()
g9_ref = DecisionTreeClassifier(max_depth=4, min_samples_leaf=3, random_state=0).fit(g9_X[:300], g9_y[:300])
g9_sk = g9_ref.score(g9_X[300:], g9_y[300:])
print(f"own tree {g9_acc:.3f}, scikit-learn {g9_sk:.3f}")
assert g9_acc > 0.95 and abs(g9_acc - g9_sk) < 0.02
```

The line for `child` uses a shorter form of the weighted impurity. For a child with $n_L$ rows and class counts $c_k$, size times impurity is $n_L(1-\sum_kc_k^2/n_L^2)=n_L-\sum_kc_k^2/n_L$. For $n$ rows and $d$ features, one node costs $O(dn\log n)$ for sorting. The rows at one level of the tree add up to at most $n$, so a tree of depth $D$ costs at most $O(Ddn\log n)$. Interviewers often ask next how to avoid sorting at every node: sort each feature once at the start, or use bins.

**Exercise 9.22 (coding).** Turn the tree into a random forest and compute the out-of-bag accuracy.

*Solution.* Two kinds of randomness are needed: a bootstrap sample per tree and random features per split. To keep the code short, we use scikit-learn's tree, whose `max_features` argument draws the features at each split. For the out-of-bag estimate, add a tree's probabilities only for the rows that are not in its sample.

```python
def g9_forest(X, y, trees, max_features, seed):
    rng = np.random.default_rng(seed)
    n, classes = len(y), y.max() + 1
    votes, seen, model = np.zeros((n, classes)), np.zeros(n), []
    for _ in range(trees):
        rows = rng.integers(0, n, n)
        tree = DecisionTreeClassifier(max_features=max_features, random_state=int(rng.integers(1 << 30)))
        tree.fit(X[rows], y[rows])
        out = np.setdiff1d(np.arange(n), rows)
        # tree.classes_ may miss a class that the bootstrap sample did not contain
        votes[np.ix_(out, tree.classes_)] += tree.predict_proba(X[out])
        seen[out] += 1
        model.append(tree)
    ok = seen > 0
    return model, (votes[ok].argmax(1) == y[ok]).mean()

def g9_forest_predict(model, X, classes):
    total = np.zeros((len(X), classes))
    for tree in model:
        total[:, tree.classes_] += tree.predict_proba(X)
    return total.argmax(1)

g9_noisy = np.where(g9_rng.uniform(size=600) < 0.15, g9_rng.integers(0, 3, 600), g9_y)
g9_model, g9_oob = g9_forest(g9_X[:300], g9_noisy[:300], 200, 2, 1)
g9_test = (g9_forest_predict(g9_model, g9_X[300:], 3) == g9_noisy[300:]).mean()
print(f"forest: out-of-bag accuracy {g9_oob:.3f}, test accuracy {g9_test:.3f}")
assert abs(g9_oob - g9_test) < 0.06
```

Both estimates use 300 rows, so they differ by chance as well. The comment in the code marks a real trap: a rare class can be missing from a bootstrap sample, and the columns of `predict_proba` then no longer match the class numbers.

**Exercise 9.23 (coding).** Write gradient boosting for binary classification with log loss. Use a Newton step in each leaf and early stopping.

*Solution.* The score starts at the log-odds of the base rate. In each round, compute $p=\sigma(F)$, train a tree on $y-p$, and replace each leaf value by the sum of $y-p$ divided by the sum of $p(1-p)$ plus $\lambda$. Keep the round with the smallest validation loss.

```python
from sklearn.tree import DecisionTreeRegressor

def g9_logloss(y, F):
    return np.mean(np.logaddexp(0, F) - y * F)

def g9_boost(X, y, Xv, yv, rate=0.1, depth=3, lam=1.0, rounds=500, patience=30):
    base = np.log(y.mean() / (1 - y.mean()))
    F, Fv = np.full(len(y), base), np.full(len(yv), base)
    trees, best, best_round = [], g9_logloss(yv, Fv), 0
    for m in range(1, rounds + 1):
        p = 1 / (1 + np.exp(-F))
        tree = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=10, random_state=0).fit(X, y - p)
        leaf = tree.apply(X)
        size = tree.tree_.node_count
        value = np.bincount(leaf, y - p, size) / (np.bincount(leaf, p * (1 - p), size) + lam)
        F += rate * value[leaf]
        Fv += rate * value[tree.apply(Xv)]
        trees.append((tree, value))
        loss = g9_logloss(yv, Fv)
        if loss < best:
            best, best_round = loss, m
        elif m - best_round >= patience:
            break
    return base, trees[:best_round], best, g9_logloss(yv, np.full(len(yv), base)), m

g9_Z = g9_rng.standard_normal((1500, 5))
g9_t = (g9_rng.uniform(size=1500) < 1 / (1 + np.exp(-(2 * g9_Z[:, 0] * g9_Z[:, 1] + g9_Z[:, 2])))).astype(float)
g9_base, g9_trees, g9_best, g9_start, g9_stop = g9_boost(g9_Z[:1000], g9_t[:1000], g9_Z[1000:], g9_t[1000:])
print(f"validation log loss: start {g9_start:.3f}, best {g9_best:.3f} after {len(g9_trees)} trees; stopped at {g9_stop}")
assert g9_best < g9_start - 0.1
```

The loss is written as $\log(1+e^F)-yF$. This equals the usual log loss and does not overflow for large scores. The best validation value was used to choose the number of trees, so it is slightly too good as an estimate of quality.

**Exercise 9.24 (debugging).** This function should compute the weighted Gini impurity of a split. For a pure left child with 1 row and a right child with 50 positives and 49 negatives it returns about 0.25. What is wrong?

```python
# fragment
def split_impurity(left, right):
    return (gini(left) + gini(right)) / 2
```

*Solution.* It averages the two children without weights. A child with one row is always pure, so its zero counts for half, and the split looks excellent. The correct value is $\frac{1}{100}\cdot0+\frac{99}{100}\cdot0.49995\approx0.495$, almost no gain. With this error a tree tends to cut off single rows. Weight each child by its share of the rows.

**Exercise 9.25 (debugging).** This boosting loop for squared error does not learn. With `rate=0.1` its training error stays high in every round. With `rate=1` the error jumps up and down. Find the mistake.

```python
# fragment
for m in range(rounds):
    tree = fit_tree(X, y - F)
    trees.append(tree)
    F = rate * tree.predict(X)
```

*Solution.* The last line replaces the prediction. It should add to it: `F += rate * tree.predict(X)`. The model is a sum of all trees, but this code keeps only the last one, multiplied by 0.1. With rate 1 the first round can look perfect: if the tree fits exactly, `F` equals `y`. But the next tree is trained on zeros, so `F` becomes 0 and the error is large again. This repeats, which explains the jumps. When debugging, print the training loss in every round. For squared error, trees with mean values in their leaves and a rate between 0 and 1, it must never increase.

**Exercise 9.26 (design).** A bank wants to predict loan default. It has 400,000 past loans, 120 features, 3 percent defaults, and must explain refusals. Compare logistic regression, a random forest and boosted trees, and describe how you would decide.

*Solution.* Start with the prediction moment: use only information known when the customer applies. Split by time, training on older loans and testing on newer ones, and wait until the outcome of the loans is known. Loans that were refused in the past have no outcome, so the data describe only accepted customers. State this limit.

Logistic regression with grouped features is the baseline, and it is easy to explain. Boosted trees will probably find more structure in 120 mixed features. A forest is a useful check because it needs little tuning. With 400,000 rows and 12,000 defaults there are enough data for all three.

Accuracy is useless here, since predicting "no default" for everyone scores 97 percent. Compare precision and recall at the number of refusals the bank would make, the expected cost, and the calibration of the probabilities (Chapter 11), because interest rates depend on them. If class weights were used in training, correct the probabilities.

For explanations, monotone constraints on income and debt remove behaviour that nobody can defend, and Shapley values show which features moved one score (Chapter 59). Compare error rates between groups of customers. Rules that the law requires stay outside the model. Choose boosted trees only if their gain over logistic regression is stable over several time periods and larger than the cost of explaining and operating them.

**Exercise 9.27 (design).** A shop predicts daily sales for 2,000 products and 300 stores. Sales grow 10 percent per year. Someone proposes one boosted model for each of the 600,000 pairs. What do you recommend?

*Solution.* Each separate model would see only a few hundred days, and new products would have none. One global model can learn shared patterns, such as weekends and promotions, from all pairs. Give it the store, the product group, the price, the calendar, and past sales of the pair, such as the values 7 and 28 days ago and their averages. If the forecast is made 14 days ahead, only values at least 14 days old may be used.

Trees cannot continue the 10 percent growth beyond the training range. Predict the ratio of sales to the recent average of the pair instead of the sales. The model multiplies this ratio by the average at the end, and the average carries the growth.

Compare with simple baselines, for example the sales of the same weekday last week. Evaluate with several cut-off dates, always training before and testing after. If the shop needs to avoid empty shelves, predict a high quantile, such as 0.9, with the quantile loss. Between the extremes of one model and 600,000, test one model per product group and keep it only if it is better on future dates.

The next block recomputes the numbers used in the small examples of this chapter.

```python
def g9_check_examples():
    from math import log, log2, exp, sqrt, isclose as eq
    G = lambda *c: 1 - sum((v / sum(c)) ** 2 for v in c)
    E = lambda *c: -sum(v / sum(c) * log2(v / sum(c)) for v in c if v)
    W = lambda f, *ch: sum(sum(c) * f(*c) for c in ch) / sum(sum(c) for c in ch)
    near = lambda a, b, tol=0.0006: abs(a - b) <= tol
    # trees
    assert near(G(6, 4), 0.48) and near(E(6, 4), 0.971) and near(E(9, 1), 0.469)
    assert near(G(6, 4) - W(G, (4, 0), (2, 4)), 0.213) and near(E(6, 4) - W(E, (4, 0), (2, 4)), 0.420)
    assert near(W(E, (4, 0), (2, 4)), 0.551) and near(E(2, 4), 0.918)
    assert near(W(G, (300, 100), (100, 300)), 0.375) and near(W(G, (200, 400), (200, 0)), 0.333)
    assert near(W(G, (1, 0), (499, 500)), 0.4995, 1e-5) and near(log2(10), 3.322)
    lab = [1, 1, 0, 1, 0, 0]
    sweep = [W(G, *[(sum(s), len(s) - sum(s)) for s in (lab[:i], lab[i:])]) for i in range(1, 6)]
    assert all(near(a, b) for a, b in zip(sweep, [0.4, 0.25, 0.444, 0.25, 0.4]))
    assert near(1e5 * log2(1e5) / 1e6, 1.7, 0.05) and near(81 / 102, 0.794) and 2 ** 29 - 1 > 5e8
    # forests
    assert near((1 - 1 / 10) ** 10, 0.349) and near(exp(-1), 0.368)
    assert near(0.632 ** 10, 0.01, 0.001) and near(0.6 * G(2, 4), 0.267)
    # AdaBoost
    a = 0.5 * log(3); w = [0.25 * exp(a)] + [0.25 * exp(-a)] * 3
    assert near(a, 0.549) and near(sum(w), 0.866) and eq(w[0] / sum(w), 0.5) and eq(w[1] / sum(w), 1 / 6)
    assert near(0.5 * log(9), 1.10, 0.002) and near(0.5 * log(1.5), 0.20, 0.003)
    assert near(exp(6), 403.4, 0.1) and near(1 / (1 + exp(-1)), 0.73, 0.002)
    r = 2 * sqrt(0.24)
    assert near(r ** 100, 0.13, 0.001) and r ** 452 < 1e-4 < r ** 451
    assert near(log(1e4) / -log(r), 451.2, 0.05)
    # gradient boosting
    y = [2, 4, 10, 12]; F = [5, 5, 9, 9]
    assert sum((v - 7) ** 2 for v in y) / 4 == 17 and sum((v - f) ** 2 for v, f in zip(y, F)) / 4 == 5
    assert near(log(3), 1.099) and 0.7 ** 7 < 0.1 < 0.7 ** 6 and 0.9 ** 22 < 0.1 < 0.9 ** 21
    gain = lambda GL, HL, GR, HR, lam: 0.5 * (GL**2 / (HL + lam) + GR**2 / (HR + lam) - (GL + GR)**2 / (HL + HR + lam))
    assert near(gain(-1, 0.5, 1, 0.5, 1), 0.667)
    h = 0.999 * 0.001
    assert near(0.001 / h, 1.001) and near(-0.999 / h, -1000, 0.01) and near(0.001 / (h + 1), 0.001, 1e-5)
    assert near(-0.999 / (h + 1), -0.998, 1e-4)
    assert near(gain(-6, 6, 4, 4, 0), 4.8) and near(gain(-4, 4, 2, 6, 0), 2.133)
    assert near(gain(-7, 4, 7, 4, 0), 12.25) and near(gain(-6, 3, 6, 5, 0), 9.6)
    assert near(gain(-4, 5, 3, 3, 1), 2.403) and near(gain(-6, 3, 5, 5, 1), 6.528)
    assert eq((1 - 0.2) / 0.1, 8) and (1 + 0.5) / 2 == 0.75 and (1 + 0 + 0.5) / 3 == 0.5
    # values from the tables and the practice section
    ratio = lambda f, *ch: (E(*f) - W(E, *ch)) / E(*[sum(c) for c in ch])
    assert near(ratio((6, 4), (4, 0), (2, 4)), 0.433)
    assert near(ratio((6, 4), *[(1, 0)] * 6, *[(0, 1)] * 4), 0.292)
    corr = lambda s2, rho, B: s2 * (rho + (1 - rho) / B)
    assert eq(corr(4, 0.25, 4), 1.75) and near(corr(1, 0.3, 50), 0.314)
    assert all(near(corr(1, r_, B), v) for r_, B, v in
               [(0.3, 10, 0.370), (0.3, 100, 0.307), (0.9, 10, 0.910), (0.9, 100, 0.901)])
    assert near((0.9 + 0.4 + 0.4) / 3, 0.567) and near((1 - 1 / 5) ** 5, 0.328) and near((1 - 1 / 1000) ** 1000, 0.368)
    sse = lambda v: sum((x - sum(v) / len(v)) ** 2 for x in v)
    assert sse(y) == 68 and sse(y[:2]) + sse(y[2:]) == 4
    assert 5 * 19 == 95 and eq(0.5 / (0.5 + 19 * 0.5), 0.05) and near((0 + G(500, 499)) / 2, 0.25)
    assert 4 + 4 + 6 == 14 and 4 / 2 + 4 + 6 / 2 == 9
    z = [3, 5, 10, 14]
    assert sse(z) == 74 and sse(z[:2]) + sse(z[2:]) == 10 and sse(z[:3]) == 26
    assert eq(20 + 0.1 * 6 + 0.1 * 4, 21) and eq(2 / 0.8, 2.5) and eq(0.5 / 0.8, 0.625) and 100 * 254 == 25_400
    # other parts
    assert eq(0.5 * 0.9 / 0.5, 0.9) and eq(0.9 * 0.9 + 0.1 * 0.1, 0.82) and near(1 - 0.95 ** 100, 0.994)
    assert near(0.5 - W(G, (40, 10), (10, 40)), 0.18) and near(0.5 - W(G, (50, 30), (0, 20)), 0.125)
    assert near(0.3 + 0.7 / 500, 0.3014, 1e-9) and near(0.2 + 0.8 / 500, 0.2016, 1e-9)
    assert eq(0.8 * 0.5 + 0.2 * 2, 0.8) and near(99 / 100 * G(50, 49), 0.495) and near(G(50, 49) / 2, 0.25)
    assert near(sum((v - 29 / 3) ** 2 for v in (5, 10, 14)), 40.67, 0.01)
    assert 100 * 255 * 16 == 408_000 and near(8 / 12, 0.667)
    print("small examples of Chapter 9 checked")

g9_check_examples()
```

## Fundamentals and follow-up

### Tree splits and leaf purity

**Fundamentals.** A node has four observations, two positive and two negative. The Gini impurity is $1-\sum_jp_j^2$, where $p_j$ is the fraction of rows in class $j$. Compute it.

**Follow-up.** A split sends one positive row left and the other three rows right. Find its Gini gain and compare it with a split that separates the two classes.

### Worked solutions

**Fundamentals.** Both fractions are $1/2$. The impurity is $1-1/4-1/4=1/2$, the largest possible value for two classes.

**Follow-up.** The left child has one row, so its impurity is zero. The right child has one positive and two negatives, so its impurity is $1-(1/3)^2-(2/3)^2=4/9$. Weighting by size gives $\frac14\cdot0+\frac34\cdot\frac49=\frac13$. The gain is $\frac12-\frac13=\frac16$. A split that separates the classes leaves two pure children and gains the full $\frac12$, three times as much.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS229 (2026)](source:C01). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

MIT 6.867 lectures 12 to 14 ([M12](source:M12), [M13](source:M13), [M14](source:M14)) derive boosting, its relation to margins, and generalization. *The Elements of Statistical Learning*, chapters 9, 10, 15, and 16, covers trees, boosting, random forests, and ensembles in depth. Primary sources: Breiman et al., *Classification and Regression Trees* (1984); Breiman, "Random forests" (Machine Learning, 2001); Freund and Schapire (1997) for AdaBoost; Friedman, "Greedy function approximation: a gradient boosting machine" (Annals of Statistics, 2001); Chen and Guestrin, "XGBoost" (KDD 2016); Ke et al., "LightGBM" (NeurIPS 2017); Strobl et al. (2007) on the bias of impurity importance; and Grinsztajn, Oyallon, and Varoquaux, "Why do tree-based models still outperform deep learning on tabular data?" (NeurIPS 2022). Tabular foundation models: Müller et al., "Transformers can do Bayesian inference" (ICLR 2022); Hollmann et al., "TabPFN: a Transformer that solves small tabular classification problems in a second" (ICLR 2023); Hollmann et al., "Accurate predictions on small data with a tabular foundation model" (Nature 2025).
