# Kernels, support vector machines, nearest neighbours, and naive Bayes

Suppose you must classify a new example using a set of labelled examples. One approach is to draw a boundary and leave as much room as possible between that boundary and the nearest training points. Another is to look up similar examples and use their labels. A third is to ask how likely the observed features would be under each class. These lead to support vector machines, nearest neighbours, and naive Bayes. Each starts with a different question about what the data can tell us.

The chapter assumes dot products, lengths and eigenvalues (Chapter 1), and derivatives (Chapter 2). Everything else is built here, including the Lagrange multipliers used for the support vector machine. Vectors are columns, $N$ is the number of training examples, $d$ is the number of features, and $\Vert v\Vert$ is the ordinary length $\sqrt{v^\top v}$. In the first half of the chapter the two class labels are written $+1$ and $-1$, because then "the prediction has the correct sign" becomes a single product, as we will see.

## Maximum-margin classification

### Distance to a hyperplane

A **linear classifier** computes a score $f(x)=w^\top x+b$ and predicts the sign of the score. The vector $w$ holds one weight per feature and the number $b$ is the **intercept** or bias. The points with score zero form the **decision boundary**. In two dimensions it is a line, in three a plane, and in general it is called a **hyperplane**.

The vector $w$ is perpendicular to the boundary. To see this, take two points $p$ and $q$ on the boundary. Both have score zero, so subtracting the two equations gives $w^\top(p-q)=0$. The difference $p-q$ is a direction along the boundary, and its dot product with $w$ is zero.

How far is a point $x$ from the boundary? Let $p$ be the point of the boundary closest to $x$. We get from $p$ to $x$ by walking perpendicular to the boundary, that is, along the unit vector $w/\Vert w\Vert$. Let $r$ be the signed length of that walk, positive on the side towards which $w$ points:

```math
x=p+r\frac{w}{\Vert w\Vert}.
```

Take the dot product with $w$ and add $b$. On the left we get $f(x)$. On the right, $w^\top p+b=0$ because $p$ is on the boundary, and $w^\top w/\Vert w\Vert=\Vert w\Vert$. So $f(x)=r\Vert w\Vert$, and

```math
r=\frac{w^\top x+b}{\Vert w\Vert}.
```

**Example.** Let $w=(3,4)$ and $b=-5$. Then $\Vert w\Vert=5$. The point $(3,4)$ has the score $9+16-5=20$, so it lies at distance $20/5=4$ on the positive side. The origin has the score $-5$ and lies at distance 1 on the negative side.

Now bring in the label. The product $yf(x)$ is positive exactly when the score has the sign of the label, that is, when the example is classified correctly. This product is called the **functional margin**. It cannot measure confidence by itself. Multiply $w$ and $b$ by 10: the boundary does not move and no prediction changes, yet every functional margin becomes ten times larger. Dividing by $\Vert w\Vert$ removes this freedom. The **geometric margin** $yf(x)/\Vert w\Vert$ is the actual distance of a correctly classified point from the boundary.

### The hard-margin SVM

Call the training set **linearly separable** if some hyperplane puts all positive examples on one side and all negative examples on the other. Usually many hyperplanes do. The **support vector machine** (SVM) chooses the one whose closest training point is as far away as possible. The idea is that a new point will be close to, but not exactly at, the training points, so a boundary with room on both sides makes fewer mistakes when the inputs shift a little.

As written, this is an awkward problem: maximize the smallest of $N$ ratios. The scaling freedom makes it simple. Since multiplying $(w,b)$ by a positive number changes nothing, we may choose the scale at which the closest point has functional margin exactly 1:

```math
\min_i\ y_i(w^\top x_i+b)=1.
```

At this scale the closest point lies at distance $1/\Vert w\Vert$. Making this distance large is the same as making $\Vert w\Vert$ small, and also the same as making $\frac12\Vert w\Vert^2$ small. The square removes the root and the factor $\frac12$ makes the derivative tidy. The **hard-margin SVM** is therefore

```math
\min_{w,b}\ \tfrac12\Vert w\Vert^2\quad\text{subject to}\quad y_i(w^\top x_i+b)\ge1,\ \ i=1,\ldots,N.
```

We wrote $\ge1$ for every point instead of "the smallest equals 1". At the optimum the two agree. If all margins were strictly above 1, we could shrink $w$ and $b$ slightly, still satisfy every constraint, and have a smaller norm. The two lines $f(x)=1$ and $f(x)=-1$ are the edges of the empty strip between the classes. Its full width is $2/\Vert w\Vert$.

**Example with two points.** On a number line, put a negative example at $x=1$ and a positive one at $x=3$. The constraints are $3w+b\ge1$ and $-(w+b)\ge1$. Add them: $2w\ge2$, so $w\ge1$. The smallest norm is at $w=1$. The constraints then say $b\ge-2$ and $b\le-2$, so $b=-2$. The boundary is $x=2$, halfway between the points, and each point is at distance 1.

**Example in the plane.** Put a negative example at $(0,0)$ and positive ones at $(2,0)$ and $(3,3)$. The first two points are 2 apart, so no strip between the classes can be wider than 2. The choice $w=(1,0)$, $b=-1$ reaches width $2/1=2$, so it is optimal. The three functional margins are $1$, $1$ and $3-1=2$. The point $(3,3)$ is strictly outside the strip. Deleting it would not change the answer.

**Is the solution unique?** Yes, when both classes are present. First $w$. Suppose two different weight vectors $w_1$ and $w_2$ were both optimal, so they have the same length. Their average still satisfies every constraint, because each constraint is linear in $(w,b)$. But the average of two different vectors of the same length is shorter than either of them, just as the midpoint of a chord lies inside the circle. That contradicts optimality.

Now $b$, with $w$ fixed. Let $u$ be the smallest value of $w^\top x_i$ among the positive examples and $v$ the largest among the negative ones. The constraints say $b\ge1-u$ and $b\le-1-v$. An interval of choices would remain only if $u-v>2$. But then the gap between the classes is wider than needed. We could multiply $w$ by $2/(u-v)$, which is below 1, center the boundary, and still satisfy all constraints with a smaller norm. So $u-v=2$ at the optimum, and $b$ has one possible value.

The perceptron's mistake bound $(R/\gamma)^2$ in Chapter 7 already suggested that a large margin $\gamma$ makes learning easier. Margin-based generalization bounds make this precise (Chapter 12). A larger margin is not a guarantee, though: it is measured in the units of the features, and rescaling one feature changes which boundary has the largest margin.

### A short introduction to Lagrange multipliers

The next step rewrites the problem in a form that reveals which points matter. It needs one tool, which we first try on the smallest possible problem:

```math
\min_w\ \tfrac12w^2\quad\text{subject to}\quad w\ge1.
```

The answer is clearly $w=1$, with value $\frac12$. Here is how the tool finds it. Replace the hard rule by a price $\alpha\ge0$ per unit of violation. The amount of violation is $1-w$. The **Lagrangian** is the cost plus the price paid:

```math
\mathcal L(w,\alpha)=\tfrac12w^2+\alpha(1-w).
```

For a fixed price, minimize over $w$: the derivative $w-\alpha$ is zero at $w=\alpha$. Substituting gives the best cost at that price, $g(\alpha)=\frac12\alpha^2+\alpha(1-\alpha)=\alpha-\frac12\alpha^2$. This is the **dual function**.

For every price $\alpha\ge0$, $g(\alpha)$ is at most the true optimum. The reason is that for a permitted $w$ the violation $1-w$ is zero or negative, so the Lagrangian is at most the cost, and minimizing over all $w$ can only lower it further. This is **weak duality**. The **dual problem** looks for the best of these lower bounds. Here the derivative $1-\alpha$ is zero at $\alpha=1$, where $g(1)=\frac12$. The lower bound meets the true optimum, and $w=\alpha=1$ is the solution. When the two values are equal we speak of **strong duality**. It holds for a convex quadratic cost with linear constraints whenever some point satisfies the constraints, which covers all the problems in this section.

If the constraint were $w\ge-1$, the unconstrained minimum $w=0$ would already be permitted. The price would then be zero. This is a general rule, called **complementary slackness**: at the optimum, for each constraint, either its price is zero or it holds with equality. In symbols, the product of the price and the slack is zero. A constraint that has room to spare is free of charge.

Four conditions together characterize the optimum of a convex problem of this kind. They are the **Karush–Kuhn–Tucker (KKT) conditions**: the derivative of the Lagrangian with respect to the original variables is zero, the original constraints hold, the prices are not negative, and complementary slackness holds. Chapter 5 treats constrained optimization more generally.

### The dual problem

Now the SVM. Give each of the $N$ constraints a price $\alpha_i\ge0$. The violation of constraint $i$ is $1-y_i(w^\top x_i+b)$, so

```math
\mathcal{L}(w,b,\alpha)=\tfrac12\Vert w\Vert^2+\sum_i\alpha_i\big[1-y_i(w^\top x_i+b)\big].
```

**Step 1: minimize over $w$ and $b$.** Set both derivatives to zero.

```math
\frac{\partial\mathcal{L}}{\partial w}=w-\sum_i\alpha_iy_ix_i=0\ \Longrightarrow\ w=\sum_i\alpha_iy_ix_i,\qquad\frac{\partial\mathcal{L}}{\partial b}=-\sum_i\alpha_iy_i=0.
```

The first says that the weight vector is a weighted sum of the training examples: positive examples push it one way and negative examples the other. The second says that the total push of the two classes is equal.

**Step 2: substitute back.** Look at the terms of $\mathcal L$ one at a time. The first is

```math
\tfrac12\Vert w\Vert^2=\tfrac12\Big(\sum_i\alpha_iy_ix_i\Big)^\top\Big(\sum_j\alpha_jy_jx_j\Big)=\tfrac12\sum_{i,j}\alpha_i\alpha_jy_iy_j\thinspace x_i^\top x_j.
```

The term $-\sum_i\alpha_iy_iw^\top x_i$ is $-w^\top\sum_i\alpha_iy_ix_i=-w^\top w$, which is minus twice the first term. The term $-b\sum_i\alpha_iy_i$ is zero by the second condition. What remains is $\sum_i\alpha_i$. Adding everything, the dual problem is

```math
\max_\alpha\ \sum_i\alpha_i-\tfrac12\sum_{i,j}\alpha_i\alpha_jy_iy_j\thinspace x_i^\top x_j\quad\text{subject to}\quad\alpha_i\ge0,\ \ \sum_i\alpha_iy_i=0.
```

**Step 3: read the solution.** Complementary slackness says $\alpha_i[y_i(w^\top x_i+b)-1]=0$. So $\alpha_i>0$ is possible only for points exactly on the edge of the strip. The points with $\alpha_i>0$ are the **support vectors**. The weight vector is a sum over them alone, and every other training point could be deleted without changing the classifier.

The intercept comes from any support vector $s$. There $y_s(w^\top x_s+b)=1$. Multiply both sides by $y_s$ and use $y_s^2=1$ to get $b=y_s-w^\top x_s$. In practice we average this over the support vectors to reduce rounding error. A new point is classified by the sign of

```math
f(x)=\sum_i\alpha_iy_i\thinspace x_i^\top x+b.
```

**Example, continued.** Take the negative point 1 and the positive point 3 again. The condition $\sum_i\alpha_iy_i=0$ forces both prices to be the same number $a$. The products are $3\cdot3=9$, $1\cdot1=1$ and $3\cdot1=3$, and the mixed product appears twice with a minus sign. So the double sum is $a^2(9+1-6)=4a^2$ and the dual cost is $2a-2a^2$. Its derivative $2-4a$ is zero at $a=\frac12$. Then $w=\frac12\cdot3-\frac12\cdot1=1$ and $b=1-1\cdot3=-2$, as before. The dual value is $1-\frac12=\frac12$, which equals $\frac12w^2$. Strong duality holds.

Two facts make the dual important. The data appear only through dot products $x_i^\top x_j$, which is what will make kernels possible. And the number of unknowns is $N$ instead of $d+1$, which helps when there are more features than examples and hurts when there are many examples.

A useful check follows from Step 3. Multiply each slackness condition out and add: $\sum_i\alpha_i=\sum_i\alpha_iy_iw^\top x_i+b\sum_i\alpha_iy_i=\Vert w\Vert^2$. In the example, $\frac12+\frac12=1=w^2$.

The hard-margin SVM is fragile. It has no solution when the classes overlap, and one mislabelled point near the other class can move the boundary a long way, because only the closest points decide.

### The soft-margin SVM

Let each point break its constraint by some amount $\xi_i\ge0$ (the Greek letter xi), called its **slack**, and charge $C$ per unit of slack:

```math
\min_{w,b,\xi}\ \tfrac12\Vert w\Vert^2+C\sum_i\xi_i\quad\text{subject to}\quad y_i(w^\top x_i+b)\ge1-\xi_i,\ \ \xi_i\ge0.
```

Because slack costs money, the optimum uses as little as possible: $\xi_i=\max(0,1-y_if(x_i))$. The next table shows what the numbers mean for the fixed classifier $f(x)=x-2$.

| Point | Label | Score | Functional margin | Slack | Meaning |
|---|---|---|---|---|---|
| 3.5 | $+1$ | 1.5 | 1.5 | 0 | outside the strip, correct |
| 3.0 | $+1$ | 1.0 | 1.0 | 0 | exactly on the edge |
| 2.5 | $+1$ | 0.5 | 0.5 | 0.5 | inside the strip, still correct |
| 2.0 | $+1$ | 0.0 | 0.0 | 1 | on the decision boundary |
| 1.5 | $+1$ | $-0.5$ | $-0.5$ | 1.5 | wrong side |

So a slack between 0 and 1 is a correct point inside the strip, and a slack above 1 is a training error. The number of training errors is at most $\sum_i\xi_i$.

**What $C$ does.** Put negative examples at 0 and 1, and positive ones at 1.5, 3 and 4. The point 1.5 is an unusual positive example, close to the negative class. Solving the problem for several $C$ gives:

| $C$ | $w$ | Width of the strip | Total slack |
|---|---|---|---|
| 0.5 | 0.667 | 3.0 | 1.667 |
| 2 | 1 | 2.0 | 1.5 |
| 4 | 2 | 1.0 | 1.0 |
| 8 or more | 4 | 0.5 | 0 |

With a small $C$ the classifier accepts some slack and keeps a wide strip. With a large $C$ it squeezes the strip into the narrow gap between 1 and 1.5, which is the hard-margin answer. **Large $C$ means weak regularization**: the training data are fitted closely, with higher variance. Small $C$ means a smoother boundary and more bias. As $C$ tends to zero, the weights go to zero.

**The dual.** Besides $\alpha_i$ for the margin constraint, introduce a price $\mu_i\ge0$ for $\xi_i\ge0$. The Lagrangian gains the terms $C\xi_i-\alpha_i\xi_i-\mu_i\xi_i$. Its derivative with respect to $\xi_i$ must be zero:

```math
C-\alpha_i-\mu_i=0.
```

With this condition all terms containing $\xi_i$ cancel, so the dual cost is the same as before. Only one thing changes. Since $\mu_i=C-\alpha_i$ must not be negative, each price now has a ceiling:

```math
0\le\alpha_i\le C.
```

This is the **box constraint**. It says that no single example may pull on the boundary with more than strength $C$, which is why the soft margin resists outliers.

**Reading the prices.** The two slackness conditions are $\alpha_i[y_if(x_i)-1+\xi_i]=0$ and $\mu_i\xi_i=0$. They give three cases.

| Position of the point | Reason | Price |
|---|---|---|
| outside the strip, $y_if(x_i)>1$ | the margin constraint has room to spare | $\alpha_i=0$ |
| inside the strip or misclassified, $`y_if(x_i)< 1`$ | $\xi_i>0$, so $\mu_i=0$ | $\alpha_i=C$ |
| exactly on the edge, $y_if(x_i)=1$ | neither condition forces an end of the range | $0\le\alpha_i\le C$ |

Support vectors are again the points with $\alpha_i>0$. They now include all points inside the strip and all misclassified ones. To find $b$, use a support vector with $`0< \alpha_i< C`$, because it is known to lie exactly on the edge.

If no such "free" support vector exists, the intercept may not be unique. Take the two points 1 and 3 again with $C=\frac14$. The unconstrained dual solution was $\frac12$, above the ceiling, so both prices are $\frac14$ and $w=\frac14\cdot3-\frac14\cdot1=\frac12$. The slacks are $1-(1.5+b)$ and $1+(0.5+b)$. Their sum is 1 whatever $b$ is, as long as both are nonnegative, that is, for every $b$ between $-1.5$ and $-0.5$. Libraries take the middle, $b=-1$, which puts the boundary at $x=2$.

### Hinge loss and the regularization view

Insert the optimal slack $\xi_i=\max(0,1-y_if(x_i))$ into the cost and the constraints disappear. Divide the cost by $NC$, which does not change the minimizer, and write $\lambda=1/(NC)$:

```math
\min_{w,b}\ \frac{\lambda}{2}\Vert w\Vert^2+\frac1N\sum_i\max\big(0,\thinspace 1-y_if(x_i)\big),\qquad f(x)=w^\top x+b.
```

The function $\max(0,1-m)$ of the margin $m=yf(x)$ is the **hinge loss**. So the soft-margin SVM is ordinary training: an average loss plus an $\ell_2$ penalty, as in ridge or logistic regression. Only the loss is different. Compare the usual losses at a few margins:

| Margin $m$ | 0–1 loss | Hinge $\max(0,1-m)$ | Logistic $\log(1+e^{-m})$ | Exponential $e^{-m}$ | Squared $(1-m)^2$ |
|---|---|---|---|---|---|
| 2 | 0 | 0 | 0.127 | 0.135 | 1 |
| 0.5 | 0 | 0.5 | 0.474 | 0.607 | 0.25 |
| 0 | 1 | 1 | 0.693 | 1 | 1 |
| $-1$ | 1 | 2 | 1.313 | 2.718 | 4 |
| $-5$ | 1 | 6 | 5.007 | 148.4 | 36 |

The **0–1 loss** counts errors. We would like to minimize it, but it is flat almost everywhere with a jump at zero, so derivatives give no direction. The hinge loss lies above it and is convex. It is exactly zero from $m=1$ on, so comfortably correct points contribute nothing. That is where the sparsity in support vectors comes from. The logistic loss is never exactly zero, so every point keeps some influence. The hinge and logistic losses both grow linearly for badly wrong points. The exponential loss of AdaBoost explodes there, so a mislabelled point can dominate it. The squared loss punishes even points that are "too correct": at $m=2$ its loss is 1.

**The subgradient.** The hinge has a corner at $m=1$, where the slope jumps from $-1$ to $0$. For an example with $m< 1$ the gradient of the loss is $-y_ix_i$ with respect to $w$ and $-y_i$ with respect to $b$. For $m>1$ it is zero. At the corner, any slope between the two describes a line that touches the graph and stays below it. Such a slope is called a **subgradient**, and we may choose any of them. Our code chooses zero. A gradient step on one example therefore reads: shrink the weights a little, and if the margin is below 1, also add a multiple of $y_ix_i$.

The perceptron of Chapter 7 uses the loss $\max(0,-m)$: it corrects a point only when it is wrong. The SVM differs in two ways. It also corrects points that are right by less than 1, and it shrinks the weights. Without the shrinking, "less than 1" would mean nothing, because $w$ could simply grow.

### Solving SVMs in practice

**Linear SVM, many examples.** Minimize the hinge form directly. The **Pegasos** method takes one random example at a time and uses the step size $1/(\lambda t)$ at step $t$. Each step costs as much as the number of nonzero features in one example, which suits sparse text data. LIBLINEAR solves the dual by coordinate descent. Both take time roughly linear in the size of the data.

**Kernel SVM.** The dual has $N$ unknowns and an $N\times N$ matrix. **Sequential minimal optimization** (SMO), used by LIBSVM, changes only two prices at a time. Why two? The equation $\sum_i\alpha_iy_i=0$ must stay true. Changing a single price would break it, while two prices can move together so that the sum is kept.

Here is the step for the pair $(i,j)$. Let $E_i=f(x_i)-y_i$ be the current prediction error of example $i$, and let $\eta=x_i^\top x_i+x_j^\top x_j-2x_i^\top x_j=\Vert x_i-x_j\Vert^2$. Along the direction that keeps the sum, the dual cost is a parabola in one variable with curvature $\eta$. Its maximum is at

```math
\alpha_j^{\text{new}}=\alpha_j+\frac{y_j(E_i-E_j)}{\eta},
```

after which $\alpha_j$ is clipped to the range that keeps both prices in the box, and $\alpha_i$ changes by the amount that restores the sum.

Try it on our two points, starting from $\alpha=0$ and $b=0$. All scores are zero, so the positive point 3 has error $-1$ and the negative point 1 has error $+1$. With $j$ the positive point, $\eta=(3-1)^2=4$ and $\alpha_j=0+1\cdot(1-(-1))/4=\frac12$. The other price becomes $\frac12$ as well. One step gives the exact solution. With more points, the steps repeat until all KKT conditions hold up to a tolerance. Chapter 148 derives the step in full, explains how the pair is chosen, and implements it.

A kernel SVM needs between $O(N^2)$ and $O(N^3)$ time in practice. The full matrix needs $O(N^2)$ memory: for $N=10^5$ in double precision that is $8\times10^{10}$ bytes, or 80 GB, so solvers keep only part of it. Beyond about $10^5$ examples one normally uses the approximations described below, or a different model.

**More than two classes.** An SVM separates two classes. **One-versus-rest** trains $K$ classifiers, each separating one class from all others, and predicts the class with the largest score. **One-versus-one** trains a classifier for each of the $K(K-1)/2$ pairs and lets them vote. The second sounds more expensive, but each problem is small. With $K=10$ classes of 1,000 examples and a solver of cubic cost, one-versus-rest needs $10\cdot(10^4)^3=10^{13}$ units of work, while one-versus-one needs $45\cdot(2{,}000)^3=3.6\times10^{11}$, about 28 times less. One-versus-rest has a different weakness: each of its problems is imbalanced, and the scores of separately trained classifiers need not be on the same scale.

A single joint problem is also possible. The **Crammer–Singer** loss for scores $f_1,\ldots,f_K$ and true class $y$ is $`\max(0,1+\max_{j\ne y}f_j-f_y)`$: the true class must beat the best other class by at least 1. With scores $(2,1.5,-1)$ and true class 1 the loss is $1+1.5-2=0.5$, although the prediction is correct.

**Imbalanced classes.** If 1% of the examples are positive, a uniform $C$ lets the many negatives outvote the few positives. Use a larger price for the rare class, $C_+$ and $C_-$, for example inversely proportional to the class counts. Then choose the decision threshold on validation data for the metric that matters (Chapter 11).

**Probabilities.** The score of an SVM is not a probability. **Platt scaling** fits a logistic function $\sigma(af(x)+c)$ to scores computed on data that were not used for training (Chapter 11, and Q10 below).

### Support vector regression

The same ideas apply when the target $y$ is a real number. **Support vector regression** (SVR) chooses a tolerance $\epsilon>0$ and ignores errors smaller than that. Its loss is the **$\epsilon$-insensitive loss**

```math
\max\big(0,\thinspace|y-f(x)|-\epsilon\big).
```

With $\epsilon=0.5$, errors of 0.3, 0.5 and 2 cost 0, 0 and 1.5. Picture a tube of half-width $\epsilon$ around the graph of $f$. Points inside the tube cost nothing. Points outside pay the distance to the tube, not its square, so outliers have limited influence.

**The primal problem.** A target may lie above or below the tube, so there are two slacks, $\xi_i$ for above and $\xi_i^\ast$ for below:

```math
\min\ \tfrac12\Vert w\Vert^2+C\sum_i(\xi_i+\xi_i^\ast)\quad\text{subject to}\quad\begin{aligned}y_i-f(x_i)&\le\epsilon+\xi_i,\cr f(x_i)-y_i&\le\epsilon+\xi_i^\ast,\end{aligned}\quad\xi_i,\xi_i^\ast\ge0.
```

A small norm means a flat function. The problem says: find the flattest function that stays within $\epsilon$ of the targets, and pay $C$ per unit where that fails.

**The dual.** Give the first constraint the price $\alpha_i\ge0$ and the second $\alpha_i^\ast\ge0$, and follow the same steps as before. The derivative with respect to $w$ gives $w=\sum_i(\alpha_i-\alpha_i^\ast)x_i$. The derivative with respect to $b$ gives $\sum_i(\alpha_i-\alpha_i^\ast)=0$. The derivatives with respect to the slacks give the ceilings $\alpha_i\le C$ and $\alpha_i^\ast\le C$. A point cannot be above and below the tube at once, so at most one of its two prices is nonzero. We can then work with one signed number $\beta_i=\alpha_i-\alpha_i^\ast$, whose absolute value is $\alpha_i+\alpha_i^\ast$. Substituting back gives

```math
\max_\beta\ \sum_iy_i\beta_i-\epsilon\sum_i|\beta_i|-\tfrac12\sum_{i,j}\beta_i\beta_j\thinspace x_i^\top x_j\quad\text{subject to}\quad\sum_i\beta_i=0,\ \ |\beta_i|\le C,
```

and the prediction is $f(x)=\sum_i\beta_ix_i^\top x+b$. Complementary slackness gives the same picture as before: $\beta_i=0$ strictly inside the tube, $|\beta_i|=C$ strictly outside, and anything between on the edge. The term $\epsilon\sum_i|\beta_i|$ is an $\ell_1$ penalty, the penalty that produces exact zeros in the lasso (Chapter 7). A wider tube therefore gives fewer support vectors.

**Example.** Two points, $(x,y)=(0,0)$ and $(2,2)$, with $\epsilon=0.5$ and $C$ large. The flattest line that stays inside the tolerance passes through $0+0.5$ at $x=0$ and through $2-0.5$ at $x=2$. Its slope is $(1.5-0.5)/2=0.5$ and its intercept $0.5$. The least-squares line has slope 1: the tube allowed SVR to be flatter. Check with the dual. The sum constraint gives $\beta=(-a,a)$. The cost is $2a-0.5\cdot2a-\frac12a^2\cdot4=a-2a^2$, with maximum at $a=\frac14$. So $w=\frac14\cdot2=0.5$, as found directly.

**Choosing the parameters.** $\epsilon$ is in the units of the target: a good start is the size of error that does not matter, or the noise level. $C$ trades flatness against errors outside the tube. Standardize the target too, or $\epsilon$ and $C$ have no natural scale. Compared with kernel ridge regression, described below, SVR gives a sparse solution and is less sensitive to outliers, but needs an iterative solver and has one more parameter.

### Two relatives: the ν-SVM and the one-class SVM

$C$ is hard to interpret. The **ν-SVM** replaces it by a number $\nu$ between 0 and 1 (the Greek letter nu) with a direct meaning. At the solution, provided the strip has positive width, at most a fraction $\nu$ of the training points lie strictly inside the strip or on the wrong side, and at least a fraction $\nu$ are support vectors. So $\nu=0.1$ says roughly "tolerate up to 10% margin violations". For the right pair of values it gives the same classifier as the ordinary SVM. Not every $\nu$ is possible: with very imbalanced classes the largest feasible value is $2\min(N_+,N_-)/N$.

The **one-class SVM** has no labels at all. It looks for a region that contains most of the data, for detecting anomalies. In the feature space of a kernel, it finds the hyperplane that separates the data from the origin with the largest distance. Again $\nu$ is an upper limit on the fraction of training points left outside and a lower limit on the fraction of support vectors. With an RBF kernel the result is a smooth outline around the dense parts of the data. It is sensitive to the kernel width, and $\nu$ encodes a guess about how contaminated the training data are.

### SVM versus logistic regression

Both are linear classifiers with a convex loss and an $\ell_2$ penalty, and both can use kernels. The differences follow from the losses.

| | SVM (hinge) | Logistic regression |
|---|---|---|
| Points that influence the solution | support vectors only | all points |
| Output | a score, not a probability | an estimate of $P(y=1\mid x)$ |
| With a kernel | sparse, so prediction is cheaper | all $N$ coefficients are normally nonzero |
| Separable data, no regularization | the hard margin has a finite solution | the weights grow without limit |
| Loss | has a corner | smooth, so Newton's method applies |

On separable data the two are closer than they look. Gradient descent on the unregularized logistic loss lets the length of $w$ grow forever, but its direction converges to that of the hard-margin SVM (Chapter 12). In practice, with tuned regularization, their accuracy is usually similar. Choose logistic regression if you need probabilities, easy online updates or many classes. Choose an SVM if you want a kernel with sparse prediction, or if the margin is the natural notion.

## Kernels

### The kernel trick

A linear boundary is often not enough. A standard example is **XOR**. Four points in the plane, $(1,1)$ and $(-1,-1)$ with label $+1$, and $(1,-1)$ and $(-1,1)$ with label $-1$. No line separates them. Add one new feature, the product $x_1x_2$. It equals $+1$ for the first pair and $-1$ for the second, so in the new space a threshold at zero is enough.

In general, choose a **feature map** $\phi$ that turns an input $x$ into a longer vector $\phi(x)$, and fit a linear model on $\phi(x)$. A boundary that is flat in the new space can be curved in the original one. The problem is size: useful feature maps can have millions of coordinates, or infinitely many.

The dual SVM offers a way out. It uses the data only through dot products. So we never need $\phi(x)$ itself, only the numbers

```math
k(x,z)=\langle\phi(x),\phi(z)\rangle.
```

The notation $\langle u,v\rangle$ is the **inner product**, which for ordinary vectors is the dot product $u^\top v$. A function $k$ that computes such an inner product is a **kernel**. The **kernel trick** is to replace every dot product in an algorithm by a kernel that is cheap to evaluate. The classifier becomes $f(x)=\sum_i\alpha_iy_ik(x_i,x)+b$.

The trick does not "project the data" anywhere, and it does not make the model free. It computes the inner product that the projection would have given, without building the projection.

**The polynomial kernel.** For $x,z\in\mathbb{R}^2$ take $k(x,z)=(x^\top z)^2$ and expand:

```math
(x_1z_1+x_2z_2)^2=x_1^2z_1^2+2x_1x_2z_1z_2+x_2^2z_2^2=\phi(x)^\top\phi(z),\qquad\phi(x)=(x_1^2,\ \sqrt2x_1x_2,\ x_2^2).
```

Check with $x=(1,2)$ and $z=(3,1)$. The dot product is $5$ and its square is $25$. The feature vectors are $(1,2\sqrt2,4)$ and $(9,3\sqrt2,1)$, with inner product $9+12+4=25$.

For $k(x,z)=(x^\top z+c)^p$ with $c>0$, the feature space holds all products of features up to degree $p$. There are $\binom{d+p}{p}$ of them. For $d=1000$ and $p=3$ that is about $1.7\times10^8$ coordinates, while the kernel costs one dot product of length 1000 and a cube.

**XOR solved by hand.** Use $k(x,z)=(x^\top z+1)^2$ on the four points. Each point has $x^\top x=2$, so $k(x,x)=9$. Two different points have the dot product $0$ or $-2$, and in both cases $k=1$. The problem looks the same from every point, so try equal prices $\alpha_i=a$. The dual cost is $4a$ minus half of a double sum. In that sum the four diagonal terms give $9a^2$ each. The twelve others give $a^2y_iy_j$. For each point one other point has the same label and two have the opposite one, so its three terms add up to $-a^2$. The double sum is $36a^2-4a^2=32a^2$. The cost $4a-16a^2$ is largest at $a=\frac18$.

The classifier is $f(x)=\frac18\sum_iy_i(x_i^\top x+1)^2$. Write $s=x_1+x_2$ and $t=x_1-x_2$. The positive points contribute $(s+1)^2+(1-s)^2=2s^2+2$, and the negative ones $2t^2+2$. The difference is $2(s^2-t^2)=8x_1x_2$, so

```math
f(x)=x_1x_2.
```

The SVM has found the product feature by itself. All four points have margin exactly 1 and are support vectors.

**The Gaussian or RBF kernel** is $k(x,z)=\exp(-\gamma\Vert x-z\Vert^2)$. It is 1 when the points coincide and falls towards 0 as they move apart. RBF stands for radial basis function: the value depends only on the distance. With $\gamma=\frac12$, points at distances 0, 1, 2 and 3 have the kernel values 1, 0.607, 0.135 and 0.011. Its feature space is infinite-dimensional (Q3 below computes it).

The classifier $\sum_i\alpha_iy_ik(x_i,x)+b$ is then a sum of bumps, one on each support vector, positive or negative according to the label. The parameter $\gamma$ sets their width. It is often written $\gamma=1/(2\ell^2)$, where the **length scale** $\ell$ is the distance over which similarity fades.

**Which way does $\gamma$ go?** A large $\gamma$ gives narrow bumps. Each training point influences only its immediate surroundings, and the model can memorize any labelling of distinct points. A small $\gamma$ gives wide bumps and a smooth, almost linear or quadratic boundary. Some texts write the kernel as $\exp(-\Vert x-z\Vert^2/\gamma)$, and then the direction is reversed. State your convention before you answer.

**A measured example.** Two interleaved half-moons with noise, 400 training points and 4,000 validation points. Each cell shows training accuracy, validation accuracy and the number of support vectors.

| $\gamma$ | $C=0.1$ | $C=1$ | $C=100$ |
|---|---|---|---|
| 0.01 | 0.780 / 0.788 / 400 | 0.840 / 0.837 / 238 | 0.860 / 0.850 / 144 |
| 0.1 | 0.835 / 0.833 / 251 | 0.865 / 0.849 / 165 | 0.900 / 0.901 / 118 |
| 1 | 0.890 / 0.893 / 193 | 0.910 / 0.912 / 116 | 0.905 / 0.910 / 100 |
| 10 | 0.907 / 0.911 / 314 | 0.910 / 0.912 / 170 | 0.932 / 0.872 / 120 |
| 100 | 0.932 / 0.859 / 400 | 0.955 / 0.876 / 356 | 0.995 / 0.853 / 310 |

Read it as a diagnosis chart. At the top left, training and validation accuracy are both low: the model underfits, and raising $\gamma$ or $C$ helps. At the bottom right, training accuracy is 0.995 and validation accuracy 0.853: it overfits, and lowering $\gamma$ or $C$ helps. The good region is a diagonal band, because a smoother kernel can be compensated by a larger $C$. That is why the two are tuned together, on a logarithmic grid. Because we chose the best cell on the validation set, its accuracy is slightly optimistic, and a final test set is needed.

```python
def rbf_grid():
    from sklearn.svm import SVC
    from sklearn.datasets import make_moons
    X, y = make_moons(400, noise=0.3, random_state=0)
    X_val, y_val = make_moons(4000, noise=0.3, random_state=1)
    for gamma in (0.01, 0.1, 1, 10, 100):
        cells = []
        for C in (0.1, 1, 100):
            model = SVC(C=C, gamma=gamma).fit(X, y)
            cells.append(f"{model.score(X, y):.3f} / {model.score(X_val, y_val):.3f} / {len(model.support_)}")
        print(f"gamma={gamma:<5}", "   ".join(cells))
rbf_grid()
```

**Scale the features first.** The kernel depends on raw distances, so a feature measured in large units dominates it. Standardize using the mean and standard deviation of the training set only. A common starting value is $\gamma=1/(d\cdot\text{variance})$. For $d$ standardized features the average squared distance between two random points is $2d$, so with $\gamma=1/d$ the exponent is about $-2$ and the similarities are neither all 0 nor all 1.

Kernels exist for other objects too. The Laplacian kernel $e^{-\gamma\Vert x-z\Vert_1}$ is less smooth, the Matérn family (Chapter 55) lets you choose the smoothness, string kernels count shared substrings, and graph kernels count shared walks or subtree patterns (Chapter 49 explains the Weisfeiler–Lehman relabelling that the subtree version uses). In each case the model is unchanged and only the similarity is new.

### Valid kernels

Not every similarity function is an inner product in some space. The test uses the **Gram matrix**. For points $x_1,\ldots,x_n$ it is the table $K_{ij}=k(x_i,x_j)$.

**Rule.** A function $k$ is a valid kernel exactly when, for every finite set of points, the Gram matrix is symmetric and **positive semidefinite** (PSD). PSD means $c^\top Kc\ge0$ for every vector $c$, or equivalently that no eigenvalue is negative (Chapter 1).

**Why an inner product passes the test.** Suppose $k(x,z)=\langle\phi(x),\phi(z)\rangle$. Then

```math
c^\top Kc=\sum_{i,j}c_ic_j\langle\phi(x_i),\phi(x_j)\rangle=\Big\langle\sum_ic_i\phi(x_i),\sum_jc_j\phi(x_j)\Big\rangle=\Big\Vert\sum_ic_i\phi(x_i)\Big\Vert^2\ge0.
```

A squared length is never negative.

**Why passing the test is enough, for finitely many points.** If $K$ is PSD, its eigendecomposition is $K=U\Lambda U^\top$ with no negative eigenvalues. Let $\Phi=U\Lambda^{1/2}$. Then $\Phi\Phi^\top=K$. So row $i$ of $\Phi$ is a feature vector for point $i$, and the inner products of the rows are the entries of $K$. For example,

```math
K=\begin{bmatrix}1&0.5\cr0.5&1\end{bmatrix}
```

is reproduced by the feature vectors $(1,0)$ and $(0.5,0.866)$, since $0.5^2+0.866^2=1$.

**For infinitely many inputs** the construction is the same in spirit, but the feature vectors are functions. The next section carries it out.

**What goes wrong without the condition.** Take a "similarity" that gives

```math
K=\begin{bmatrix}1&2\cr2&1\end{bmatrix}.
```

Each point is more similar to the other than to itself. With $c=(1,-1)$ we get $c^\top Kc=1-2-2+1=-2$, which would be a negative squared length. Use it in the hard-margin dual with labels $+1$ and $-1$ and equal prices $a$. The cost is $2a-\frac12a^2(1-4+1)=2a+a^2$, which grows without limit. The problem has no solution. With a box constraint a maximum exists, but the problem is no longer concave, so a solver may stop at a poor local solution, and the picture of a margin is lost. The sigmoid function $\tanh(ax^\top z+c)$, which some libraries offer as a kernel, fails the test for many parameter values.

**Building kernels from kernels.** Let $k_1$ and $k_2$ be valid. The following are valid too.

| New kernel | Why |
|---|---|
| $ck_1$ with $c\ge0$ | multiply the features by $\sqrt c$ |
| $k_1+k_2$ | place the two feature vectors one after the other |
| $k_1k_2$ | use all products of one feature from each |
| $g(x)k_1(x,z)g(z)$ for any function $g$ | multiply $\phi(x)$ by the number $g(x)$ |
| $k_1(\psi(x),\psi(z))$ for any map $\psi$ | apply $\psi$ first, for example a neural network |
| $\exp(k_1)$ | the series $1+k_1+k_1^2/2+\cdots$ uses only sums, products and positive factors, and limits of PSD matrices are PSD |

A difference $k_1-k_2$ is not valid in general: $k_2$ may be the larger one.

The RBF kernel follows. Expand $\Vert x-z\Vert^2=\Vert x\Vert^2-2x^\top z+\Vert z\Vert^2$ to get

```math
e^{-\gamma\Vert x-z\Vert^2}=e^{-\gamma\Vert x\Vert^2}\cdot e^{2\gamma x^\top z}\cdot e^{-\gamma\Vert z\Vert^2}.
```

The middle factor is the exponential of a linear kernel. The outer factors have the form $g(x)$ and $g(z)$.

### Reproducing kernel Hilbert spaces and the representer theorem

This section answers two questions. What set of functions does a kernel method search? And why does the answer always look like $\sum_i\beta_ik(x_i,x)$, although the set may be infinite-dimensional?

**The space of functions.** Fix a point $x$ and look at $k(x,\cdot)$, the function that takes any $z$ and returns $k(x,z)$. For the RBF kernel it is a bump centred at $x$. Now take all finite weighted sums of such functions, for example

```math
f=2k(x_1,\cdot)-k(x_2,\cdot).
```

Define the inner product of two bumps to be the kernel value of their centres, $\langle k(x,\cdot),k(z,\cdot)\rangle=k(x,z)$, and extend it to sums by multiplying out. The squared norm of $f=\sum_i\beta_ik(x_i,\cdot)$ is then

```math
\Vert f\Vert^2=\sum_{i,j}\beta_i\beta_jk(x_i,x_j)=\beta^\top K\beta,
```

which is never negative because $K$ is PSD. Finally, include the limits of sequences of such functions that settle down in this norm, so that no holes are left. (If two sums have distance zero in this norm, they are the same function, by the evaluation bound below.) The result is the **reproducing kernel Hilbert space** (RKHS) of $k$, written $\mathcal H$. A Hilbert space is a vector space with an inner product and no holes. This also completes the rule of the previous section: $\phi(x)=k(x,\cdot)$ is a feature map for any PSD function $k$.

**The reproducing property.** Take the inner product of $f=\sum_i\beta_ik(x_i,\cdot)$ with the bump at $x$:

```math
\langle f,k(x,\cdot)\rangle=\sum_i\beta_ik(x_i,x)=f(x).
```

So evaluating a function at a point is itself an inner product. This gives the name.

**What the norm means.** By the Cauchy–Schwarz inequality (Chapter 1), $|f(x)|\le\Vert f\Vert\sqrt{k(x,x)}$, so a function with zero norm is zero everywhere. The same argument for two points gives

```math
|f(x)-f(z)|\le\Vert f\Vert\cdot\Vert\phi(x)-\phi(z)\Vert.
```

A function with small norm cannot change much between two points that the kernel considers similar. Penalizing the norm therefore asks for smoothness, as defined by the kernel.

**Example.** Let $k(x_1,x_1)=k(x_2,x_2)=1$ and $k(x_1,x_2)=0.5$, and take $f=2k(x_1,\cdot)-k(x_2,\cdot)$. Then $f(x_1)=2-0.5=1.5$ and $f(x_2)=1-1=0$. The squared norm is $4\cdot1+1\cdot1-2\cdot2\cdot1\cdot0.5=3$. The bound says $|f(x_1)|\le\sqrt3=1.73$, and indeed $1.5$ is smaller.

**Representer theorem.** Consider the training problem

```math
\min_{f\in\mathcal H}\ \sum_{i=1}^N\ell(y_i,f(x_i))+\lambda\Vert f\Vert^2,\qquad\lambda>0,
```

for any loss $\ell$ that depends on $f$ only through its values at the training points. If a minimizer exists, it has the form $f(x)=\sum_{i=1}^N\beta_ik(x_i,x)$.

*Proof.* The idea is that anything outside the span of the training bumps costs norm and brings nothing.

Step 1. Split any candidate as $`f=f_\parallel+f_\perp`$. The first part is a combination of the $N$ functions $k(x_i,\cdot)$. The second is orthogonal to all of them.

Step 2. The second part is invisible at the training points. By the reproducing property $`f_\perp(x_i)=\langle f_\perp,k(x_i,\cdot)\rangle=0`$. So the loss of $f$ equals the loss of $`f_\parallel`$.

Step 3. The second part costs something. By Pythagoras $`\Vert f\Vert^2=\Vert f_\parallel\Vert^2+\Vert f_\perp\Vert^2`$.

Step 4. If $`f_\perp`$ were not zero, dropping it would keep the loss and lower the penalty, so $f$ would not be a minimizer. Hence $`f_\perp=0`$. $\square$

The proof uses only that the penalty strictly increases with the norm. A search over an infinite-dimensional space has become a search over $N$ numbers. The kernel SVM, kernel ridge regression, the posterior mean of a Gaussian process (Chapter 55) and kernel PCA (Chapter 10) all have this form. An unpenalized intercept may be added; the same proof applies to the penalized part.

**Which coefficients are zero?** The theorem does not say. The loss decides. For a differentiable loss, setting the derivative to zero gives $\beta_i=-\frac{1}{2\lambda}\ell'(y_i,f(x_i))$ (with $K$ invertible): each coefficient is proportional to the slope of the loss at that point. The hinge loss has slope zero beyond the margin, so those coefficients vanish and the solution is sparse. The squared loss has slope zero only for a perfect fit, and the logistic loss never, so kernel ridge regression and **kernel logistic regression** use all the points. The latter gives probabilities in exchange.

### Kernel ridge regression

Ridge regression (Chapter 7) becomes nonlinear with a kernel. Let $y$ be the column of $N$ targets and minimize

```math
\sum_{i=1}^N(y_i-f(x_i))^2+\lambda\Vert f\Vert^2,\qquad\lambda>0.
```

By the representer theorem $f(x)=\sum_j\beta_jk(x_j,x)$. The column of predictions at the training points is $K\beta$, and the squared norm is $\beta^\top K\beta$. So the problem is to minimize $\Vert y-K\beta\Vert^2+\lambda\beta^\top K\beta$ over $\beta$. The gradient (Chapter 2) is

```math
2K(K\beta-y)+2\lambda K\beta=2K\big[(K+\lambda I)\beta-y\big].
```

It is zero if the bracket is zero:

```math
\beta=(K+\lambda I)^{-1}y.
```

The inverse exists because the eigenvalues of $K$ are at least 0 and those of $K+\lambda I$ at least $\lambda>0$. The cost is convex, so this is a minimum. If $K$ is singular, other $\beta$ also solve the equation. Two solutions then differ by a vector $v$ with $Kv=0$, whose function has squared norm $v^\top Kv=0$. They describe the same function.

**Example.** Two training points with $k(x_1,x_2)=0.5$ and $k(x_i,x_i)=1$, targets $1$ and $3$, and $\lambda=0.5$. Then

```math
K+\lambda I=\begin{bmatrix}1.5&0.5\cr0.5&1.5\end{bmatrix},\qquad(K+\lambda I)^{-1}=\frac12\begin{bmatrix}1.5&-0.5\cr-0.5&1.5\end{bmatrix},\qquad\beta=\begin{bmatrix}0\cr2\end{bmatrix}.
```

The predictions at the training points are $K\beta=(1,2)$. The first target is matched and the second is pulled down from 3 to 2. If the kernel is an RBF kernel, the prediction far away from both points is close to 0, because all kernel values vanish there. A kernel model with a local kernel does not extrapolate a trend. Center the targets first, so that "zero" means the average.

**Quick exercise.** Suppose two observations are taken at the same input, their targets are 1 and 3, and the kernel value at this input with itself is 1. Take $\lambda=2$. What prediction does the fitted function make there?

**Solution.** All entries of $K$ equal 1. The two equations are $a+2\beta_1=1$ and $a+2\beta_2=3$ with $a=\beta_1+\beta_2$. Adding them gives $4a=4$, so the prediction is $a=1$. The mean target is 2, and the penalty pulls the prediction towards zero. As a direct check, the cost at this input is $(1-a)^2+(3-a)^2+2a^2$, with derivative $8a-8$.

A new input costs $N$ kernel evaluations. Training by a dense solver costs $O(N^3)$ time and $O(N^2)$ memory. With the linear kernel, $K=XX^\top$ and this is ordinary ridge regression solved through an $N\times N$ system instead of a $d\times d$ one, which is cheaper when $d>N$. Finally, the same formula is the posterior mean of a Gaussian process with kernel $k$ and noise variance $\lambda$ (Chapter 55).

### Scaling kernels: Nyström and random features

With $N=10^6$ the matrix $K$ has $10^{12}$ entries. Two approximations avoid it. Both replace the kernel by an explicit feature vector of moderate length, after which any fast linear method can be used.

**The Nyström method** describes each point by its similarity to a few chosen points. Pick $m$ **landmarks**, with $m$ much smaller than $N$. For a point $x$ let $k_m(x)$ be the column of its $m$ similarities to the landmarks, and let $K_{mm}$ be the table of similarities among the landmarks. We approximate the feature vector $\phi(x)$ by its projection onto the span of the landmarks' feature vectors. As in least squares, the coefficients $c$ of the projection solve the normal equations $K_{mm}c=k_m(x)$. The inner product of two projected vectors is then

```math
k(x,z)\approx k_m(x)^\top K_{mm}^{-1}k_m(z),\qquad K\approx K_{Nm}K_{mm}^{-1}K_{mN},
```

where $K_{Nm}$ is the $N\times m$ table of similarities between all points and the landmarks. The corresponding explicit features are $K_{mm}^{-1/2}k_m(x)$. The cost is $O(Nm^2+m^3)$. If landmarks are redundant, use the pseudoinverse.

*Example.* Points at 0, 1 and 2 on a line, with an RBF kernel for which neighbours at distance 1 have similarity 0.5. At distance 2 the exponent is four times larger, so the similarity is $0.5^4=0.0625$. Use the middle point as the only landmark. Then $k(0,1)$ is reproduced exactly, but $k(0,2)$ is approximated by $0.5\cdot0.5/1=0.25$ and $k(0,0)$ by $0.25$ instead of 1. Points far from every landmark are represented badly. So choose landmarks that cover the data, for example by random sampling or by $K$-means centres.

**Random Fourier features** (Rahimi and Recht, 2007) do not look at the data. They apply to kernels that depend only on the difference $x-z$ and are scaled so that $k(x,x)=1$. **Bochner's theorem** says that a continuous function $k(x-z)$ is a valid kernel of this kind exactly when it is an average of cosine waves over some probability distribution $p$ of frequencies $\omega$:

```math
k(x-z)=\mathbb{E}_{\omega\sim p}\big[\cos(\omega^\top(x-z))\big].
```

For the RBF kernel $e^{-\gamma\Vert x-z\Vert^2}$, $p$ is the Gaussian $\mathcal{N}(0,2\gamma I)$: narrow bumps need high frequencies. An average can be estimated by sampling. We need one more step, because $\cos(\omega^\top(x-z))$ is not yet a product of something about $x$ and something about $z$. The identity $2\cos A\cos B=\cos(A-B)+\cos(A+B)$ with $A=\omega^\top x+c$ and $B=\omega^\top z+c$ gives

```math
2\cos(\omega^\top x+c)\cos(\omega^\top z+c)=\cos(\omega^\top(x-z))+\cos(\omega^\top(x+z)+2c).
```

If the shift $c$ is uniform on $[0,2\pi]$, the last term averages to zero. So sample $D$ frequencies and $D$ shifts once, and use the features

```math
z(x)=\sqrt{\tfrac{2}{D}}\big(\cos(\omega_1^\top x+c_1),\ldots,\cos(\omega_D^\top x+c_D)\big).
```

The dot product $z(x)^\top z(x')$ is then an average of $D$ random terms whose expected value is exactly $k(x,x')$. Its error shrinks like $1/\sqrt D$, so ten times more accuracy needs a hundred times more features. Computing the features costs $O(NDd)$, and one pass of a linear method over them costs $O(ND)$.

| | Nyström | Random Fourier features |
|---|---|---|
| Kernels | any | shift-invariant |
| Uses the training inputs | yes | no |
| Usually needs | fewer features, if the kernel matrix is close to low rank | more features |
| Streaming data | landmarks must be chosen first | features are fixed in advance |

A two-layer neural network whose first layer is random and never trained is exactly a random-feature model. Infinitely wide networks trained by gradient descent behave, in a certain regime, like kernel methods with the so-called neural tangent kernel (Chapter 12). The difference that matters in practice is that ordinary networks learn their features, while a kernel fixes them.

## Nearest-neighbour methods

### The algorithm and its parameters

$k$-nearest neighbours (kNN) has almost no training. It stores the examples. For a new input, called the **query**, it finds the $k$ stored examples closest to it. For classification it predicts the most common label among them. For regression it predicts the average of their targets.

Do not confuse it with $K$-means. kNN is supervised and its $k$ counts neighbours. $K$-means is a clustering method without labels, and its $K$ counts clusters (Chapter 10).

**Cost.** Storing $N$ examples with $d$ features needs $O(Nd)$ memory. One query compares against all of them, which takes $O(Nd)$ time. Picking the $k$ smallest distances takes another $O(N)$ time on average with a partial selection, against $O(N\log N)$ for a full sort. So kNN is cheap to train and expensive to use, the opposite of most models.

**The number of neighbours $k$.** With $k=1$ every training point is its own nearest neighbour, so the training error is zero (unless two identical inputs carry different labels). That tells us nothing about new data. The boundary bends around every noisy point: low bias, high variance. A larger $k$ averages over more neighbours and smooths the boundary, with less variance and more bias. With $k=N$ the prediction is the majority class everywhere. Choose $k$ by cross-validation. With two classes, an odd $k$ avoids tied votes.

**Scale the features.** Distances add up contributions from all features, so the feature with the largest numbers dominates. Take a query with age 30 and income 50,000. Person A has age 31 and income 52,000. Person B has age 60 and income 50,500. The raw distances are about 2,000 to A and 501 to B, so B is "nearer": age hardly counts. Now divide each feature by its standard deviation, say 15 years and 20,000. The distances become $\sqrt{(1/15)^2+0.1^2}=0.12$ to A and $\sqrt{2^2+0.025^2}=2.0$ to B. Irrelevant features do harm as well, because each adds noise to every distance and the method cannot learn to ignore it.

**The distance function.**

| Distance | Formula | When |
|---|---|---|
| Euclidean | $\sqrt{\sum_j(x_j-z_j)^2}$ | the default after standardizing |
| Manhattan | $\sum_j\vert x_j-z_j\vert$ | less dominated by one large difference |
| Cosine | $1-x^\top z/(\Vert x\Vert\Vert z\Vert)$ | direction matters, not length: text, embeddings |
| Hamming | number of positions that differ | categorical or binary features |
| Mahalanobis | $\sqrt{(x-z)^\top\Sigma^{-1}(x-z)}$ | correlated features with covariance $\Sigma$ |

For vectors of length one, Euclidean and cosine distance give the same ranking, since $\Vert a-b\Vert^2=\Vert a\Vert^2+\Vert b\Vert^2-2a^\top b=2-2\cos\theta$. **Metric learning** learns the matrix in the Mahalanobis distance from pairs known to be similar or different. The modern version trains a neural network so that similar items get nearby **embeddings**, and runs nearest-neighbour search on those. That is the basis of image retrieval, face recognition and semantic search (Chapter 34).

**Weighting the votes.** A neighbour at distance 1 should perhaps count more than one at distance 2.5. Suppose the three nearest neighbours have label A at distance 1, B at 2, and B at 2.5. A plain vote gives B, 2 to 1. With weights equal to one over the distance, A gets 1 and B gets $0.5+0.4=0.9$, so A wins. If the distance is zero the weight is infinite, so you need a rule, such as letting exact matches decide alone. For regression, a weighted average with kernel weights,

```math
\hat f(x)=\frac{\sum_ik(x,x_i)y_i}{\sum_ik(x,x_i)},
```

is called the **Nadaraya–Watson** estimator. The attention mechanism of transformers has the same form, with learned similarities (Chapter 16).

**Limits to remember.** kNN regression averages observed targets, so it can never predict above the largest or below the smallest target it has seen: it does not extrapolate. With a rare class, most neighbours belong to the common class even near rare examples, so weight the votes by class or lower the threshold for the rare class. Leave-one-out cross-validation, on the other hand, is nearly free: for each training point, search for its neighbours and skip the point itself.

**A smaller training set.** Points deep inside a class region do not affect the 1-NN boundary. **Condensed** nearest neighbours keeps only a subset that still classifies all training points correctly, which mostly keeps points near the boundary. **Edited** nearest neighbours does the opposite: it removes points whose own neighbours disagree with their label, which cleans noise.

### What nearest neighbours can achieve

The **Bayes error** $R^\ast$ is the lowest error any classifier can reach, given the features. It is not zero when the classes overlap: if inputs like $x$ belong to class 1 in 80% of cases, the best prediction is class 1, and it is wrong 20% of the time.

Cover and Hart (1967) showed that with unlimited data, 1-NN has at most twice the Bayes error. Here is the reason. With enough data the nearest neighbour lies practically at the query. Its label is then an independent draw from the same class probabilities as the query's own label. The prediction is wrong when the two draws differ. In the 80/20 example this has probability $2\cdot0.8\cdot0.2=0.32$, against a Bayes error of $0.2$. The factor is 1.6, below 2.

For $K$ classes the sharper bound is $R^\ast\big(2-\frac{K}{K-1}R^\ast\big)$. If $k$ grows with the data but more slowly, $k\to\infty$ and $k/N\to0$, the error of kNN converges to $R^\ast$ itself. The theory section below proves these statements. They are promises for unlimited data. How much data is needed depends on the dimension.

### The curse of dimensionality

Local methods assume that there are training points near the query. In many dimensions, usually there are none. Three calculations show it.

**A neighbourhood is not small.** Spread data evenly over the unit cube $[0,1]^d$. A smaller cube with side $s$ has volume $s^d$, so to contain a fraction $r$ of the data it needs $s=r^{1/d}$. To hold 1% of the data:

| Dimension $d$ | 1 | 2 | 10 | 100 |
|---|---|---|---|---|
| Side $0.01^{1/d}$ | 0.01 | 0.10 | 0.63 | 0.955 |

In 100 dimensions the "neighbourhood" covers 95.5% of the range of every feature. Seen from the other side, a grid with 10 points per axis needs $10^d$ points.

**The volume is near the surface.** Shrink a ball by 5%. Its volume is multiplied by $0.95^d$. In 100 dimensions that is $0.006$, so 99.4% of the volume lies in the outer 5%. A random point is almost always near the edge, where a neighbourhood sticks out of the data.

**All distances become similar.** The squared distance between two random points is a sum of $d$ terms $T_j=(x_j-z_j)^2$. If the coordinates are independent with the same distribution, the sum has mean $d\thinspace\mathbb E[T]$ and standard deviation $\sqrt{d\thinspace\mathrm{Var}(T)}$. The spread relative to the mean is therefore proportional to $1/\sqrt d$. For uniform coordinates $\mathbb E[T]=\frac16$ and $\mathrm{Var}(T)=\frac7{180}$, which gives a relative spread of $1.18/\sqrt d$ for squared distances. In 100 dimensions that is 12%, and about half of that, 6%, for the distances themselves. In the laboratory, the farthest of 500 random points is 41 times as far away as the nearest for $d=2$, and only 1.12 times for $d=1000$. This argument is for a fixed number of points. If their number grows with $d$, the smallest distance needs a finer analysis.

**Why kNN still works on real data.** Real features are not independent. Photographs of a face under changing light and pose move along a few directions in the space of all pixel values. What counts is this small **intrinsic dimension**, not the number of features, which is called the **ambient dimension**. A good learned representation also makes distances meaningful. So the remedies are to reduce the dimension, to select features, or to learn an embedding.

### Fast search

**KD-trees.** A KD-tree splits the data at the median of one coordinate, then splits each half at the median of another coordinate, and so on. We walk through one search. The seven points are $(2,3),(3,8),(5,5),(6,1),(7,7),(8,2),(9,9)$. Sorted by the first coordinate, the median is $(6,1)$, the root. Its left half has the median $(5,5)$ by the second coordinate, with children $(2,3)$ and $(3,8)$. Its right half has $(7,7)$, with children $(8,2)$ and $(9,9)$.

Search for the point nearest to $(5,2)$. All distances below are squared.

1. At the root, $5< 6$, so go left first. At $(5,5)$, $2< 5$, so go to $(2,3)$. Its distance is $9+1=10$, the best so far.
2. Return to $(5,5)$. Its distance is 9, the new best. Could $(3,8)$, on the other side of the line $x_2=5$, be better? Everything there is at least $(5-2)^2=9$ away. That is not below 9, so skip it.
3. Return to $(6,1)$. Its distance is $1+1=2$, the new best. The other side of the line $x_1=6$ is at least $1$ away. That is below 2, so we must look.
4. On the right, visit $(8,2)$ at distance 9 and $(7,7)$ at 29. The point $(9,9)$ is behind the line $x_2=7$, at least 25 away, so skip it.

The answer is $(6,1)$, after computing 5 of 7 distances. With many points in a few dimensions, a query visits about $\log N$ nodes. In many dimensions the bounds rarely exclude anything and the search visits nearly everything. The rule of thumb is that a KD-tree stops helping at around 20 dimensions. **Ball trees** use spheres instead of boxes and hold out somewhat longer.

**Approximate search.** For embeddings with hundreds of dimensions we accept missing a true neighbour now and then. The usual measure is **recall**: the fraction of true nearest neighbours that the search returns.

**Locality-sensitive hashing** (LSH) gives similar vectors the same hash code. Draw a random hyperplane through the origin and note on which side a vector lies. Two vectors at angle $\theta$ are separated with probability $\theta/\pi$. With 10 hyperplanes, the 10-bit codes agree with probability $(1-\theta/\pi)^{10}$. That is $0.017$ at 60 degrees and $0.001$ at 90 degrees. One table finds few neighbours, but with 100 independent tables the chance that at least one agrees is $0.83$ against $0.09$. More bits remove false candidates, and more tables recover missed ones.

**Inverted files** cluster the vectors and search only the clusters nearest to the query. **HNSW** connects each vector to some of its neighbours and walks through this graph greedily. **Product quantization** compresses vectors into short codes. Chapter 34 introduces these and Chapter 82 builds a vector-search system with them.

### Practice choosing neighbors when the cutoff is tied

Suppose four training inputs are $-1,1,1,4$, in that row order, with labels B, A, B and A. For a query at zero, their squared distances are $1,1,1,16$. With two neighbors, three rows compete for two places. Choose smaller row indices when distances tie. The first two neighbors have one vote each, so use the smaller label in sorted order and predict A. This is a separate choice from resolving the distance tie. State both conventions before coding them.

Selection is the same idea as finding the $k$-th smallest element in an unsorted array. Since NumPy indexes from zero, the cutoff sits at position $k-1$, even when $k$ equals the training-set size. Keep every row strictly below the cutoff. Among rows tied at the cutoff, take the earliest ones until there are $k$ rows. A partition's internal order is unspecified, so use the original row indices to resolve ties.

```python
import numpy as np

def knn_classify(X_train, y_train, query, k):
    if not 1 <= k <= len(X_train):
        raise ValueError("k must be between 1 and the number of training rows")
    distances_squared = np.sum((X_train - query) ** 2, axis=1)
    cutoff = np.partition(distances_squared, k - 1)[k - 1]
    nearer = np.flatnonzero(distances_squared < cutoff)
    tied = np.flatnonzero(distances_squared == cutoff)
    picked = np.concatenate((nearer, tied[:k - len(nearer)]))
    labels, votes = np.unique(y_train[picked], return_counts=True)
    return labels[np.argmax(votes)]

knn_x = np.array([[-1.], [1.], [1.], [4.]])
knn_y = np.array(["B", "A", "B", "A"])
knn_query = np.array([0.])
assert knn_classify(knn_x, knn_y, knn_query, 1) == "B"
assert knn_classify(knn_x, knn_y, knn_query, 2) == "A"
assert knn_classify(knn_x, knn_y, knn_query, 4) == "A"

# Compare against a full sort on inputs with repeated integer coordinates.
knn_rng = np.random.default_rng(814)
for _ in range(50):
    points = knn_rng.integers(-2, 3, size=(12, 2))
    labels = knn_rng.integers(0, 3, size=len(points))
    query = knn_rng.integers(-2, 3, size=2)
    d2 = np.sum((points - query) ** 2, axis=1)
    ordered_rows = np.lexsort((np.arange(len(points)), d2))
    for k in range(1, len(points) + 1):
        votes = np.bincount(labels[ordered_rows[:k]], minlength=3)
        assert knn_classify(points, labels, query, k) == votes.argmax()
```

## Naive Bayes

### The model

The classifiers so far draw a boundary directly. A **generative** classifier first describes how each class produces its data. It needs two things: the **prior** $p(y)$, how common each class is, and the **likelihood** $p(x\mid y)$, how probable the features are within the class. Bayes' theorem then turns them around:

```math
p(y\mid x)=\frac{p(y)\thinspace p(x\mid y)}{p(x)}\ \propto\ p(y)\thinspace p(x\mid y).
```

The sign $\propto$ means "proportional to". The denominator is the same for every class, so we can ignore it when comparing classes, and recover it at the end by making the probabilities add up to 1.

The difficulty is $p(x\mid y)$. With $d$ yes/no features there are $2^d$ possible inputs. For $d=30$ that is over a billion probabilities per class, far more than any dataset could estimate. **Naive Bayes** assumes that the features are **conditionally independent** given the class:

```math
p(x\mid y)=\prod_{j=1}^dp(x_j\mid y).
```

Now each class needs only $d$ separate one-dimensional estimates. The assumption is called naive because it is rarely true. It says that once we know a message is spam, seeing the word "free" tells us nothing more about whether "money" also appears. It does not say that the words are independent overall. Across all messages, "free" makes spam more likely, and spam makes "money" more likely.

A product of hundreds of small numbers becomes too small for floating point. So we add logarithms instead:

```math
\hat y=\arg\max_k\Big[\log p(y=k)+\sum_j\log p(x_j\mid y=k)\Big].
```

Training is counting, in one pass over the data, $O(Nd)$. Classifying one input costs $O(Kd)$ for $K$ classes.

### A spam filter by hand

The vocabulary has four words: free, money, meeting, report. In the training messages, spam contains these words 4, 3, 0 and 1 times, and normal mail 1, 1, 4 and 2 times. Each class has 8 words in total. 40% of messages are spam. We treat a message as a bag of words, in which only the counts matter.

The obvious estimate of $p(\text{free}\mid\text{spam})$ is $4/8$. But then $p(\text{meeting}\mid\text{spam})=0/8=0$, and one occurrence of "meeting" would make the spam probability zero whatever else the message says. The fix is **smoothing**: pretend that we saw every word once more in each class. The spam counts become $5,4,1,2$ with total 12, and the normal counts $2,2,5,3$ with total 12.

*Message "free money meeting".* Multiply the prior by the three word probabilities:

```math
\text{spam: }0.4\cdot\tfrac{5}{12}\cdot\tfrac{4}{12}\cdot\tfrac{1}{12}=\tfrac{8}{1728},\qquad\text{normal: }0.6\cdot\tfrac{2}{12}\cdot\tfrac{2}{12}\cdot\tfrac{5}{12}=\tfrac{12}{1728}.
```

The spam probability is $8/(8+12)=0.40$. The word "meeting" is five times as likely in normal mail and balances the other two. Without smoothing it would have been exactly 0.

*Message "free free money".* Spam gives $0.4\cdot5\cdot5\cdot4=40$ and normal $0.6\cdot2\cdot2\cdot2=4.8$, both over 1728. The spam probability is $40/44.8=0.893$.

### Variants

The way each $p(x_j\mid y)$ is modelled gives the variants.

**Multinomial naive Bayes** is the one we just used. It treats every word as a draw from a class-specific distribution over the vocabulary, $`p(x\mid y=k)\propto\prod_j\theta_{kj}^{x_j}`$, where $x_j$ is the count of word $j$ and $\theta_{kj}$ its probability in class $k$. It is the usual choice for text.

**Bernoulli naive Bayes** records only whether each word is present. Absent words count too, through the factor $1-\theta_{kj}$. It can suit short texts.

**Gaussian naive Bayes** is for continuous features. It gives each feature in each class its own normal distribution $\mathcal N(\mu_{jk},\sigma_{jk}^2)$, with mean and variance estimated from the examples of that class.

**Categorical naive Bayes** counts the values of features such as "colour". Different types can be mixed in one model, because each feature only contributes its own factor.

**Complement naive Bayes** is a variant for text with imbalanced classes. It estimates the word probabilities of each class from all documents *outside* that class and prefers the class whose complement fits the document worst. A rare class then has estimates based on many documents.

### Smoothing

In general, add a pseudo-count $\alpha>0$ to every count:

```math
\hat\theta_{kj}=\frac{n_{kj}+\alpha}{n_k+\alpha V},
```

where $n_{kj}$ is the count of word $j$ in class $k$, $n_k$ the total count in class $k$, and $V$ the size of the vocabulary. The term $\alpha V$ in the denominator makes the probabilities sum to 1. With $\alpha=1$ this is **Laplace smoothing**. Choose $\alpha$ on validation data. With a large vocabulary, $\alpha=1$ is often too much (Exercise 8.4).

Smoothing has a Bayesian meaning. Place a **Dirichlet prior** with all parameters equal to $\alpha$ on the word probabilities (Chapter 3). The posterior is again a Dirichlet distribution, with parameters $n_{kj}+\alpha$, and its mean is exactly the formula above. Its mode, the most probable value, subtracts 1 from each parameter, so the same formula is the *mode* under a prior with parameters $\alpha+1$. Interviewers sometimes ask for this distinction.

Words that never appeared in training for *any* class are different. They are not in the vocabulary, and are normally ignored. N-gram language models have the same zero-count problem (Chapter 33).

### Naive Bayes is a linear classifier

For two classes, compare the posteriors by the logarithm of their ratio, the **log-odds**. Let $\pi_k$ be the prior of class $k$ and $L=\sum_jx_j$ the number of words. The full multinomial likelihood is

```math
p(x\mid y=k,L)=\frac{L!}{\prod_jx_j!}\prod_j\theta_{kj}^{x_j}.
```

The factor in front counts the orders in which the same words could appear. It is the same for both classes, so it cancels in the ratio:

```math
\log\frac{p(y=1\mid x)}{p(y=0\mid x)}=\log\frac{\pi_1}{\pi_0}+\sum_jx_j\log\frac{\theta_{1j}}{\theta_{0j}}.
```

This is an intercept plus a weighted sum of the counts: a linear classifier. In the spam example the weights are $\log\frac52=0.92$ for free, $\log2=0.69$ for money, $\log\frac15=-1.61$ for meeting and $\log\frac23=-0.41$ for report, and the intercept is $\log\frac{0.4}{0.6}=-0.41$. The first message scores $-0.41+0.92+0.69-1.61=-0.41$, so its odds are $e^{-0.41}=0.67=8/12$, as before.

The formula assumes that the message length says nothing about the class. If spam is typically longer, add a term for the length.

Bernoulli naive Bayes is linear too. Word $j$ contributes $\log(\theta_{1j}/\theta_{0j})$ if present and $\log\frac{1-\theta_{1j}}{1-\theta_{0j}}$ if absent. Put the "absent" values of all words into the intercept. The weight of a word is then the difference of the two.

Logistic regression has the same form, $w^\top x+b$. The difference is how the weights are found. Naive Bayes computes each weight from its own word's counts. Logistic regression fits all weights together so that the predictions are right.

### Gaussian naive Bayes, LDA and QDA

Three classical models describe each class by a normal distribution and differ only in the covariance matrix $\Sigma_k$ of class $k$.

| Model | Covariance | Numbers to estimate | Boundary |
|---|---|---|---|
| QDA | a full matrix per class | $Kd(d+1)/2$ | quadratic |
| LDA | one full matrix shared by all classes | $d(d+1)/2$ | linear |
| Gaussian naive Bayes | a diagonal per class | $Kd$ | quadratic |
| the same with shared variances | one shared diagonal | $d$ | linear |

QDA and LDA are quadratic and linear **discriminant analysis**. With $d=20$ features and $K=3$ classes the counts are 630, 210, 60 and 20. More parameters mean less bias and more variance.

**Why shared variances give a linear boundary.** In one dimension, the log-ratio of two normal densities with the same variance $\sigma^2$ is

```math
\frac{(x-\mu_0)^2-(x-\mu_1)^2}{2\sigma^2}=\frac{(\mu_1-\mu_0)\thinspace x}{\sigma^2}+\frac{\mu_0^2-\mu_1^2}{2\sigma^2}.
```

The terms $x^2$ cancel. With different variances they do not, and the boundary is quadratic. The same happens in many dimensions with a shared covariance matrix: the terms $x^\top\Sigma^{-1}x$ cancel. Chapter 148 implements LDA and QDA.

### Why it works despite a false assumption

Suppose the evidence for class 1 is a word that is four times as likely in class 1. With equal priors the odds are 4 and the probability is $4/5=0.8$. Now add two more features that are exact copies of the first. They bring no information, but naive Bayes treats them as new evidence. The odds become $4^3=64$ and the probability $64/65=0.985$. The class is still correct. The confidence is wrong.

This is typical. Correlated features are counted more than once, so the probabilities are pushed towards 0 and 1. If you need probabilities, calibrate them (Chapter 11). Choosing the class needs only the correct order, which often survives (Domingos and Pazzani, 1997). It does not always: if the copied evidence points one way and several separate features point the other way, double counting can change the decision.

The second reason is low variance. Each parameter is a simple count or average, so it is estimated well from little data. Ng and Jordan (2001) compared naive Bayes with logistic regression. Naive Bayes approaches its final error with a number of examples of order $\log d$, while logistic regression needs an order of $d$, but logistic regression has a final error that is at least as low. So naive Bayes often leads on small training sets and logistic regression on large ones.

### Missing features and changed priors

A generative model handles two practical situations with no retraining.

**A missing feature.** Sum the joint probability over all values of the missing feature. Its factor sums to 1, so it disappears from the product. In practice, skip that feature. This is correct if the fact that it is missing is itself unrelated to the class.

**A changed prior.** Suppose the training set was balanced, 50% spam, but in use only 1% of mail is spam. The likelihoods stay the same, so replace the prior. An input with probability 0.9 under the balanced prior has odds 9. The new prior odds are $1/99$, so the new odds are $9/99=0.091$ and the probability is $0.083$. The same correction works for any classifier that gives calibrated probabilities.

### Generative versus discriminative, summarized

| | Naive Bayes, LDA (generative) | Logistic regression (discriminative) | Linear SVM |
|---|---|---|---|
| Models | $p(x\mid y)$ and $p(y)$ | $p(y\mid x)$ | a separating hyperplane |
| Fitted by | counting and averaging | convex optimization of the log-likelihood | convex optimization of the hinge loss |
| Little data | low variance, often better | needs regularization | needs regularization |
| Much data | limited by its assumptions | usually better | similar to logistic regression |
| Probabilities | often overconfident | usually reasonable | none without calibration |
| Missing features | skip the factor | must be filled in | must be filled in |
| New class | estimate that class alone | retrain | retrain |

### Practice with a class whose observed feature does not vary

Gaussian naive Bayes models each feature within each class as a Gaussian, and adds feature log densities because it assumes conditional independence within that class. Suppose the only measured feature is 0 for both examples in class A, and 2 for both examples in class B. The estimated class variances are zero. Substituting these into a Gaussian density would divide by zero. A variance floor is one explicit modeling convention. Use $v=1/4$ for the floor in this example and equal class priors.

For a measurement $x=1.5$, the log score for a class of mean $\mu$ is $\log(1/2)-\frac12\log(2\pi v)-(x-\mu)^2/(2v)$. The log-prior and normalization terms are the same in both classes. The squared distances are $2.25$ and $0.25$. Their difference is 2, so the log odds favor B by $2/(2v)=4$. B's predicted probability is $1/(1+e^{-4})\approx0.982$. A smaller floor would increase confidence even though the data are unchanged. Choose and test the floor on held-out data when the probabilities will be used to make decisions.

## Which of these methods should you use?

| Situation | A sensible first choice | Reason |
|---|---|---|
| Many sparse features, such as text | linear SVM or logistic regression, with naive Bayes as baseline | with $d$ large the classes are often nearly linearly separable |
| Few examples, few features, curved boundary | RBF SVM or Gaussian process | smoothness is a good assumption, and $N$ is small enough |
| Very little training data or time | naive Bayes | low variance, one pass |
| Good embeddings already available | kNN, or a linear model on the embeddings | the representation has done the hard work |
| Classes or examples change every day | kNN | adding an example needs no training |
| Mixed tabular data, thousands of rows or more | gradient-boosted trees (Chapter 9) | no scaling needed, handles interactions |
| Images, audio, long text | a neural network | features must be learned |

An interviewer who asks which classifier to use *in very high dimensions* usually wants this argument: with $d$ much larger than $N$, a linear model already has enough freedom to fit the training data, so use a linear one with strong regularization, and avoid methods based on raw distances.

## Learning theory of kernels, surrogate losses and local methods

This part is more mathematical. It answers five questions that an expert may ask next. What decides how fast a kernel method learns? How many random features are enough? Why does minimizing the hinge loss give a good classifier but not a probability? Why does the nearest-neighbour bound hold? And how fast do local methods learn in $d$ dimensions?

### Mercer's theorem, eigenvalue decay and effective dimension

**From matrices to functions.** A symmetric PSD matrix can be written as $K=\sum_i\mu_iu_iu_i^\top$, with eigenvalues $\mu_i\ge0$ and orthonormal eigenvectors $u_i$ (Chapter 1). A kernel is like a matrix whose rows and columns are indexed by all inputs, and **Mercer's theorem** gives it the same form:

```math
k(x,z)=\sum_{i=1}^\infty\mu_i\thinspace e_i(x)e_i(z),\qquad\mu_1\ge\mu_2\ge\cdots\ge0.
```

The $e_i$ are the **eigenfunctions**: functions that keep their shape when we average them against the kernel, $\int k(x,z)e_i(z)\thinspace d\rho(z)=\mu_ie_i(x)$. Here $\rho$ is the distribution of the inputs, and orthonormal means that $\int e_ie_j\thinspace d\rho$ is 1 for $i=j$ and 0 otherwise. The theorem requires a continuous PSD kernel on a closed bounded set, with $\rho$ giving some mass to every open part of it. The eigenvalues of the matrix $K/n$ from $n$ samples estimate the $\mu_i$.

**What the eigenvalues mean.** The theorem gives an explicit feature map, with coordinates $\sqrt{\mu_i}\thinspace e_i(x)$. A function $f=\sum_ia_ie_i$ has the squared norm

```math
\Vert f\Vert^2=\sum_i\frac{a_i^2}{\mu_i}.
```

(In terms of the features its weights are $a_i/\sqrt{\mu_i}$.) A component along an eigenfunction with a tiny eigenvalue is therefore very expensive. For smooth kernels, the first eigenfunctions vary slowly and later ones oscillate faster and faster. So the kernel prefers slowly varying functions, and the speed at which the eigenvalues fall says how strongly. For the Gaussian RBF kernel they fall faster than any power of $i$. For the Laplace kernel $e^{-\gamma|x-z|}$ on an interval they fall like $i^{-2}$, so rougher functions stay affordable.

**Effective dimension.** How many directions does kernel ridge regression really use? Measure the inputs in the coordinates of the eigenfunctions. In direction $i$, ridge regression multiplies the unregularized estimate by the shrinkage factor

```math
s_i=\frac{\mu_i}{\mu_i+\lambda},
```

the same factor as in ordinary ridge regression (Chapter 7). Here the loss is an average over $n$ examples, so the penalty $\lambda$ corresponds to $n\lambda$ in the earlier matrix formula. If $\mu_i$ is much larger than $\lambda$, the factor is near 1 and the direction is fitted freely. If $\mu_i$ is much smaller, the direction is switched off. The sum of the factors counts the active directions:

```math
d(\lambda)=\sum_i\frac{\mu_i}{\mu_i+\lambda}.
```

This is the **effective dimension**. For eigenvalues $1$, $0.1$, $0.01$ and $\lambda=0.1$ it is $0.909+0.5+0.091=1.5$. A model with infinitely many features can have an effective dimension of 5.

**Bias and variance.** Consider the idealized calculation in which the eigenfunctions behave exactly orthogonally on the sample and the noise has variance $\sigma^2$. In each direction the noise contributes the variance $\sigma^2/n$, multiplied by $s_i^2$. Since $s_i\le1$,

```math
\text{variance}=\frac{\sigma^2}{n}\sum_is_i^2\le\frac{\sigma^2d(\lambda)}{n}.
```

The bias in direction $i$ is the part shrunk away, $(1-s_i)a_i=\frac{\lambda}{\mu_i+\lambda}a_i$. Square it and write $a_i^2=\mu_i\cdot(a_i^2/\mu_i)$:

```math
\text{bias}^2=\sum_i\frac{\lambda^2\mu_i}{(\mu_i+\lambda)^2}\cdot\frac{a_i^2}{\mu_i}\le\frac{\lambda}{4}\sum_i\frac{a_i^2}{\mu_i}=\frac{\lambda}{4}\Vert f\Vert^2,
```

because $\lambda\mu_i/(\mu_i+\lambda)^2\le\frac14$ for all positive numbers (it says $(\mu_i-\lambda)^2\ge0$). So a larger $\lambda$ raises the bias in proportion and lowers the effective dimension. Full proofs for random inputs give the same scales, with extra conditions.

**The learning rate.** Suppose $\mu_i$ falls like $i^{-b}$ with $b>1$. The eigenvalues are larger than $\lambda$ up to about the index $J=\lambda^{-1/b}$. Each of these directions contributes roughly 1, about $J$ in total. Beyond $J$ the terms are about $\mu_i/\lambda$, and the sum $\sum_{i>J}i^{-b}$ is about $J^{1-b}$ up to a constant. Since $\lambda=J^{-b}$, this part is $J^{1-b}/J^{-b}=J$ as well. So $d(\lambda)$ is of order $\lambda^{-1/b}$.

Balance the bias, of order $\lambda$, against the variance, of order $\lambda^{-1/b}/n$. Setting them equal gives $\lambda^{1+1/b}=1/n$, so $\lambda$ and the squared error are of order $n^{-b/(b+1)}$ (Caponnetto and De Vito, 2007, give the precise theorem). For $b=2$ this is $n^{-2/3}$. For very fast decay it approaches $1/n$, the rate of a model with a fixed number of parameters.

```python
import numpy as np, math
from threadpoolctl import threadpool_limits

# Kernel spectra: smoothness of the kernel sets eigenvalue decay and the effective dimension.
def kr_spectra(seed=801, n=800):
    g = np.random.default_rng(seed)
    x = np.sort(g.uniform(0, 1, n)); D = np.abs(x[:, None] - x[None, :])
    for name, K in (('RBF (gamma=10)', np.exp(-10 * D**2)), ('Laplace (gamma=10)', np.exp(-10 * D))):
        mu = np.clip(np.linalg.eigvalsh(K / n)[::-1], 0, None)
        dl = {lam: (mu / (mu + lam)).sum() for lam in (1e-2, 1e-3, 1e-4)}
        print(f'{name:18s}: eigenvalues 1,5,20,80: ' + ', '.join(f'{mu[i]:.1e}' for i in (0, 4, 19, 79)) +
              '; effective dimension at lambda=1e-2,1e-3,1e-4: ' + ', '.join(f'{v:.1f}' for v in dl.values()))
with threadpool_limits(4):
    kr_spectra()
```

Eigenvalues of the normalized Gram matrix of 800 uniform points on $[0,1]$, with $\gamma=10$ for both kernels:

| | $\mu_1$ | $\mu_5$ | $\mu_{20}$ | $\mu_{80}$ |
|---|---|---|---|---|
| RBF | 0.48 | 0.015 | rounding level | rounding level |
| Laplace | 0.19 | 0.067 | 0.0056 | 0.00032 |

| | $d(10^{-2})$ | $d(10^{-3})$ | $d(10^{-4})$ |
|---|---|---|---|
| RBF | 4.7 | 6.3 | 7.6 |
| Laplace | 21.8 | 67.7 | 193.4 |

For the Laplace kernel, each tenfold reduction of $\lambda$ multiplies the effective dimension by about 3. The prediction $\lambda^{-1/2}$ gives $\sqrt{10}=3.16$. For the RBF kernel it barely grows.

The same analysis applies to very wide neural networks in the kernel regime (Chapter 12). The eigenvalues of their tangent kernel are larger for slowly varying functions, which explains why such networks learn those first.

### How many random features are enough

Write $\Delta=x-y$. One random Fourier feature contributes the term $2\cos(\omega^\top x+c)\cos(\omega^\top y+c)$, which we split earlier into

```math
T=\cos(\omega^\top\Delta)+\cos(\omega^\top(x+y)+2c).
```

**Mean.** The second part averages to zero over the random shift $c$, so $\mathbb E[T]=k(\Delta)$. The estimate is unbiased for every $D$.

**Variance.** Use $\cos^2a=\frac12(1+\cos2a)$. The first part has the mean square $\frac12+\frac12k(2\Delta)$, because the average of $\cos(\omega^\top2\Delta)$ is the kernel at $2\Delta$. The second part has the mean square $\frac12$. The product of the two parts averages to zero over $c$. Subtract the squared mean:

```math
\mathrm{Var}(T)=1+\tfrac12k(2\Delta)-k(\Delta)^2.
```

An average of $D$ independent terms has variance $\mathrm{Var}(T)/D$, so the error at one pair of points falls like $1/\sqrt D$.

```python
# Random Fourier features: unbiased with the predicted variance; error falls as 1/sqrt(D).
def kr_rff(seed=802, d=5, gamma=0.5):
    g = np.random.default_rng(seed)
    x, y = g.standard_normal(d) * 0.6, g.standard_normal(d) * 0.6
    k = lambda v: math.exp(-gamma * v @ v); delta = x - y
    var1 = 1 + 0.5 * k(2 * delta) - k(delta) ** 2               # per-feature variance of 2 cos(w.x+b) cos(w.y+b)
    for D in (10, 100, 1000):
        est = []
        for r in range(4000 if D == 1000 else 20000):
            w = g.normal(0, math.sqrt(2 * gamma), (D, d)); b = g.uniform(0, 2 * math.pi, D)
            est.append(2 / D * np.sum(np.cos(w @ x + b) * np.cos(w @ y + b)))
        est = np.array(est)
        print(f'D={D:4d}: mean {est.mean():.4f} (k={k(delta):.4f}), sd {est.std():.4f}, predicted sd {math.sqrt(var1/D):.4f}')
kr_rff()
```

For two points in five dimensions with the true value $k=0.1302$:

| $D$ | Mean of the estimates | Measured standard deviation | Predicted |
|---|---|---|---|
| 10 | 0.1292 | 0.3109 | 0.3136 |
| 100 | 0.1311 | 0.0992 | 0.0992 |
| 1,000 | 0.1301 | 0.0320 | 0.0314 |

**Without the random shift.** Use two features per frequency, $\cos(\omega^\top x)$ and $\sin(\omega^\top x)$. Their contribution to the dot product is $\cos(\omega^\top x)\cos(\omega^\top y)+\sin(\omega^\top x)\sin(\omega^\top y)=\cos(\omega^\top\Delta)$ exactly. The second part of $T$ is gone, and the variance per frequency falls by $\frac12$. But each frequency now uses two coordinates. For the same total width $D$ there are $D/2$ frequencies, and the variance is $(1+k(2\Delta)-2k(\Delta)^2)/D$. The difference from the shifted version is $(\frac12k(2\Delta)-k(\Delta)^2)/D$. For the Gaussian kernel $k(2\Delta)=k(\Delta)^4$, so the difference is negative, and the paired version is better at every distance.

**All pairs at once.** For the largest error over all pairs of points in a region of diameter $R$ to be below $\epsilon$, Rahimi and Recht (2007) show that a number of features of order $(d/\epsilon^2)\log(\sigma_pR/\epsilon)$ is enough, where $\sigma_p^2$ is the mean squared length of the frequencies. For prediction, less is needed. For kernel ridge regression, under standard conditions, a number of features of order $\sqrt n\log n$ already keeps the $1/\sqrt n$ learning rate of the exact kernel (Rudi and Rosasco, 2017). For $n=10^6$ that means thousands of features, not a million. Nyström has comparable results (Rudi, Camoriano and Rosasco, 2015). Methods that sample the landmarks or frequencies according to their importance can come down to about $d(\lambda)$ features, up to logarithms. Plain uniform sampling does not have this guarantee in general.

### Surrogate losses and classification calibration

We want few errors, the 0–1 loss, but we minimize the hinge, logistic or exponential loss instead. A loss used in this way is a **surrogate**. When is that justified?

**One input at a time.** Fix $x$ and let $\eta=P(y=1\mid x)$. If the score there is $f$, the loss is $\varphi(f)$ when $y=1$ and $\varphi(-f)$ when $y=-1$. The expected loss is

```math
H(f)=\eta\varphi(f)+(1-\eta)\varphi(-f).
```

With unlimited data and a flexible model, training would find the $f$ that minimizes $H$ at every input. We want its sign to be the correct one: positive if $\eta>\frac12$, negative if $\eta<\frac12$. A loss for which this holds, with every score of the wrong sign strictly worse, is called **classification-calibrated**.

**The best score for each loss.**

*Hinge.* For $f$ between $-1$ and $1$, $H(f)=\eta(1-f)+(1-\eta)(1+f)=1-(2\eta-1)f$. This is a straight line. If $\eta>\frac12$ it falls until $f=1$. Beyond that the first term is zero and the second grows, so the minimum is at $f=1$. If $\eta<\frac12$ it is at $f=-1$.

*Logistic.* $H'(f)=-\frac{\eta}{1+e^f}+\frac{1-\eta}{1+e^{-f}}$. Multiply by $1+e^f$, and note that $\frac{1+e^f}{1+e^{-f}}=e^f$. The condition is $e^f=\eta/(1-\eta)$, so $f$ is the log-odds.

*Exponential.* $-\eta e^{-f}+(1-\eta)e^f=0$ gives $e^{2f}=\eta/(1-\eta)$: half the log-odds.

*Squared hinge.* On $[-1,1]$, $-2\eta(1-f)+2(1-\eta)(1+f)=0$ gives $f=2\eta-1$.

```python
# Surrogate losses: the pointwise minimiser of the conditional risk for each loss.
def kr_surrogates():
    from scipy.optimize import minimize_scalar
    losses = {'hinge': lambda m: max(0.0, 1 - m), 'logistic': lambda m: math.log1p(math.exp(-m)),
              'exponential': lambda m: math.exp(-m), 'squared hinge': lambda m: max(0.0, 1 - m) ** 2}
    for eta in (0.6, 0.75, 0.9):
        row = []
        for name, phi in losses.items():
            res = minimize_scalar(lambda f: eta * phi(f) + (1 - eta) * phi(-f), bounds=(-10, 10), method='bounded',
                                  options={'xatol': 1e-10})
            row.append(f'{name} {res.x:+.4f}')
        print(f'eta={eta}: ' + ', '.join(row) + f'; logit {math.log(eta/(1-eta)):+.4f}, half-logit {0.5*math.log(eta/(1-eta)):+.4f}, 2eta-1 {2*eta-1:+.4f}')
kr_surrogates()
```

| $\eta$ | Hinge | Logistic | Exponential | Squared hinge |
|---|---|---|---|---|
| 0.6 | $+1$ | 0.405 | 0.203 | 0.2 |
| 0.75 | $+1$ | 1.099 | 0.549 | 0.5 |
| 0.9 | $+1$ | 2.197 | 1.099 | 0.8 |

All four have the correct sign. The last three can be turned back into $\eta$. The hinge cannot: it gives $+1$ for $\eta=0.6$ and for $\eta=0.9$. **The hinge loss learns the decision, not the probability.** That is why SVM scores need a separate calibration step.

**The theorem.** Bartlett, Jordan and McAuliffe (2006) proved that a convex $\varphi$ is classification-calibrated exactly when it is differentiable at 0 with $\varphi'(0)<0$. In words: at the boundary, the loss must push the score towards the correct side. The hinge has its corner at 1, not at 0, so it passes. The perceptron loss $\max(0,-m)$ has its corner at 0 and fails: the useless score $f=0$ has loss zero for every $\eta$.

**How much does a small surrogate error guarantee?** Let $\theta=|2\eta-1|$. Predicting the wrong class at $x$ costs exactly $\theta$ extra errors per example: $\max(\eta,1-\eta)-\min(\eta,1-\eta)$. For a convex loss of this kind, the best score that does not have the correct sign is $f=0$. So the smallest surrogate excess of a wrong decision is $\psi(\theta)=H(0)-\min_fH(f)$. Computing it:

| Loss | $H(0)$ | $\min H$ | $\psi(\theta)$ |
|---|---|---|---|
| Hinge | 1 | $1-\theta$ | $\theta$ |
| Exponential | 1 | $2\sqrt{\eta(1-\eta)}=\sqrt{1-\theta^2}$ | $1-\sqrt{1-\theta^2}$ |
| Logistic | $\log2$ | entropy of $\eta$ | about $\theta^2/2$ for small $\theta$ |

Averaging over $x$, and using that $\psi$ is convex (Jensen's inequality, Chapter 3), gives for every classifier $f$

```math
\psi\big(R(f)-R^\ast\big)\le R_\varphi(f)-R_\varphi^\ast,
```

where $R$ is the error rate, $R_\varphi$ the expected surrogate loss, and the star marks the best possible value. If the surrogate excess is $0.01$, the hinge guarantees an excess error rate of at most $0.01$, and the logistic loss about $\sqrt{0.02}=0.14$. These are worst-case guarantees over all distributions and do not say that the hinge performs better in practice.

With more than two classes, softmax cross-entropy is calibrated, but some natural hinge losses are not (Tewari and Bartlett, 2007). The Crammer–Singer loss can fail when no class has a probability above one half.

### Why nearest neighbours work, and how fast

**The Cover–Hart bound, with proof.** We treat two classes first. Assume that $\eta(x)=P(y=1\mid x)$ is a continuous function.

*Step 1: the neighbour comes close.* Take a query $x$ where the data have positive probability in every small ball, which holds for almost every query. Let $p$ be the probability of a ball of radius $\epsilon$ around $x$. The chance that all $n$ training inputs miss it is $(1-p)^n$, which tends to zero. This is true for every $\epsilon$, so the distance to the nearest neighbour tends to zero.

*Step 2: its label is a fresh draw.* Given the inputs, the query's label and the neighbour's label are independent, with probabilities $\eta(x)$ and $\eta$ at the neighbour's position. By continuity the two probabilities agree in the limit.

*Step 3: the error at one query.* The prediction is wrong when one label is 1 and the other is not. That has probability $\eta(1-\eta)+(1-\eta)\eta=2\eta(1-\eta)$.

*Step 4: compare with the Bayes error.* The Bayes error at $x$ is $r=\min(\eta,1-\eta)$. Since one of $\eta$ and $1-\eta$ is $r$ and the other is $1-r$, the 1-NN error at $x$ is $2r(1-r)$.

*Step 5: average over all queries.* The Bayes error is $R^\ast=\mathbb E[r]$. The mean of a square is at least the square of the mean, $\mathbb E[r^2]\ge(\mathbb E[r])^2$. So

```math
R_{\text{1-NN}}=2\big(\mathbb E[r]-\mathbb E[r^2]\big)\le2R^\ast(1-R^\ast)\le2R^\ast.\qquad\square
```

Equality holds when $r$ is the same everywhere.

**Several classes.** Two draws from the class probabilities $p_1,\ldots,p_K$ agree with probability $\sum_jp_j^2$, so the error is $1-\sum_jp_j^2$. Let $r=1-\max_jp_j$. The largest class contributes $(1-r)^2$. The other $K-1$ probabilities sum to $r$, and their squares sum to at least $r^2/(K-1)$, with equality when they are equal. So the error is at most $1-(1-r)^2-\frac{r^2}{K-1}=2r-\frac{K}{K-1}r^2$. Averaging as in Step 5 gives the bound $R^\ast(2-\frac{K}{K-1}R^\ast)$.

**Consistency.** One neighbour is not enough to reach the Bayes error, because a single label is noisy. **Stone's theorem** (1977) says that kNN with $k\to\infty$ and $k/n\to0$ reaches $R^\ast$ for every distribution on $\mathbb R^d$, with a suitable rule for ties. The first condition averages out the noise. The second keeps the neighbourhood small.

**How fast? The rate for regression.** Suppose the density of inputs is not close to zero around the query, and the target function does not change by more than a constant times the distance (it is **Lipschitz**).

*Radius.* A ball of radius $\rho$ in $d$ dimensions has volume proportional to $\rho^d$, so it contains about $n\rho^d$ points. To contain $k$ points it needs $\rho$ of order $(k/n)^{1/d}$.

*Bias.* Inside this ball the function differs from its value at the query by at most a constant times $\rho$. The squared bias is of order $(k/n)^{2/d}$.

*Variance.* An average of $k$ independent noise terms has variance $\sigma^2/k$.

*Balance.* Set $(k/n)^{2/d}=1/k$. Then $k^{(d+2)/d}=n^{2/d}$, so $k$ is of order $n^{2/(d+2)}$, and the squared error is of order

```math
\frac1k=n^{-2/(d+2)}.
```

No method can do better than this order for all Lipschitz functions (Stone, 1982; Györfi and others, 2002). This is the curse of dimensionality as a rate. To halve the squared error, multiply the data by $2^{(d+2)/2}$:

| Dimension | 1 | 8 | 100 |
|---|---|---|---|
| Factor of data to halve the error | 2.8 | 32 | $2^{51}\approx2\times10^{15}$ |

To escape, a method must assume more: a smoother function (the kernel rates above), a small intrinsic dimension (which then replaces $d$ in the exponent), or a structure such as additivity or sparsity.

```python
# 1-NN error against the Cover-Hart limit, and kNN regression rates in 1 and 8 dimensions.
from scipy.spatial import cKDTree
def kr_knn(seed=803):
    g = np.random.default_rng(seed)
    eta = lambda x: 0.5 + 0.4 * np.sin(3 * x[:, 0])             # P(y=1|x) on [0,1]^2
    Xt = g.uniform(0, 1, (200000, 2)); et = eta(Xt)
    bayes = np.mean(np.minimum(et, 1 - et)); limit = np.mean(2 * et * (1 - et))
    for n in (100, 1000, 10000, 100000):
        X = g.uniform(0, 1, (n, 2)); y = g.uniform(size=n) < eta(X)
        yt = g.uniform(size=len(Xt)) < et
        _, idx = cKDTree(X).query(Xt[:50000])
        print(f'1-NN, n={n:6d}: error {np.mean(y[idx] != yt[:50000]):.4f}; '
              f'limit E[2 eta(1-eta)] {limit:.4f}; Bayes {bayes:.4f}; Cover-Hart bound 2R*(1-R*) {2*bayes*(1-bayes):.4f}')
    for d in (1, 8):
        f = lambda x: np.sin(2 * x.sum(1) / math.sqrt(d))
        errs = []
        for n in (1000, 8000, 64000):
            X = g.uniform(0, 1, (n, d)); y = f(X) + 0.3 * g.standard_normal(n)
            Q = g.uniform(0, 1, (4000, d)); k = max(1, int(round(n ** (2 / (d + 2)))))
            _, idx = cKDTree(X).query(Q, k=k)
            pred = y[idx].mean(1) if k > 1 else y[idx]
            errs.append(np.mean((pred - f(Q)) ** 2))
        slope = math.log(errs[2] / errs[0]) / math.log(64)
        print(f'kNN regression, d={d}: MSE at n=1000,8000,64000: ' + ', '.join(f'{e:.5f}' for e in errs) +
              f'; fitted exponent {slope:.3f} (theory -2/(d+2) = {-2/(d+2):.3f})')
kr_knn()
```

The first experiment uses $\eta(x)=0.5+0.4\sin(3x_1)$ on the unit square. The Bayes error is 0.2348, the predicted 1-NN limit $\mathbb E[2\eta(1-\eta)]$ is 0.3326, and the Cover–Hart bound is 0.3593.

| Training points | 100 | 1,000 | 10,000 | 100,000 |
|---|---|---|---|---|
| 1-NN error | 0.3108 | 0.3341 | 0.3374 | 0.3330 |

The error settles at the predicted limit, well above the Bayes error. A thousand times more data do not help. The lower value at $n=100$ comes from one random training set.

The second experiment is kNN regression with $k=n^{2/(d+2)}$.

| | $n=1{,}000$ | $n=8{,}000$ | $n=64{,}000$ | Measured exponent | Theory |
|---|---|---|---|---|---|
| $d=1$ | 0.00141 | 0.00017 | 0.00005 | $-0.791$ | $-0.667$ |
| $d=8$ | 0.04700 | 0.02532 | 0.01505 | $-0.274$ | $-0.200$ |

In one dimension the error falls by a factor of 27, and in eight dimensions by a factor of 3. Both are a little faster than the theory, which covers the worst Lipschitz function. The function here is smoother. That is our reading of the gap and we did not test it separately.

**Exercise 8.T1.** Two kernels give the same training error. At the chosen $\lambda$ one has effective dimension 15 and the other 400, with $n=2000$. Which do you expect to generalize better, and what does that rely on? **Solution.** The variance bound $\sigma^2d(\lambda)/n$ is about 27 times smaller for the first. If the target is smooth in the sense of the first kernel, so that its norm is small there, the first should do better. If the target is rough, the first kernel has a large bias and the answer can reverse. The training error alone does not settle it, so compare on validation data.

**Exercise 8.T2.** A team trains an SVM and reports "probabilities" by passing its scores through a sigmoid with slope 1. What is wrong, and what is the fix? **Solution.** A sigmoid with slope 1 turns log-odds into a probability. The hinge loss does not estimate log-odds: its best score is $\pm1$ whatever $\eta$ is. Fit the slope and intercept on held-out scores (Platt scaling), fit a monotone function (isotonic regression), or train with the logistic loss.

**Exercise 8.T3.** With a million training points, does 1-NN reach the Bayes error? **Solution.** No. Its limit is $\mathbb E[2\eta(1-\eta)]$, which equals the Bayes error only if $\eta$ is 0, $\frac12$ or 1 at almost every input. To reach the Bayes error $k$ must grow with $n$, more slowly than $n$. How soon the limit is near depends on the dimension.

## Implementation laboratory

The script has four parts: a linear SVM trained with Pegasos, kernel ridge regression with and without random features, distance concentration, and multinomial naive Bayes. In the SVM the intercept is treated as the weight of a constant feature, so it is penalized too. That is simpler but slightly different from the standard problem.

```python
import numpy as np
rng = np.random.default_rng(0)

# Linear SVM by stochastic subgradient descent on the hinge loss (Pegasos).
N = 400
X = np.vstack([rng.normal([2, 2], 1.0, (N // 2, 2)), rng.normal([-2, -2], 1.0, (N // 2, 2))])
y = np.r_[np.ones(N // 2), -np.ones(N // 2)]
Xb = np.column_stack([X, np.ones(N)])          # bias as a feature (penalized here, for brevity)
lam, w = 0.01, np.zeros(3)
for t in range(1, 20001):
    i = rng.integers(N); eta = 1 / (lam * t)
    margin = y[i] * (w @ Xb[i])
    w = (1 - eta * lam) * w + (eta * y[i] * Xb[i] if margin < 1 else 0)
print("train accuracy:", (np.sign(Xb @ w) == y).mean(), " margin width 2/||w||:", 2 / np.linalg.norm(w[:2]))

# Kernel ridge regression with an RBF kernel, and its random-Fourier-feature approximation.
def rbf(A, B, gamma):
    d2 = (A**2).sum(1)[:, None] + (B**2).sum(1)[None, :] - 2 * A @ B.T
    return np.exp(-gamma * d2)
Xr = rng.uniform(-3, 3, (300, 1)); yr = np.sin(2 * Xr[:, 0]) + 0.1 * rng.standard_normal(300)
Xt = np.linspace(-3, 3, 200)[:, None]
gamma, lam = 2.0, 1e-2
beta = np.linalg.solve(rbf(Xr, Xr, gamma) + lam * np.eye(300), yr)
pred_exact = rbf(Xt, Xr, gamma) @ beta
D = 2000
W = rng.normal(0, np.sqrt(2 * gamma), (1, D)); c = rng.uniform(0, 2 * np.pi, D)
Z = lambda A: np.sqrt(2 / D) * np.cos(A @ W + c)
Zr = Z(Xr)
wf = np.linalg.solve(Zr.T @ Zr + lam * np.eye(D), Zr.T @ yr)
pred_rff = Z(Xt) @ wf
print("max |exact - RFF| =", np.abs(pred_exact - pred_rff).max(),
      " kernel approx error =", np.abs(Zr[:5] @ Zr[:5].T - rbf(Xr[:5], Xr[:5], gamma)).max())

# Distance concentration: relative spread of distances shrinks like 1/sqrt(d).
for d in [2, 10, 100, 1000]:
    P = rng.random((500, d)); q = rng.random(d)
    dist = np.linalg.norm(P - q, axis=1)
    print(d, round(dist.std() / dist.mean(), 4), round(dist.max() / dist.min(), 3))

# Multinomial naive Bayes with Laplace smoothing on toy count data.
V = 6
docs = np.array([[3, 0, 1, 0, 0, 0], [2, 1, 0, 0, 0, 0], [0, 0, 0, 2, 3, 1], [0, 1, 0, 3, 1, 2]])
labels = np.array([0, 0, 1, 1]); alpha = 1.0
log_prior = np.log(np.bincount(labels) / len(labels))
counts = np.array([docs[labels == k].sum(0) for k in range(2)])
log_theta = np.log((counts + alpha) / (counts.sum(1, keepdims=True) + alpha * V))
test = np.array([1, 0, 0, 0, 0, 1])           # contains word 5, never seen in class 0
scores = log_prior + test @ log_theta.T
print("class scores:", scores, "-> predicted", scores.argmax())
```

The SVM classifies 99.75% of its two well-separated training clouds correctly, with a strip of width 1.85. Exact kernel ridge regression and its version with 2,000 random features differ by at most 0.011 over the whole interval, although single kernel values are off by up to 0.026.

| Dimension | Standard deviation / mean of the distances | Farthest / nearest |
|---|---|---|
| 2 | 0.463 | 41.1 |
| 10 | 0.175 | 3.10 |
| 100 | 0.055 | 1.34 |
| 1,000 | 0.018 | 1.12 |

From 10 to 1,000 dimensions the relative spread falls by a factor of 9.7, close to the $\sqrt{100}=10$ predicted. The naive Bayes scores are $-4.03$ for class 0 and $-5.20$ for class 1, so class 0 wins, although the test document contains a word never seen in class 0. Without smoothing, that word would have excluded it.

## Check the classifier's intercept and Gaussian scores

For a linear SVM with mean hinge loss, write $m_i=y_i(x_i^\top w+b)$ for the signed margin. If $m_i<1$, the hinge term $1-m_i$ contributes $-y_ix_i$ to the derivative with respect to the weight vector and $-y_i$ to the derivative with respect to the intercept. If $m_i>1$, both contributions vanish. At $m_i=1$ the implementation below chooses zero, one valid subgradient. The slope penalty $\lambda\Vert w\Vert^2/2$ adds $\lambda w$ to the slope gradient. It adds nothing to the intercept gradient.

For two training pairs $(x,y)=(0,-1)$ and $(2,1)$, start at $w=b=0$. Both margins are zero, so the slope derivative is $(0-2)/2=-1$ and the intercept derivative is $(1-1)/2=0$. One step of size 0.1 gives $w=0.1$ and leaves $b=0$. With more steps an unpenalized intercept can move the separating line away from the origin. This fixture uses the mean loss so duplicating the full batch leaves its updates unchanged.

```python
import numpy as np

def train_linear_hinge(X, y, penalty, step_size, steps):
    weight = np.zeros(X.shape[1])
    bias = 0.0
    for _ in range(steps):
        active = y * (X @ weight + bias) < 1
        score_gradient = -y * active / len(y)
        weight -= step_size * (X.T @ score_gradient + penalty * weight)
        bias -= step_size * score_gradient.sum()
    return weight, bias

hinge_x = np.array([[0.0], [2.0]])
hinge_y = np.array([-1.0, 1.0])
weight_h, bias_h = train_linear_hinge(hinge_x, hinge_y, 0.1, 0.1, 1)
assert np.allclose(weight_h, [0.1]) and bias_h == 0
weight_h, bias_h = train_linear_hinge(hinge_x, hinge_y, 0.1, 0.1, 500)
assert np.array_equal(np.sign(hinge_x @ weight_h + bias_h), hinge_y)
```

For Gaussian naive Bayes, the fit stores a mean and variance for each feature within each class. To score new rows, it adds the log prior to the sum of the feature log densities. In the example below, class A has three rows at zero, and class B has one row at two. With the same variance floor in both classes, an observation at the midpoint has the same density in each. The estimated prior of A is three times as large, so A wins. A fit with equal priors would tie at that point. This is a useful diagnostic because it isolates the effect of priors from that of the data likelihood.

```python
def gaussian_naive_bayes_fit(X, y, floor):
    if floor <= 0:
        raise ValueError("the variance floor must be positive")
    classes, counts = np.unique(y, return_counts=True)
    by_class = [X[y == label] for label in classes]
    means = np.array([group.mean(axis=0) for group in by_class])
    variances = np.maximum(np.array([group.var(axis=0) for group in by_class]), floor)
    return classes, np.log(counts / len(y)), means, variances

def gaussian_naive_bayes_scores(X, fitted):
    _, log_prior, means, variances = fitted
    square_error = (X[:, None, :] - means[None, :, :]) ** 2
    terms = np.log(2 * np.pi * variances) + square_error / variances
    return log_prior - 0.5 * terms.sum(axis=-1)

nb_x = np.array([[0.0], [0.0], [0.0], [2.0]])
nb_y = np.array(["A", "A", "A", "B"])
nb_fit = gaussian_naive_bayes_fit(nb_x, nb_y, 0.25)
nb_scores = gaussian_naive_bayes_scores(np.array([[1.0], [2.0]]), nb_fit)
assert np.isclose(nb_scores[0, 0] - nb_scores[0, 1], np.log(3))
assert nb_fit[0][nb_scores.argmax(axis=1)].tolist() == ["A", "B"]
```

## Interview questions with model answers

**"Derive the SVM dual and explain support vectors."** Attach a price $\alpha_i\ge0$ to each constraint $y_i(w^\top x_i+b)\ge1$. Setting the derivatives of the Lagrangian to zero gives $w=\sum_i\alpha_iy_ix_i$ and $\sum_i\alpha_iy_i=0$. Substituting back gives $\max_\alpha\sum_i\alpha_i-\frac12\sum_{i,j}\alpha_i\alpha_jy_iy_jx_i^\top x_j$. Complementary slackness makes $\alpha_i=0$ for every point beyond the margin. The points with $\alpha_i>0$ are the support vectors, and they alone determine the classifier.

**"What does $C$ do?"** It is the price of violating the margin. A large $C$ fits the training data closely, with a narrow margin and high variance. A small $C$ allows violations and gives a wider margin and more bias. It is the inverse of the regularization strength.

**"What is the kernel trick, and what makes a function a valid kernel?"** An algorithm that uses data only through dot products can use $k(x,z)=\langle\phi(x),\phi(z)\rangle$ instead, and so work in the feature space without computing $\phi$. A function is a valid kernel exactly when every Gram matrix it produces is symmetric and has no negative eigenvalue.

**"How does $\gamma$ affect an RBF SVM?"** With $k=\exp(-\gamma\Vert x-z\Vert^2)$, a large $\gamma$ makes the influence of each point very local, so the boundary becomes complex and can overfit. A small $\gamma$ gives a smooth boundary that can underfit. Tune it together with $C$ on a logarithmic grid.

**"Why does kNN struggle in high dimensions?"** A neighbourhood with a fixed share of the data covers most of the range of every feature, and all distances become similar. It still works if the data have a low intrinsic dimension, or if a learned representation makes distances meaningful.

**"Naive Bayes assumes independence, which is false. Why does it work?"** Classification needs only the right order of the class scores, which often survives wrong probabilities. The parameters are simple counts with low variance, so it does well with little data. Its probabilities are overconfident, because correlated evidence is counted more than once.

## Failure cases to recognize

| What was written | What goes wrong | What to do |
|---|---|---|
| kNN or an RBF SVM on raw features | the feature with the largest numbers decides every distance | standardize with training statistics |
| the scaler is fitted on all data before cross-validation | information from the validation fold leaks into training | put the scaler inside the pipeline |
| "large $C$ means strong regularization" | it is the reverse: $\lambda=1/(NC)$ | describe $C$ as the price of a violation |
| $C$ is kept when the training set grows tenfold | the hinge sum grows, so the penalty matters less | tune again, or fix $\lambda$ |
| tuning $\gamma$ at a fixed $C$ | the best $\gamma$ depends on $C$ | search a logarithmic grid over both |
| the SVM score is passed through a sigmoid and called a probability | the hinge loss does not estimate log-odds | calibrate on held-out scores |
| a home-made similarity is used as a kernel | the dual may no longer be concave | check the eigenvalues of the Gram matrix, and prove the property |
| naive Bayes without smoothing | one unseen word gives probability zero | add a pseudo-count |
| naive Bayes multiplies hundreds of probabilities | the product underflows to zero for every class | add logarithms |
| Gaussian naive Bayes with a constant feature | the variance is zero | set a variance floor |
| naive Bayes probabilities are used as confidences | correlated features are counted several times | calibrate, or use only the ranking |
| a KD-tree on 500-dimensional embeddings | it visits almost every point | use an approximate index, and measure its recall |

## Hard interview questions with worked answers

These questions ask for a derivation or for an explanation of a mechanism. Try each one on paper before reading the answer. Kernels and SVMs belong to the mathematical part of an interview. Nearest neighbours and naive Bayes more often test breadth.

**Q1 (math). "Write the soft-margin SVM as a loss plus regularizer, and say what the margin is."**

*Start from the constraints.* The problem is to minimize $\tfrac12\Vert w\Vert^2+C\sum_i\xi_i$ subject to $y_if(x_i)\ge1-\xi_i$ and $\xi_i\ge0$, with $f(x)=w^\top x+b$.

*Remove the slack.* For fixed $w$ and $b$, slack only costs money, so each $\xi_i$ takes its smallest permitted value, $\max(0,1-y_if(x_i))$. Insert this and divide by $C$:

```math
\min_{w,b}\ \sum_i\max(0,1-y_if(x_i))+\frac{1}{2C}\Vert w\Vert^2.
```

This is the hinge loss plus an $\ell_2$ penalty.

*The margin.* The distance from the boundary to each of the lines $f(x)=\pm1$ is $1/\Vert w\Vert$. The full strip has width $2/\Vert w\Vert$. Some texts call the first number the margin and others the second, so say which one you mean.

*Compare with logistic regression.* Its loss $\log(1+e^{-yf})$ is never zero, so every point influences the solution. The hinge loss is zero beyond the margin, so only points on or inside it do.

**Q2 (math). "Is the product of two kernels a kernel? Is $\tanh(a\thinspace x^\top y+c)$?"**

*The product: yes.* The Gram matrix of the product is the entry-by-entry product of two PSD matrices, written $K_1\odot K_2$. Write each matrix as a sum of simple ones, $K_1=\sum_iu_iu_i^\top$ and $K_2=\sum_jv_jv_j^\top$. Entry $(r,s)$ of the product is

```math
\sum_{i,j}u_{ir}u_{is}v_{jr}v_{js}=\sum_{i,j}(u_{ir}v_{jr})(u_{is}v_{js}).
```

So $K_1\odot K_2=\sum_{i,j}(u_i\odot v_j)(u_i\odot v_j)^\top$, a sum of matrices of the form $qq^\top$. Each is PSD, because $c^\top qq^\top c=(c^\top q)^2\ge0$. This is the **Schur product theorem**. In terms of features, the product kernel uses all products of one feature from each kernel.

*The sigmoid: not in general.* A PSD matrix cannot have a negative number on its diagonal, since $e_i^\top Ke_i=K_{ii}$ for the unit vector $e_i$. Take $a>0$, $c< 0$ and a point close to the origin. Then $\tanh(a\Vert x\Vert^2+c)$ is negative. One counterexample is enough. In the check below the smallest diagonal entry is $-0.52$ and the smallest eigenvalue $-12.9$. That a library offers the function is not a proof.

**Q3 (math). "What is the feature space of the RBF kernel?"**

*Split the exponent.* In one dimension $(x-y)^2=x^2-2xy+y^2$, so

```math
e^{-\gamma(x-y)^2}=e^{-\gamma x^2}\thinspace e^{-\gamma y^2}\thinspace e^{2\gamma xy}.
```

*Expand the last factor* with $e^t=\sum_kt^k/k!$: $e^{2\gamma xy}=\sum_{k\ge0}\frac{(2\gamma)^k}{k!}x^ky^k$.

*Share each term between the two points.* The kernel is $\sum_k\phi_k(x)\phi_k(y)$ with

```math
\phi_k(x)=e^{-\gamma x^2}\sqrt{\frac{(2\gamma)^k}{k!}}\thinspace x^k,\qquad k=0,1,2,\ldots
```

The features are powers of every degree with quickly falling weights, all damped by $e^{-\gamma x^2}$. The space is infinite-dimensional, yet the kernel is one exponential.

*What this space can represent.* The RBF kernel is **universal**: on a closed bounded set, functions in its space come as close as we like to any continuous function. So the capacity must be limited by the norm penalty and by $\gamma$. With a very large $\gamma$ the Gram matrix is close to the identity, every point is similar only to itself, and the model overfits. With a very small $\gamma$ all entries are close to 1, the model can hardly distinguish points, and the matrix is ill-conditioned (Chapter 1, Q11).

**Q4 (math). "State the representer theorem and explain why it matters."**

*Statement.* Minimize $\sum_i\ell(y_i,f(x_i))+\lambda\Vert f\Vert^2$ with $\lambda>0$ over the function space of a kernel. Every minimizer has the form $f(x)=\sum_{i=1}^n\alpha_ik(x_i,x)$.

*Proof in three sentences.* Split $f$ into a part in the span of the functions $k(x_i,\cdot)$ and an orthogonal part. By the reproducing property $f(x_i)=\langle f,k(x_i,\cdot)\rangle$, the orthogonal part is zero at every training point, so it does not change the loss. It does increase the norm, so in a minimizer it must be zero.

*Two cautions.* The theorem describes a minimizer but does not prove that one exists. For a convex, continuous loss it does. The theorem also does not say that many $\alpha_i$ are zero. That comes from the hinge loss.

*Why it matters.* An infinite-dimensional search becomes a search for $n$ numbers. For the squared loss the answer is $\alpha=(K+\lambda I)^{-1}y$. The price is that the model must keep its training points, and that a dense solver needs $O(n^3)$ time and $O(n^2)$ memory.

**Q5 (depth). "Kernel methods are $O(n^3)$. How do you scale them to millions of points?"**

*Approximate the kernel with explicit features.* Then train a linear model.

Random Fourier features write a shift-invariant kernel as an average of cosine waves. For $e^{-\Vert x-y\Vert^2/(2\ell^2)}$, draw each frequency $\omega$ from $\mathcal N(0,\ell^{-2}I)$ and each shift $c$ uniformly from $[0,2\pi]$. Then $\mathbb E[2\cos(\omega^\top x+c)\cos(\omega^\top y+c)]=k(x,y)$. With $D$ such features, forming and solving the least-squares system costs $O(nD^2+D^3)$, and one pass of a stochastic method $O(nD)$. The error falls like $1/\sqrt D$. In the check below the largest error over all pairs is 0.40, 0.12 and 0.03 for $D=100$, $1{,}000$ and $10{,}000$: about a factor of three for ten times more features.

Nyström uses $m$ landmark points, $K\approx K_{nm}K_{mm}^{-1}K_{mn}$. It adapts to the data and often needs fewer features when the eigenvalues fall quickly.

*Keep the exact kernel but avoid the factorization.* Conjugate gradients solve $(K+\lambda I)\alpha=y$ using only products of the matrix with a vector. These can be computed in blocks without storing $K$. Each product still costs $O(n^2)$.

*Question the choice.* With millions of examples, a linear model on good embeddings, boosted trees or a neural network is often the simpler answer. Say so.

**Q6 (math). "What is the asymptotic error of the 1-nearest-neighbour classifier?"**

*The idea.* With unlimited data the nearest neighbour is practically at the query. Its label is a second, independent draw from the same class probabilities. For two classes with $P(y=1\mid x)=\eta$, the two draws differ with probability $2\eta(1-\eta)$. The Bayes error at the same place is $\min(\eta,1-\eta)$.

*The bound.* One of the factors $\eta$ and $1-\eta$ is the Bayes error and the other is at most 1. So $2\eta(1-\eta)\le2\min(\eta,1-\eta)$. Averaging over the inputs, the error is at most twice the Bayes error $R^\ast$. The sharper form for $K$ classes is $R^\ast(2-\frac{K}{K-1}R^\ast)$.

*Numbers.* With $\eta=0.2$ everywhere the limit is $0.32$ and the Bayes error $0.2$. The check with 20,000 training points gives 0.321.

*Going further.* With $k\to\infty$ and $k/n\to0$, kNN reaches $R^\ast$. All of this is about the limit. The number of points needed to get near it can grow exponentially with the intrinsic dimension.

**Q7 (depth). "Explain the curse of dimensionality with two numbers."**

*Volume near the surface.* Scaling a ball by 0.99 multiplies its volume by $0.99^d$. So the outer 1% shell holds $1-0.99^d$ of the volume: 9.6% for $d=10$ and 99.3% for $d=500$.

*Distances become similar.* The squared distance is a sum of $d$ independent terms. Its mean grows like $d$ and its standard deviation like $\sqrt d$, so the relative spread shrinks like $1/\sqrt d$. In one random sample of 1,000 points, the farthest is 47 times as far from the query as the nearest for $d=2$, and 1.11 times for $d=1000$. (The laboratory used 500 other points and found 41 and 1.12.) The word "nearest" then carries little information.

*What to conclude.* Neighbourhood methods need data that really vary in few directions, or a learned representation. The same effect makes the cosine similarity of random high-dimensional vectors concentrate near zero (Chapter 1, Q7).

**Q8 (math). "Show that multinomial naive Bayes is a linear classifier."**

*Take logarithms.* With word counts $x_w$, class priors $\pi_c$ and word probabilities $\theta_{cw}$,

```math
\log p(c\mid x)=\log\pi_c+\sum_wx_w\log\theta_{cw}+\text{a term that is the same for all classes}.
```

*Read off the form.* The score of class $c$ is linear in the counts, with weights $\log\theta_{cw}$ and intercept $\log\pi_c$. The boundary between two classes is $\log\frac{\pi_1}{\pi_0}+\sum_wx_w\log\frac{\theta_{1w}}{\theta_{0w}}=0$, a hyperplane.

*What is different from logistic regression.* The form is the same. The weights come from counting each word separately instead of from maximizing the probability of the labels.

*Why smoothing is needed.* If a word never appears in class $c$, then $\theta_{cw}=0$ and its weight is $-\infty$. One occurrence vetoes the class. Add-one smoothing, $\theta_{cw}=(n_{cw}+1)/(n_c+V)$ with vocabulary size $V$, prevents that.

**Q9 (stats). "Naive Bayes or logistic regression: which wins with little data, and which with a lot?"**

*The two sources of error.* Naive Bayes estimates every parameter by a simple count, so its variance is low. Its false independence assumption causes a bias that more data cannot remove. Logistic regression makes the weaker assumption that the log-odds are linear. It has less bias and more variance.

*The result.* Ng and Jordan (2001) compared such pairs. Naive Bayes comes close to its final error with a number of examples of order $\log d$. Logistic regression needs an order of $d$. The final error of logistic regression is at least as low.

*The answer.* Naive Bayes often wins with few examples and logistic regression with many. Where they cross depends on how badly independence fails. It need not happen at all in a given dataset: if independence holds, naive Bayes does not lose. And regularized logistic regression is a stronger opponent on small data than the unregularized one in the theory.

**Q10 (breadth). "How do you get probabilities from an SVM?"**

*What the score is.* $f(x)$ is a signed score. Dividing by $\Vert w\Vert$ gives the signed distance from the boundary. Neither is a probability.

*Platt scaling.* Fit $p(y=1\mid f)=\sigma(af+b)$ on scores of examples that were *not* used to train the SVM, from a validation split or from cross-validation. Scores on the training data are misleading, since training pushed those points towards the margin. Isotonic regression fits any increasing function instead of a sigmoid, and needs more data.

*Several classes.* Calibrate each one-versus-rest score and normalize, or calibrate each pair and combine the pairwise probabilities.

*Why it is necessary.* The best score for the hinge loss is $+1$ or $-1$, depending only on whether $\eta(x)$ is above one half. The size of $\eta(x)$ is lost. The logistic loss has the log-odds as its best score, which can be converted back.

**Q11 (stats). "Can the number of support vectors tell you something about generalization?"**

*Leave one out.* Remove one training point, train again, and test on that point. The average error over all points is the leave-one-out error.

*The argument.* A point with $\alpha_i=0$ satisfies $y_if(x_i)\ge1$. Removing it leaves the solution as it was, so the new model still classifies it correctly. Only support vectors can cause errors. So the leave-one-out error is at most the fraction of support vectors.

*What it says about new data.* The leave-one-out error is an unbiased estimate of the expected test error of a model trained on $n-1$ points. So that expected error is at most the expected fraction of support vectors in a sample of $n$ points. This is Vapnik's bound.

*How to use it.* In the check below the fraction is 0.53 and the leave-one-out error 0.15. The bound holds but is loose. Many support vectors do not prove that a model is bad. They are a reason to look: perhaps $C$ is very small, $\gamma$ is far too large so that every point supports itself, or the classes simply overlap. The number also sets the cost of prediction.

```python
# Checks for the interview answers of this section.
import numpy as np
from sklearn.svm import SVC
from sklearn.datasets import make_classification
from sklearn.model_selection import LeaveOneOut, cross_val_score
rng = np.random.default_rng(0)

# Q2: Hadamard product of PSD Gram matrices is PSD; tanh kernel can have negative diagonal.
X = rng.standard_normal((30, 3)); K1 = X @ X.T; K2 = np.exp(-0.5 * ((X[:, None] - X[None]) ** 2).sum(-1))
print("Q2 min eigenvalue of K1*K2:", np.linalg.eigvalsh(K1 * K2).min())
Kt = np.tanh(1.0 * X @ X.T - 1.0)
print("Q2 tanh kernel: min diagonal", Kt.diagonal().min().round(3), " min eigenvalue", np.linalg.eigvalsh(Kt).min().round(3))

# Q3: truncated feature map of the 1-D RBF kernel.
g = 0.5; x, y = 0.7, -0.4; k = np.arange(30)
from math import factorial
phi = lambda t: np.exp(-g * t ** 2) * np.sqrt((2 * g) ** k / np.array([factorial(int(i)) for i in k], float)) * t ** k
print("Q3 feature-map inner product vs kernel:", phi(x) @ phi(y), np.exp(-g * (x - y) ** 2))

# Q5: random Fourier features approximate the RBF kernel; error ~ 1/sqrt(D).
Xs = rng.standard_normal((200, 5)); ell = 1.5
Kexact = np.exp(-((Xs[:, None] - Xs[None]) ** 2).sum(-1) / (2 * ell ** 2))
for D in (100, 1000, 10000):
    Om = rng.standard_normal((D, 5)) / ell; b = rng.uniform(0, 2 * np.pi, D); Z = np.sqrt(2 / D) * np.cos(Xs @ Om.T + b)
    print(f"Q5 D={D:>5}: max |K - ZZ^T| = {np.abs(Kexact - Z @ Z.T).max():.3f}")

# Q6: 1-NN error approaches 2 eta (1 - eta) for a constant eta.
eta = 0.2; n = 20000; Xn = rng.random((n, 1)); yn = rng.random(n) < eta; Xq = rng.random((5000, 1)); yq = rng.random(5000) < eta
order = np.argsort(Xn[:, 0]); pos = np.clip(np.searchsorted(Xn[order, 0], Xq[:, 0]), 1, n - 1)
left, right = order[pos - 1], order[pos]; nn = np.where(np.abs(Xn[left, 0] - Xq[:, 0]) < np.abs(Xn[right, 0] - Xq[:, 0]), left, right)
print("Q6 1-NN error:", np.mean(yn[nn] != yq), " 2 eta (1-eta) =", 2 * eta * (1 - eta), " Bayes error:", eta)

# Q7: shell volume fraction and distance concentration.
print("Q7 1 - 0.99^d for d = 10, 500:", round(1 - 0.99 ** 10, 3), round(1 - 0.99 ** 500, 4))
for d in (2, 1000):
    P = rng.random((1000, d)); q = rng.random(d); dist = np.linalg.norm(P - q, axis=1)
    print(f"Q7 d={d}: max/min distance ratio = {dist.max() / dist.min():.2f}")

# Q8: multinomial NB decision function is linear in the counts.
from sklearn.naive_bayes import MultinomialNB
Xc = rng.poisson(1.0, (300, 20)); yc = (Xc[:, :5].sum(1) > Xc[:, 5:10].sum(1)).astype(int)
nb = MultinomialNB(alpha=1.0).fit(Xc, yc); w = nb.feature_log_prob_[1] - nb.feature_log_prob_[0]; b0 = nb.class_log_prior_[1] - nb.class_log_prior_[0]
lp = nb.predict_joint_log_proba(Xc) if hasattr(nb, "predict_joint_log_proba") else nb._joint_log_likelihood(Xc)
print("Q8 NB log-odds equals linear function:", np.abs((lp[:, 1] - lp[:, 0]) - (Xc @ w + b0)).max())

# Q11: leave-one-out error <= fraction of support vectors.
Xb, yb = make_classification(n_samples=120, n_features=5, random_state=1)
svm = SVC(C=1.0, kernel='rbf', gamma='scale').fit(Xb, yb)
loo = 1 - cross_val_score(SVC(C=1.0, kernel='rbf', gamma='scale'), Xb, yb, cv=LeaveOneOut()).mean()
print("Q11 LOO error:", round(loo, 3), " fraction of SVs:", round(len(svm.support_) / len(yb), 3))
```

## Exercises

**Exercise 8.1.** Show that the hard-margin SVM solution is unchanged if a training point that is not a support vector is removed.

*Solution.* Removing a point with $\alpha_i=0$ leaves the remaining multipliers optimal for the reduced dual (the objective and constraints restricted to the other points are unchanged, and the old optimum remains feasible and satisfies the KKT conditions). Equivalently, the primal constraint of that point was inactive.

**Exercise 8.2.** Prove that $k(x,z)=(x^\top z+1)^2$ is a valid kernel and give an explicit feature map for $x\in\mathbb{R}^2$.

*Solution.* $(x^\top z+1)^2=(x^\top z)^2+2x^\top z+1$, a sum of valid kernels. Explicitly, $\phi(x)=(x_1^2,x_2^2,\sqrt2x_1x_2,\sqrt2x_1,\sqrt2x_2,1)$.

**Exercise 8.3.** For uniform data in $[0,1]^d$ with $N=10^6$ points, what side length must a sub-cube have to contain 10 points on average when $d=20$?

*Solution.* The fraction needed is $10^{-5}$, so the side is $(10^{-5})^{1/20}=10^{-0.25}\approx0.56$, more than half the range of every coordinate.

**Exercise 8.4.** In multinomial naive Bayes with vocabulary size 50,000, class $k$ contains 10,000 word tokens and word $j$ never appears in it. What probability does Laplace smoothing ($\alpha=1$) assign, and how does it compare with a word that appeared 10 times?

*Solution.* $1/(10{,}000+50{,}000)\approx1.7\times10^{-5}$ versus $11/60{,}000\approx1.8\times10^{-4}$. With a vocabulary much larger than the class's token count, Laplace smoothing moves a lot of mass to unseen words; smaller $\alpha$ is often better for text.

**Exercise 8.5.** Show that the soft-margin dual has the box constraint $0\le\alpha_i\le C$.

*Solution.* The Lagrangian gains $C\sum_i\xi_i-\sum_i\alpha_i\xi_i-\sum_i\mu_i\xi_i$. Setting $\partial/\partial\xi_i=C-\alpha_i-\mu_i=0$ with $\mu_i\ge0$ gives $\alpha_i\le C$, and the $\xi_i$ terms then vanish from the dual objective, which is otherwise unchanged.

**Exercise 8.6.** How does rescaling one input feature affect an RBF SVM, nearest neighbors, and a threshold decision tree?

*Solution.* Rescaling one feature multiplies its squared-distance contribution by the square of the scale factor. It can therefore change which neighbor is closest or how much the RBF kernel changes. Standardize when equalized feature scales suit the task, or deliberately weight features to reflect the desired distance. A strictly increasing transformation preserves a feature's order, so an exact threshold tree can still obtain the same training partitions with transformed thresholds. Approximations that use fixed bins or numerical cutoffs can behave differently.

## More practice, from easy to hard

Several of these exercises are modelled on questions that interviewers are reported to ask about [support vector machines](https://www.github.com/Devinterview-io/svm-interview-questions), [nearest neighbours](https://analyticsvidhya.com/?p=38436), [k-means and kNN](https://prepfully.com/answers/kmeans-vs-knn), the [representer theorem](https://prachub.com/interview-questions/what-does-the-representer-theorem-imply-about-the-form-of-a-kernel-svm-solution) and [Mercer's condition](https://prachub.com/interview-questions/why-must-a-valid-kernel-function-satisfy-mercers-condition). We cannot confirm where or how often they were asked. The wording and the numbers here are our own. Try each one before you read the solution.

### Warm-up

**Exercise 8.7.** A linear SVM has $w=(6,8)$ and $b=-10$. How wide is the strip between the two margins? Is the point $(2,1)$ with label $+1$ correctly classified? What are its slack and its distance from the boundary?

*Solution.* $\Vert w\Vert=\sqrt{36+64}=10$, so the width is $2/10=0.2$. The score is $12+8-10=10$. It is positive, so the point is correct. The functional margin 10 is above 1, so the slack is 0. The distance is $10/10=1$.

**Exercise 8.8.** What is the difference between a hard and a soft margin? When would you use a hard one?

*Solution.* A hard margin allows no point inside the strip. It exists only if the classes are separable, and one odd point can move it a long way. A soft margin allows violations at the price $C$ per unit of slack. Use a hard margin only if the data are separable and you trust every label. Even then a soft margin with a large $C$ gives the same answer.

**Exercise 8.9.** An RBF SVM has 71% training accuracy and 70% validation accuracy. A linear model has 80%. What would you change?

*Solution.* Both numbers are low and close together, so the model underfits. Raise $C$ or $\gamma$, on a logarithmic grid. First check that the features are standardized, since one feature in large units can cause the same picture. If training accuracy were 99% and validation accuracy 70%, you would do the opposite.

**Exercise 8.10.** What is the difference between kNN and $K$-means?

*Solution.* kNN is a supervised method for classification or regression. It has no training phase to speak of, and $k$ is the number of neighbours that vote. $K$-means is unsupervised clustering. It has a training loop that moves centres, and $K$ is the number of clusters. A new point costs $O(Nd)$ in kNN and $O(Kd)$ in $K$-means. Both use distances, so both need sensible feature scales.

**Exercise 8.11.** The neighbours of a query have targets 10, 12 and 20 at distances 1, 2 and 4. What do kNN regression with $k=3$ and inverse-distance weighting predict?

*Solution.* The plain average is $42/3=14$. The weights are 1, 0.5 and 0.25, with sum 1.75. The weighted average is $(10+6+5)/1.75=12$.

**Exercise 8.12.** Why is naive Bayes called naive, and does it assume that features are independent?

*Solution.* It assumes that they are independent *within each class*. Overall they may be strongly dependent, because all of them depend on the class. The assumption is naive because features in one class are usually related too: in spam, "free" and "money" tend to appear together.

### Calculations and derivations

**Exercise 8.13.** In the spam example, classify the message "meeting report free" with add-one smoothing. How does the answer change if the prior of spam is 0.8?

*Solution.* Spam gives $0.4\cdot1\cdot2\cdot5=4$ and normal mail $0.6\cdot5\cdot3\cdot2=18$, both divided by $12^3$. The probability of spam is $4/22=0.18$. With the prior 0.8 the products are $8$ and $0.2\cdot30=6$, so the probability is $8/14=0.57$ and the decision changes.

**Exercise 8.14.** A disease classifier was trained on 50% positive examples. In the clinic 2% of patients are ill. It outputs 0.95 for a patient. What is the corrected probability, and what must hold for the correction to be valid?

*Solution.* The odds are $0.95/0.05=19$. The training prior odds were 1 and the new ones are $2/98$. The corrected odds are $19\cdot2/98=0.388$, so the probability is $0.388/1.388=0.28$. The output must be calibrated on the training mix, and the distribution of features within each class must be the same in the clinic.

**Exercise 8.15.** Which of these are valid kernels on real numbers: (a) $xz+1$, (b) $xz-1$, (c) $\cos(x-z)$, (d) $-|x-z|$, (e) $\min(x,z)$ for $x,z\ge0$?

*Solution.*

(a) Valid, with the features $(x,1)$.

(b) Not valid. At $x=z=0$ it is $-1$, a negative diagonal entry.

(c) Valid: $\cos(x-z)=\cos x\cos z+\sin x\sin z$, with the features $(\cos x,\sin x)$.

(d) Not valid. Its diagonal is zero, and a PSD matrix with a zero diagonal must be all zero, because its $2\times2$ determinant $0-K_{12}^2$ would otherwise be negative.

(e) Valid. Let $\phi_x(t)$ be 1 for $0\le t\le x$ and 0 elsewhere. The integral of $\phi_x(t)\phi_z(t)$ over $t$ is the length of the overlap, which is $\min(x,z)$.

**Exercise 8.16.** Two points have kernel values $k(x,x)=k(z,z)=1$ and $k(x,z)=0.5$. How far apart are they in the feature space? What does this say about nearest neighbours with an RBF kernel?

*Solution.* $\Vert\phi(x)-\phi(z)\Vert^2=k(x,x)-2k(x,z)+k(z,z)=1-1+1=1$, so the distance is 1. For an RBF kernel the squared distance is $2-2e^{-\gamma\Vert x-z\Vert^2}$, which increases with the original distance. The order of neighbours is the same, so unweighted kNN gains nothing from an RBF kernel.

**Exercise 8.17.** Show that the double sum in the hard-margin dual at the optimum equals $\sum_i\alpha_i$, and use it to compute the margin for $\alpha=(0.5,0.3,0.2)$, assuming these are the optimal prices.

*Solution.* The double sum is $\Vert w\Vert^2$. Multiply each slackness condition $\alpha_i[y_i(w^\top x_i+b)-1]=0$ out and add them. This gives $w^\top\sum_i\alpha_iy_ix_i+b\sum_i\alpha_iy_i=\sum_i\alpha_i$. The left side is $\Vert w\Vert^2+0$. Here $\Vert w\Vert^2=1$, so the distance from the boundary to the nearest point is 1 and the strip has width 2. The prices are also consistent with $\sum_i\alpha_iy_i=0$, since $0.5=0.3+0.2$.

**Exercise 8.18.** For SVR with $\epsilon=1$, the predictions are $5$, $5$, $5$ and the targets $5.5$, $6$ and $9$. What are the losses, and what can you say about the coefficient $\beta_i$ of each point?

*Solution.* The errors are 0.5, 1 and 4, so the losses are 0, 0 and 3. The first point is strictly inside the tube, so $\beta=0$. The second is exactly on the edge, so $0\le\beta\le C$. The third is outside and above, so $\beta=C$.

**Exercise 8.19.** You have $N=2{,}000$ examples and $d=50{,}000$ sparse features. Would you solve the primal or the dual? And with $N=10^7$ and $d=100$?

*Solution.* In the first case the dual is attractive. It has 2,000 unknowns, and the $2{,}000\times2{,}000$ Gram matrix takes 32 MB. A linear kernel is the natural choice, since $d$ is much larger than $N$. In the second case a Gram matrix would have $10^{14}$ entries. Solve the primal, or use a linear-time method such as Pegasos or dual coordinate descent, which never form it.

### Code and diagnosis

**Exercise 8.20.** Implement kNN classification for a batch of queries without a Python loop over the training points. What does it cost, and where can it go wrong?

*Solution.* Use $\Vert q-x\Vert^2=\Vert q\Vert^2-2q^\top x+\Vert x\Vert^2$, so that all distances come from one matrix product.

```python
import numpy as np

def knn_batch(X, y, Q, k):
    """Majority vote of the k nearest rows of X for each row of Q; y holds 0..K-1."""
    if not 1 <= k <= len(X):
        raise ValueError("k must be between 1 and the number of training rows")
    d2 = (Q**2).sum(1)[:, None] - 2 * Q @ X.T + (X**2).sum(1)[None]
    near = np.argpartition(d2, k - 1, axis=1)[:, :k]
    votes = np.zeros((len(Q), y.max() + 1), int)
    np.add.at(votes, (np.arange(len(Q))[:, None], y[near]), 1)
    return votes.argmax(1)

X = np.array([[0., 0], [0, 1], [5, 5], [6, 5], [5, 6]])
y = np.array([0, 0, 1, 1, 1])
print("knn_batch:", knn_batch(X, y, np.array([[1., 0], [5, 4]]), 3))
gen = np.random.default_rng(0)
A, labels, B = gen.normal(size=(300, 4)), gen.integers(0, 3, 300), gen.normal(size=(50, 4))
slow = [np.bincount(labels[np.argsort(((A - q)**2).sum(1))[:7]], minlength=3).argmax() for q in B]
assert np.array_equal(knn_batch(A, labels, B, 7), slow)
```

For $Q$ queries the matrix product costs $O(QNd)$ and the selection $O(QN)$. `argpartition` avoids sorting everything. Three things can go wrong. The distance table needs $QN$ numbers, so process the queries in blocks. Subtracting large numbers loses digits when the points are far from the origin and close to each other, so center the data. And equal distances or votes are resolved silently: here `argmax` takes the smallest label, while the choice among tied neighbours is unspecified. The first implementation in this chapter fixes that rule.

**Exercise 8.21.** Compute the best SMO step for the pair $x_1=0$ with label $-1$ and $x_2=4$ with label $+1$, starting from $\alpha=0$, $b=0$, first with $C=10$ and then with $C=0.1$.

*Solution.* The errors are $E_1=0-(-1)=1$ and $E_2=0-1=-1$, and $\eta=(4-0)^2=16$. The step is $\alpha_2=0+1\cdot(1+1)/16=0.125$. It lies inside the box for $C=10$, so $\alpha_1=\alpha_2=0.125$ and $w=0.125\cdot4=0.5$. The width is $2/0.5=4$, the distance between the points. For $C=0.1$ the value is clipped to $0.1$, so $w=0.4$ and the strip has width 5: both points lie inside it.

**Exercise 8.22.** A naive Bayes spam filter works well offline. A colleague adds all two-word phrases as features. Accuracy hardly moves, but almost all scores are now above 0.999 or below 0.001. What happened?

*Solution.* A phrase repeats the evidence of its words. Naive Bayes multiplies all factors as if they were independent, so the same evidence is counted two or three times and the odds move to extremes. The order of the classes mostly survives, so accuracy does not change much. Calibrate the scores on held-out data, choose the threshold there, or use logistic regression, which can share the weight among correlated features.

**Exercise 8.23.** A kNN classifier has 0% training error with $k=1$. A colleague concludes that $k=1$ is best. In a second experiment, validation accuracy with 300 features is much worse than with the 10 best ones. Explain both.

*Solution.* With $k=1$ each training point finds itself at distance zero, so the training error says nothing. Use leave-one-out or cross-validation. In the second experiment, the additional features contribute noise to every distance. With 290 irrelevant standardized features, the 10 useful ones make up only about a thirtieth of the squared distance. kNN cannot learn to ignore them, so select features or learn a metric. The selection must happen inside each cross-validation fold.

### Harder questions

**Exercise 8.24.** Can an RBF SVM fit every labelling of distinct training points?

*Solution.* Yes, if $C$ is large enough. The Gram matrix of an RBF kernel at distinct points is not only PSD but positive definite, so it can be inverted. (This is a known theorem. The kernel is an average of waves of all frequencies, and no nonzero combination of the points cancels all of them.) Solve $K\beta=y$ with $y$ the vector of labels. The function $\sum_i\beta_ik(x_i,x)$ then has the value $y_i$ at each $x_i$, so every functional margin is 1 and the hard-margin problem has a solution. So the capacity is unlimited (infinite VC dimension, Chapter 12). Generalization has to come from the norm penalty and the choice of $\gamma$.

**Exercise 8.25.** Two classes have the priors $\frac12$ and are normal in one dimension with means $0$ and $2$. Where is the boundary if both variances are 1? What if the second has variance 4?

*Solution.* With equal variances the terms $x^2$ cancel. The boundary is the midpoint, $x=1$. In the second case set the log-densities equal: $-\frac{x^2}{2}=-\log2-\frac{(x-2)^2}{8}$. Multiply by $-8$: $4x^2=8\log2+(x-2)^2$, so $3x^2+4x-4-8\log2=0$. The solutions are

```math
x=\frac{-4\pm\sqrt{16+12(4+8\log2)}}{6}=\frac{-4\pm11.42}{6},
```

that is, $x=1.24$ and $x=-2.57$. The first class wins between them and the wide class wins on both sides. A quadratic boundary can have two pieces.

**Exercise 8.26.** One feature is copied, so that it appears $m$ times. What happens to naive Bayes, to $\ell_2$-regularized logistic regression, to a linear SVM and to kNN?

*Solution.* In naive Bayes the weight of the feature is multiplied by $m$. In logistic regression and the SVM, only the sum of the $m$ weights matters for the score. To get a total weight $v$ at the lowest $\ell_2$ price, the model gives each copy $v/m$, and the penalty is $m(v/m)^2=v^2/m$. So the feature is penalized $m$ times less, but the evidence is not counted twice. In kNN the squared difference of that feature counts $m$ times, as if it had been scaled by $\sqrt m$.

**Exercise 8.27.** Prove that the solution of kernel ridge regression with $\lambda\to0$ passes through all training targets if $K$ is invertible, and find the function it approaches as $\lambda\to\infty$.

*Solution.* The fitted values are $K(K+\lambda I)^{-1}y$. As $\lambda\to0$ this tends to $KK^{-1}y=y$. Along an eigenvector of $K$ with eigenvalue $s$, the factor is $s/(s+\lambda)$, which tends to 1. As $\lambda\to\infty$ all factors tend to 0, so the function tends to zero everywhere. More precisely $\beta\approx y/\lambda$, so $f(x)\approx\frac1\lambda\sum_iy_ik(x_i,x)$: a small multiple of the kernel-weighted sum of the targets.

**Exercise 8.28.** An LSH index uses $b$ random hyperplanes per table and $T$ tables. Two vectors agree on one hyperplane with probability $p$. Give the probability that they share a bucket in at least one table. For $p=0.9$ and $b=20$, how many tables are needed to find the pair with probability 0.95?

*Solution.* One table matches with probability $p^b$, so none of $T$ independent tables matches with probability $(1-p^b)^T$. The answer is $1-(1-p^b)^T$. Here $0.9^{20}=0.1216$. We need $0.8784^T\le0.05$, so $T\ge\log0.05/\log0.8784=23.1$: 24 tables. An unrelated pair at a right angle has $p=\frac12$ and matches in one of the 24 tables with probability about $24\cdot2^{-20}=2.3\times10^{-5}$.

## Check the hand calculations

The small examples in this chapter are meant to be done on paper. This script recomputes them, so that a printed number can be trusted.

```python
import numpy as np
from math import comb, exp, log, sqrt

def same(a, b, tol=6e-3):
    assert np.allclose(a, b, rtol=0, atol=tol), (a, b)

def check_hand_examples():
    from sklearn.svm import SVC, SVR

    # Distance, margins and the dual.
    w, b = np.array([3., 4]), -5
    same([(w @ [3, 4] + b) / 5, b / 5], [4, -1])
    line = SVC(kernel="linear", C=1e6).fit([[1.], [3]], [-1, 1])
    same([line.coef_[0, 0], line.intercept_[0]], [1, -2]); same(np.abs(line.dual_coef_), .5)
    plane = SVC(kernel="linear", C=1e6).fit([[0., 0], [2, 0], [3, 3]], [-1, 1, 1])
    same(plane.coef_, [[1, 0]]); same(plane.intercept_, -1); assert len(plane.support_) == 2
    x, y = np.array([0., 1, 1.5, 3, 4]), np.array([-1, -1, 1, 1, 1])
    for C, weight, slack in ((.5, .667, 1.667), (2, 1, 1.5), (4, 2, 1), (8.1, 4, 0)):
        m = SVC(kernel="linear", C=C, tol=1e-8).fit(x[:, None], y)
        same(m.coef_[0, 0], weight, .02)
        same(np.maximum(0, 1 - y * m.decision_function(x[:, None])).sum(), slack, .02)
    for b in (-1.5, -1, -.5):
        same(max(0, 1 - (1.5 + b)) + max(0, 1 + .5 + b), 1)
    m = np.array([2, .5, 0, -1, -5])
    same(np.log1p(np.exp(-m)), [.127, .474, .693, 1.313, 5.007]); same(np.exp(-m), [.135, .607, 1, 2.718, 148.4], .02)
    same((1 - m)**2, [1, .25, 1, 4, 36])
    same([10 * 1e4**3 / 1e13, 45 * 2000**3 / 3.6e11, 1e13 / 3.6e11], [1, 1, 27.8], .03)
    tube = SVR(kernel="linear", epsilon=.5, C=100, tol=1e-8).fit([[0.], [2]], [0, 2])
    same([tube.coef_[0, 0], tube.intercept_[0]], [.5, .5])

    # Kernels.
    phi = lambda v: np.array([v[0]**2, sqrt(2) * v[0] * v[1], v[1]**2])
    same(phi((1, 2)) @ phi((3, 1)), 25); same(comb(1003, 3) / 1e8, 1.7, .03)
    corners, sign = np.array([[1., 1], [-1, -1], [1, -1], [-1, 1]]), np.array([1, 1, -1, -1])
    v = np.array([.3, -.7]); same(sum(sign * (corners @ v + 1)**2) / 8, v.prod())
    gram = (corners @ corners.T + 1)**2; same(sign @ gram @ sign, 32)
    same(np.exp(-.5 * np.arange(4)**2), [1, .607, .135, .011])
    K = np.array([[1, .5], [.5, 1]]); f = np.array([2, -1])
    same(K @ f, [1.5, 0]); same(f @ K @ f, 3)
    beta = np.linalg.solve(K + .5 * np.eye(2), [1, 3]); same(beta, [0, 2]); same(K @ beta, [1, 2])
    same([.5**4, .5 * .5], [.0625, .25])

    # Nearest neighbours.
    same([sqrt(1 + 2000**2), sqrt(30**2 + 500**2)], [2000, 500.9], .2)
    same([sqrt((1 / 15)**2 + .1**2), sqrt(2**2 + .025**2)], [.12, 2.0])
    same(.01**(1 / np.array([1, 2, 10, 100])), [.01, .1, .63, .955]); same(.95**100, .006, 5e-4)
    same([7 / 180, sqrt(7 / 180) * 6], [1 / 15 - 1 / 36, 1.18])
    points = np.array([(2, 3), (3, 8), (5, 5), (6, 1), (7, 7), (8, 2), (9, 9)])
    same(((points - [5, 2])**2).sum(1), [10, 40, 9, 2, 29, 9, 65])
    same([(2 / 3)**10, .5**10], [.017, .001], 5e-4)
    same([1 - (1 - (2 / 3)**10)**100, 1 - (1 - .5**10)**100], [.83, .09])

    # Naive Bayes.
    spam, ham = np.array([5, 4, 1, 2]), np.array([2, 2, 5, 3])
    def p_spam(counts, prior=.4):
        s, h = prior * np.prod(spam**np.array(counts)), (1 - prior) * np.prod(ham**np.array(counts))
        return s / (s + h)
    same([p_spam([1, 1, 1, 0]), p_spam([2, 1, 0, 0]), p_spam([1, 0, 1, 1]), p_spam([1, 0, 1, 1], .8)], [.40, .893, .18, .57])
    same(np.log(spam / ham), [.92, .69, -1.61, -.41]); same(log(.4 / .6), -.41); same(exp(-.405), 8 / 12)
    same([4 / 5, 64 / 65], [.8, .985]); same([9 / 99, (9 / 99) / (1 + 9 / 99)], [.091, .083], 1e-3)
    d, k = 20, 3; assert (k * d * (d + 1) // 2, d * (d + 1) // 2, k * d, d) == (630, 210, 60, 20)

    # Theory.
    mu = np.array([1, .1, .01]); same((mu / (mu + .1)).sum(), 1.5)
    same([2**1.5, 2**5, 2.0**51 / 1e15], [2.8, 32, 2.25], .05); same(sqrt(.02), .14)
    for eta in (.6, .75, .9):
        grid = np.linspace(-3, 3, 60001)
        risk = lambda loss: eta * loss(grid) + (1 - eta) * loss(-grid)
        hinge, expo = risk(lambda t: np.maximum(0, 1 - t)), risk(lambda t: np.exp(-t))
        theta = 2 * eta - 1
        same([1 - hinge.min(), 1 - expo.min()], [theta, 1 - sqrt(1 - theta**2)], 1e-3)
        same(grid[expo.argmin()], .5 * log(eta / (1 - eta)), 1e-3)
    gen = np.random.default_rng(0)
    for K_classes in (2, 3, 5):
        p = gen.dirichlet(np.ones(K_classes), 1000); r = 1 - p.max(1)
        assert (1 - (p**2).sum(1) <= 2 * r - K_classes / (K_classes - 1) * r**2 + 1e-12).all()

    # Practice.
    odds = 19 * 2 / 98; same([odds, odds / (1 + odds)], [.388, .28])
    same((10 + 12 / 2 + 20 / 4) / 1.75, 12); same(2000**2 * 8 / 1e6, 32)
    roots = np.sort(np.roots([3, 4, -4 - 8 * log(2)])); same(roots, [-2.57, 1.24])
    p = .9**20; same([p, log(.05) / log(1 - p)], [.1216, 23.1], .05); same(24 * 2.0**-20 * 1e5, 2.3, .05)
    for C, weight in ((10, .5), (.1, .4)):
        same(SVC(kernel="linear", C=C, tol=1e-8).fit([[0.], [4]], [-1, 1]).coef_[0, 0], weight)
    print("small examples: all recomputed")

check_hand_examples()
```

## Fundamentals and follow-up

### Kernels and similarity

**Fundamentals.** A linear kernel is the dot product $k(x,z)=x_1z_1+x_2z_2$. Compute it for $x=(1,2)$ and $z=(2,-1)$.

**Follow-up.** Show that $k(x,z)=(1+xz)^2$ for real scalars $x,z$ is a valid inner-product kernel.

### Worked solutions

**Fundamentals.** The value is $1\cdot2+2\cdot(-1)=0$. These two feature vectors are orthogonal.

**Follow-up.** Expand the square to $1+2xz+x^2z^2$. Each term is an inner product contribution from $\phi(x)=(1,\sqrt2x,x^2)$. For any finite inputs $x_i$ and coefficients $c_i$, the quadratic form of the Gram matrix equals $\lVert\sum_i c_i\phi(x_i)\rVert_2^2\ge0$, as follows by expanding the squared norm.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS229 (2026)](source:C01). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

The CS229 notes on generative learning algorithms and naive Bayes ([S02](source:S02)) and on support vector machines ([S03](source:S03)), and MIT 6.867 lectures 3 and 6 to 8 on maximum margin classification, kernels, and kernel optimization ([M03](source:M03), [M06](source:M06), [M07](source:M07), [M08](source:M08)), cover this chapter in course form. Schölkopf and Smola, *Learning with Kernels*, is the standard monograph on kernel methods; Rahimi and Recht, "Random features for large-scale kernel machines" (NeurIPS 2007), introduced random Fourier features. Cover and Hart, "Nearest neighbor pattern classification" (IEEE Trans. Information Theory, 1967), proves the factor-of-two bound; Ng and Jordan, "On discriminative vs. generative classifiers" (NeurIPS 2001), compares naive Bayes and logistic regression.
