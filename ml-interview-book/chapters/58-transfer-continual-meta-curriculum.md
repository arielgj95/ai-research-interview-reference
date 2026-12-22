# Transfer, domain adaptation, meta-learning, continual learning, and curricula

An image classifier trained on indoor photographs may be useful for pictures taken outdoors, but it might also rely on lighting that never occurs in the new setting. Sometimes we can label a few new examples. Sometimes we have only unlabeled samples, or we must learn a new task while retaining an old one. This chapter works through what each setting lets us estimate and how to tell whether transfer actually helps.

Two words recur throughout. The **source** is the data, task or population we already learned from. The **target** is the one we now care about. The settings differ in what is available about the target. In fine-tuning we have some labeled target examples. In domain adaptation we have target inputs but no target labels. In few-shot learning we have a handful of labels for classes never seen before. In continual learning tasks arrive one after another, and earlier data may no longer be available. In multitask learning several tasks are trained at the same time, and in curriculum learning we choose the order of the training examples. Each section below starts from its own definitions, so the sections can be read in any order.

## Transfer learning by fine-tuning

### Backbones, heads and what can change

Most transfer in practice starts from a **pretrained model**, a network already trained on a large source dataset such as ImageNet photographs or web text. It helps to split such a network into two parts. The **backbone** maps an input to a feature vector. The **head** maps that feature vector to the output of a particular task, for example a final linear layer followed by a softmax over 1,000 ImageNet classes. To reuse the model for a new task, we keep the backbone, replace the head with one sized for the new labels, and train on the target data. The decision is how much of the backbone to let change.

A **linear probe** freezes the whole backbone and trains only a new linear head on its features. Training is cheap, it cannot damage the pretrained features, and it answers a useful question: do the existing features already separate the target classes? With a small target set, it is the baseline that everything else must beat.

**Full fine-tuning** updates every parameter, starting from the pretrained values. It can adapt the features to the target, but with few target examples it can also overfit or lose useful pretrained structure. A common compromise is to freeze the early layers, which tend to compute generic features such as edges and textures, and fine-tune only the later ones. A related practice is **layer-wise learning-rate decay**, which gives the later layers larger learning rates and the early layers smaller ones.

**Parameter-efficient fine-tuning** keeps the pretrained weights frozen and adds a small number of new trainable parameters. **Adapters** (Houlsby et al., 2019) insert small bottleneck layers inside each block. Each one projects the hidden state of width $d$ down to a small width $m$, applies a nonlinearity, projects back up to $d$, and adds the result to the original hidden state. **LoRA** (low-rank adaptation; Hu et al., 2021) leaves a weight matrix $W\in\mathbb R^{d\times k}$ frozen and learns a correction of low rank:

```math
W_{\text{adapted}}=W+BA,\qquad B\in\mathbb R^{d\times r},\quad A\in\mathbb R^{r\times k},\quad r\ll\min(d,k).
```

The product $BA$ is a $d\times k$ matrix, but it is described by only $r(d+k)$ numbers. For a $4096\times4096$ projection with $r=8$, that is $8\times8192=65{,}536$ trainable parameters instead of $16{,}777{,}216$, about 0.39%. $B$ is initialized to zero, so $BA=0$ and the adapted model starts exactly at the pretrained one. Because the correction can be merged into $W$ after training, LoRA adds no inference cost.

Freezing parameters and freezing the function the backbone computes are not the same thing. In a model with **batch normalization**, which normalizes each feature using a running estimate of its mean and variance, training mode keeps updating those running statistics even when no gradients are stored for the weights. Dropout also changes the features between passes in training mode. When comparing a frozen probe with a fine-tuned model, say whether those layers ran in training or evaluation mode. If target batch statistics are deliberately used for adaptation, include that as its own configuration.

### Why fine-tuning from a random head can hurt, and LP-FT

Kumar et al. (2022) observed that full fine-tuning can give *better* accuracy on the target's training distribution but *worse* accuracy under a further distribution shift than a linear probe. Their explanation concerns the new head. At the start of fine-tuning the head is random, so its predictions are poor and the loss gradients flowing back into the backbone are large and essentially arbitrary. Those gradients change the features, but only in the directions spanned by the fine-tuning inputs. Features of inputs that look different from the fine-tuning data receive no corrective signal. The head then adapts to the changed features, and an out-of-distribution input, which partly relies on unchanged features, meets a head that no longer matches them. The theory section of this chapter proves the key step for a two-layer linear model: gradient descent cannot change the features in directions orthogonal to the training inputs.

The remedy is simple. First train only the head with the backbone frozen, a linear probe. Then fine-tune everything starting from that head. This is **LP-FT**. Because the head already fits, the initial gradients into the backbone are small, and the features move only as much as the target data require. In their experiments LP-FT matched or improved fine-tuning in distribution and improved out-of-distribution accuracy.

Two related techniques average weights instead of changing the training procedure. **WiSE-FT** (Wortsman et al., 2022) interpolates between the pretrained weights $\theta_0$ and the fine-tuned weights $\theta_1$:

```math
\theta_\alpha=(1-\alpha)\theta_0+\alpha\theta_1,\qquad 0\le\alpha\le1.
```

Intermediate values of $\alpha$ often keep most of the fine-tuned accuracy while recovering much of the pretrained model's robustness. This works when the two models lie in a region where the loss changes smoothly between them, which is typical when one was fine-tuned from the other. **Model soups** average the weights of several models fine-tuned from the same start with different hyperparameters.

### When transfer helps

Transfer helps when three conditions hold together. Source and target share useful structure, the target has limited data, and the pretrained representation captures the variation that matters for the target. **Negative transfer** is the opposite outcome: starting from the source makes the target result worse than training on the target alone. It occurs when the source is so different that its learned features mislead, or when a method forces the model to discard target-specific information. The only way to know which case you are in is to compare with a model trained from scratch on the target, given the same tuning effort. Kornblith, Shlens and Le (2019) found that ImageNet models with higher ImageNet accuracy usually transfer better. The exceptions were tasks with very different image statistics, such as fine-grained or medical images.

### Practice

**Question (fundamentals).** You have 500 labeled X-ray images and a model pretrained on natural photographs. What do you try first, and why?

*Answer.* A linear probe on the frozen backbone, then LP-FT or a parameter-efficient method such as LoRA, compared with a model trained from scratch. With 500 images, full fine-tuning from a random head risks overfitting and distorting the features. The probe shows whether the pretrained features are useful at all. Medical images differ strongly from photographs, so the from-scratch comparison is especially important.

**Question (calculation).** How many trainable parameters does LoRA with rank 16 add to a $1024\times4096$ weight matrix, and what fraction of the matrix is that?

*Answer.* $r(d+k)=16\times(1024+4096)=81{,}920$, against $1024\times4096=4{,}194{,}304$ parameters in the matrix, about 1.95%.

**Question (debugging).** A frozen-backbone probe gives different features for the same image on two consecutive calls. What is the likely cause?

*Answer.* The backbone is in training mode, so dropout is active, or batch normalization is using the batch statistics of different batches. Call the evaluation mode for the backbone, or deliberately choose and report a configuration that uses target batch statistics.

## Domain adaptation

**Domain adaptation** is the setting in which we have labeled data from a source population and want a model that works on a different target population, for which we have few or no labels. Each population is described by a joint distribution of inputs $x$ and labels $y$. We write $p_S(x,y)$ for the source and $p_T(x,y)$ for the target. Any joint distribution can be factored in two ways: $p(x,y)=p(x)\thinspace p(y\mid x)$, or $p(x,y)=p(y)\thinspace p(x\mid y)$. The kinds of shift are named by which factor changes and which stays fixed. Deciding which one applies is the first step, because each kind admits a different correction.

### Identify which distribution changed

Under **covariate shift**, the input distribution changes, $p_T(x)\ne p_S(x)$, while the labeling rule stays the same, $p_T(y\mid x)=p_S(y\mid x)$. A hospital that buys a new scanner produces images with different brightness, but a tumour is still a tumour. Under **label shift**, the class proportions change, $p_T(y)\ne p_S(y)$, while the appearance of each class stays the same, $p_T(x\mid y)=p_S(x\mid y)$. A disease screening model moved from a specialist clinic, where half the patients are ill, to the general population, where few are, is the standard example. Under **concept shift**, the labeling rule itself changes: the same transaction may be labeled fraud this year and not last year. No method based only on unlabeled target inputs can detect or repair a concept shift. That takes new labels.

Unlabeled target inputs can show that input frequencies changed. They cannot establish that the labeling rule stayed the same. That part is an assumption, and it should be stated.

### Covariate shift and importance weighting

Suppose a model has a loss $\ell(x,y)$ for each example, and we want its expected loss on the target, the **target risk** $R_T=\mathbb E_{(x,y)\sim p_T}[\ell(x,y)]$. We have only labeled source examples. Under covariate shift we can still compute $R_T$ by reweighting. Write the expectation as an integral and multiply and divide by $p_S(x)$:

```math
R_T=\int p_T(x)\thinspace p(y\mid x)\thinspace\ell(x,y)\thinspace dx\thinspace dy=\int p_S(x)\thinspace p(y\mid x)\thinspace\frac{p_T(x)}{p_S(x)}\thinspace\ell(x,y)\thinspace dx\thinspace dy=\mathbb E_{(x,y)\sim p_S}\left[w(x)\thinspace\ell(x,y)\right].
```

The **importance weight** $w(x)=p_T(x)/p_S(x)$ is how much more common the input is in the target than in the source. The step uses the shared labeling rule $p(y\mid x)$. It also requires $p_S(x)>0$ wherever $p_T(x)>0$, a condition called **support** or **overlap**. Otherwise the division is undefined. Training a model to minimize the weighted source loss then targets the target risk (Shimodaira, 2000).

**A two-bin example.** Suppose inputs come in two kinds, A and B. In the source population their probabilities are $0.9$ and $0.1$. The target has equal numbers of both. Within each kind the label rule and the classifier are the same, so the error rates within A and B carry over. If those rates are $0.1$ and $0.4$, the source error is $0.9(0.1)+0.1(0.4)=0.13$, while the target error is $0.5(0.1)+0.5(0.4)=0.25$.

With only labeled source rows, weight each row by the target probability of its kind divided by the source probability. The weights are $0.5/0.9=5/9$ and $0.5/0.1=5$. In the source expectation, the first kind's mass times its weight becomes $0.9(5/9)=0.5$, and the second becomes $0.1(5)=0.5$. This reproduces the target calculation. If the source has no B rows, the second weight is undefined. No amount of reweighting can then recover the unknown error on B. You need target labels there, or a supported assumption that supplies the missing quantity.

**The cost of large weights.** Reweighting is unbiased but can be noisy, because a few heavily weighted examples dominate. A useful summary is the **effective sample size**, $(\sum_iw_i)^2/\sum_iw_i^2$. If all weights are equal it equals the number of examples $n$, and it shrinks as the weights become uneven. In the two-bin example the weights average $\mathbb E[w]=1$, and their mean square is $\mathbb E[w^2]=0.9(5/9)^2+0.1(5)^2\approx2.78$. The effective sample size is therefore about $n/2.78=0.36n$: 1,000 source examples carry roughly the information of 360. In practice weights are often clipped at a maximum value, which reduces the variance at the price of some bias.

**Estimating the weights with a domain classifier.** Usually $p_T(x)$ and $p_S(x)$ are unknown, and estimating densities of images or text directly is hopeless. A simpler route is to train a probabilistic classifier to tell source inputs from target inputs. Pool $n_S$ source inputs and $n_T$ target inputs, label them $S$ and $T$, and fit a classifier that outputs $P(T\mid x)$. In the pooled data the prior probability of $T$ is $\pi_T=n_T/(n_S+n_T)$. By Bayes' rule, $P(T\mid x)=\pi_Tp_T(x)/p(x)$ and $P(S\mid x)=\pi_Sp_S(x)/p(x)$, where $p(x)$ is the pooled density. Dividing the two expressions cancels $p(x)$:

```math
\frac{P(T\mid x)}{P(S\mid x)}=\frac{\pi_T}{\pi_S}\cdot\frac{p_T(x)}{p_S(x)}\quad\Longrightarrow\quad w(x)=\frac{P(T\mid x)}{1-P(T\mid x)}\cdot\frac{n_S}{n_T}.
```

With 1,000 source and 500 target inputs, an input to which the classifier assigns $P(T\mid x)=0.6$ gets weight $(0.6/0.4)\times2=3$. The weights are only as good as the classifier's probabilities, so the classifier should be calibrated. A domain classifier that is nearly perfectly accurate is also a warning: the domains barely overlap, and the weights will be extreme.

### Label shift and how to estimate the new class proportions

Under label shift the appearance of each class is fixed, so only the class prior needs correcting. Start from Bayes' rule in the target, $p_T(y\mid x)\propto p(x\mid y)\thinspace p_T(y)$. Substitute $p(x\mid y)=p_S(y\mid x)p_S(x)/p_S(y)$, which is Bayes' rule in the source. The factor $p_S(x)$ appears for every class and cancels when we normalize:

```math
p_T(y\mid x)=\frac{p_S(y\mid x)\thinspace p_T(y)/p_S(y)}{\sum_cp_S(c\mid x)\thinspace p_T(c)/p_S(c)}.
```

The formula needs a positive source prior for each class with positive target prior, an accurate (calibrated) source posterior, and an estimate of the target prior.

**Worked example.** The source has balanced classes, and a particular image gets source positive probability 0.8. The target positive prior is 0.1. The adjusted masses are $0.8(0.1/0.5)=0.16$ for the positive class and $0.2(0.9/0.5)=0.36$ for the negative class. The normalized positive probability is $0.16/0.52=4/13\approx0.308$. Under equal decision costs, the predicted class changes. If the appearance within a class also changes, adjusting the prior alone need not repair the probabilities.

**Estimating the target prior without target labels.** **Black-box shift estimation** (BBSE; Lipton, Wang and Smola, 2018) uses any fixed classifier $\hat y(x)$, even an inaccurate one. On held-out labeled source data, measure the joint frequencies $C_{ij}=P_S(\hat y=i,\thinspace y=j)$. On unlabeled target data, measure how often each label is predicted, $\mu_i=P_T(\hat y=i)$. Under label shift, the probability of a prediction given the true class, $P(\hat y=i\mid y=j)$, is the same in both domains, because the prediction depends only on $x$, and $p(x\mid y)$ did not change. Therefore

```math
\mu_i=\sum_jP(\hat y=i\mid y=j)\thinspace p_T(y=j)=\sum_jC_{ij}\thinspace\frac{p_T(y=j)}{p_S(y=j)}.
```

Writing $w_j=p_T(y=j)/p_S(y=j)$, this is the linear system $\mu=Cw$. If $C$ is invertible, $w=C^{-1}\mu$, and the target prior is $w_j\thinspace p_S(y=j)$.

Take a binary problem with balanced source classes and a classifier that detects 90% of class 1 and 80% of class 0. On source data,

```math
C=\begin{pmatrix}0.5\times0.8&0.5\times0.1\\0.5\times0.2&0.5\times0.9\end{pmatrix}=\begin{pmatrix}0.40&0.05\\0.10&0.45\end{pmatrix},
```

with rows for the predicted class (0, then 1) and columns for the true class. Suppose the target actually has 80% class 0. Then the classifier predicts class 0 for $`0.8\times0.8+0.2\times0.1=66\%`$ of target inputs, so $\mu=(0.66,0.34)$. Solving $Cw=\mu$ gives $w=(1.6,0.4)$, and the estimated target prior is $(1.6\times0.5,0.4\times0.5)=(0.8,0.2)$, the true value. With finite samples, $C$ and $\mu$ are estimates, and an ill-conditioned $C$, from a classifier that confuses classes heavily, magnifies their errors. An alternative is an EM procedure that alternates between adjusting posteriors with the current prior and re-estimating the prior as the average adjusted posterior (Saerens, Latinne and Decaestecker, 2002). It also needs calibrated posteriors.

### A bound on target error

The methods in the next subsection try to make source and target features look alike. A classical bound explains when that helps and when it cannot. Consider binary classification. Let $\mathcal H$ be the set of prediction rules we are willing to use, for example all linear classifiers. For a rule $h$ and a domain $D$, write $\epsilon_D(h)=P_D(h(X)\ne Y)$ for its error. For two rules $h$ and $g$, write $\epsilon_D(h,g)=P_D(h(X)\ne g(X))$ for how often they disagree on that domain's inputs. Disagreement can be measured without labels.

Define the divergence between the domains as the largest difference, over pairs of rules in $\mathcal H$, between how often the rules disagree on source inputs and on target inputs:

```math
d_{\mathcal H\Delta\mathcal H}(S,T)=2\sup_{h,g\in\mathcal H}\left\lvert\epsilon_S(h,g)-\epsilon_T(h,g)\right\rvert.
```

Here $\sup$, the supremum, is the least upper bound, which plays the role of a maximum when the maximum may not be attained. A small divergence means that no pair of rules in $\mathcal H$ can disagree much more often on one domain than on the other.

Let $h^\ast$ be the rule in $\mathcal H$ with the smallest combined error $\epsilon_S(g)+\epsilon_T(g)$, assuming one exists. Write $\lambda=\epsilon_S(h^\ast)+\epsilon_T(h^\ast)$. Now bound the target error of any rule $h$ in three steps.

*Step 1.* Whenever $h$ is wrong on an input, either $h^\ast$ is wrong as well or the two rules disagree. So $\epsilon_T(h)\le\epsilon_T(h^\ast)+\epsilon_T(h,h^\ast)$.

*Step 2.* Move the disagreement from target to source. By the definition of the divergence, $\epsilon_T(h,h^\ast)\le\epsilon_S(h,h^\ast)+\frac12d_{\mathcal H\Delta\mathcal H}(S,T)$.

*Step 3.* On the source, whenever $h$ and $h^\ast$ disagree, at least one of them is wrong. So $\epsilon_S(h,h^\ast)\le\epsilon_S(h)+\epsilon_S(h^\ast)$.

Chaining the three inequalities and collecting $\epsilon_T(h^\ast)+\epsilon_S(h^\ast)=\lambda$ gives

```math
\epsilon_T(h)\le\epsilon_S(h)+\tfrac12d_{\mathcal H\Delta\mathcal H}(S,T)+\lambda.
```

This is the population form of the bound of Ben-David et al. (2010). It says the target error is small if three things are small: the source error, which we can measure; the divergence, which we can estimate from unlabeled data; and $\lambda$, which measures whether one rule can do well on *both* domains at once. Target labels are needed to measure $\lambda$, and that term is where alignment can fail.

A simple example shows the failure. Suppose both domains have exactly the same input distribution, but every source example has label 0 and every target example has label 1. The divergence is zero, because the inputs look identical. Yet any rule that is right on the source is wrong on the target, so the combined error of every rule is one and $\lambda=1$. Making the input distributions match cannot fix a change in the labels. The theory section gives a sharper result: when class proportions differ, perfectly aligned features force errors.

### Alignment methods

The idea behind alignment is to learn a feature map $z=f(x)$ such that source features and target features have the same distribution, while a classifier on $z$ still predicts the source labels well. If the labeling rule on $z$ is shared, the bound above suggests target error will then be close to source error. Methods differ in how they measure and reduce the difference between the two feature distributions.

**Domain-adversarial training.** DANN (Ganin et al., 2016) adds a second head, a **domain classifier** $D$ that takes a feature vector and predicts whether it came from the source or the target. If the domain classifier cannot do better than chance, the two feature distributions are hard to tell apart. Training therefore has opposing goals. The domain classifier tries to minimize its loss $L_d$, while the feature extractor tries to minimize the label loss $L_y$ on source data and to *maximize* $L_d$. With feature parameters $\theta_f$, label-head parameters $\theta_y$ and domain-head parameters $\theta_d$, the objective is the **minimax problem**

```math
\min_{\theta_f,\theta_y}\ \max_{\theta_d}\ \left[L_y(\theta_f,\theta_y)-\lambda L_d(\theta_f,\theta_d)\right],
```

where $\lambda>0$ trades the two goals. Maximizing $-\lambda L_d$ over $\theta_d$ is the same as minimizing the domain loss.

A **gradient reversal layer** implements this in one ordinary backward pass. It sits between the features and the domain classifier. In the forward pass it is the identity, passing the features unchanged. In the backward pass it multiplies the gradient by $-\lambda$. The domain classifier's own parameters therefore receive the normal gradient of $L_d$ and learn to classify domains. The feature extractor receives the negated gradient and moves to make domains harder to tell apart. Training is unstable in the way minimax games often are, so $\lambda$ is usually increased gradually from 0 during training. Ganin et al. used $\lambda_p=2/(1+e^{-10p})-1$, where $p$ runs from 0 to 1 over training.

*Practice with a gradient reversal layer.* The task loss sends the encoder the gradient $(2,1)$, and the domain loss would send it $(4,-2)$ through an ordinary identity layer. Set the reversal factor to $\lambda=0.5$. The encoder receives $(2,1)-0.5(4,-2)=(0,2)$, so a gradient descent step of size $0.1$ changes its two weights by $(0,-0.2)$. A task head gradient of 3 still gives an update of $-0.3$. A domain head gradient of $-4$ still gives an update of $+0.4$. Only the derivative on the path from the domain head back to the encoder changes sign. Test an implementation by checking that the forward outputs are equal and by checking all three gradients separately.

The check below gives the two heads independent trainable offsets. A hook changes the derivative of the domain branch's copy of the encoder output. The task branch sees the original output, so its gradient stays intact.

```python
import torch

encoder_output = torch.tensor([1.0, 3.0], requires_grad=True)
task_offset = torch.tensor(0.0, requires_grad=True)
domain_offset = torch.tensor(0.0, requires_grad=True)
domain_input = encoder_output.clone()
domain_input.register_hook(lambda gradient: -0.5 * gradient)
torch.testing.assert_close(domain_input, encoder_output)

task_loss = encoder_output @ torch.tensor([2.0, 1.0]) + 3 * task_offset
domain_loss = domain_input @ torch.tensor([4.0, -2.0]) - 4 * domain_offset
(task_loss + domain_loss).backward()
torch.testing.assert_close(encoder_output.grad, torch.tensor([0.0, 2.0]))
torch.testing.assert_close(task_offset.grad, torch.tensor(3.0))
torch.testing.assert_close(domain_offset.grad, torch.tensor(-4.0))
```

**Maximum mean discrepancy.** Instead of training an adversary, one can compute a distance between the two feature distributions and add it to the loss. The simplest choice compares means. If $\mu_S$ and $\mu_T$ are the average source and target features, $\lVert\mu_S-\mu_T\rVert^2$ is zero when the means agree. But two distributions can share a mean and still differ. Source features $\lbrace0,2\rbrace$ and target features $\lbrace1,1\rbrace$ both have mean 1, yet one is spread out and the other is not.

The fix is to compare the means of richer features. Map each value $x$ to a feature vector $\phi(x)$ and compare the averages $\mathbb E_S[\phi(x)]$ and $\mathbb E_T[\phi(x)]$. With $\phi(x)=(x^2,\sqrt2\thinspace x,1)$, the average now records both the mean and the mean square. For the example above, the source has mean square $(0+4)/2=2$ and the target has mean square 1, so the difference is detected. The squared distance between the averaged feature vectors is the **maximum mean discrepancy**:

```math
\mathrm{MMD}^2=\left\lVert\mathbb E_{x\sim S}[\phi(x)]-\mathbb E_{y\sim T}[\phi(y)]\right\rVert^2.
```

We never need to compute $\phi$ explicitly. Expand the square, using independent copies $x,x'$ from the source and $y,y'$ from the target:

```math
\mathrm{MMD}^2=\mathbb E\left[\phi(x)^\top\phi(x')\right]+\mathbb E\left[\phi(y)^\top\phi(y')\right]-2\thinspace\mathbb E\left[\phi(x)^\top\phi(y)\right].
```

Only inner products of feature vectors appear. A **kernel** is a function $k(a,b)$ that equals such an inner product, $k(a,b)=\phi(a)^\top\phi(b)$, for some feature map $\phi$. The feature map above has kernel $\phi(a)^\top\phi(b)=a^2b^2+2ab+1=(ab+1)^2$. So

```math
\mathrm{MMD}^2=\mathbb E\left[k(x,x')\right]+\mathbb E\left[k(y,y')\right]-2\thinspace\mathbb E\left[k(x,y)\right],
```

and each expectation is estimated by averaging the kernel over pairs of samples. Check the example with $k(a,b)=(ab+1)^2$. The source pairs $(0,0),(0,2),(2,0),(2,2)$ give kernel values $1,1,1,25$, average 7. The target pairs all give $(1+1)^2=4$. The cross pairs give $(0+1)^2=1$ and $(2+1)^2=9$, average 5. So $\mathrm{MMD}^2=7+4-2\times5=1$. That is exactly the squared difference of the mean squares, $(2-1)^2$, as the feature vector predicts.

The most common choice is the **Gaussian kernel** $k(a,b)=\exp\left(-\lVert a-b\rVert^2/(2s^2)\right)$ with a bandwidth $s$. Its feature map is infinite-dimensional and, in effect, records every moment of the distribution. As a result, MMD with a Gaussian kernel is zero only when the two distributions are identical (Gretton et al., 2012). For the same example with $s=1$, the averages are $0.568$, $1$ and $0.607$, giving $\mathrm{MMD}^2\approx0.355$. Averaging over all pairs, including each sample with itself, gives a slightly biased estimate. The unbiased version leaves out the pairs of a sample with itself. Domain-adaptation methods add an MMD term between source and target feature batches to the training loss (Long et al., 2015).

**CORAL.** CORAL (correlation alignment; Sun, Feng and Saenko, 2016) matches second-order statistics. Let $C_S$ and $C_T$ be the covariance matrices of source and target features, after each feature has been centred. A linear map that gives source features the target covariance has two steps. **Whitening** multiplies by $C_S^{-1/2}$, the inverse of the matrix square root, which turns the source covariance into the identity. **Re-colouring** multiplies by $C_T^{1/2}$, which turns the identity into the target covariance. With feature vectors as rows of $X_S$,

```math
X_S\mapsto X_SC_S^{-1/2}C_T^{1/2}.
```

To check this, write $A=C_S^{-1/2}C_T^{1/2}$. The new covariance is $A^\top C_SA=C_T^{1/2}C_S^{-1/2}C_SC_S^{-1/2}C_T^{1/2}=C_T$, using that the square roots of covariance matrices are symmetric. For example, with $C_S=\mathrm{diag}(4,1)$ and $C_T=\mathrm{diag}(1,9)$, $A=\mathrm{diag}(1/2,1)\cdot\mathrm{diag}(1,3)=\mathrm{diag}(1/2,3)$. The source feature $(2,1)$ becomes $(1,3)$. The first coordinate is shrunk by half, matching a standard deviation that falls from 2 to 1, and the second is tripled, matching one that rises from 1 to 3. **Deep CORAL** (Sun and Saenko, 2016) instead adds a penalty to the network's loss, $\frac{1}{4d^2}\lVert C_S-C_T\rVert_F^2$. Here $d$ is the feature dimension and $\lVert\cdot\rVert_F$, the Frobenius norm, is the square root of the sum of squared entries.

**Re-estimating normalization statistics (AdaBN).** A batch-normalization layer standardizes each feature with a mean $m$ and standard deviation $s$, computing $(u-m)/s$, then applies a learned scale and shift. At test time, $m$ and $s$ are running averages collected on the training data. **AdaBN** (Li et al., 2018) simply recomputes $m$ and $s$ on target inputs and changes nothing else. It needs no labels and no training.

It is strong when the shift acts like a change of scale and offset on each feature. Suppose a feature becomes $u'=au+b$ in the target, with $a>0$. Its target mean is $am+b$ and its standard deviation is $as$, so the re-normalized value is

```math
\frac{u'-(am+b)}{as}=\frac{au+b-am-b}{as}=\frac{u-m}{s},
```

exactly what the source model saw. The chapter's laboratory dims and brightens digit images, mapping each pixel $x$ to $0.5x+0.4$ after a slight blur. AdaBN alone lifts target accuracy from near chance to about 87%. When the shift is not of this form, for example when objects change shape, re-normalization helps less.

### Self-training

**Self-training** uses the model's own predictions as labels. Train on the source, predict the unlabeled target inputs, keep the predictions whose probability exceeds a threshold such as 0.9 as **pseudo-labels**, and retrain on them, possibly repeating. It relies on the **cluster assumption**: target inputs form groups, each group shares a label, and the decision boundary should pass through the sparse regions between groups. Confident predictions are then mostly correct and push the boundary away from the groups. The danger is **confirmation bias**. If the initial model is systematically wrong on some region, its confident mistakes become training labels and the error is reinforced. In the laboratory, self-training from a source model that was near chance on the target stayed near chance. After AdaBN had made the initial predictions reasonable, self-training improved them. The semi-supervised section below derives the standard loss and its evaluation pitfalls.

### Test-time adaptation

**Test-time adaptation** updates part of a deployed model using the unlabeled inputs it receives, without access to the source data. **TENT** (Wang et al., 2021) minimizes the **entropy** of the model's predictions on each test batch. The entropy of a probability vector $p$ is $H(p)=-\sum_kp_k\log p_k$. It is largest for a uniform prediction, $\log2\approx0.693$ for two classes at $(0.5,0.5)$, and smaller for a confident one, $0.325$ at $(0.9,0.1)$. TENT updates only the scale and shift parameters of the normalization layers, after replacing their statistics with those of the test batch. The hope is that a model that becomes more confident on target inputs is also more often correct.

The risks follow from the objective. Predicting the same class for everything has zero entropy, so the procedure can collapse to confident wrong predictions, especially under a stream whose shift keeps changing. The prediction for one input depends on the other inputs in its batch, so a batch containing a single class biases the statistics. And with no labels, nothing signals failure.

The order of the stream matters. An **episodic** protocol resets the adaptation state at each episode boundary. A **continual** protocol carries the state forward, so an unusual batch can influence later predictions. Compare those modes on the same ordered data, state whether each input is predicted before or after the update it contributes to, and keep labels aside only for scoring. If production predicts one item at a time, tuning batch statistics on a shuffled held-out set measures a different procedure from the one that will be deployed.

### Domain generalization

**Domain generalization** asks for more than adaptation. The model trains on several source domains, for example photographs, sketches and paintings, and must perform on a new domain of which it sees *no* data, not even unlabeled inputs. **Invariant risk minimization** (IRM; Arjovsky et al., 2019) looks for features on which the same classifier is optimal in every training domain. The hope is that such features are causal and keep working in new domains. The theory section shows its behaviour on a small linear problem. **Group distributionally robust optimization** (group DRO; Sagawa et al., 2020) minimizes the worst domain's loss instead of the average. If a model has loss 0.2 on a domain that makes up 90% of the training data and 0.8 on one that makes up 10%, the average loss is $0.9\times0.2+0.1\times0.8=0.26$, which hides the poor domain. Group DRO's objective is $\max(0.2,0.8)=0.8$, and training on it shifts effort to the poor domain. In practice it keeps a weight $q_g$ for each domain and raises the weights of domains with high loss, $q_g\propto q_g\thinspace e^{\eta\ell_g}$ after each step.

A large re-evaluation, DomainBed (Gulrajani and Lopez-Paz, 2021), found that plain empirical risk minimization on the pooled sources, with careful model selection, matched or beat most specialized methods. The key word is *selection*. Choosing hyperparameters by accuracy on the test domain uses information that a real deployment does not have. Fair protocols select on held-out data from the training domains, or leave one training domain out in turn. Improvements must be measured against a well-tuned baseline under such a protocol.

### Practice

**Question (fundamentals).** A model trained in one country is deployed in another. Name the three kinds of shift and one diagnostic that distinguishes covariate shift from label shift.

*Answer.* The three are covariate shift (input distribution changes, labeling rule fixed), label shift (class proportions change, class appearance fixed) and concept shift (labeling rule changes). One diagnostic is to compare the distribution of predicted labels on the target with the prediction for a BBSE-estimated prior. Under label shift, $\mu=Cw$ must have a solution with nonnegative $w$. A solution with negative entries suggests the label-shift assumption fails. A small labeled target sample settles the question more directly.

**Question (calculation).** A domain classifier is trained on 2,000 source and 1,000 target inputs and gives $P(T\mid x)=0.25$ for a source example. What importance weight does that example get?

*Answer.* $w=(0.25/0.75)\times(2000/1000)=2/3$.

**Question (calculation).** With the confusion matrix $C$ of the BBSE example above, the target predicted-class frequencies are $\mu=(0.425,0.575)$. Estimate the target prior.

*Answer.* Solve $0.40w_0+0.05w_1=0.425$ and $0.10w_0+0.45w_1=0.575$. From the first equation, $w_0=(0.425-0.05w_1)/0.4$. Substituting into the second gives $0.10625-0.0125w_1+0.45w_1=0.575$, so $w_1=1.0714$ and $w_0=0.9286$. The prior is about $(0.464,0.536)$.

**Question (judgement).** A domain-adversarial model makes the source and target features indistinguishable, yet target accuracy fell. Give two reasons.

*Answer.* If class proportions differ, perfectly aligned features force errors on at least one domain, as the theory section shows. Alignment may also have matched target cats to source dogs, which makes $\lambda$ in the bound large. Check class proportions with BBSE, consider class-conditional or class-weighted alignment, and validate on a small labeled target sample.

**Question (hard, case).** A model that detects a disease has AUROC 0.95 at hospital A, where 30% of patients are ill. At hospital B, where 5% are ill, its AUROC is 0.92 on 2,000 patients, 100 of them ill, and doctors say its probabilities are too high. What changed, and what do you do?

*Answer.* First separate ranking from probability. AUROC is the chance that a random ill patient scores higher than a random healthy one. It can stay high while every probability is wrong.

Test the simplest explanation, label shift. If only the share of ill patients changed, a score of 0.6 at A should be corrected by Bayes' rule. The masses are $0.6(0.05/0.30)=0.1$ for ill and $0.4(0.95/0.70)=0.543$ for healthy, so the corrected probability is $0.1/0.643=0.156$. That is a large change, and it matches the doctors' complaint.

The two AUROC values give a second clue. AUROC compares ill with healthy patients, so it does not depend on how many of each there are. Under pure label shift it should stay at 0.95, apart from sampling noise. With only 100 ill patients the noise is not small: the Hanley–McNeil approximation gives a standard error of about 0.019 for the 0.92. The drop of 0.03 is about 1.6 standard errors even if we treat 0.95 as exact. It raises a doubt about pure label shift and does not settle it.

Next, use labeled patients from B, split into one part for fitting and one for testing. Apply the prior correction and draw a reliability diagram on the test part. If it lies near the diagonal, the correction is enough. If it does not, look for errors that cluster by scanner, protocol, age group or disease severity, because then the appearance of the classes or the labeling rule changed. Recalibration on the fitting part can repair the probabilities if the ranking is still good enough. If the ranking has failed for one scanner, no calibration map based on the score alone will restore it, and the model needs data from that scanner.

*Follow-up: "Why not fit temperature scaling on all the data from B and report the result?"* The same patients would then fit the correction and grade it. Temperature scaling also changes only the spread of the logits. A change in prevalence shifts every logit by the same constant, here $\log(0.05/0.95)-\log(0.30/0.70)=-2.10$, and a temperature cannot produce a shift. Chapter 63 (question A9) has a short version of this case with a simulation.

```python
# Checks for the domain-adaptation section.
import numpy as np
w = np.array([5 / 9, 5.0]); p = np.array([0.9, 0.1])
print("two-bin weighted error", p @ (w * np.array([0.1, 0.4])), " effective sample fraction", round((p @ w) ** 2 / (p @ w ** 2), 3))
print("domain-classifier weights", 0.6 / 0.4 * 1000 / 500, round(0.25 / 0.75 * 2000 / 1000, 4))
ill, well = 0.6 * 0.05 / 0.30, 0.4 * 0.95 / 0.70; logit = lambda q: np.log(q / (1 - q)); a, m1, m0 = 0.92, 100, 1900
print("hospital B: corrected probability", round(ill / (ill + well), 3), " logit shift", round(logit(0.05) - logit(0.30), 2))
assert np.isclose(logit(ill / (ill + well)) - logit(0.6), logit(0.05) - logit(0.30))
se = np.sqrt((a * (1 - a) + (m1 - 1) * (a / (2 - a) - a**2) + (m0 - 1) * (2 * a**2 / (1 + a) - a**2)) / (m1 * m0))
print("Hanley-McNeil standard error", round(se, 3), " drop in standard errors", round(0.03 / se, 1))
C = np.array([[0.40, 0.05], [0.10, 0.45]])
for mu in (np.array([0.66, 0.34]), np.array([0.425, 0.575])):
    print("BBSE target prior", (np.linalg.solve(C, mu) * 0.5).round(3))
def mmd2(k, X, Y): return k(X[:, None], X[None]).mean() + k(Y[:, None], Y[None]).mean() - 2 * k(X[:, None], Y[None]).mean()
S, T = np.array([0.0, 2.0]), np.array([1.0, 1.0])
print("MMD^2 linear", mmd2(lambda a, b: a * b, S, T), " quadratic", mmd2(lambda a, b: (a * b + 1) ** 2, S, T),
      " Gaussian", round(mmd2(lambda a, b: np.exp(-(a - b) ** 2 / 2), S, T), 3))
A = np.diag([0.5, 1.0]) @ np.diag([1.0, 3.0])
print("CORAL map of (2, 1):", np.array([2.0, 1.0]) @ A, " new covariance", np.diag(A.T @ np.diag([4.0, 1.0]) @ A))
u = np.random.default_rng(0).normal(3, 2, 10000); v = 0.5 * u + 0.4
print("AdaBN: largest difference after re-normalizing", np.abs((u - u.mean()) / u.std() - (v - v.mean()) / v.std()).max())
H = lambda q: -(q * np.log(q)).sum()
print("entropy", round(H(np.array([0.5, 0.5])), 3), round(H(np.array([0.9, 0.1])), 3))
```

## Few-shot learning and meta-learning

### The problem: learning a class from a handful of examples

Suppose a wildlife app must recognize five bird species that were not in its training data, and the ecologists can supply only one labelled photograph of each. An ordinary classifier trained from scratch on five images would memorize them and generalize poorly. What makes the task feasible is that we have plenty of labelled photographs of *other* species. The question is how to turn experience with many old classes into the ability to learn a new class from very few examples.

This is the **few-shot classification** problem. A few terms make it precise.

The **base classes** are the classes with plenty of labelled data, used for training. The **novel classes** are the new classes we must recognize at test time. They are disjoint from the base classes: no novel class appears during training.

An **$N$-way $K$-shot task** asks the model to distinguish $N$ novel classes after seeing $K$ labelled examples of each. The bird example is 5-way 1-shot. The $N\times K$ labelled examples form the **support set**. The examples we must then classify form the **query set**. The model may use the support labels; the query labels are used only to score it.

**Meta-learning**, sometimes described as "learning to learn", trains a model so that it becomes good at solving such small tasks. Its central device is the **episode**. To build one training episode, sample $N$ classes from the base classes, sample $K$ support examples and some query examples from each, and ask the model to classify the queries using only the support set. The training loss is the query loss. Because each episode has the same shape as a test task, training practices exactly the skill that will be tested. At evaluation time, episodes are drawn from the novel classes in the same way.

Because a single episode contains only $N\times K$ support examples, test accuracy varies a lot from episode to episode. Papers therefore report the mean accuracy over many test episodes, often 600 or more, with a 95% confidence interval. If the episode accuracies have standard deviation $s$ over $n$ independent episodes, the approximate interval is the mean $\pm1.96\thinspace s/\sqrt n$. With $s=0.08$ and $n=600$, the half-width is $1.96\times0.08/\sqrt{600}\approx0.0064$, or about 0.6 percentage points. Two methods whose means differ by less than this are not clearly distinguished.

There are two broad families of methods. **Metric-based methods** learn an embedding in which a new class can be recognized by comparing distances. **Optimization-based methods** such as MAML learn a starting point from which a few gradient steps fit a new task. We take each in turn.

### Embeddings and prototypical networks

An **embedding network** $f_\phi$ is a neural network with parameters $\phi$ that maps an input $x$, such as an image, to a vector $f_\phi(x)$ of $d$ real numbers. The aim is that inputs of the same class map to nearby vectors and inputs of different classes map to distant ones. If that holds even for classes the network never saw, a new class can be learned simply by remembering where its few examples land.

**Prototypical networks** (Snell, Swersky and Zemel, 2017) implement this idea as directly as possible. Let $S_k$ be the support examples of class $k$, with $\lvert S_k\rvert=K$. The **prototype** of class $k$ is the mean of their embeddings:

```math
c_k=\frac1K\sum_{x_i\in S_k}f_\phi(x_i).
```

A query $x$ is classified by its squared Euclidean distance to each prototype. To turn distances into probabilities, the model applies a **softmax** to the negative distances. The softmax of numbers $s_1,\dots,s_N$ is the vector with entries $e^{s_k}/\sum_je^{s_j}$; its entries are positive and sum to one, and larger inputs receive larger probabilities. Thus

```math
p_\phi(y=k\mid x)=\frac{\exp\left(-\lVert f_\phi(x)-c_k\rVert^2\right)}{\sum_{j=1}^N\exp\left(-\lVert f_\phi(x)-c_j\rVert^2\right)}.
```

The nearest prototype gets the highest probability.

**A worked example.** Take a two-dimensional embedding, a 2-way 2-shot task and a frozen encoder. Class A's support examples land at $(0,0)$ and $(2,0)$, and class B's at $(2,2)$ and $(4,2)$. The prototypes are the averages, $c_A=(1,0)$ and $c_B=(3,2)$.

A query at $(1,1)$ has squared distance $(1-1)^2+(1-0)^2=1$ to $c_A$ and $(1-3)^2+(1-2)^2=5$ to $c_B$. The probabilities are

```math
p(A\mid x)=\frac{e^{-1}}{e^{-1}+e^{-5}}=\frac{1}{1+e^{-4}}\approx0.982,\qquad p(B\mid x)\approx0.018.
```

A query at $(2,1)$ has squared distance $1+1=2$ to $c_A$ and $1+1=2$ to $c_B$. Each class gets probability exactly $1/2$. If the system must output a single label, the tie rule has to be decided before the evaluation is run. Notice also that the queries played no role in forming the prototypes. That separation between support and query data is what makes the query accuracy an honest estimate.

**Training.** During meta-training, $\phi$ is unknown. For each episode we compute the prototypes from the support set and the probabilities for each query, then take the **cross-entropy loss**, the negative log probability of the correct class, averaged over the queries. In the example, if $(1,1)$ is a class A query, its loss is $-\log0.982\approx0.018$. Gradient descent on this loss changes $\phi$. The gradient flows into $\phi$ through both the query embedding and the prototypes, because the prototypes are themselves computed with $f_\phi$. Over many episodes the network learns an embedding in which class means separate classes well.

**Why a prototypical network is a linear classifier.** Expand the squared distance, writing $z=f_\phi(x)$:

```math
\lVert z-c_k\rVert^2=(z-c_k)^\top(z-c_k)=z^\top z-2c_k^\top z+c_k^\top c_k.
```

The term $z^\top z$ is the same for every class $k$. Adding the same number to every input of a softmax does not change its output, since the common factor $e^{\text{const}}$ cancels from numerator and denominator. So we may drop $-z^\top z$ and use the scores

```math
-\lVert z-c_k\rVert^2+z^\top z=2c_k^\top z-\lVert c_k\rVert^2=w_k^\top z+b_k,\qquad w_k=2c_k,\quad b_k=-\lVert c_k\rVert^2.
```

These are the scores of an ordinary linear softmax classifier on the embedding, with weights and biases read off from the prototypes. The prototypes are a way of writing down a linear classifier from $K$ examples without any training on the new classes. In the example above, $w_A=(2,0)$, $b_A=-1$, $w_B=(6,4)$ and $b_B=-13$. For the query $(1,1)$ the scores are $2-1=1$ and $10-13=-3$. They differ by 4, exactly as the negative distances $-1$ and $-5$ did.

**Why the mean is the right prototype.** Among all points $c$, the mean of the support embeddings $z_1,\dots,z_K$ minimizes the total squared distance $\sum_i\lVert z_i-c\rVert^2$. To see this, set the gradient with respect to $c$ to zero:

```math
\nabla_c\sum_{i=1}^K\lVert z_i-c\rVert^2=-2\sum_{i=1}^K(z_i-c)=0\quad\Longrightarrow\quad c=\frac1K\sum_{i=1}^Kz_i.
```

The function is a sum of convex quadratics, so this stationary point is the minimum.

The same property holds for a whole family of distance-like functions called **Bregman divergences**. Pick a strictly convex, differentiable function $F$. The Bregman divergence between $x$ and $c$ is the gap between $F(x)$ and the tangent line of $F$ drawn at $c$:

```math
D_F(x,c)=F(x)-F(c)-\nabla F(c)^\top(x-c).
```

Because $F$ is convex, it lies above its tangents, so $D_F\ge0$, with equality only when $x=c$. With $F(x)=\lVert x\rVert^2$ we get $\lVert x\rVert^2-\lVert c\rVert^2-2c^\top(x-c)=\lVert x-c\rVert^2$, the squared Euclidean distance.

Let $m$ be the mean of $z_1,\dots,z_K$. Compare the total divergence to an arbitrary $c$ with the total divergence to $m$. The terms $F(z_i)$ appear in both totals and cancel. The tangent term at $m$ vanishes because $\sum_i(z_i-m)=0$. The tangent term at $c$ becomes $\sum_i(z_i-c)=K(m-c)$. What remains is

```math
\sum_{i=1}^KD_F(z_i,c)-\sum_{i=1}^KD_F(z_i,m)=K\left[F(m)-F(c)-\nabla F(c)^\top(m-c)\right]=K\thinspace D_F(m,c)\ge0.
```

So the mean minimizes the total divergence for every Bregman divergence, not only for squared Euclidean distance (Banerjee et al., 2005). This is the precise sense of the statement that the mean is the natural prototype for these distances. For a distance that is not a Bregman divergence, such as the plain Euclidean distance $\lVert x-c\rVert$ without the square, the minimizer is generally a different point; for that distance it is the geometric median.

**Other metric-based methods.** **Matching networks** (Vinyals et al., 2016) do not average. They compare the query with every support example, turn the similarities into weights that sum to one, and predict the weighted average of the support labels. **Relation networks** (Sung et al., 2018) replace the fixed distance by a small network that takes a query embedding and a class embedding and outputs a similarity score.

**A strong simple baseline.** Two careful studies changed how the field reads these methods. Chen et al. (2019) and Tian et al. (2020) trained one ordinary classifier on all base classes at once, discarded its output layer, and used the remaining network as a fixed embedding. On each novel task they fitted only a linear classifier, or a nearest-mean classifier, on the support embeddings. This plain recipe matched or beat many elaborate meta-learning methods on the standard benchmarks. The lesson is that most of the benefit comes from a good representation, and the specific episodic procedure matters less. When proposing a new few-shot method, compare it with this baseline under the same backbone and training budget.

### MAML: learning an initialization that adapts quickly

**The idea.** Model-agnostic meta-learning, or **MAML** (Finn, Abbeel and Levine, 2017), takes a different approach. Instead of learning a fixed embedding, it learns a starting point for gradient descent. Let $\theta$ be all the parameters of a model. For a new task, MAML takes a few gradient steps on the task's support set, starting from $\theta$. The goal is to choose $\theta$ so that, after those few steps, the model does well on the task's query set. The method is called model-agnostic because it uses only gradients and so applies to any model trained by gradient descent, including classifiers, regressors and reinforcement-learning policies.

**The objective.** For a task $\mathcal T$, write $L_s(\theta)$ for the loss on its support set and $L_q(\theta)$ for the loss on its query set. Both are numbers that depend on the parameters. With one inner gradient step of size $\alpha$, the **adapted parameters** are

```math
\theta'=\theta-\alpha\nabla_\theta L_s(\theta).
```

MAML chooses $\theta$ to minimize the query loss after adaptation, summed over training tasks:

```math
\min_\theta\sum_{\mathcal T}L_q^{\mathcal T}\big(\theta'_{\mathcal T}(\theta)\big).
```

The inner step adapts to a task. The outer minimization, called the **meta-update**, improves the starting point. Note the order: the query loss is evaluated at $\theta'$, but we differentiate with respect to $\theta$. To do that we must account for how $\theta'$ depends on $\theta$.

**The meta-gradient in one dimension.** Start with a single parameter and quadratic losses, where every step can be written out. Let the support loss be $L_s(\theta)=\frac a2(\theta-s)^2$, a bowl with minimum at $s$ and curvature $a>0$. Let the query loss be $L_q(\theta)=\frac b2(\theta-q)^2$, with minimum at $q$ and curvature $b>0$.

The support gradient is $L_s'(\theta)=a(\theta-s)$. The adapted parameter is therefore

```math
\theta'=\theta-\alpha a(\theta-s)=(1-\alpha a)\theta+\alpha as.
```

The meta-objective is $L_q(\theta')=\frac b2(\theta'-q)^2$. By the chain rule, its derivative with respect to $\theta$ is the derivative of $L_q$ at $\theta'$ times the derivative of $\theta'$ with respect to $\theta$:

```math
\frac{d}{d\theta}L_q(\theta')=L_q'(\theta')\cdot\frac{d\theta'}{d\theta}=b(\theta'-q)\cdot(1-\alpha a).
```

The factor $1-\alpha a$ equals $1-\alpha L_s''(\theta)$, one minus the step size times the second derivative of the support loss. It measures how much a change in the starting point survives the inner step. If $\alpha a$ is close to 1, the inner step jumps almost to $s$ wherever it starts, so the starting point barely matters and the meta-gradient is small.

Take numbers: $a=2$, $s=1$, $b=1$, $q=3$, $\alpha=0.1$ and $\theta=0$. Then $\theta'=0.8\times0+0.1\times2\times1=0.2$. The query gradient at $\theta'$ is $1\times(0.2-3)=-2.8$. The meta-gradient is $-2.8\times0.8=-2.24$. A finite-difference check, evaluating the meta-objective at $\theta=\pm10^{-6}$, gives the same value.

Setting the meta-gradient to zero gives $\theta'=q$, so the best initialization satisfies $(1-\alpha a)\theta+\alpha as=q$, that is,

```math
\theta^\ast=\frac{q-\alpha as}{1-\alpha a}=\frac{3-0.2}{0.8}=3.5.
```

The best starting point is not the query optimum $q=3$. MAML deliberately starts beyond it, at 3.5, because it knows the inner step will pull the parameter toward the support optimum $s=1$. MAML optimizes where adaptation *ends*, not where it begins.

**The meta-gradient in general.** Now let $\theta$ be a vector of $P$ parameters. The **Hessian** $H_s(\theta)=\nabla^2L_s(\theta)$ is the $P\times P$ matrix of second derivatives, with entries $\partial^2L_s/\partial\theta_i\partial\theta_j$. It is the matrix version of $a$ above. The **Jacobian** of $\theta'$ with respect to $\theta$ is the matrix whose $(i,j)$ entry is $`\partial\theta'_i/\partial\theta_j`$. Differentiating $\theta'=\theta-\alpha\nabla L_s(\theta)$ entry by entry gives

```math
\frac{\partial\theta'}{\partial\theta}=I-\alpha H_s(\theta),
```

because the derivative of $\theta$ with respect to itself is the identity $I$, and the derivative of the gradient $\nabla L_s$ is the Hessian.

The multivariate chain rule says that the gradient of $L_q(\theta')$ with respect to $\theta$ is the transposed Jacobian times the gradient of $L_q$ at $\theta'$:

```math
\nabla_\theta L_q(\theta')=\left(\frac{\partial\theta'}{\partial\theta}\right)^\top\nabla L_q(\theta')=\left(I-\alpha H_s(\theta)\right)\nabla L_q(\theta').
```

The transpose disappears because a Hessian is symmetric when the loss has continuous second derivatives: the order of differentiation does not matter. In one dimension this formula reduces to the scalar result $(1-\alpha a)\cdot b(\theta'-q)$.

**Computing it without forming the Hessian.** A network with $P=10^7$ parameters has a Hessian with $10^{14}$ entries, far too many to store. We never need the matrix itself, only its product with the vector $v=\nabla L_q(\theta')$. That **Hessian-vector product** can be computed as the gradient of the scalar $\nabla L_s(\theta)^\top v$ with respect to $\theta$, holding $v$ fixed, since $\nabla_\theta\left(\nabla L_s(\theta)^\top v\right)=H_s(\theta)v$. Automatic differentiation computes this at a cost of a small constant number of gradient evaluations. In practice one writes the inner step as part of the computation graph (in PyTorch, with `create_graph=True` when computing the inner gradient) and lets back-propagation through the inner step produce $H_sv$ automatically. The price is memory: the activations of the inner step must be kept for the backward pass.

**Several inner steps.** With $k$ inner steps $\theta_0=\theta$ and $\theta_{t+1}=\theta_t-\alpha\nabla L_s(\theta_t)$, the chain rule applies once per step, and the Jacobian is a product:

```math
\nabla_\theta L_q(\theta_k)=\left(I-\alpha H_s(\theta_0)\right)\left(I-\alpha H_s(\theta_1)\right)\cdots\left(I-\alpha H_s(\theta_{k-1})\right)\nabla L_q(\theta_k).
```

Memory grows linearly with $k$, because every intermediate step must be stored. The product of matrices can also shrink or blow up the gradient, just as in back-propagation through time in a recurrent network. That is one reason MAML training becomes unstable with many inner steps.

**First-order MAML.** **First-order MAML** (FOMAML) drops the Hessian terms and uses $\nabla L_q(\theta')$ as if it were the meta-gradient. It saves the memory and the second-order computation. It is an approximation, and it can be poor. In the one-dimensional example it uses $-2.8$ instead of $-2.24$. In the extreme case $\alpha a=1$, the inner step lands exactly at $s$ from any starting point, so the true meta-gradient is zero, while the first-order estimate $b(s-q)$ is not.

With a single task, the two methods still stop at the same place, because both gradients vanish when $\theta'=q$. With several tasks, they generally disagree. Take two tasks with $\alpha=0.1$ and $b=1$. Task 1 has $a=2$, $s=1$, $q=3$, so its factor is $c_1=1-0.2=0.8$. Task 2 has $a=8$, $s=0$, $q=-1$, so its factor is $c_2=1-0.8=0.2$. Writing the adapted parameter as $`\theta'_t=c_t\theta+\alpha a_ts_t`$, the exact MAML condition is $`\sum_tc_t(\theta'_t-q_t)=0`$, which gives

```math
\theta_{\text{MAML}}=\frac{\sum_tc_t(q_t-\alpha a_ts_t)}{\sum_tc_t^2}=\frac{0.8\times2.8+0.2\times(-1)}{0.64+0.04}=3.0.
```

The first-order condition drops the factors $c_t$ from the gradient, $`\sum_t(\theta'_t-q_t)=0`$, which gives $\theta_{\text{FO}}=\sum_t(q_t-\alpha a_ts_t)/\sum_tc_t=(2.8-1)/1.0=1.8$. The post-adaptation query loss is 1.36 for MAML and 1.85 for FOMAML. The exact method gives task 2 little influence because its inner step nearly ignores the starting point. The first-order method treats both tasks equally. In practice FOMAML often performs close to MAML on standard image benchmarks, but the example shows the approximation is a modelling choice, not an identity.

**Reptile.** Reptile (Nichol, Achiam and Schulman, 2018) is an even simpler first-order method. For a sampled task, run $k$ steps of stochastic gradient descent from $\theta$ to obtain $\tilde\theta$, then move the initialization part of the way toward the result:

```math
\theta\leftarrow\theta+\beta\left(\tilde\theta-\theta\right),
```

where $\beta$ is the outer step size. It needs no separate query set and no second derivatives.

It is worth seeing why this does more than ordinary training. With $k=1$, $\tilde\theta-\theta=-\alpha g_1$, where $g_1$ is the gradient on one minibatch, so Reptile is just stochastic gradient descent on the average loss over tasks. The difference appears with two or more steps. Let $g_1$ and $g_2$ be the gradients of the losses on two minibatches from the same task, and $H_1$ and $H_2$ their Hessians, all evaluated at $\theta$. Two steps give

```math
\theta_1=\theta-\alpha g_1,\qquad\theta_2=\theta_1-\alpha\nabla L_2(\theta_1).
```

Expand the second gradient around $\theta$ to first order (a Taylor expansion): $\nabla L_2(\theta_1)\approx g_2+H_2(\theta_1-\theta)=g_2-\alpha H_2g_1$. Substituting,

```math
\theta_2-\theta\approx-\alpha(g_1+g_2)+\alpha^2H_2g_1,
```

with an error of order $\alpha^3$. Now use a product rule. The gradient of the inner product $g_1^\top g_2$, viewed as a function of $\theta$, is $\nabla(g_1^\top g_2)=H_1g_2+H_2g_1$. If the two minibatches are equally likely to come in either order, the expected value of $H_2g_1$ equals the expected value of $H_1g_2$, so each is half of the expected gradient of $g_1^\top g_2$. Taking expectations,

```math
\mathbb E\left[\theta_2-\theta\right]\approx-\alpha\thinspace\mathbb E\left[g_1+g_2\right]+\frac{\alpha^2}{2}\nabla\thinspace\mathbb E\left[g_1^\top g_2\right].
```

The first term decreases the average loss, as ordinary training would. The second term moves $\theta$ in the direction that *increases* the inner product between gradients of different minibatches of the same task. When the gradients from different minibatches agree, a step on one minibatch also lowers the loss on the other, which is what it means for a few steps to generalize within the task. MAML contains a term with the same effect (Nichol et al., 2018). The expansion assumes a small $\alpha$; a numerical check on a smooth nonlinear loss shows the error of this approximation shrinking by a factor of about a thousand when $\alpha$ shrinks tenfold, as the order-$`\alpha^3`$ error predicts.

**Implicit MAML.** Implicit MAML (Rajeswaran et al., 2019) avoids storing the inner trajectory. It defines the adapted parameters as the exact minimizer of the support loss plus a pull back toward the starting point,

```math
\phi^\ast(\theta)=\arg\min_\phi\left[L_s(\phi)+\frac\lambda2\lVert\phi-\theta\rVert^2\right],
```

where $\lambda>0$ sets the strength of the pull. At the minimum the gradient vanishes: $\nabla L_s(\phi^\ast)+\lambda(\phi^\ast-\theta)=0$. This equation holds for every $\theta$, so we can differentiate it with respect to $\theta$. Writing $H=\nabla^2L_s(\phi^\ast)$ and $J=\partial\phi^\ast/\partial\theta$, we get $HJ+\lambda(J-I)=0$, hence

```math
J=\lambda\left(H+\lambda I\right)^{-1}=\left(I+\tfrac1\lambda H\right)^{-1},
```

provided $H+\lambda I$ is invertible. The meta-gradient is $J\nabla L_q(\phi^\ast)$. It is computed by solving a linear system with the conjugate-gradient method, which again needs only Hessian-vector products. The memory cost no longer depends on how many inner steps were used to find $\phi^\ast$. The formula is exact only if $\phi^\ast$ is the exact minimizer, so a poorly converged inner solver gives a biased meta-gradient.

**Practical difficulties.** MAML is sensitive to the inner step size $\alpha$, unstable with many inner steps, and expensive in memory. Antoniou, Edwards and Storkey (2019) describe a set of training fixes for these problems. Batch normalization needs care. If its statistics are computed from the whole query batch at test time, the prediction for one query depends on the other queries. This **transductive** setting can raise reported accuracy, and Nichol et al. (2018) report results with and without it. Raghu et al. (2020) found that for standard image benchmarks, most of MAML's benefit comes from reusing features learned in the body of the network; adapting only the final layer in the inner loop (their ANIL method) performed about as well. This agrees with the strong-baseline finding for metric methods.

### In-context learning as meta-learning

Large language models can perform a new task from a few examples placed in the prompt, with no change to their parameters. This is **in-context learning**. It can be viewed as meta-learning. Pretraining on a huge variety of documents exposes the model to many implicit tasks, and next-token prediction rewards inferring the task from earlier text. The forward pass then plays the role of the inner adaptation. Controlled studies support this view for simple function classes. Transformers trained on sequences of input-output pairs from random linear functions learn to predict new outputs with accuracy close to least squares fitted to the in-context examples (Garg et al., 2022), and some constructions implement steps of gradient descent within the forward pass (von Oswald et al., 2023).

The analogy has limits. In-context accuracy depends on the format, order and choice of examples in the prompt, and it provides no statistical guarantee comparable to fitting a model on the same $K$ examples. When evaluating it, use fixed prompt templates, several orderings and held-out tasks.

### Practice

**Question (fundamentals).** In a 5-way 1-shot evaluation, how many labelled examples does the model see for each episode, and why must the evaluation classes differ from the training classes?

*Answer.* It sees $5\times1=5$ labelled support examples. If the classes overlapped with training classes, the network could recognize them from memorized training data, so the score would not measure learning from one example.

**Question (calculation).** A 3-way 1-shot prototypical network has prototypes $c_1=(0,0)$, $c_2=(2,0)$ and $c_3=(0,2)$. What is the probability of each class for the query $z=(1,1)$, and what changes for $z=(2,1)$?

*Answer.* For $(1,1)$ each squared distance is 2, so each class gets $1/3$. For $(2,1)$ the squared distances are $5$, $1$ and $5$. The probabilities are $e^{-1}/(e^{-1}+2e^{-5})\approx0.965$ for class 2 and about $0.018$ for each of the others.

**Question (derivation).** Derive the MAML meta-gradient for one inner step and explain each factor.

*Answer.* As shown above, $\nabla_\theta L_q(\theta')=(I-\alpha H_s(\theta))\nabla L_q(\theta')$. The vector $\nabla L_q(\theta')$ says how to change the adapted parameters to reduce the query loss. The matrix $I-\alpha H_s(\theta)$ translates that change back to the starting point, accounting for how the inner step responds to the starting point.

**Question (debugging).** Your MAML implementation trains, but its meta-gradient equals the first-order gradient exactly. What is the likely bug?

*Answer.* The inner gradient was computed without keeping its graph, for example without `create_graph=True` in PyTorch, or the adapted parameters were detached. The Hessian term is then silently zero.

**Question (judgement).** An interviewer asks whether you would use MAML for a new few-shot image product. How do you answer?

*Answer.* Start with the strong baseline: pretrain a backbone on all base classes and fit a linear or nearest-mean classifier on each new task's support set. Try MAML or a metric method only if it beats that baseline with the same backbone and compute, measured over many episodes with confidence intervals.

```python
# Checks for the few-shot section: prototype probabilities, the linear-classifier identity,
# the Bregman mean property, the MAML meta-gradient and the Reptile expansion.
import numpy as np
rng = np.random.default_rng(0)

P = np.array([[1.0, 0.0], [3.0, 2.0]]); z = np.array([1.0, 1.0])
d2 = ((P - z) ** 2).sum(1); p = np.exp(-d2) / np.exp(-d2).sum()
lin = 2 * P @ z - (P ** 2).sum(1)
print("squared distances", d2, "p(A)", round(p[0], 3), "linear scores", lin)   # 1, 5 ; 0.982 ; 1, -3

X = rng.random((5, 3)) + 0.1; m = X.mean(0); c = rng.random(3) + 0.1
F = lambda x: (x * np.log(x) - x).sum(); dF = np.log
D = lambda x, c: F(x) - F(c) - dF(c) @ (x - c)
print("Bregman: total(c) - total(mean) =", sum(D(x, c) for x in X) - sum(D(x, m) for x in X), " K*D(m,c) =", len(X) * D(m, c))

a, s, b, q, alpha, theta = 2.0, 1.0, 1.0, 3.0, 0.1, 0.0
meta = lambda t: 0.5 * b * ((t - alpha * a * (t - s)) - q) ** 2
tp = theta - alpha * a * (theta - s)
print("MAML", b * (tp - q) * (1 - alpha * a), "finite difference", (meta(1e-6) - meta(-1e-6)) / 2e-6, "first order", b * (tp - q))

tasks = [(2.0, 1.0, 3.0), (8.0, 0.0, -1.0)]                       # (a, s, q), b = 1
cs = [1 - alpha * a_ for a_, _, _ in tasks]; r = [q_ - alpha * a_ * s_ for a_, s_, q_ in tasks]
t_maml = sum(c_ * r_ for c_, r_ in zip(cs, r)) / sum(c_ * c_ for c_ in cs); t_fo = sum(r) / sum(cs)
post = lambda t: sum(0.5 * (c_ * t - r_) ** 2 for c_, r_ in zip(cs, r))
print("two tasks: MAML", round(t_maml, 3), "loss", round(post(t_maml), 3), "| first order", round(t_fo, 3), "loss", round(post(t_fo), 3))

A1, A2 = rng.standard_normal((4, 3)), rng.standard_normal((4, 3)); y1, y2 = rng.standard_normal(4), rng.standard_normal(4)
g = lambda A, y, t: A.T @ np.tanh(A @ t - y)                        # gradient of sum log cosh(A t - y)
t0 = rng.standard_normal(3)
ip = lambda t: g(A1, y1, t) @ g(A2, y2, t)
grad_ip = np.array([(ip(t0 + 1e-6 * e) - ip(t0 - 1e-6 * e)) / 2e-6 for e in np.eye(3)])
for lr in (1e-1, 1e-2):
    two = lambda Aa, ya, Ab, yb: (lambda t1: t1 - lr * g(Ab, yb, t1))(t0 - lr * g(Aa, ya, t0))
    mean_step = 0.5 * (two(A1, y1, A2, y2) + two(A2, y2, A1, y1)) - t0
    pred = -lr * (g(A1, y1, t0) + g(A2, y2, t0)) + 0.5 * lr ** 2 * grad_ip
    print(f"Reptile expansion error at step size {lr}: {np.linalg.norm(mean_step - pred):.1e}")
```

The checks print probabilities 0.982 and linear scores $1$ and $-3$; equal values for the two sides of the Bregman identity; a MAML gradient of $-2.24$ matching the finite difference, against $-2.8$ for the first-order estimate; initializations 3.0 and 1.8 with post-adaptation losses 1.36 and 1.85; and a Reptile expansion error that falls by roughly a factor of a thousand, from about $5\times10^{-3}$ to about $5\times10^{-6}$, when the step size falls tenfold.

## Continual learning

### Catastrophic forgetting and the three scenarios

A model trained on one task and then trained on a second task, with no access to the first task's data, usually loses accuracy on the first. When the loss is severe this is called **catastrophic forgetting**. The reason is simple. Gradient descent on the second task changes whatever parameters reduce the second loss, and nothing in that loss says which changes would damage the first task. **Continual learning**, also called lifelong or incremental learning, studies how to learn a sequence of tasks while keeping what was learned before.

How hard this is depends on what the model is told at test time. van de Ven and Tolias (2019) distinguish three scenarios. Take a sequence that first teaches digits 0 and 1, then 2 and 3, and so on. In **task-incremental** learning, the model is told which task an input belongs to, so it can use a separate output head per task and only has to choose between 0 and 1, or between 2 and 3. In **domain-incremental** learning, the label set stays the same while the inputs change, for example the same two classes photographed under new conditions. In **class-incremental** learning, new classes are added to one shared output and the model must decide among all classes seen so far without being told the task. Class-incremental learning is the hardest, because the model has never trained on old and new classes together and so has never learned the boundary between them.

### Measuring forgetting

Let $a_{t,j}$ be the accuracy on held-out examples of task $j$ after training stage $t$. These numbers form an **accuracy matrix**: row $t$ records every task's accuracy after stage $t$. With $T$ stages, the **average final accuracy** is $\frac1T\sum_{j=1}^Ta_{T,j}$. **Backward transfer** compares each old task's final accuracy with its accuracy just after it was learned:

```math
\mathrm{BWT}=\frac{1}{T-1}\sum_{j=1}^{T-1}\left(a_{T,j}-a_{j,j}\right),\qquad T>1.
```

A negative value means forgetting. A positive value is possible, when later training improves an earlier task. **Forward transfer** measures a task before it is trained and compares that score with a model that has seen no earlier tasks. It shows whether earlier tasks made the new one easier.

For two stages, suppose task A reaches 90% after stage 1. After stage 2, A has 75% and B has 95%. Average final accuracy is $`(75+95)/2=85\%`$. Backward transfer is $75-90=-15$ percentage points. The strong result on B raises the average while A has deteriorated, which is why both numbers are reported. A forgetting measure based on each task's *best* earlier score uses a different reference. If A had reached 94% midway through a longer sequence, its loss from that peak would be $94-75=19$ points.

### Regularization: elastic weight consolidation

**Elastic weight consolidation** (EWC; Kirkpatrick et al., 2017) adds a penalty that discourages changing parameters that were important for the old task. The derivation explains what "important" means.

*Step 1: Bayes' rule.* Treat the parameters $\theta$ as uncertain and update beliefs about them with data. After seeing task A's data $\mathcal D_A$ and then task B's data $\mathcal D_B$, assumed independent given $\theta$, Bayes' rule gives

```math
\log p(\theta\mid\mathcal D_A,\mathcal D_B)=\log p(\mathcal D_B\mid\theta)+\log p(\theta\mid\mathcal D_A)+\text{const}.
```

The first term is the negative of task B's loss. The second, the posterior after task A, carries everything task A taught us. But computing it requires task A's data, which we no longer have.

*Step 2: Laplace approximation.* Approximate $\log p(\theta\mid\mathcal D_A)$ by a second-order Taylor expansion around its maximum $\theta_A^\ast$, the parameters found after training on A. At a maximum the gradient is zero, so the first-order term vanishes:

```math
\log p(\theta\mid\mathcal D_A)\approx\log p(\theta_A^\ast\mid\mathcal D_A)-\frac12(\theta-\theta_A^\ast)^\top H_A(\theta-\theta_A^\ast),
```

where $H_A$ is the Hessian of the negative log posterior at $\theta_A^\ast$. This is the logarithm of a Gaussian density centred at $\theta_A^\ast$ with precision (inverse covariance) $H_A$, which is why the method is called a Laplace approximation. Large curvature along a direction means the old task's loss rises steeply there, so moving along it is costly.

*Step 3: the Fisher information.* A network can have millions of parameters, so $H_A$ is far too large to store. EWC keeps only its diagonal and estimates it with the **Fisher information**. For a model $p_\theta(y\mid x)$, the Fisher information is the expected outer product of the **score**, the gradient of the log-likelihood:

```math
F=\mathbb E_{x}\thinspace\mathbb E_{y\sim p_\theta(\cdot\mid x)}\left[\nabla_\theta\log p_\theta(y\mid x)\thinspace\nabla_\theta\log p_\theta(y\mid x)^\top\right].
```

It equals the expected Hessian of the negative log-likelihood, when $y$ is drawn from the model itself. To see why, differentiate $\log p$ twice. Writing $\nabla$ for $\nabla_\theta$,

```math
\nabla^2\log p=\frac{\nabla^2p}{p}-\nabla\log p\thinspace\nabla\log p^\top.
```

Take the expectation over $y\sim p_\theta(\cdot\mid x)$. The first term becomes $\sum_y\nabla^2p_\theta(y\mid x)=\nabla^2\sum_yp_\theta(y\mid x)=\nabla^21=0$, because probabilities sum to one. Moving the derivative outside the sum is allowed for smooth models. What remains is $-\mathbb E[\nabla^2\log p]=\mathbb E[\nabla\log p\thinspace\nabla\log p^\top]=F$. The Fisher needs only first derivatives, which back-propagation provides. Its diagonal entry $F_i$ is the average squared score along parameter $i$.

*Step 4: the penalty.* Keeping the diagonal and dropping constants, the objective for task B becomes

```math
\mathcal L(\theta)=\mathcal L_B(\theta)+\frac\lambda2\sum_iF_{A,i}\left(\theta_i-\theta^\ast_{A,i}\right)^2.
```

Each parameter is tied to its old value by a spring whose stiffness is its Fisher value. The factor $\lambda$ absorbs the number of task-A examples (the Hessian of a sum of $N$ losses is about $N$ times the per-example Fisher), and in practice it is tuned.

*A one-parameter example.* For logistic regression with one weight $\theta$ and one input $x=1$, the model gives $p=\sigma(\theta)$ for label 1, where $\sigma(t)=1/(1+e^{-t})$. The score for label 1 is $1-p$ and for label 0 it is $-p$. With $\theta=\log9$, $p=0.9$. Averaging the squared score over labels drawn from the model gives $F=0.9(0.1)^2+0.1(0.9)^2=0.09$. That equals $p(1-p)$, the second derivative of the logistic loss, as the identity predicts. Implementations that instead use the *observed* label, the **empirical Fisher**, get $(0.1)^2=0.01$ if the label was 1 and $0.81$ if it was 0. Both differ from the true curvature, which is one reason the empirical Fisher can misrepresent importance (Kunstner, Balles and Hennig, 2019). The example also shows that a confident model ($p$ near 0 or 1) has small Fisher values, so EWC protects such a task only weakly.

*A stability limit.* With plain gradient descent at step size $\eta$, the penalty's gradient along parameter $i$ is $\lambda F_i(\theta_i-\theta_i^\ast)$. Ignoring the task loss, one step maps the difference $e_i=\theta_i-\theta_i^\ast$ to $(1-\eta\lambda F_i)e_i$. The iteration converges only if $\lvert1-\eta\lambda F_i\rvert<1$ for every $i$, that is, if $\lambda<2/(\eta\max_iF_i)$. In the chapter's laboratory, $\eta=0.05$ and the largest Fisher entry was about 0.12, so $\lambda$ had to stay below about 340. Larger values produced NaN losses.

EWC helps in the task-incremental scenario. It fails in the class-incremental one, because the problem there is not drift of old parameters but the missing boundary between old and new classes, which no parameter anchor provides. Other methods estimate importance differently: synaptic intelligence accumulates each parameter's contribution to the loss decrease during training, and memory-aware synapses use the sensitivity of the output instead of the loss.

### Replay

**Experience replay** keeps a small memory of past examples and mixes them into each new training batch. The model then keeps seeing old classes next to new ones, which is exactly what class-incremental learning needs. It is simple and is the strongest baseline on most benchmarks. In the laboratory, replay of 20 stored examples per task raised class-incremental accuracy from 0.19 to 0.81.

The memory must represent the whole stream fairly even though its length is unknown in advance. **Reservoir sampling** (Vitter, 1985) does this with a buffer of size $k$. The first $k$ items fill the buffer. The $n$-th item after that, for $n>k$, is kept with probability $k/n$, and if kept it replaces a buffer slot chosen uniformly at random. After $n$ items, every item seen so far is in the buffer with probability exactly $k/n$. To prove it, follow an item that arrived at step $m>k$. It enters with probability $k/m$. At each later step $j$, it is evicted only if the new item is kept and the uniformly chosen slot is its own, which has probability $(k/j)(1/k)=1/j$. So it survives step $j$ with probability $(j-1)/j$. The product telescopes:

```math
\frac km\cdot\frac{m}{m+1}\cdot\frac{m+1}{m+2}\cdots\frac{n-1}{n}=\frac kn.
```

An item among the first $k$ starts in the buffer with probability 1 and survives steps $k+1$ to $n$, giving $\frac{k}{k+1}\cdots\frac{n-1}{n}=\frac kn$ as well.

Variants change what is stored or how it is used. **Generative replay** samples pseudo-examples of old tasks from a generative model when storing raw data is not allowed, for example for privacy reasons. **Dark experience replay** also stores the old model's logits and adds a distillation term. **GEM** and **A-GEM** (Lopez-Paz and Ranzato, 2017; Chaudhry et al., 2019) use the memory to constrain the update direction instead. A-GEM computes a reference gradient $g_{\text{ref}}$ on a memory batch. If the new task's gradient $g$ conflicts with it, $g^\top g_{\text{ref}}<0$, the update would increase the memory loss to first order, so A-GEM removes the conflicting component:

```math
\tilde g=g-\frac{g^\top g_{\text{ref}}}{\lVert g_{\text{ref}}\rVert^2}\thinspace g_{\text{ref}}.
```

The result is perpendicular to $g_{\text{ref}}$, so it no longer increases the memory loss to first order. With $g=(1,-1)$ and $g_{\text{ref}}=(0,1)$, the inner product is $-1$, and $\tilde g=(1,-1)+(0,1)=(1,0)$.

### Distillation

**Learning without forgetting** (LwF; Li and Hoiem, 2017) preserves old behaviour without storing old data. Before training on the new task, record the old model's outputs on the *new* task's inputs. While training, add a loss that keeps the new model's outputs for the old classes close to those recordings. This is **knowledge distillation**, with the old model as the teacher. The outputs are compared after dividing the logits by a **temperature** $\tau>1$, which softens the probabilities so that the relative scores of the less likely classes also carry signal. With logits $(2,0)$, the softmax gives $(0.881,0.119)$ at $\tau=1$ and $(0.731,0.269)$ at $\tau=2$. The distillation loss is the cross-entropy $-\sum_kq_k\log p_k$ between the softened teacher probabilities $q$ and the softened student probabilities $p$. It works best when the new inputs resemble the old ones enough to reveal the old functions. **iCaRL** (Rebuffi et al., 2017) combines a small exemplar memory, distillation and a nearest-class-mean classifier for class-incremental learning.

### Architectural methods

Another option is to give each task its own parameters. **Progressive networks** add a new column of layers for each task, with connections from the frozen earlier columns. **PackNet** prunes the network after each task and freezes the weights that remain for that task, leaving the pruned weights free for the next. These methods avoid forgetting by construction, but the model grows or runs out of free capacity, and they usually need the task identity at test time to choose which parameters to use.

### Large pretrained models

For large pretrained models, forgetting usually means losing general capabilities during fine-tuning on a narrow domain. The common mitigations are low learning rates, parameter-efficient adapters per task, and mixing some of the original pretraining data into the new training. When continuing to pretrain a language model on new data, re-warming the learning rate and then decaying it again, together with replay of a small fraction of the original data, can approach the result of retraining from scratch on all the data (Ibrahim et al., 2024).

### The stability–plasticity trade-off and loss of plasticity

Strong anchoring preserves old tasks but prevents the model from learning new ones. Weak anchoring does the opposite. This tension is the **stability–plasticity trade-off**. A second, less obvious problem appears over long sequences of tasks: the network can lose its ability to learn at all. Dohare et al. (2024) showed this **loss of plasticity** on long task sequences. Suggested mechanisms include units that are never active and so receive no gradient, growing weight norms, and collapsing diversity of the learned features. Remedies include periodically reinitializing units that contribute little (continual backpropagation), shrinking weights toward zero and adding noise at task boundaries, and regularizing toward the initial parameters. The theory section reproduces the dead-unit and weight-growth mechanisms on a small network.

### Practice

**Question (fundamentals).** After three tasks, the accuracy matrix has diagonal entries $a_{1,1}=0.95$, $a_{2,2}=0.90$, $a_{3,3}=0.92$ and final row $(0.70,0.85,0.92)$. Compute the average final accuracy and the backward transfer.

*Answer.* Average final accuracy is $(0.70+0.85+0.92)/3\approx0.823$. Backward transfer is $\frac12\left[(0.70-0.95)+(0.85-0.90)\right]=-0.15$.

**Question (derivation).** Why can the Fisher information be computed with only first derivatives, even though EWC needs curvature?

*Answer.* The expected Hessian of the negative log-likelihood equals the expected outer product of the score when labels are drawn from the model, because the extra term $\mathbb E[\nabla^2p/p]$ is the second derivative of $\sum_yp=1$, which is zero.

**Question (calculation).** You train with SGD at step size 0.01, and the largest Fisher entry is 0.5. What is the largest stable EWC strength?

*Answer.* $\lambda<2/(0.01\times0.5)=400$.

**Question (system design).** A deployed vision model must learn new product categories every week, and privacy rules forbid storing customer images. What would you propose?

*Answer.* The setting is class-incremental, so parameter regularization alone will fail. Options are feature replay (store compact features or class statistics instead of images, if the rules allow), generative replay, or distillation from the previous model on the new week's data, combined with a nearest-class-mean classifier. Evaluate with an accuracy matrix over weeks on a fixed held-out set for every category, and report the memory and compute each option adds.

```python
# Checks for the continual-learning section.
import numpy as np
sig = lambda t: 1 / (1 + np.exp(-t)); p = sig(np.log(9))
print("Fisher", round(p * (1 - p) ** 2 + (1 - p) * p ** 2, 4), " p(1-p)", round(p * (1 - p), 4), " empirical:", round((1 - p) ** 2, 4), round(p ** 2, 4))
print("stable lambda bounds", 2 / (0.05 * 0.12), 2 / (0.01 * 0.5))
g, gref = np.array([1.0, -1.0]), np.array([0.0, 1.0]); print("A-GEM", g - (g @ gref) / (gref @ gref) * gref)
sm = lambda z: np.exp(z) / np.exp(z).sum(); print("temperature 1 and 2", sm(np.array([2.0, 0.0])).round(3), sm(np.array([1.0, 0.0])).round(3))
rng = np.random.default_rng(1); k, n, trials = 5, 40, 40000; counts = np.zeros(n)
for _ in range(trials):
    buf = list(range(k))
    for i in range(k, n):
        if rng.random() < k / (i + 1): buf[rng.integers(k)] = i
    counts[buf] += 1
print(f"reservoir inclusion: min {counts.min() / trials:.3f}, max {counts.max() / trials:.3f}, k/n = {k / n}")
print("accuracy-matrix practice", round((0.70 + 0.85 + 0.92) / 3, 3), (0.70 - 0.95 + 0.85 - 0.90) / 2)
```

## Multitask learning

### What multitask learning is and why it can help

A self-driving car's camera network has to detect vehicles, segment the drivable road and estimate the depth of each pixel. One option is to train three separate networks. Another is to train one network with a shared body, often called the **backbone** or **trunk**, and three small output **heads**, one per task. That second option is **multitask learning** (Caruana, 1997). The same pattern appears in recommendation systems, where one model predicts whether a user will click an item, watch it to the end and buy it.

The most common design is **hard parameter sharing**. Let $\theta_{\text{sh}}$ be the shared parameters and $\theta_k$ the parameters of the head for task $k$, where $k=1,\dots,K$. For an input $x$, the backbone computes a feature vector $h=f(x;\theta_{\text{sh}})$, and head $k$ computes its prediction from $h$. In **soft parameter sharing**, each task has its own network and the networks are encouraged to stay similar, for example by a penalty on the difference between their weights or by learned connections between them.

Sharing can help for three reasons. First, the shared layers receive training signal from all tasks, so they effectively see more data. Second, a representation that must serve several tasks is less likely to latch on to a pattern that is useful for only one of them by chance, which acts as a form of regularization. Third, a task with plentiful labels can teach features that a related task with few labels needs. Sometimes a task is added only for this reason and its own predictions are never used. It is then called an **auxiliary task**.

Sharing can also hurt. If two tasks need different features, the shared layers must compromise, and one or both tasks may end up worse than they would be with their own network. This is **negative transfer**, also called **task interference**. The only way to know whether it happens is to compare each task's metric under multitask training with a single-task model trained and tuned with the same care.

### The combined loss and why task weights matter

Each task has its own loss $L_k(\theta_{\text{sh}},\theta_k)$. Gradient descent needs a single number to minimize, so the usual objective is a weighted sum

```math
L=\sum_{k=1}^Kw_kL_k,\qquad w_k>0.
```

A head's parameters $\theta_k$ appear only in its own loss, so $\nabla_{\theta_k}L=w_k\nabla_{\theta_k}L_k$. A weight there acts only as a learning-rate multiplier for that head. The shared parameters receive a sum of contributions from every task:

```math
\nabla_{\theta_{\text{sh}}}L=\sum_{k=1}^Kw_k\nabla_{\theta_{\text{sh}}}L_k.
```

This sum is where the tasks compete. A task whose weighted gradient is large controls the direction in which the shared layers move.

The scales of different losses can differ by orders of magnitude for reasons that have nothing to do with importance. Suppose depth is measured in metres with a squared-error loss, and typical errors are 10 metres, so the loss is about 100. Suppose road segmentation uses cross-entropy with a typical value of about 0.7. With equal weights, the depth gradient will usually dominate the shared update. Simply changing the depth unit from metres to centimetres would multiply that loss by $10^4$. A set of weights tuned for one unit is therefore wrong for another. The methods below are different ways to choose the weights, or the update direction, more systematically.

### Uncertainty weighting

Kendall, Gal and Cipolla (2018) derived task weights from a probabilistic model. Treat the target $y$ of a regression task as the prediction $\hat y$ plus Gaussian noise with variance $\sigma^2$. Here $\sigma$ measures how noisy the task's labels are. The **negative log-likelihood** of the target is minus the log of the Gaussian density:

```math
-\log\left[\frac{1}{\sqrt{2\pi}\thinspace\sigma}\exp\left(-\frac{(y-\hat y)^2}{2\sigma^2}\right)\right]=\frac{(y-\hat y)^2}{2\sigma^2}+\log\sigma+\frac12\log(2\pi).
```

The constant term can be ignored. Write $L_k$ for task $k$'s squared-error loss and treat $\sigma_k$ as a parameter to learn alongside the network. Summing over tasks gives

```math
L=\sum_{k=1}^K\left(\frac{L_k}{2\sigma_k^2}+\log\sigma_k\right).
```

Each task's weight is $w_k=1/(2\sigma_k^2)$. If $\sigma_k$ were free with no other term, training could make every weight zero by sending $\sigma_k$ to infinity. The term $\log\sigma_k$ prevents this: it grows as $\sigma_k$ grows.

To see what the learned weight does, fix $L_k$ and find the best $\sigma_k$. Writing $v=\sigma_k^2$, the task's term is $L_k/(2v)+\frac12\log v$. Its derivative with respect to $v$ is $-L_k/(2v^2)+1/(2v)$. Setting this to zero gives $v=L_k$. At the optimum, then, $\sigma_k^2$ equals the task's current loss, and its weight is $1/(2L_k)$. The weighted gradient becomes

```math
\frac{1}{2L_k}\nabla L_k=\frac12\nabla\log L_k.
```

So, when the $\sigma_k$ keep up with the losses, uncertainty weighting behaves like minimizing the sum of the logarithms of the task losses. A logarithm does not care about units: changing metres to centimetres multiplies $L_k$ by a constant, which adds a constant to $\log L_k$ and leaves its gradient unchanged. This explains why the method removes the arbitrary scale problem described above. It also shows a risk. A task whose loss is close to zero receives a very large weight, so a task that is nearly solved, or whose labels are nearly noise-free, can come to dominate.

In practice the network learns $u_k=\log\sigma_k^2$ instead of $\sigma_k$, because $u_k$ can take any real value and the weight $\frac12e^{-u_k}$ is always positive. The task term becomes $\frac12e^{-u_k}L_k+\frac12u_k$. For classification, Kendall et al. used a similar form derived from an approximation to a softmax with a temperature. That form is a heuristic rather than an exact likelihood.

### GradNorm

GradNorm (Chen et al., 2018) chooses weights by looking at gradients directly. It picks one shared layer, usually the last one, with weights $W$. For each task it measures the size of that task's weighted gradient on $W$:

```math
G_k=\lVert\nabla_Ww_kL_k\rVert,\qquad\bar G=\frac1K\sum_{k=1}^KG_k.
```

It also measures how fast each task is learning. Let $\tilde L_k=L_k(t)/L_k(0)$ be the current loss divided by the loss at the start of training; a smaller value means the task has improved more. The **relative inverse training rate** is $r_k=\tilde L_k/\left(\frac1K\sum_j\tilde L_j\right)$. A task with $r_k>1$ is behind the others.

GradNorm wants each task's gradient size to equal the average, scaled up for tasks that lag: the target for task $k$ is $\bar G\thinspace r_k^{\gamma}$, where $\gamma\ge0$ is a hyperparameter that sets how strongly to favour lagging tasks. It updates the weights $w_k$ by gradient descent on

```math
L_{\text{grad}}=\sum_{k=1}^K\left\lvert G_k-\bar G\thinspace r_k^{\gamma}\right\rvert,
```

treating the targets $\bar G\thinspace r_k^{\gamma}$ as constants. After each update, the weights are rescaled to sum to $K$ so that only their ratios change. With $\gamma=0$, GradNorm simply equalizes the gradient sizes of all tasks on the chosen layer.

### Conflicting gradients and PCGrad

Weights change how much each task's gradient counts. They do not change the directions of the gradients. Write $g_i=\nabla_{\theta_{\text{sh}}}L_i$ for task $i$'s gradient on the shared parameters. Two gradients **conflict** when they point in partly opposite directions, that is, when their inner product is negative, $g_i^\top g_j<0$.

To see why conflicts matter, use a first-order Taylor expansion. A small step $\Delta\theta=-\eta d$ in direction $-d$, with step size $\eta>0$, changes loss $i$ by approximately

```math
L_i(\theta-\eta d)-L_i(\theta)\approx-\eta\thinspace g_i^\top d.
```

The loss goes down if $g_i^\top d>0$ and up if $g_i^\top d<0$. Plain multitask training uses $d=g_1+g_2$. Take $g_1=(1,0)$ and $g_2=(-2,0.1)$. Then $g_1^\top g_2=-2$, a conflict. The sum is $d=(-1,0.1)$. It gives $g_1^\top d=-1<0$, so this step *increases* task 1's loss, while $g_2^\top d=2.01>0$ decreases task 2's loss. Task 2's larger gradient wins.

Conflict alone does not guarantee that the plain sum hurts a task. With $g_1=(1,1)$ and $g_2=(-1,0.5)$, the inner product is $-0.5$, yet the sum $(0,1.5)$ has positive inner product with both gradients. The harmful case is a conflict combined with a large difference in gradient size.

**PCGrad**, short for projecting conflicting gradients (Yu et al., 2020), modifies each gradient before summing. If $g_i$ conflicts with $g_j$, it removes from $g_i$ the component that points along $g_j$. The component of $g_i$ in the direction of $g_j$ is the projection $\frac{g_i^\top g_j}{\lVert g_j\rVert^2}g_j$, so the modified gradient is

```math
g_i^{\text{PC}}=g_i-\frac{g_i^\top g_j}{\lVert g_j\rVert^2}g_j\qquad\text{if }g_i^\top g_j<0.
```

You can check that the result is perpendicular to $g_j$:

```math
\left(g_i^{\text{PC}}\right)^\top g_j=g_i^\top g_j-\frac{g_i^\top g_j}{\lVert g_j\rVert^2}\lVert g_j\rVert^2=0.
```

So $g_i^{\text{PC}}$ no longer pushes against task $j$. With more than two tasks, PCGrad goes through the other tasks in random order and projects against each conflicting original gradient in turn. The update is the sum of the modified gradients.

For two tasks, the combined direction $d=g_1^{\text{PC}}+g_2^{\text{PC}}$ never increases either loss to first order. Since $g_2^{\text{PC}}$ is perpendicular to $g_1$, we have $g_1^\top d=g_1^\top g_1^{\text{PC}}=\lVert g_1\rVert^2-\frac{(g_1^\top g_2)^2}{\lVert g_2\rVert^2}$. By the Cauchy–Schwarz inequality, $(g_1^\top g_2)^2\le\lVert g_1\rVert^2\lVert g_2\rVert^2$, so this quantity is at least zero. The same argument applies to task 2.

Apply it to $g_1=(1,0)$ and $g_2=(-2,0.1)$, where $\lVert g_2\rVert^2=4.01$ and $\lVert g_1\rVert^2=1$:

```math
g_1^{\text{PC}}=(1,0)-\frac{-2}{4.01}(-2,0.1)\approx(0.0025,0.0499),\qquad g_2^{\text{PC}}=(-2,0.1)-\frac{-2}{1}(1,0)=(0,0.1).
```

Their sum is $d\approx(0.0025,0.1499)$. Now $g_1^\top d\approx0.0025$ and $g_2^\top d\approx0.010$. Both losses decrease, but the update is far smaller than the plain sum. When two gradients point in nearly opposite directions, there is little room to improve both at once. PCGrad then makes slow progress instead of sacrificing one task.

### A common descent direction: MGDA

When tasks conflict, there is often no single best parameter vector, only trade-offs. A parameter vector is **Pareto optimal** if no other vector improves one task without making another worse. Gradient methods look for points where no small step can improve every task at once. Such a point is **Pareto stationary**: some combination $\sum_k\alpha_kg_k$ with $\alpha_k\ge0$ and $\sum_k\alpha_k=1$ is the zero vector.

The **multiple gradient descent algorithm** (MGDA; Désidéri, 2012), used for deep multitask learning by Sener and Koltun (2018), picks the shortest vector in the set of such combinations:

```math
d=\sum_k\alpha_kg_k,\qquad\alpha=\arg\min_{\alpha_k\ge0,\ \sum_k\alpha_k=1}\Big\lVert\sum_k\alpha_kg_k\Big\rVert^2.
```

For two tasks, write $d(\alpha)=\alpha g_1+(1-\alpha)g_2=g_2+\alpha(g_1-g_2)$ for $\alpha$ between 0 and 1. Its squared length is a quadratic in $\alpha$. Setting the derivative to zero,

```math
\frac{d}{d\alpha}\lVert g_2+\alpha(g_1-g_2)\rVert^2=2(g_1-g_2)^\top\left(g_2+\alpha(g_1-g_2)\right)=0\quad\Longrightarrow\quad\alpha^\ast=\frac{(g_2-g_1)^\top g_2}{\lVert g_1-g_2\rVert^2}.
```

If this value falls outside $[0,1]$, it is clipped to the nearest end.

When $\alpha^\ast$ lies strictly between 0 and 1, the direction decreases both losses equally to first order. The optimality condition $(g_1-g_2)^\top d=0$ says $g_1^\top d=g_2^\top d$. Expanding $\lVert d\rVert^2=d^\top d=\alpha^\ast g_1^\top d+(1-\alpha^\ast)g_2^\top d$ and using that equality gives

```math
g_1^\top d=g_2^\top d=\lVert d\rVert^2\ge0.
```

The value is zero only when $d=0$, which is exactly Pareto stationarity. For the example $g_1=(1,0)$, $g_2=(-2,0.1)$, we get $\alpha^\ast=4.01/9.01\approx0.667$ and $d\approx(0.0011,0.0333)$, with $g_1^\top d=g_2^\top d=\lVert d\rVert^2\approx0.0011$. Like PCGrad, MGDA makes only a tiny step here. It also tends toward the task with the smaller gradient, since the shortest combination stays close to the shorter vector. In practice the step direction is often rescaled. Computing the gradients of all tasks separately costs one backward pass per task. Sener and Koltun reduce this by using gradients with respect to the shared features, which gives an upper bound on the true objective.

### How much do these methods help?

The gradient-manipulation literature claims consistent gains, but careful re-evaluations are less positive. Xin et al. (2022) and Kurin et al. (2022) compared many such methods with plain weighted sums whose weights and regularization were tuned with the same budget. They found that the tuned simple sum was usually as good, and that many reported gains came from weaker baselines. The practical lesson is to establish a strong baseline first. That means single-task models and a tuned weighted sum, compared on each task's own metric, over several random seeds. Methods such as uncertainty weighting or PCGrad are worth trying when the losses have very different scales or when the inner products between task gradients are often strongly negative. You can log those inner products, or the cosine similarities, during training to find out.

A related practical question is which tasks to group together. Standley et al. (2020) showed that the best grouping depends on the network size and the training budget, and that tasks thought to be related do not always help each other. Measure the effect of combining tasks instead of assuming it.

### Architectures: from shared trunks to mixtures of experts

Hard sharing assumes that one representation suits every task. When tasks are only loosely related, a better option is to let each task choose how much to share. The **multi-gate mixture-of-experts** model (MMoE; Ma et al., 2018) does this with a set of $E$ sub-networks called **experts**, $f_1,\dots,f_E$, that are shared by all tasks. Each task $k$ has its own **gate**, a small network that outputs weights over the experts:

```math
\pi_k(x)=\mathrm{softmax}(W_kx)\in\mathbb R^E,\qquad h_k(x)=\sum_{e=1}^E\pi_{k,e}(x)\thinspace f_e(x),\qquad\hat y_k=\text{head}_k\left(h_k(x)\right).
```

Here $W_k$ is the gate's weight matrix, $\pi_{k,e}$ is the weight task $k$ gives to expert $e$, and $h_k$ is the representation passed to task $k$'s head. Tasks that need the same features learn to weight the same experts. Tasks that conflict can rely on different ones. A later design, progressive layered extraction (PLE; Tang et al., 2020), adds experts reserved for individual tasks next to the shared ones.

In recommendation, multitask models also deal with how the labels are observed. A purchase can only be observed after a click, so a model of purchase given click trained only on clicked items learns from a different population from the one it is applied to, which is all impressions. The entire-space multitask model (ESMM; Ma et al., SIGIR 2018) addresses this by training on all impressions. It predicts the click probability $p_{\text{CTR}}$ and the purchase-given-click probability $p_{\text{CVR}}$ with separate towers. Their product, $p_{\text{CTCVR}}=p_{\text{CTR}}\times p_{\text{CVR}}$, is the probability of a click followed by a purchase. Both $p_{\text{CTR}}$ and $p_{\text{CTCVR}}$ can be supervised on every impression, so the purchase-given-click tower is learned without training only on the clicked subset.

### Practice

**Question (fundamentals).** You add an auxiliary depth-prediction task to an image-segmentation model, and segmentation accuracy falls. Give two possible causes and how you would check them.

*Answer.* The depth loss may be on a much larger scale, so its gradient dominates the shared layers. Compare the gradient norms of the two tasks on the last shared layer. The tasks may also need conflicting features. Log the cosine similarity between their shared-layer gradients and compare with a single-task model tuned with the same care.

**Question (calculation).** Two tasks have gradients $g_1=(3,0)$ and $g_2=(-1,1)$ on the shared parameters. Do they conflict? What does PCGrad return for task 1?

*Answer.* $g_1^\top g_2=-3<0$, so they conflict. With $\lVert g_2\rVert^2=2$, $g_1^{\text{PC}}=(3,0)-\frac{-3}{2}(-1,1)=(1.5,1.5)$. Check: $(1.5,1.5)^\top(-1,1)=0$.

**Question (derivation).** Show that with uncertainty weighting, the learned weight of a regression task approaches $1/(2L_k)$.

*Answer.* Minimize $L_k/(2v)+\frac12\log v$ over $v=\sigma_k^2$. The derivative $-L_k/(2v^2)+1/(2v)$ is zero at $v=L_k$, so the weight $1/(2v)$ becomes $1/(2L_k)$.

**Question (system design).** A shopping app predicts clicks and purchases. Why might you prefer MMoE over a single shared trunk, and what would you measure to decide?

*Answer.* Clicks and purchases are related but respond to different signals. Price matters more for purchases, for example, so a single trunk may force a compromise. Compare per-task offline metrics, such as AUC and calibration for each task, against single-task models and a tuned shared trunk. Then confirm the effect on the business metric in an online experiment.

```python
# Checks for the multitask section: uncertainty weighting, PCGrad and two-task MGDA.
import numpy as np

L = 4.0; v = np.linspace(0.5, 10.0, 200_001)
print("uncertainty weighting: best sigma^2 =", round(v[np.argmin(L / (2 * v) + 0.5 * np.log(v))], 4), "for task loss", L)

g1, g2 = np.array([1.0, 0.0]), np.array([-2.0, 0.1])
print("plain sum: g1.d =", (g1 + g2) @ g1, " g2.d =", round((g1 + g2) @ g2, 3))
p1 = g1 - (g1 @ g2) / (g2 @ g2) * g2; p2 = g2 - (g2 @ g1) / (g1 @ g1) * g1; d = p1 + p2
print("PCGrad d =", d.round(4), " g1.d =", round(d @ g1, 4), " g2.d =", round(d @ g2, 4), " p1.g2 =", round(p1 @ g2, 12))

a = np.clip((g2 - g1) @ g2 / ((g1 - g2) @ (g1 - g2)), 0, 1); dm = a * g1 + (1 - a) * g2
grid = np.linspace(0, 1, 1_000_001); norms = ((grid[:, None] * g1 + (1 - grid[:, None]) * g2) ** 2).sum(1)
print("MGDA alpha =", round(a, 4), "(grid search", round(grid[norms.argmin()], 4), ")  g1.d =", round(dm @ g1, 5), " g2.d =", round(dm @ g2, 5), " |d|^2 =", round(dm @ dm, 5))

q1, q2 = np.array([3.0, 0.0]), np.array([-1.0, 1.0])
print("practice PCGrad:", q1 - (q1 @ q2) / (q2 @ q2) * q2)
```

The checks print a best $\sigma^2$ of 4.0 for a task loss of 4; a plain-sum inner product of $-1$ with task 1's gradient; a PCGrad direction of about $(0.0025,0.1499)$ with positive inner products 0.0025 and 0.0100; an MGDA weight of 0.667, which agrees with a grid search, and equal values of about 0.0011 for $g_1^\top d$, $g_2^\top d$ and $\lVert d\rVert^2$; and the practice answer $(1.5,1.5)$.

## Curriculum learning

### Ordering the training data

Standard training shuffles the data, so every example is equally likely to appear at any time. **Curriculum learning** (Bengio et al., 2009) instead presents examples in a meaningful order, usually from easy to hard, as in school. A curriculum needs two ingredients. A **difficulty score** ranks the examples. Common choices are the loss under a reference model trained beforehand, the confidence of the label, the length of a sentence, or the amount of noise added. A **pacing function** decides how much of the ranked data is available at each point of training. For example, a linear pacing function starts with the easiest 20% and adds data at a constant rate until the whole set is available halfway through training.

Two explanations are usually given for why this might help. Early in training the model cannot yet make use of hard examples, and their gradients mostly add noise. Easy examples give a clearer signal and steer the parameters toward a good region first. In a related view from optimization, training on easy data first is like minimizing a smoothed version of the objective and then gradually sharpening it, a strategy known as a **continuation method**.

**Self-paced learning** (Kumar, Packer and Koller, 2010) lets the model choose its own curriculum. Give each example $i$ a selection variable $v_i\in\lbrace0,1\rbrace$ and minimize

```math
\sum_iv_i\thinspace\ell_i(\theta)-\lambda\sum_iv_i
```

jointly over the parameters $\theta$ and the selections $v$. For fixed $\theta$, each $v_i$ appears only in the term $v_i(\ell_i-\lambda)$. Setting $v_i=1$ lowers the objective exactly when $\ell_i< \lambda$, so the optimal choice is to include the examples whose current loss is below $\lambda$. With losses $(0.2,0.9,3.0)$ and $\lambda=1$, the first two examples are used. As training proceeds, $\lambda$ is increased, and once it exceeds 3.0 all three are included.

The opposite strategies are also used. **Anti-curriculum** presents hard examples first. **Hard-example mining** focuses each batch on the examples with the highest current loss, on the grounds that easy examples carry little information once they are learned.

### What the evidence says

Empirical results are mixed. A large study by Wu, Dyer and Neyshabur (2021) found that curricula help mainly when the training budget is limited or the labels are noisy. With a standard budget, random order was as good. Gains reported in individual papers often disappear when the baseline is tuned with the same compute.

A small calculation shows that the effect of order also depends on the step size. Consider learning a single number $w^\ast$ from noisy observations $y_t=w^\ast+\sigma_t\varepsilon_t$, where the $\varepsilon_t$ are independent standard normal noise and $\sigma_t$ is the noise level of example $t$. One pass of stochastic gradient descent on the squared error $\frac12(w-y_t)^2$ with a constant step $\eta$ gives

```math
w_{t+1}=w_t-\eta(w_t-y_t),\qquad\text{so}\qquad w_{t+1}-w^\ast=(1-\eta)(w_t-w^\ast)+\eta\sigma_t\varepsilon_t.
```

Unrolling this recursion over $n$ examples, the error at the end is

```math
w_n-w^\ast=(1-\eta)^n(w_0-w^\ast)+\eta\sum_{t=0}^{n-1}(1-\eta)^{n-1-t}\sigma_t\varepsilon_t.
```

The noise of example $t$ is multiplied by $(1-\eta)^{n-1-t}$, which is largest for the last examples. Since the $\varepsilon_t$ are independent, the variance of the final error is $\eta^2\sum_t(1-\eta)^{2(n-1-t)}\sigma_t^2$. The final parameter is dominated by the last examples seen. With $\eta=0.1$ and 100 examples, 50 with noise $\sigma=0.1$ and 50 with $\sigma=3$, this variance is about $0.47$ if the easy examples come first and about $0.0005$ if they come last. For the final result, the order that *ends* on clean data wins, which is an anti-curriculum. With a decreasing step $\eta_t=1/(t+1)$ the final iterate is the plain average of all observations, whose variance $\frac{1}{n^2}\sum_t\sigma_t^2\approx0.045$ does not depend on the order at all. So whether a curriculum helps cannot be separated from the learning-rate schedule. The theory section repeats this experiment in ten dimensions.

### Curricula in reinforcement learning and in language-model training

Curricula matter more in **reinforcement learning**. When the reward arrives only on success, an agent that never succeeds by chance never learns anything, and a hard task is unlearnable from scratch. Curricula make early success possible. **Automatic goal generation** proposes goals at the edge of what the agent can currently achieve. **Reverse curriculum generation** (Florensa et al., 2017) starts episodes near the goal and gradually moves the start state further away. **Domain randomization** with growing ranges and **prioritized level replay** (Jiang et al., 2021), which replays training levels where the agent is still improving, are other forms.

In **language-model pretraining**, data schedules act as curricula. Examples include warming up the sequence length, shifting the data mixture toward high-quality or domain-specific data near the end of training, and staged pretraining. A related family chooses *which* data to train on rather than its order. RHO-LOSS (Mindermann et al., 2022) prefers points whose loss is high for the current model but low for a reference model, skipping both noisy and already-learned points. DoReMi (Xie et al., 2023) tunes the proportions of data domains with a small proxy model.

Common failure modes are curricula that never reach the hard data, difficulty scores that correlate with spurious features (short sentences may all come from one source), and gains that vanish against a tuned baseline.

### Practice

**Question (fundamentals).** What two choices define a curriculum, and what baseline must it beat?

*Answer.* A difficulty score and a pacing function. It must beat random order trained with the same compute and the same tuning effort, including the learning-rate schedule.

**Question (calculation).** In self-paced learning with $\lambda=0.5$, which examples with losses $(0.1,0.4,0.6,2.0)$ are selected?

*Answer.* Those with loss below 0.5: the first two.

**Question (judgement).** A colleague reports that easy-to-hard ordering improved final accuracy by 1 point. What would you check?

*Answer.* Whether the baseline used the same number of steps and an equally tuned learning-rate schedule, whether the result holds across several seeds, and whether the difficulty score is correlated with label noise. Because a constant step weights the last examples most, the gain may come from ending on clean data rather than from starting on easy data. Comparing with a decaying schedule separates the two.

```python
# Checks for the curriculum section.
import numpy as np
losses, lam = np.array([0.2, 0.9, 3.0]), 1.0
print("self-paced selection", (losses < lam).astype(int), (np.array([0.1, 0.4, 0.6, 2.0]) < 0.5).astype(int))
eta, n = 0.1, 100
var = lambda s: eta ** 2 * sum((1 - eta) ** (2 * (n - 1 - t)) * s[t] ** 2 for t in range(n))
easy_first, hard_first = [0.1] * 50 + [3.0] * 50, [3.0] * 50 + [0.1] * 50
print(f"final-error variance, constant step: easy first {var(easy_first):.3f}, hard first {var(hard_first):.5f}; "
      f"1/t step (running mean) {sum(s * s for s in easy_first) / n ** 2:.3f}")
```

## Semi-supervised learning as an assumption about unlabeled data

### Three related settings

Three settings use data without labels, and they are easy to confuse. **Self-supervised pretraining** creates its own targets from the inputs, for example predicting a masked word, and learns general features before any labeled task exists. **Semi-supervised learning** has one predictive task, a small labeled sample for it, and a larger unlabeled sample from the same population. **Domain adaptation** has labeled data from one population and unlabeled data from another. The three overlap, but their assumptions differ.

The central fact about semi-supervised learning is this. An unlabeled input carries information about the input distribution $p(x)$. It says nothing about the labeling rule $p(y\mid x)$ unless we assume some link between the two. Every semi-supervised method makes such an assumption, and its success depends on whether the assumption holds.

### Why unlabeled data can help, and why it can hurt

Three assumptions are common. The **cluster assumption** says that inputs in the same dense group tend to share a label, so the decision boundary should pass through sparse regions. The **manifold assumption** says the data lie near a lower-dimensional surface and that points close along that surface should get similar outputs. **Consistency under augmentation** assumes that certain transformations, such as cropping or colour changes, do not change the label. None of these follows from having many observations.

Each can fail. If the true boundary cuts through a dense cluster, pushing the boundary into sparse regions moves it confidently to the wrong place. If colour determines the class, an augmentation that changes colours destroys the label. If the unlabeled pool contains classes absent from the labeled task, forcing every unlabeled point into an existing class creates systematically false labels.

**A thought experiment.** Suppose the labeled data come from one cluster, and the unlabeled data reveal a second cluster with no labels at all. The unlabeled density shows the second cluster perfectly. It cannot say whether that cluster belongs to the same class as the first, to a different existing class, or to a new class. Any confident answer comes from an assumption or a prior. In an interview, stating this lack of identifiability is stronger than promising that more unlabeled data will always help.

### Pseudo-labels with consistency: the FixMatch objective

The most widely used modern method combines pseudo-labels with consistency. FixMatch (Sohn et al., 2020) works as follows. Let $\mathcal D_l$ be the labeled examples and $\mathcal D_u$ the unlabeled ones. Each unlabeled input $u$ is transformed twice: a **weak augmentation** $a_w$, such as a flip and a small shift, and a **strong augmentation** $a_s$, such as heavy colour distortion and cutout. The model's prediction on the weak view serves as the target. Call its probability vector $q(u)$. Its **confidence** is the largest probability, $c(u)=\max_kq_k(u)$, and the **pseudo-label** is the class that attains it, $\hat y(u)=\arg\max_kq_k(u)$. The model is then trained to predict that pseudo-label from the strong view, but only when the confidence exceeds a threshold $\tau$, typically 0.95.

Write $\mathrm{CE}(y,p)=-\log p_y$ for the cross-entropy of label $y$ under the predicted probabilities $p$, and $\mathbb 1[\cdot]$ for the indicator, which is 1 when the condition holds and 0 otherwise. For an unlabeled batch $\mathcal B_u$, the objective is

```math
\begin{aligned}
L(\theta)&=L_l(\theta)+\lambda_uL_u(\theta),\\
L_u(\theta)&=\frac1{\lvert\mathcal B_u\rvert}\sum_{u\in\mathcal B_u}\mathbb 1[c(u)\ge\tau]\thinspace\mathrm{CE}\left(\hat y(u),p_\theta(\cdot\mid a_s(u))\right),
\end{aligned}
```

where $L_l$ is the ordinary supervised loss on the labeled batch and $\lambda_u$ weights the unlabeled term.

Three implementation details change the algorithm. First, gradients must not flow through the target. The weak-view prediction is treated as a constant, and nothing is differentiated through the arg max. Some methods instead compute the target with a separate **teacher** whose weights are an exponential moving average of the student's weights, updated as $\theta_{\text{teacher}}\leftarrow m\thinspace\theta_{\text{teacher}}+(1-m)\thinspace\theta_{\text{student}}$. With $m=0.999$ the teacher averages over roughly the last $1/(1-m)=1{,}000$ steps, which makes its targets more stable (Tarvainen and Valpola, 2017).

Second, the denominator above is the full unlabeled batch size, not the number of accepted examples. The difference matters. Take four unlabeled examples whose teacher confidences are 0.99, 0.55, 0.90 and 0.60, with $\tau=0.9$. Two are accepted, and suppose the student assigns their pseudo-labels probabilities 0.8 and 0.7, giving cross-entropies 0.223 and 0.357. Dividing by the batch size gives $L_u=(0.223+0.357)/4=0.145$. Dividing by the number accepted gives $0.290$, twice as large. The second version raises the effective weight of the unlabeled loss whenever few examples pass the threshold, which happens early in training. It is a different algorithm, not a harmless detail. When no example passes, the loss must be defined explicitly as zero.

Third, with **soft targets** the hard pseudo-label is replaced by the full vector $q$, and the loss becomes $-\sum_kq_k\log p_{\theta,k}$, or a KL divergence between $q$ and the prediction. Sharpening the teacher distribution, scaling it by a temperature, and thresholding it by confidence all change the target.

### Confidence is not correctness

An overconfident teacher reinforces its own errors, and raising $\lambda_u$ magnifies this **confirmation bias** rather than fixing it. A high threshold also excludes difficult classes more often than easy ones, so the pseudo-labels become imbalanced. Where a small labeled diagnostic sample is available, measure the acceptance rate and the precision of the pseudo-labels for each class.

### Evaluate the learning procedure, not the easiest subset

Keep a labeled validation set that represents the deployment population. Do not report accuracy only on the confidently pseudo-labeled examples, because the algorithm chose that subset itself. Compare with a supervised-only baseline that has the same architecture, augmentation, optimizer, tuning budget and compute. Then remove the unlabeled data, the confidence filter, the strong augmentation and the teacher averaging one at a time, to see which part helps. If the unlabeled pool contains the test inputs, the protocol is **transductive** and should be reported as such. Duplicates and near-duplicates between the labeled and unlabeled splits can make the method look more label-efficient than it is.

### Positive–unlabeled learning

Some datasets record only positives. A user who clicked an item is a recorded positive, but a user who did not click may simply not have seen it. This is **positive–unlabeled (PU) learning**. Let $Y$ be the true class and $S=1$ mean that an example was recorded as positive. A common assumption is that positives are recorded **completely at random**: each true positive is recorded with the same probability $c$, regardless of its features. Then

```math
P(S=1\mid x)=c\thinspace P(Y=1\mid x),
```

so a classifier trained to predict $S$ from $x$ gives the true posterior after dividing by $c$ (Elkan and Noto, 2008). If $c=0.4$ and the classifier predicts $P(S=1\mid x)=0.3$, then $P(Y=1\mid x)=0.75$. The constant $c$ can be estimated as the average of $P(S=1\mid x)$ over held-out recorded positives, since for those $P(Y=1\mid x)=1$ under the assumption. Treating every unlabeled example as a negative learns the recording process, not the class. If the chance of recording depends on the features even among positives, for example because popular items are shown more often, the simple correction fails, and the recording mechanism must be modelled.

### Checks: pseudo-label weighting, prior shift, frozen normalization buffers and the meta-gradient

The block below checks several small claims from this chapter in one place. The unlabeled loss divided by the full batch equals the accepted-only loss times the acceptance rate. The label-shift correction of the domain-adaptation section gives $4/13$. A one-dimensional MAML meta-gradient matches finite differences. A batch-normalization layer with frozen weights still updates its running mean in training mode but not in evaluation mode.

```python
def semisupervised_depth_checks():
    import numpy as np
    teacher = np.array([[0.99, 0.01], [0.55, 0.45], [0.1, 0.9], [0.6, 0.4]])
    student = np.array([[0.8, 0.2], [0.5, 0.5], [0.3, 0.7], [0.5, 0.5]])
    accepted = teacher.max(1) >= 0.9
    labels = teacher.argmax(1)
    ce = -np.log(student[np.arange(4), labels])
    full_batch_loss = (accepted * ce).mean()
    selected_loss = ce[accepted].mean()
    assert np.isclose(full_batch_loss, selected_loss * accepted.mean())
    print(f"unlabeled loss over the full batch {full_batch_loss:.3f}, over accepted examples {selected_loss:.3f}")
    assert np.isclose(0.3 / 0.4, 0.75)                                            # PU correction
    theta, a, b, alpha = 0.3, 2., -1., 0.4
    def outer(t):
        adapted = t - alpha*(t-a)
        return 0.5*(adapted-b)**2
    adapted = theta-alpha*(theta-a)
    exact = (1-alpha)*(adapted-b)
    eps = 1e-6
    assert np.isclose((outer(theta+eps)-outer(theta-eps))/(2*eps), exact)
    assert not np.isclose(exact, adapted-b)
    source_posterior = np.array([.2, .8])
    source_prior = np.array([.5, .5])
    target_prior = np.array([.9, .1])
    target_mass = source_posterior * target_prior / source_prior
    np.testing.assert_allclose(target_mass[1] / target_mass.sum(), 4 / 13)

    # No parameter update is needed to change a normalization buffer.
    import torch

    bn = torch.nn.BatchNorm1d(2)
    bn.requires_grad_(False)
    x = torch.tensor([[2., 4.], [4., 8.]])
    bn.train()
    with torch.no_grad():
        bn(x)
    torch.testing.assert_close(bn.running_mean, x.mean(0) * bn.momentum)
    before = bn.running_mean.clone()
    bn.eval()
    with torch.no_grad():
        bn(2 * x)
    torch.testing.assert_close(bn.running_mean, before)
    print("Adaptation checks: prior shift, frozen buffers, acceptance weights, and meta-gradient")
semisupervised_depth_checks()
```

### Practice

**Question (fundamentals).** Why can unlabeled data not, by themselves, tell you the labels of a newly discovered cluster?

*Answer.* Unlabeled data describe only $p(x)$. Assigning a label to a cluster requires an assumption linking $p(x)$ to $p(y\mid x)$, such as the cluster assumption, or some labels from that cluster.

**Question (debugging).** Early in FixMatch training, the loss on unlabeled data spikes whenever only one or two examples pass the threshold. What is the likely cause?

*Answer.* The unlabeled loss is divided by the number of accepted examples rather than by the batch size, so a single accepted example receives the weight of a full batch.

**Question (calculation).** In a PU problem with labeling probability $c=0.25$, a classifier for recorded positives outputs 0.2. What is the posterior that the example is truly positive, and what assumption did you use?

*Answer.* $0.2/0.25=0.8$, assuming positives are recorded completely at random, independently of their features.

## Theory in depth: transfer, adaptation and forgetting

The sections above introduce each method from its definitions and derive the basic results. This part goes further and derives the results an expert is expected to reproduce: why fine-tuning distorts features, when a shared representation makes a new task cheap, why aligning marginal feature distributions can force error, what invariant risk minimisation computes on a linear problem, how the implicit meta-gradient is obtained, why linear models forget and when EWC is exact, what loss of plasticity looks like, what multi-objective descent and linear scalarisation can reach, and what order of examples helps stochastic gradient descent. Each section ends with a CPU laboratory using its own random generator; together they run in about 30 seconds.

### Why fine-tuning distorts features

Kumar et al. (2022) analyse a two-layer linear model $f(x)=v^\top Bx$ with pretrained features $B_0$ and a new head $v$. Suppose the fine-tuning inputs lie in a subspace $S$ of the input space. The gradient of the squared loss with respect to $B$ is $v\thinspace r^\top X/n$, a matrix whose rows lie in the span of the inputs, so gradient descent changes $B$ only on $S$: for any $x\perp S$, $Bx=B_0x$ throughout training. If the head starts random, early gradients are large and change $B$ on $S$ substantially to fit the data; the head then co-adapts to these changed features. An out-of-distribution input with components outside $S$ is mapped by a mixture of changed features (on $S$) and unchanged ones (off $S$), and the head, tuned to the changed ones, is no longer correct for the combination. Linear probing keeps $B_0$ and only fits $v$, so if $B_0$ is good, out-of-distribution error stays small. Fitting the head first (LP-FT) makes the initial gradients on $B$ small, so fine-tuning changes the features little while still improving in-distribution fit. The analysis assumes good pretrained features and a large shift; with poor features or no shift, full fine-tuning wins. On 10 distribution-shift datasets the paper reports that fine-tuning was on average 2% better in distribution and 7% worse out of distribution than linear probing (abstract).

The laboratory uses $d=40$ inputs, $k=5$ features, pretrained features within 0.02 of the truth, and in-distribution inputs in a 10-dimensional subspace. The linear probe had relative test errors 0.0149 in distribution and 0.0271 out of distribution; fine-tuning from a random head reached 0.0000 in distribution but 3.1485 out of distribution, after changing the features by 0.668 inside the input span and by $6\times10^{-16}$ outside it; LP-FT reached 0.0000 and 0.0258, changing the features by only 0.030.

```python
# Feature distortion in a two-layer linear model (after Kumar et al., 2022): fine-tuning from a random head changes the
# features only inside the span of the fine-tuning inputs, so out-of-distribution inputs meet a head fitted to distorted features.
import numpy as np
r58a_rng = np.random.default_rng(5801)
d, k, m, n = 40, 5, 10, 200
B_star = r58a_rng.normal(size=(k, d)) / np.sqrt(d); w_star = r58a_rng.normal(size=k)
B0 = B_star + 0.02 * r58a_rng.normal(size=(k, d))                               # good pretrained features
S = np.linalg.qr(r58a_rng.normal(size=(d, m)))[0]                               # ID inputs live in an m-dimensional subspace
Xid = r58a_rng.normal(size=(n, m)) @ S.T * np.sqrt(d / m); yid = Xid @ B_star.T @ w_star
Xood = r58a_rng.normal(size=(2000, d)); yood = Xood @ B_star.T @ w_star; Xte = r58a_rng.normal(size=(2000, m)) @ S.T * np.sqrt(d / m); yte = Xte @ B_star.T @ w_star
def r58_train(B, v, steps, lr, train_B):
    B, v = B.copy(), v.copy()
    for _ in range(steps):
        H = Xid @ B.T; r = H @ v - yid
        gv = H.T @ r / n; gB = np.outer(v, r @ Xid) / n
        v -= lr * gv
        if train_B: B -= lr * gB
    return B, v
mse = lambda B, v, X, y: np.mean((X @ B.T @ v - y) ** 2) / np.mean(y ** 2)
v0 = r58a_rng.normal(size=k)
B_lp, v_lp = r58_train(B0, v0, 3000, 0.05, False)
B_ft, v_ft = r58_train(B0, v0, 3000, 0.05, True)
B_lpft, v_lpft = r58_train(B_lp, v_lp, 3000, 0.05, True)
P_perp = np.eye(d) - S @ S.T
for name, (B, v) in (("linear probe", (B0, v_lp)), ("fine-tune from a random head", (B_ft, v_ft)), ("LP then FT", (B_lpft, v_lpft))):
    print(f"{name:30s}: relative test error ID {mse(B, v, Xte, yte):.4f}, OOD {mse(B, v, Xood, yood):.4f}; "
          f"feature change inside the ID span {np.linalg.norm((B - B0) @ S):.3f}, outside {np.linalg.norm((B - B0) @ P_perp):.1e}")
```

### When a shared representation makes a new task cheap

Suppose $T$ source tasks are linear regressions $y=\theta_t^\top B^\top x+\varepsilon$ that share an unknown $k$-dimensional representation $B\in\mathbb R^{d\times k}$ with $k\ll d$. If $B$ were known, a new task would need about $k$ samples instead of $d$. Tripuraneni, Jin and Jordan (2021) and Du et al. (2021) show that $B$ can be estimated from the sources with error that decreases with the total number of source samples $Tn$ (not only $n$), provided the task vectors $\theta_t$ are diverse enough to span all $k$ directions, and that the target excess risk is then of order $k/n_{\text{target}}$ plus the subspace error times the signal. The conditions matter: without task diversity, some directions of $B$ are never identified, and without a truly shared structure, the estimated subspace imposes bias, which is negative transfer in its simplest form. A simple estimator stacks per-task least-squares solutions and keeps their top-$`k`$ left singular vectors.

In the laboratory, 50 source tasks with 200 samples each in $d=100$ dimensions recover a 5-dimensional subspace with largest principal-angle sine 0.060. A target task fitted in the learned subspace had test MSE 0.534, 0.248, 0.183, 0.159 and 0.149 with 10, 20, 50, 100 and 200 samples, while ridge regression on all 100 inputs had 55.954, 49.977, 31.341, 4.450 and 0.263 (signal variance 62.7). The learned representation's error floor, about 0.15, is the bias from its residual subspace error.

```python
# Representation transfer: T source tasks share a k-dimensional subspace of a d-dimensional input space. Estimating the
# subspace from the sources (SVD of per-task estimates) lets a target task be learned from about k instead of d samples.
import numpy as np
r58b_rng = np.random.default_rng(5802)
d, k, T, n_src, noise = 100, 5, 50, 200, 0.5
B = np.linalg.qr(r58b_rng.normal(size=(d, k)))[0]
thetas = r58b_rng.normal(size=(T, k)) * 2
est = []
for t in range(T):
    X = r58b_rng.normal(size=(n_src, d)); y = X @ B @ thetas[t] + noise * r58b_rng.normal(size=n_src)
    est.append(np.linalg.lstsq(X, y, rcond=None)[0])
U = np.linalg.svd(np.array(est).T, full_matrices=False)[0][:, :k]
print(f"principal angles between the learned and true subspaces: max sin {np.sqrt(1 - np.linalg.svd(U.T @ B, compute_uv=False).min() ** 2):.3f}")
theta_t = r58b_rng.normal(size=k) * 2; Xte = r58b_rng.normal(size=(5000, d)); yte = Xte @ B @ theta_t
for n_t in (10, 20, 50, 100, 200):
    errs = {"in the learned subspace": [], "ridge in all d inputs": []}
    for rep in range(50):
        X = r58b_rng.normal(size=(n_t, d)); y = X @ B @ theta_t + noise * r58b_rng.normal(size=n_t)
        c = np.linalg.lstsq(X @ U, y, rcond=None)[0]; errs["in the learned subspace"].append(np.mean((Xte @ U @ c - yte) ** 2))
        w = np.linalg.solve(X.T @ X + 1.0 * np.eye(d), X.T @ y); errs["ridge in all d inputs"].append(np.mean((Xte @ w - yte) ** 2))
    print(f"{n_t:3d} target samples: test MSE " + ", ".join(f"{k_} {np.mean(v):.3f}" for k_, v in errs.items()) + f" (signal variance {np.mean(yte ** 2):.1f})")
```

### What domain alignment can and cannot do

**The Ben-David bound, proved.** For hypotheses $h,f$ let $\epsilon_D(h,f)=P_D(h(x)\ne f(x))$, which satisfies the triangle inequality. With labelling function $f$ and the joint-optimal $h^\ast=\arg\min_{h'}\epsilon_S(h')+\epsilon_T(h')$, for any $h$,

```math
\epsilon_T(h)\le\epsilon_T(h^\ast)+\epsilon_T(h,h^\ast)\le\epsilon_T(h^\ast)+\epsilon_S(h,h^\ast)+\big\lvert\epsilon_T(h,h^\ast)-\epsilon_S(h,h^\ast)\big\rvert\le\epsilon_T(h^\ast)+\epsilon_S(h)+\epsilon_S(h^\ast)+\tfrac12d_{\mathcal H\Delta\mathcal H}(S,T),
```

using the triangle inequality twice and the definition of the $\mathcal H\Delta\mathcal H$ divergence as twice the largest difference in disagreement probability between the domains. Collecting terms gives $\epsilon_T(h)\le\epsilon_S(h)+\frac12d_{\mathcal H\Delta\mathcal H}+\lambda$ with $\lambda=\epsilon_S(h^\ast)+\epsilon_T(h^\ast)$. Mansour, Mohri and Rostamizadeh (2009) give a discrepancy-distance version for general losses.

**A lower bound under label shift.** Zhao et al. (2019) show that alignment can be harmful. If a representation $Z=g(X)$ has the same distribution in both domains, then any prediction $\hat Y=h(Z)$ does too, so $P_S(\hat Y=1)=P_T(\hat Y=1)$. Since $\epsilon_D(h\circ g)\ge\lvert P_D(\hat Y=1)-P_D(Y=1)\rvert$,

```math
\epsilon_S+\epsilon_T\ge\big\lvert P_S(Y=1)-P_T(Y=1)\big\rvert ,
```

and their paper gives a sharper version with the Jensen–Shannon distance. When label marginals differ, perfectly invariant features force a sum of errors at least the label shift, whatever the classifier. Alignment methods therefore need to align class-conditional distributions, weight classes (importance-weighted alignment), or correct for label shift directly (Chapter 57).

In the laboratory, $x\mid y\sim\mathcal N(\pm1,1)$ with source priors $(0.5,0.5)$ and target priors $(0.8,0.2)$. Without adaptation, source and target errors were 0.158 and 0.155. Aligning the target marginal to the source marginal by a quantile map raised the target error to 0.322 (sum 0.479, above the bound 0.3), while correcting the decision threshold for the prior ratio, to $-0.693$, gave the target Bayes error of 0.109.

```python
# Aligning marginals under label shift forces error (Zhao et al., 2019): if a representation has the same distribution in
# both domains, so does any prediction made from it, and the sum of source and target errors is at least |P_S(Y=1) - P_T(Y=1)|.
import numpy as np
r58c_rng = np.random.default_rng(5803)
def r58_draw(n, p1): y = (r58c_rng.random(n) < p1).astype(int); return np.where(y == 1, 1.0, -1.0) + r58c_rng.normal(size=n), y
xs, ys = r58_draw(50000, 0.5); xt, yt = r58_draw(50000, 0.8)
thr = 0.0                                                                       # Bayes threshold for the source
err = lambda x, y, t: np.mean((x > t).astype(int) != y)
print(f"no adaptation: source error {err(xs, ys, thr):.3f}, target error {err(xt, yt, thr):.3f}")
# "Perfect alignment": map target features through the quantile transform that makes their marginal equal the source's.
ranks = np.argsort(np.argsort(xt)) / len(xt); xt_al = np.quantile(xs, ranks)
print(f"marginals aligned: source error {err(xs, ys, thr):.3f}, target error {err(xt_al, yt, thr):.3f}; sum {err(xs, ys, thr) + err(xt_al, yt, thr):.3f} >= |0.5 - 0.8| = 0.3")
# Correcting for label shift instead: move the threshold by the log prior ratio (target priors assumed estimated, e.g. by BBSE).
t_ls = -0.5 * np.log(0.8 / 0.2)                                                # posterior log-odds 2x + log(0.8/0.2) for N(+-1, 1)
print(f"label-shift correction of the threshold to {t_ls:.3f}: target error {err(xt, yt, t_ls):.3f} (Bayes error on the target)")
```

### Invariant risk minimisation on a linear problem

IRM (Arjovsky et al., 2019) seeks a representation $\Phi$ such that one classifier $w$ is simultaneously optimal in every training environment, on the hypothesis that such invariant predictors rely on causal features that keep working in new environments. The bilevel problem is relaxed to IRMv1: minimise $\sum_eR_e(\Phi)+\lambda\sum_e\lVert\nabla_{s\mid s=1}R_e(s\cdot\Phi)\rVert^2$, the squared gradient of each environment's risk with respect to a scalar multiplier on the predictor, which is zero when rescaling the predictor cannot improve any environment. Rosenfeld, Ravikumar and Risteski (2021) show that in the linear setting the true IRM optimum often fails to recover the invariant predictor unless the number of environments exceeds the number of spurious features, and that in the nonlinear setting IRM can behave like ERM away from the training environments; Gulrajani and Lopez-Paz (2021) found that well-tuned ERM matches IRM on DomainBed. The method is a hypothesis about how environments vary, not a guarantee.

The laboratory uses $Y=X_1+\varepsilon$ and a spurious $X_2=Y+\sigma_e\eta$ with $\sigma_e=0.1$ and 1 in the two training environments. Pooled least squares put weights $(0.333,0.668)$ on $(X_1,X_2)$ and had test MSE 4.096 in a new environment with $\sigma=3$. The IRMv1 objective moved the weights to $(0.562,0.523)$, $(0.932,0.182)$ and $(0.965,0.123)$ for $\lambda=1$, 100 and $10^4$, with test MSE 2.678, 0.968 and 0.898; the invariant predictor $(1,0)$ had 0.978. The penalty approaches but does not reach the invariant solution, and in this test environment the residual use of $X_2$ still helps slightly; in an environment where the spurious relation reversed, it would hurt.

```python
# Invariant risk minimisation on a linear two-environment problem: Y = X1 + noise, X2 = Y + environment-dependent noise.
# Pooled least squares leans on the spurious X2; the IRMv1 penalty (squared gradient of each environment's risk with respect
# to a scalar multiplier on the predictor) pushes the solution toward the invariant predictor that uses X1 only.
import numpy as np
from scipy.optimize import minimize
r58d_rng = np.random.default_rng(5804)
def r58_env(n, s):
    x1 = r58d_rng.normal(size=n); yv = x1 + r58d_rng.normal(size=n); x2 = yv + s * r58d_rng.normal(size=n); return np.c_[x1, x2], yv
envs = [r58_env(20000, 0.1), r58_env(20000, 1.0)]; Xtest, ytest = r58_env(20000, 3.0)
Xp = np.vstack([e[0] for e in envs]); yp = np.concatenate([e[1] for e in envs])
w_erm = np.linalg.lstsq(Xp, yp, rcond=None)[0]
def r58_irm(w, lam):
    tot = 0.0
    for X, yv in envs:
        f = X @ w; risk = np.mean((f - yv) ** 2); grad_s = np.mean(2 * (f - yv) * f)   # d/ds risk(s f) at s = 1
        tot += risk + lam * grad_s ** 2
    return tot
for lam in (0.0, 1.0, 100.0, 1e4):
    w = minimize(lambda w: r58_irm(w, lam), w_erm, method="BFGS").x
    print(f"IRMv1 lambda = {lam:7.0f}: weights (x1, x2) = {w.round(3)}, test MSE in a new environment (noise 3) {np.mean((Xtest @ w - ytest) ** 2):.3f}")
print(f"pooled ERM weights {w_erm.round(3)}; invariant predictor (1, 0) test MSE {np.mean((Xtest[:, 0] - ytest) ** 2):.3f}")
```

### Implicit meta-gradients

MAML's meta-gradient differentiates through the inner optimisation, which costs memory linear in the number of inner steps. **Implicit MAML** (Rajeswaran et al., 2019) defines the adapted parameters as the exact minimiser of a proximally regularised inner objective, $\phi^\ast(\theta)=\arg\min_\phi L_s(\phi)+\frac\lambda2\lVert\phi-\theta\rVert^2$. Its stationarity condition $\nabla L_s(\phi^\ast)+\lambda(\phi^\ast-\theta)=0$, differentiated with respect to $\theta$ by the implicit function theorem, gives $(H+\lambda I)\frac{d\phi^\ast}{d\theta}=\lambda I$ with $H=\nabla^2L_s(\phi^\ast)$, so

```math
\nabla_\theta L_q(\phi^\ast(\theta))=\Big(I+\frac H\lambda\Big)^{-1}\nabla L_q(\phi^\ast).
```

The linear system is solved with conjugate gradients using Hessian-vector products, independently of how the inner problem was solved, so memory does not grow with inner steps. The formula is exact only at an exact inner minimiser; with approximate inner solutions the error depends on how well the stationarity condition holds. **Reptile** (Nichol, Achiam and Schulman, 2018) has a related interpretation: a second-order Taylor expansion of its update over two inner minibatches shows that, in expectation, it descends the average loss and also ascends the inner product of gradients from different minibatches of the same task, which rewards initialisations where steps on one minibatch also help another. Raghu et al. (2020) found that MAML's benefit on standard few-shot benchmarks comes mostly from feature reuse, with little change in the body during adaptation (ANIL adapts only the head), which is consistent with the finding of Tian et al. (2020) that a good embedding does most of the work.

In the laboratory, for a quadratic task in 20 dimensions with $\lambda=2$, the implicit gradient agreed with differentiation through 2,000 unrolled inner gradient steps to $2.4\times10^{-15}$ and with a 15-iteration matrix-free CG solution to $1.5\times10^{-11}$; the first-order approximation $\nabla L_q(\phi^\ast)$ had relative error 0.450.

```python
# The implicit meta-gradient of iMAML: with inner objective L_s(phi) + (lam/2)||phi - theta||^2 solved exactly, the
# gradient of L_q(phi*(theta)) is (I + H/lam)^{-1} grad L_q(phi*), with H the Hessian of L_s at phi*. It is checked against
# differentiation through many unrolled inner steps, and computed by conjugate gradients from Hessian-vector products.
import numpy as np, torch
g = torch.Generator().manual_seed(5805); torch.set_default_dtype(torch.float64)
d, lam = 20, 2.0
A = torch.randn(d, d, generator=g); H = A @ A.T / d + 0.1 * torch.eye(d); a = torch.randn(d, generator=g); b = torch.randn(d, generator=g)
Ls = lambda p: 0.5 * (p - a) @ H @ (p - a); Lq = lambda p: 0.5 * ((p - b) ** 2).sum()
theta = torch.randn(d, generator=g)
phi_star = torch.linalg.solve(H + lam * torch.eye(d), H @ a + lam * theta)
implicit = torch.linalg.solve(torch.eye(d) + H / lam, phi_star - b)
th = theta.clone().requires_grad_(True); phi = th.clone(); eta = 0.05
for _ in range(2000): phi = phi - eta * (H @ (phi - a) + lam * (phi - th))     # unrolled inner gradient descent
unrolled = torch.autograd.grad(Lq(phi), th)[0]
x = torch.zeros(d); r = phi_star - b; p = r.clone()                                # CG on (I + H/lam) x = grad, matrix-free
for it in range(d):
    Ap = p + H @ p / lam; al = (r @ r) / (p @ Ap); x = x + al * p; rn = r - al * Ap
    if rn.norm() < 1e-10: break
    p = rn + (rn @ rn) / (r @ r) * p; r = rn
first_order = phi_star - b
print(f"|implicit - unrolled (2000 steps)| = {(implicit - unrolled).norm().item():.1e}; |implicit - CG ({it + 1} iterations)| = {(implicit - x).norm().item():.1e}")
print(f"first-order approximation (grad L_q at phi*): relative error {((first_order - implicit).norm() / implicit.norm()).item():.3f}")
torch.set_default_dtype(torch.float32)
```

### Forgetting in linear models and when EWC is exact

**Forgetting as projection.** In overparameterised linear regression, the least-squares minimizers form an affine subspace. With a stable fixed step, gradient descent started at $w_A$ (a minimizer for task A) converges to the least-squares minimizer for task B closest to $w_A$: $w_B=w_A+X_B^+(y_B-X_Bw_A)$, the orthogonal projection of $w_A$ onto that set, because gradients lie in the row space of $X_B$ and the component of $w-w_A$ orthogonal to it never changes. The forgetting of task A is $\lVert X_A(w_B-w_A)\rVert^2/n$, which is determined by how the row spaces of the two tasks are oriented relative to each other and to the true weights. Evron et al. (2022) derive exact expressions and bounds for sequences of tasks and connect continual learning in this setting to alternating projections and the Kaczmarz method; for $T$ tasks repeated cyclically $k$ times they bound forgetting by $T^2\min\lbrace1/\sqrt k,d/k\rbrace$ (abstract). Lin et al. (2023) analyse how task similarity and overparameterisation trade forgetting against generalisation.

**When EWC is exact.** If task A's loss is exactly quadratic, $L_A(w)=L_A(w_A)+\frac12(w-w_A)^\top H_A(w-w_A)$ with $H_A$ its Hessian, then minimising $L_B(w)+\frac12(w-w_A)^\top H_A(w-w_A)$ is minimising $L_A+L_B$ up to a constant: EWC with the full Hessian recovers the joint solution exactly. The approximations in practical EWC are therefore (i) the loss is not quadratic away from $w_A$, (ii) the Hessian is replaced by a diagonal Fisher, which ignores correlations between parameters, and (iii) the empirical Fisher (squared gradients at the observed labels) is used instead of the true Fisher, which Kunstner, Balles and Hennig (2019) show can differ badly from both the Fisher and the Hessian. For several tasks, Huszár (2018) points out that the Bayesian derivation gives a single cumulative penalty anchored at the latest solution, not one penalty per task anchored at each task's solution.

**Forgetting in large models.** In language models, LoRA fine-tuning learns less of the new domain than full fine-tuning but preserves more of the base model's capabilities (Biderman et al., 2024); continual pre-training on new data matches retraining from scratch on all data when the learning rate is re-warmed and re-decayed and a small fraction of old data is replayed (Ibrahim et al., 2024; Gupta et al., 2023); and Shenfeld, Pari and Agrawal (2025) report that on-policy RL fine-tuning forgets less than supervised fine-tuning at similar new-task performance, and that the amount of forgetting tracks the KL divergence between the fine-tuned and base policies on the new task, toward which on-policy RL is implicitly biased (abstracts).

In the laboratory, with $d=60$ and 20 examples per task, gradient descent on task B ended within $2\times10^{-14}$ of the projection formula in every case, and task A's loss rose from $10^{-28}$ to 11.835, 13.008 and 4.056 for three constructions of task B whose median principal angles to task A were 57, 48 and 20 degrees: forgetting falls when the tasks' row spaces are close, but one angle summary does not determine it. For ridge-regularised tasks, EWC with the full Hessian ended about $4\times10^{-14}$ from the joint solution (task-A loss 0.035); diagonal EWC ended 2.90 away (task-A loss 6.035); fine-tuning on B alone ended 4.10 away (33.668).

```python
# Forgetting in overparameterised linear regression: gradient descent on task B from the task-A solution converges to the
# projection of w_A onto task B's solution set, so forgetting depends on the angle between the tasks' row spaces.
# EWC with the full Hessian is exact for quadratic losses (it recovers the joint solution); diagonal EWC is not.
import numpy as np
r58f_rng = np.random.default_rng(5806)
d, n = 60, 20
w_true = r58f_rng.normal(size=d)
XA = r58f_rng.normal(size=(n, d)); yA = XA @ w_true
for overlap in (0.0, 0.5, 0.9):
    XB = overlap * XA + np.sqrt(1 - overlap ** 2) * r58f_rng.normal(size=(n, d)); yB = XB @ w_true
    wA = np.linalg.pinv(XA) @ yA                                                    # min-norm solution of task A
    wB = wA + np.linalg.pinv(XB) @ (yB - XB @ wA)                                  # where GD on task B from wA converges
    w = wA.copy()
    for _ in range(20000): w -= 0.002 * XB.T @ (XB @ w - yB)
    angles = np.degrees(np.arccos(np.clip(np.linalg.svd(np.linalg.qr(XA.T)[0].T @ np.linalg.qr(XB.T)[0], compute_uv=False), -1, 1)))
    print(f"overlap {overlap}: GD end point vs projection formula {np.linalg.norm(w - wB):.1e}; task-A loss after task B {np.mean((XA @ wB - yA) ** 2):.3f} "
          f"(before {np.mean((XA @ wA - yA) ** 2):.1e}); median principal angle between row spaces {np.median(angles):.0f} degrees")
lamr = 1.0                                                                       # ridge-regularised tasks: strictly convex quadratics
XB = 0.5 * XA + np.sqrt(0.75) * r58f_rng.normal(size=(n, d)); yB = XB @ w_true + 0.1 * r58f_rng.normal(size=n)
HA = XA.T @ XA + lamr / 2 * np.eye(d); HB = XB.T @ XB + lamr / 2 * np.eye(d)
wA = np.linalg.solve(HA, XA.T @ yA); w_joint = np.linalg.solve(HA + HB, XA.T @ yA + XB.T @ yB)
w_full = np.linalg.solve(HB + HA, XB.T @ yB + HA @ wA)                            # min L_B + (w - wA)' HA (w - wA) / 2 ... in closed form
w_diag = np.linalg.solve(HB + np.diag(np.diag(HA)), XB.T @ yB + np.diag(HA) * wA)
for name, w in (("EWC with the full Hessian", w_full), ("EWC with the diagonal", w_diag), ("fine-tuning on B only", np.linalg.solve(HB, XB.T @ yB))):
    print(f"{name}: distance to the joint solution {np.linalg.norm(w - w_joint):.2e}; task-A loss {np.mean((XA @ w - yA) ** 2):.3f}")
```

### Loss of plasticity

Networks trained for a long time on a sequence of tasks can lose the ability to learn new ones: Dohare et al. (2024) report binary-classification accuracy on a continual ImageNet sequence falling from 89% on early tasks to 77% by the 2000th task, about the level of a linear network. The proposed mechanisms are several and not equivalent: units that are never active (dead ReLUs) and so receive no gradient; growth of weight norms, which makes the network's function less sensitive to updates; collapse of the effective rank of representations; and changes in loss-landscape curvature, which Lyle et al. (2023) identify as more fundamental, finding plasticity loss "often in the absence of saturated units". Remedies act on these mechanisms: continual backpropagation reinitialises low-utility units, shrink-and-perturb multiplies weights by a factor below one and adds noise at task boundaries (Ash and Adams, 2020), regularisation toward the initial parameters (Kumar et al., 2023) keeps the network near a trainable region, and layer normalisation and careful optimiser settings reduce the effect.

The laboratory trains a 20–32–32–2 ReLU network on 40 consecutive tasks of memorising 256 random labels, with 150 SGD steps per task. With plain SGD, mean training accuracy was 0.849 on the first five tasks and 0.898 on the last five, so the accuracy decline reported over thousands of tasks did not appear at this scale; the mechanisms did, with dead second-layer units rising from 0.00 to 0.19 and the weight norm from 7.0 to 15.8. With shrink-and-perturb (factor 0.8, noise 0.01), accuracy on the last five tasks was 0.998, with no dead units and a weight norm of 5.6.

```python
# Loss of plasticity: a small ReLU network trained on a sequence of random-label memorisation tasks fits later tasks
# less well as dead units accumulate and weights grow; shrink-and-perturb at each task boundary counters both (one thread).
import numpy as np, torch
r58_threads = torch.get_num_threads(); torch.set_num_threads(1)
with torch.random.fork_rng():
    torch.manual_seed(5807)
    X = torch.randn(256, 20)
    def r58_run(shrink):
        net = torch.nn.Sequential(torch.nn.Linear(20, 32), torch.nn.ReLU(), torch.nn.Linear(32, 32), torch.nn.ReLU(), torch.nn.Linear(32, 2))
        opt = torch.optim.SGD(net.parameters(), lr=0.1); accs, dead, norms = [], [], []
        for task in range(40):
            yy = torch.randint(0, 2, (256,))
            if shrink and task > 0:
                with torch.no_grad():
                    for p_ in net.parameters(): p_.mul_(0.8).add_(0.01 * torch.randn_like(p_))
            for _ in range(150):
                loss = torch.nn.functional.cross_entropy(net(X), yy); opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                accs.append((net(X).argmax(1) == yy).float().mean().item())
                h = torch.relu(net[2](torch.relu(net[0](X)))); dead.append(((h > 0).float().mean(0) == 0).float().mean().item())
                norms.append(sum(p_.norm() ** 2 for p_ in net.parameters()).sqrt().item())
        return np.array(accs), np.array(dead), np.array(norms)
    for name, sh in (("plain SGD", False), ("shrink-and-perturb", True)):
        acc_, dead_, nrm = r58_run(sh)
        print(f"{name}: training accuracy on tasks 1-5 {acc_[:5].mean():.3f}, tasks 36-40 {acc_[-5:].mean():.3f}; dead second-layer units {dead_[4]:.2f} -> {dead_[-1]:.2f}; weight norm {nrm[4]:.1f} -> {nrm[-1]:.1f}")
torch.set_num_threads(r58_threads)
```

### Multi-objective descent and the limits of scalarisation

For losses $L_1,\dots,L_m$, a point is Pareto stationary if some convex combination of the gradients vanishes. MGDA (Sener and Koltun, 2018, building on Désidéri's multiple-gradient descent) finds the minimum-norm point $d$ of the convex hull of the gradients; for two tasks the minimiser of $\lVert\alpha g_1+(1-\alpha)g_2\rVert^2$ is $\alpha^\ast=\mathrm{clip}\big((g_2-g_1)^\top g_2/\lVert g_1-g_2\rVert^2,0,1\big)$. Optimality of the min-norm point over the convex hull implies $d^\top g_i\ge\lVert d\rVert^2$ for every task, so $-d$ decreases all losses at once unless $d=0$, which happens exactly at Pareto-stationary points. Linear scalarisation $\sum_iw_iL_i$ with fixed weights can reach only Pareto points on the convex hull of the attainable loss set: if the Pareto front curves away from the origin, interior points are never minimisers of any weighted sum. Whether this matters for networks is empirical; Xin et al. (2022) and Kurin et al. (2022) found that tuned scalarisation matched specialised multi-task optimisers on their benchmarks, and Royer et al. (2023) report the same at scale, which suggests that the fronts of large networks are close to convex or that optimisation, not the front, is the bottleneck.

In the laboratory, for 10,000 random pairs of gradients in five dimensions, the smallest value of $\min_id^\top g_i-\lVert d\rVert^2$ for the MGDA direction was $-5.3\times10^{-15}$ (zero up to rounding). For the front $(t,1-t^2)$, minimising weighted sums over 201 weights reached only the endpoints $t=0$ and $t=1$.

```python
# Two-task multi-objective descent. MGDA's min-norm convex combination of the task gradients is a common descent direction
# (or zero at a Pareto-stationary point); linear scalarisation can only reach points on the convex hull of the Pareto front.
import numpy as np
r58h_rng = np.random.default_rng(5808)
worst = np.inf
for _ in range(10000):
    g1, g2 = r58h_rng.normal(size=5), r58h_rng.normal(size=5)
    a = np.clip((g2 - g1) @ g2 / ((g1 - g2) @ (g1 - g2)), 0, 1); dvec = a * g1 + (1 - a) * g2
    worst = min(worst, min(dvec @ g1, dvec @ g2) - dvec @ dvec)
print(f"min over 10,000 random gradient pairs of min_i(d . g_i) - |d|^2 for the MGDA direction d: {worst:.1e} (theory: >= 0)")
t = np.linspace(0, 1, 1001); f1, f2 = t, 1 - t ** 2                                 # a non-convex Pareto front from (0, 1) to (1, 0)
reached = set()
for w in np.linspace(0, 1, 201): reached.add(round(t[np.argmin(w * f1 + (1 - w) * f2)], 3))
print(f"Pareto-optimal points reached by minimising w f1 + (1 - w) f2 over 201 weights: t in {sorted(reached)}; interior points such as t = 0.5 (f = (0.5, 0.75)) are never reached")
```

### Curricula, ordering and the step size

Theory on curricula is limited and specific. Weinshall, Cohen and Amir (2018) show for linear regression that, at a fixed distance from the optimum, examples with lower loss give faster expected convergence of SGD; Saglietti et al. (2022) analyse teacher–student networks and find that a curriculum helps only if the learning dynamics retain what was learned on easy examples, for example through a decaying learning rate or an elastic coupling between phases. A simple calculation explains why the step-size schedule matters. With a constant step $\eta$, SGD on least squares is a stable linear recursion whose final iterate weights each example's noise by roughly $(1-\eta\lambda)^{n-t}$, so the last examples dominate; the order that ends on clean examples gives the best final iterate, which is anti-curriculum, while easy-first gives the best early progress. With a $1/t$ step, the final iterate approaches the running average of all examples and the order matters much less. Data-selection methods choose rather than order examples: RHO-LOSS (Mindermann et al., 2022) trains on points whose loss is high for the current model but low for a reference model trained on held-out data, skipping noisy and already-learned points; DoReMi (Xie et al., 2023) optimises domain mixture weights for language-model pretraining with a small proxy model; and prioritised level replay (Jiang et al., 2021) samples RL training levels by their learning potential. The main text's empirical summary stands: curricula help in limited budgets, with noisy labels and in sparse-reward RL, and rarely otherwise.

In the laboratory, 4,000 examples in 10 dimensions have noise standard deviations between 0.1 and 3.0, averaged over 50 problems. With a constant step of 0.01, the squared parameter error after 10% of the data was 0.012 for easy-to-hard, 0.387 for hard-to-easy and 0.165 for random order, and at the end 0.4226, 0.0010 and 0.1677: the curriculum wins early and loses at the end by a factor of more than 400. With a $1/t$ step the final errors were 0.0074, 0.0077 and 0.0075.

```python
# Curricula for noisy linear regression with single-pass SGD: examples have heteroscedastic noise and are presented
# easy-to-hard, hard-to-easy or at random. With a constant step the last examples dominate the final iterate, so the order
# that ends on clean data wins; with a 1/t step the order matters much less.
import numpy as np
r58i_rng = np.random.default_rng(5809)
d, n = 10, 4000
res = {}
for rep in range(50):
    w = r58i_rng.normal(size=d); X = r58i_rng.normal(size=(n, d)); sd = r58i_rng.uniform(0.1, 3.0, n); y = X @ w + sd * r58i_rng.normal(size=n)
    for order_name, order in (("easy to hard", np.argsort(sd)), ("hard to easy", np.argsort(-sd)), ("random", r58i_rng.permutation(n))):
        for sched in ("constant 0.01", "1/t"):
            v = np.zeros(d); err_mid = None
            for t_, i in enumerate(order):
                lr = 0.01 if sched == "constant 0.01" else 1.0 / (t_ + 20)
                v -= lr * (X[i] @ v - y[i]) * X[i]
                if t_ == n // 10: err_mid = np.sum((v - w) ** 2)
            res.setdefault((order_name, sched), []).append((err_mid, np.sum((v - w) ** 2)))
for (o, s), v in res.items():
    v = np.array(v); print(f"{s:13s} {o:13s}: squared parameter error after 10% of the data {v[:, 0].mean():.3f}, at the end {v[:, 1].mean():.4f}")
```

## Implementation laboratory

The laboratory uses the 8×8 digits of scikit-learn throughout, so that every experiment runs on a CPU in seconds. Each part prints the quantities discussed in the measured results that follow the code.

```python
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, math
from sklearn.datasets import load_digits
from torch.func import functional_call
rng = np.random.default_rng(0); torch.manual_seed(0)
X, y = load_digits(return_X_y=True); X = torch.tensor(X / 16.0, dtype=torch.float32); y = torch.tensor(y)
acc = lambda logits, t: (logits.argmax(1) == t).float().mean().item()

# 1. Domain adaptation: target = contrast-reduced, brightened, blurred digits. Source: 700 training, 200 held-out.
perm = torch.randperm(len(y)); src, val, tgt = perm[:700], perm[700:900], perm[900:]
def shift(x):
    img = x.view(-1, 1, 8, 8); img = F.avg_pool2d(F.pad(img, (1, 1, 1, 1), mode="replicate"), 3, 1)
    return (0.5 * img + 0.4).view(-1, 64)
Xs, ys, Xsv, ysv, Xtg, ytg = X[src], y[src], X[val], y[val], shift(X[tgt]), y[tgt]
class Net(nn.Module):
    def __init__(s): super().__init__(); s.f = nn.Sequential(nn.Linear(64, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU()); s.h = nn.Linear(64, 10)
    def forward(s, x): return s.h(s.f(x))
class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam): ctx.lam = lam; return x.view_as(x)
    @staticmethod
    def backward(ctx, g): return -ctx.lam * g, None
def target_bn_stats(net):                                                         # AdaBN: re-estimate BN statistics on target inputs
    for m in net.modules():
        if isinstance(m, nn.BatchNorm1d): m.reset_running_stats(); m.momentum = None
    net.train()
    with torch.no_grad(): net(Xtg)
    net.eval()
def train_da(mode, seed, epochs=300, lam_max=1.0):
    torch.manual_seed(seed); net = Net(); disc = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
    opt = torch.optim.Adam(list(net.parameters()) + list(disc.parameters()), 1e-3); ns = len(Xs)
    for ep in range(epochs):
        net.train()
        joint = mode in ("joint-bn", "coral", "dann")                             # one forward pass over source+target: shared BN statistics
        feats = net.f(torch.cat([Xs, Xtg])) if joint else net.f(Xs); feats_s = feats[:ns]
        loss = F.cross_entropy(net.h(feats_s), ys)
        if mode == "dann":
            lam = lam_max * (2 / (1 + math.exp(-10 * ep / epochs)) - 1)
            d = disc(GradReverse.apply(feats, lam))[:, 0]
            loss = loss + F.binary_cross_entropy_with_logits(d, torch.cat([torch.zeros(ns), torch.ones(len(Xtg))]))
        if mode == "coral":
            cs, ct = torch.cov(feats_s.T), torch.cov(feats[ns:].T); loss = loss + 100 * ((cs - ct) ** 2).sum() / (4 * 64 ** 2)
        opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    if mode in ("adabn", "adabn+self-train"): target_bn_stats(net)
    if mode in ("self-train", "adabn+self-train"):                                # 3 rounds of confident pseudo-labels (p > 0.9) on target
        for _ in range(3):
            with torch.no_grad(): conf, pl = net(Xtg).softmax(1).max(1); keep = conf > 0.9
            net.train()
            for _ in range(50):
                loss = F.cross_entropy(net(Xtg[keep]), pl[keep]); opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            if mode == "adabn+self-train": target_bn_stats(net)
    with torch.no_grad(): return acc(net(Xsv), ysv), acc(net(Xtg), ytg)
for mode, kw in [("source-only", {}), ("adabn", {}), ("joint-bn", {}), ("coral", {}), ("dann", {"lam_max": 1.0}),
                 ("dann", {"lam_max": 0.1}), ("self-train", {}), ("adabn+self-train", {})]:
    r = np.array([train_da(mode, s, **kw) for s in range(3)])
    name = mode + (f" lam_max={kw['lam_max']}" if kw else "")
    print(f"{name:20s}: held-out source {r[:, 0].mean():.3f}, target {r[:, 1].mean():.3f} +- {r[:, 1].std():.3f}  (seeds: {np.round(r[:, 1], 3).tolist()})")

# 2. Prototypical networks: meta-train on digits 0-4 (half of their examples), test 5-way K-shot episodes.
base, novel = torch.where(y < 5)[0], torch.where(y >= 5)[0]
base = base[torch.randperm(len(base))]; base_tr, base_te = base[: len(base) // 2], base[len(base) // 2:]
def episode(idx_pool, classes, k, q=10):
    sup, qry = [], []
    for c in classes:
        ids = idx_pool[y[idx_pool] == c]; ids = ids[torch.randperm(len(ids))[:k + q]]; sup.append(ids[:k]); qry.append(ids[k:])
    return sup, qry
def proto_logits(f, sup, qry):
    protos = torch.stack([f(X[s]).mean(0) for s in sup]); zq = f(X[torch.cat(qry)])
    return -torch.cdist(zq, protos) ** 2, torch.cat([torch.full((len(q_),), i) for i, q_ in enumerate(qry)])
emb = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 64)); opt = torch.optim.Adam(emb.parameters(), 1e-3)
for it in range(1500):
    sup, qry = episode(base_tr, torch.randperm(5)[:3].tolist(), 5)                 # 3-way 5-shot training episodes
    lg, t_ = proto_logits(emb, sup, qry); loss = F.cross_entropy(lg, t_); opt.zero_grad(); loss.backward(); opt.step()
def few_shot(f, pool, classes, k):
    torch.manual_seed(1); a = []
    for _ in range(300):
        sup, qry = episode(pool, classes, k)
        with torch.no_grad(): lg, t_ = proto_logits(f, sup, qry); a.append(acc(lg, t_))
    return np.mean(a)
for name, f in [("raw pixels", lambda z: z), ("protonet output", emb), ("protonet hidden layer", emb[:2])]:
    print(f"{name:22s}: 5-way 1/5-shot, unseen digits 5-9: {few_shot(f, novel, range(5, 10), 1):.3f} / {few_shot(f, novel, range(5, 10), 5):.3f}"
          f";  held-out examples of digits 0-4: {few_shot(f, base_te, range(5), 1):.3f} / {few_shot(f, base_te, range(5), 5):.3f}")

# 3. MAML on sinusoid regression (amplitude in [0.1, 5], phase in [0, pi]), compared with joint pretraining.
def sample_task():
    A, ph = rng.uniform(0.1, 5), rng.uniform(0, math.pi)
    def draw(n): x = torch.tensor(rng.uniform(-5, 5, (n, 1)), dtype=torch.float32); return x, A * torch.sin(x + ph)
    return draw
model = nn.Sequential(nn.Linear(1, 40), nn.ReLU(), nn.Linear(40, 40), nn.ReLU(), nn.Linear(40, 1))
def adapt(params, x, t, steps, alpha=0.01, create_graph=False):
    for _ in range(steps):
        l = F.mse_loss(functional_call(model, params, (x,)), t)
        g = torch.autograd.grad(l, list(params.values()), create_graph=create_graph)
        params = {k: v - alpha * gi for (k, v), gi in zip(params.items(), g)}
    return params
def meta_train(maml, iters=4000):
    torch.manual_seed(0)
    for m in model.modules():
        if isinstance(m, nn.Linear): m.reset_parameters()
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    for _ in range(iters):
        loss = 0.
        for _ in range(4):
            draw = sample_task(); xs_, ts_ = draw(10); xq, tq = draw(10); p0 = dict(model.named_parameters())
            p1 = adapt(p0, xs_, ts_, 1, create_graph=True) if maml else p0           # MAML differentiates through the inner step
            loss = loss + F.mse_loss(functional_call(model, p1, (xq,)), tq)
        opt.zero_grad(); loss.backward(); opt.step()
    return {k: v.detach().clone() for k, v in model.named_parameters()}
for maml in (True, False):
    theta = meta_train(maml); errs = {0: [], 1: [], 10: []}
    for _ in range(300):
        draw = sample_task(); xs_, ts_ = draw(10); xq, tq = draw(100)
        for st in errs:
            p = adapt({k: v.clone().requires_grad_() for k, v in theta.items()}, xs_, ts_, st)
            with torch.no_grad(): errs[st].append(F.mse_loss(functional_call(model, p, (xq,)), tq).item())
    print(f"{'MAML        ' if maml else 'pretrain-all'}: query MSE after 0 / 1 / 10 gradient steps on 10 points: "
          + " / ".join(f"{np.mean(v):.3f}" for v in errs.values()))

# 4. Continual learning on 5 sequential digit tasks (0/1, 2/3, ...): task-incremental (a 2-way head per task)
#    and class-incremental (one 10-way head, task identity unknown at test time).
tasks = [torch.where((y == 2 * t) | (y == 2 * t + 1))[0] for t in range(5)]
tr_idx = [t_[: int(0.7 * len(t_))] for t_ in tasks]; te_idx = [t_[int(0.7 * len(t_)):] for t_ in tasks]
class MH(nn.Module):
    def __init__(s, cls_inc):
        super().__init__(); s.cls_inc = cls_inc; s.f = nn.Sequential(nn.Linear(64, 100), nn.ReLU(), nn.Linear(100, 100), nn.ReLU())
        s.heads = nn.ModuleList(nn.Linear(100, 10 if cls_inc else 2) for _ in range(1 if cls_inc else 5))
    def forward(s, x, t): head = s.heads[0 if s.cls_inc else t]; return head(s.f(x))
def cl_run(method, cls_inc, lam=1000.0, mem_per_task=20, epochs=30):
    torch.manual_seed(0); net = MH(cls_inc); A = np.zeros((5, 5)); anchors, memory = [], []
    target = lambda idx, t: y[idx] if cls_inc else y[idx] - 2 * t
    for t in range(5):
        opt = torch.optim.SGD(net.parameters(), 0.05)
        for _ in range(epochs):
            for b in tr_idx[t][torch.randperm(len(tr_idx[t]))].split(32):
                loss = F.cross_entropy(net(X[b], t), target(b, t))
                if method == "ewc":
                    for (Fd, star) in anchors: loss = loss + lam / 2 * sum((Fd[n] * (p - star[n]) ** 2).sum() for n, p in net.named_parameters())
                if method == "replay" and memory:
                    for (tt, mb) in memory: loss = loss + F.cross_entropy(net(X[mb], tt), target(mb, tt)) / len(memory)
                opt.zero_grad(); loss.backward(); opt.step()
        if method == "ewc":                                                      # diagonal Fisher: squared score with labels sampled from the model
            Fd = {n: torch.zeros_like(p) for n, p in net.named_parameters()}
            for i in tr_idx[t][:200]:
                net.zero_grad(); lp = F.log_softmax(net(X[i:i + 1], t), 1); s_ = torch.multinomial(lp.exp().detach(), 1)[0, 0]
                lp[0, s_].backward()
                for n, p in net.named_parameters():
                    if p.grad is not None: Fd[n] += p.grad ** 2 / 200      # heads of other tasks get no gradient
            anchors.append((Fd, {n: p.detach().clone() for n, p in net.named_parameters()}))
        if method == "replay": memory.append((t, tr_idx[t][torch.randperm(len(tr_idx[t]))[:mem_per_task]]))
        with torch.no_grad():
            for j in range(t + 1): A[t, j] = acc(net(X[te_idx[j]], j), target(te_idx[j], j))
    return A[4].mean(), np.mean([A[4, j] - A[j, j] for j in range(4)])
for cls_inc in (False, True):
    for method in ("finetune", "ewc", "replay"):
        avg, bwt = cl_run(method, cls_inc, lam=100.0 if cls_inc else 500.0)     # larger values diverge (see the stability bound in the text)
        print(f"{'class' if cls_inc else 'task'}-incremental {method:8s}: average accuracy after all tasks {avg:.3f}, backward transfer {bwt:+.3f}")
```

**Measured results.** These are from one run on a CPU (about 40 s in total) with PyTorch 2.8.0. The digits laboratory is small, so the numbers illustrate mechanisms rather than rank methods. Other PyTorch versions give the same qualitative picture, but some numbers move in the second decimal place. With PyTorch 2.6.0, for example, DANN gave 0.449 and 0.592 and MAML gave 0.957 and 0.460, against the values quoted below.

*Domain adaptation.* Each entry is the mean over three seeds of target accuracy on the 897 shifted digits. A source-only network reached 0.978 on held-out source digits but only $0.207\pm0.079$ on the target, close to chance. AdaBN, which only re-estimated the BatchNorm statistics on target inputs, reached $0.867\pm0.008$. It works so well here because the shift is mostly affine in pixel intensity ($0.5x+0.4$ after a blur), so after the first linear layer each unit's pre-activation is shifted and rescaled, and re-normalizing removes most of that. The same re-normalization costs source accuracy (0.697), since the network now uses target statistics. Self-training on top of AdaBN raised the target to $0.918\pm0.006$, while self-training from the source-only model stayed at $0.203\pm0.085$: confident pseudo-labels from a model at chance are confidently wrong, and retraining on them amplifies the error. The alignment losses were run with one forward pass over source and target together, so BatchNorm saw both domains. That shared normalization alone (the joint-BN ablation, with no alignment loss) gave $0.441\pm0.009$, which is the right baseline for them. CORAL improved on it to $0.689\pm0.021$. DANN gave $0.446\pm0.184$ with the usual schedule ($\lambda$ rising to 1) and $0.570\pm0.064$ with $\lambda$ rising to 0.1, with individual seeds between 0.24 and 0.69. Choosing $\lambda$ by looking at these target accuracies would use target labels, which unsupervised adaptation does not have. This is the model-selection problem that Gulrajani and Lopez-Paz identified, and the seed spread is the instability of the minimax game. The first version of this laboratory passed source and target through the network separately. BatchNorm's running statistics then mixed two different distributions, and DANN scored 0.113, below chance. A method can look broken because of a detail of normalization.

*Few-shot learning.* The test that matches the few-shot problem uses classes never seen in training. The prototypical network was meta-trained on 3-way 5-shot episodes drawn from half the examples of digits 0 to 4 and then evaluated in 5-way episodes on the **unseen digits 5 to 9**. There, its learned output embedding reached only 0.411 (1-shot) and 0.517 (5-shot). Nearest prototypes on raw pixels reached 0.721 and 0.887, and the network's hidden layer reached 0.653 and 0.830. As a diagnostic, the same embedding was also evaluated on held-out examples of the base digits 0 to 4. There it reached 0.967 and 0.987, against 0.768 and 0.904 for raw pixels. The contrast is the lesson. With only five base classes, the output embedding specialized to distinctions among them and discarded what separates the novel classes, while the earlier, more general layer transferred better. This is negative transfer, and it is why few-shot benchmarks use hundreds of base classes. It is also why a raw-feature or pretrained-feature baseline must always be reported, and why accuracy on base classes must never be presented as few-shot accuracy.

*MAML.* On sinusoid regression with 10 support points, the MAML initialization reached query mean squared error 0.944 after one gradient step and 0.453 after ten, from 3.237 before adaptation. A network pretrained on all tasks jointly reached 2.416 and 1.685. Joint pretraining learns the average function, which is close to zero because the phases vary, and a few small steps from there are not enough. MAML learns a point from which one step fits a specific sinusoid, and it keeps improving with more steps than it was trained for.

*Continual learning.* In the task-incremental setting, sequential fine-tuning ended at average accuracy 0.881 with backward transfer $-0.103$. EWC with $\lambda=500$ gave 0.926 and $-0.046$ (0.930 and $-0.028$ with PyTorch 2.6.0), and replay of 20 stored examples per task gave 0.919 and $-0.050$. In the class-incremental setting with one 10-way head, fine-tuning collapsed to 0.191 with backward transfer $-0.968$: after the last task, the model predicted only digits 8 and 9. EWC with $\lambda=100$ gave 0.187 and $-0.961$, no better, while replay gave 0.811 and $-0.177$ (0.822 with 50 examples per task). This matches the argument above. EWC protects parameters, but the failure in the class-incremental case is the missing boundary between old and new classes, which only joint training on old and new examples provides. The first version of this laboratory used $\lambda=5000$ and diverged with NaN losses. With SGD of step size $\eta$, the penalty adds curvature $\lambda F_i$ along parameter $i$, and gradient descent on a quadratic diverges when $\eta\lambda F_i>2$ (Chapter 5). The largest Fisher entries of the earlier tasks were about 0.025 in the task-incremental run and 0.12 in the class-incremental run. With $\eta=0.05$ the bounds are $\lambda<1600$ and $\lambda<340$, consistent with the divergence observed at $\lambda=5000$ and, in the class-incremental case, at $\lambda=1000$. An earlier version used $\lambda=1000$ in the task-incremental case. That value lies close enough to the limit that it diverged under some PyTorch versions, so the laboratory now uses 500. The Fisher of the first task was very small (largest entry $4\times10^{-4}$), because a confident model has small score variance with sampled labels, so EWC barely protected task 1. The tuned $\lambda$ values were chosen by looking at the final accuracies, which is optimistic. A fair protocol tunes $\lambda$ on a separate stream of tasks.

## Interview questions with model answers

**"Linear probe or full fine-tuning?"** With little target data or a need for robustness under shift, start with a linear probe or parameter-efficient tuning. With ample in-distribution data, fine-tune fully at a low learning rate. LP-FT, which fits the head first and then fine-tunes, avoids the feature distortion caused by a random head.

**"State the domain adaptation bound and its warning."** Target error is at most source error plus a domain divergence plus the best joint error $\lambda$. Aligning features reduces the divergence, but if no hypothesis works on both domains, or alignment mismatches classes, target error stays high or increases.

**"Derive the MAML meta-gradient."** $\nabla_\theta\mathcal{L}^{q}(\theta-\alpha\nabla\mathcal{L}^s(\theta))=(I-\alpha\nabla^2\mathcal{L}^s(\theta))\nabla\mathcal{L}^q(\theta')$. First-order MAML drops the Hessian term.

**"How does EWC work, and when does it fail?"** It is a Laplace approximation of the old task's posterior with diagonal Fisher precision, giving a quadratic penalty on moving important weights. It fails in class-incremental settings and when the diagonal approximation or a single anchor misrepresents importance across many tasks. Replay is usually stronger.

**"How do you measure forgetting?"** Build the accuracy matrix over tasks after each training stage. Report average final accuracy and backward transfer, the change in each old task's accuracy since it was learned.

**"Does curriculum learning help?"** Sometimes: with limited budgets, noisy labels, or sparse-reward RL. With standard budgets for supervised learning, random order is usually as good. Compare against a tuned baseline with equal computation.

## Hard interview questions with worked answers

Transfer-learning questions are among the most practical in applied interviews: how to fine-tune without destroying what was pre-trained, and how to learn continually without forgetting.

**Q1 (depth). "Why can full fine-tuning hurt out-of-distribution performance, and what is LP-FT?"** Kumar et al. (2022) showed, theoretically for two-layer linear networks and empirically on vision benchmarks, that fine-tuning all layers starting from a randomly initialized head distorts the pre-trained features: early in training, the random head produces large, poorly directed gradients that change the features in the directions spanned by the fine-tuning data, while features for other directions, which matter out of distribution, are left unchanged and become misaligned with the new head. Fine-tuning then improves in-distribution accuracy but can do worse than linear probing out of distribution. LP-FT first trains a linear probe on frozen features, then fine-tunes everything starting from that head, so the initial gradients are small and the features change less; it obtained better accuracy both in and out of distribution in their experiments. Related practices are small learning rates for the backbone, layer-wise learning-rate decay (smaller rates for earlier layers), and weight averaging between the pre-trained and fine-tuned models (WiSE-FT).

**Q2 (math). "Show that a prototypical network is a linear classifier on the embeddings."** A prototypical network classifies a query embedding $z$ by the nearest class prototype under squared Euclidean distance, where the prototype $c_k$ is the mean embedding of class $k$'s support examples, with probabilities $`\mathrm{softmax}_k(-\Vert z-c_k\Vert^2)`$. Expanding, $-\Vert z-c_k\Vert^2=-\Vert z\Vert^2+2c_k^\top z-\Vert c_k\Vert^2$, and the first term is the same for every class, so it cancels in the softmax. The logits are therefore $w_k^\top z+b_k$ with $w_k=2c_k$ and $b_k=-\Vert c_k\Vert^2$: a linear classifier whose weights are set directly from class means rather than learned (Snell et al., 2017). This explains why prototypical networks work well with good embeddings and why fine-tuning a linear head initialized from the prototypes is a strong few-shot baseline. The laboratory checks the equivalence.

**Q3 (stats). "How do you keep a uniform sample of an unbounded stream for experience replay in continual learning?"** Reservoir sampling keeps a buffer of size $k$: the first $k$ items fill it, and the $n$-th item thereafter replaces a uniformly chosen buffer element with probability $k/n$. By induction, after $n$ items every item seen so far is in the buffer with probability exactly $k/n$: an item that entered at step $m$ survives each later step $j$ with probability $1-(k/j)(1/k)=1-1/j$, and $\frac km\prod_{j=m+1}^n\frac{j-1}{j}=\frac kn$. In continual learning, replaying samples from such a buffer alongside new data is a strong baseline against catastrophic forgetting, often competitive with regularization methods such as EWC (the short questions above), because it directly maintains the old data distribution in the training mix. Its costs are memory and, in some settings, privacy constraints that forbid storing old data, which motivate generative replay or feature replay instead. The laboratory confirms the inclusion probabilities.

**Q4 (depth). "What is negative transfer, and how do you detect and avoid it?"** Negative transfer occurs when pre-training on, or jointly training with, a source task makes performance on the target task worse than training on the target alone. It happens when the source and target require conflicting features or label mappings, when the source dominates the joint objective, or when gradients from different tasks conflict in direction. Detect it by always comparing against a target-only baseline with matched tuning, and in multi-task training by measuring per-task performance as tasks are added or removed. Remedies include selecting source data by similarity to the target, weighting tasks (uncertainty weighting, or dynamically by validation performance), projecting away conflicting gradient components between tasks (PCGrad), task-specific parameters such as adapters, and simply fine-tuning on the target after joint pre-training. In large language models, the analogous phenomenon in multilingual training is the "curse of multilinguality," where adding languages at fixed capacity eventually hurts each language.

**Q5 (depth). "How is in-context learning related to meta-learning?"** A language model trained on next-token prediction over documents that contain many implicit tasks learns to infer the task from the examples in its context and perform it, without updating weights: pre-training acts as meta-training over a distribution of tasks, and the forward pass acts as the inner-loop adaptation. Studies on Transformers trained on synthetic regression tasks found that they implement learning algorithms in context: for linear regression, their predictions match ordinary least squares or ridge regression with the appropriate regularization (Garg et al., 2022; Akyürek et al., 2023), and constructions show that a linear self-attention layer can implement one step of gradient descent on an in-context least-squares loss (von Oswald et al., 2023). Whether large models trained on natural data use such mechanisms is less clear; Bayesian views of in-context learning as implicit inference over a latent task (Xie et al., 2022) are complementary. The practical consequence is that in-context performance depends on how closely the prompt's examples resemble the training task distribution.

```python
# Checks for the interview answers of this section.
import numpy as np
rng = np.random.default_rng(0)

# Q2: prototypical-network logits equal a linear classifier with w = 2c, b = -|c|^2 (up to a shared constant).
C = rng.standard_normal((5, 16)); z = rng.standard_normal(16)
proto = -((z - C) ** 2).sum(1); linear = 2 * C @ z - (C ** 2).sum(1)
softmax = lambda v: np.exp(v - v.max()) / np.exp(v - v.max()).sum()
print("Q2 probabilities differ by:", np.abs(softmax(proto) - softmax(linear)).max())

# Q3: reservoir sampling gives each item inclusion probability k/n.
k, n, trials = 10, 100, 20000; counts = np.zeros(n)
for _ in range(trials):
    buf = list(range(k))
    for i in range(k, n):
        j = rng.integers(0, i + 1)
        if j < k: buf[j] = i
    counts[buf] += 1
print(f"Q3 inclusion probability: min {counts.min() / trials:.3f}, max {counts.max() / trials:.3f}, k/n = {k / n}")

# Q5: least squares on in-context examples (what trained Transformers were found to match on linear tasks).
d = 5; w = rng.standard_normal(d); Xc = rng.standard_normal((20, d)); yc = Xc @ w; xq = rng.standard_normal(d)
print("Q5 OLS prediction from 20 in-context examples vs truth:", round(float(xq @ np.linalg.lstsq(Xc, yc, rcond=None)[0]), 6), round(float(xq @ w), 6))
```

**Q6 (math). "Prove that fine-tuning a two-layer linear model cannot change its features outside the span of the fine-tuning inputs, and explain what that implies for out-of-distribution accuracy."** For $f(x)=v^\top Bx$ and squared loss, $\nabla_BL=\frac1n\sum_ir_iv\thinspace x_i^\top$, whose rows are combinations of the $x_i$. Every update therefore satisfies $\Delta B\thinspace z=0$ for $z\perp\mathrm{span}\lbrace x_i\rbrace$, so $Bz=B_0z$ forever. Features change on the training span and not off it, while the head adapts to the changed ones; an out-of-distribution input that mixes both is then mapped inconsistently. With good pretrained features, a linear probe keeps the out-of-distribution error low (0.027 in the laboratory), fine-tuning from a random head raises it (3.15), and fitting the head first (LP-FT) keeps feature changes small (0.030 against 0.668) and the error low (0.026).

**Q7 (depth). "A domain-adversarial model aligns source and target features perfectly, yet target accuracy fell. How can that happen?"** If the label marginals differ, perfectly aligned features force the same prediction distribution in both domains, and $\epsilon_S+\epsilon_T\ge\lvert P_S(Y=1)-P_T(Y=1)\rvert$ (Zhao et al., 2019). Alignment may also map target class A onto source class B, violating the small-$`\lambda`$ assumption of the Ben-David bound. In the laboratory, aligning the marginal under a 0.5-to-0.8 label shift raised target error from 0.155 to 0.322, while correcting for the prior shift reduced it to 0.109. Estimate the target label distribution (BBSE or EM), align class-conditionally or with class weights, and validate on a labelled target sample.

**Q8 (math). "Derive the iMAML meta-gradient and say when it is wrong."** With $\phi^\ast(\theta)$ minimising $L_s(\phi)+\frac\lambda2\lVert\phi-\theta\rVert^2$, the implicit function theorem on $\nabla L_s(\phi^\ast)+\lambda(\phi^\ast-\theta)=0$ gives $d\phi^\ast/d\theta=\lambda(H+\lambda I)^{-1}$, hence the gradient $(I+H/\lambda)^{-1}\nabla L_q(\phi^\ast)$, computed by CG with Hessian-vector products at memory independent of the inner steps (matched to $10^{-11}$ in the laboratory). It is wrong when the inner problem is not solved accurately (the stationarity condition fails), when $H+\lambda I$ is not positive definite, or when CG is stopped too early; the first-order approximation, which drops $(I+H/\lambda)^{-1}$, had relative error 0.45 there.

**Q9 (depth). "When is EWC exact, and why does it still fail in practice?"** It is exact when the old task's loss is quadratic and the full Hessian is used: then the penalty equals the old loss up to a constant, and EWC recovers the joint optimum (to $10^{-14}$ in the laboratory). In networks the loss is not quadratic far from the old optimum, the Hessian is replaced by a diagonal (empirical) Fisher that ignores correlations (diagonal EWC ended 2.90 from the joint solution in the same quadratic problem), the empirical Fisher can misrepresent curvature, several tasks need one cumulative penalty, and in class-incremental learning the failure is the missing decision boundary between classes never trained together, which no parameter anchor supplies.

```python
# Checks for Q6 and Q9.
import numpy as np
g58q = np.random.default_rng(5810)
# Q6: a gradient step of the two-layer linear model leaves B z unchanged for z orthogonal to the inputs.
X58q = g58q.normal(size=(5, 8)); B58q = g58q.normal(size=(3, 8)); v58q = g58q.normal(size=3); r58q = g58q.normal(size=5)
z58q = (np.eye(8) - np.linalg.pinv(X58q) @ X58q) @ g58q.normal(size=8)
print(f"Q6 |(gradient of B) z| for z orthogonal to the inputs: {np.linalg.norm(np.outer(v58q, r58q @ X58q) @ z58q):.1e}")
# Q9: the quadratic penalty with the full Hessian equals the old loss up to a constant.
H58q = X58q.T @ X58q + np.eye(8); wA58q = g58q.normal(size=8); LA = lambda w: 0.5 * (w - wA58q) @ H58q @ (w - wA58q) + 3.0
w1, w2 = g58q.normal(size=8), g58q.normal(size=8)
print(f"Q9 difference between the old-loss change and the EWC-penalty change: {abs((LA(w1) - LA(w2)) - 0.5 * ((w1 - wA58q) @ H58q @ (w1 - wA58q) - (w2 - wA58q) @ H58q @ (w2 - wA58q))):.1e}")
```

## Exercises

**Exercise 58.1.** Show that a prototypical network with squared Euclidean distance is a linear classifier in embedding space.

*Solution.* $-\Vert z-c_k\Vert^2=2c_k^\top z-\Vert c_k\Vert^2-\Vert z\Vert^2$. The last term is the same for all classes and cancels in the softmax, leaving logits $w_k^\top z+b_k$ with $w_k=2c_k$ and $b_k=-\Vert c_k\Vert^2$.

**Exercise 58.2.** Derive the EWC penalty from Bayes' rule.

*Solution.* $`p(\theta\mid\mathcal{D}_A,\mathcal{D}_B)\propto p(\mathcal{D}_B\mid\theta)p(\theta\mid\mathcal{D}_A)`$. Approximating $`p(\theta\mid\mathcal{D}_A)\approx\mathcal{N}(\theta_A^\ast,\mathrm{diag}(F_A)^{-1})`$ makes $`-\log p(\theta\mid\mathcal{D}_A)=\frac12\sum_iF_{A,i}(\theta_i-\theta^\ast_{A,i})^2+\text{const}`$. The scale $\lambda$ accounts for dataset size and tempering.

**Exercise 58.3.** Why does the gradient reversal layer implement a minimax objective with a single backward pass?

*Solution.* The domain classifier's parameters receive the ordinary gradient of the domain loss and minimize it. Gradients flowing into the feature extractor pass through the reversal and are negated, so the extractor follows the negative gradient direction for the domain loss, maximizing it, while still minimizing the label loss.

**Exercise 58.4.** In class-incremental learning with a single head, why is it hard to classify an old class against a new one even if no forgetting of old features occurs?

*Solution.* The old and new classes were never trained together, so the head never learned a boundary between them. The new classes' logits are calibrated against only each other and are typically larger (recency bias), so old-class inputs get assigned to new classes.

**Exercise 58.5.** Plain SGD with step size $\eta$ minimizes a task loss plus the EWC penalty $\frac\lambda2\sum_iF_i(\theta_i-\theta_i^\ast)^2$. Ignoring the task loss, for which values of $\lambda$ does the iteration converge? Use it to explain why a large $\lambda$ produces NaN losses.

*Solution.* The penalty's gradient along coordinate $i$ is $\lambda F_i(\theta_i-\theta_i^\ast)$, so one step maps $e_i=\theta_i-\theta_i^\ast$ to $(1-\eta\lambda F_i)e_i$. The iteration converges if and only if $\lvert1-\eta\lambda F_i\rvert<1$ for every $i$, that is, $\lambda<2/(\eta\max_iF_i)$. Beyond that bound, the coordinate with the largest Fisher entry oscillates with growing amplitude, the penalty grows geometrically, and floating point overflows to infinity and then NaN. The fix is a smaller $\lambda$ or $\eta$, or an optimizer such as Adam whose per-coordinate scaling bounds the step. With the laboratory's values ($\eta=0.05$, $\max F\approx0.12$), the bound is $\lambda<340$.

**Exercise 58.6.** Prove the Zhao et al. lower bound $\epsilon_S+\epsilon_T\ge\lvert P_S(Y=1)-P_T(Y=1)\rvert$ for any classifier on a representation with equal distributions in both domains.

*Solution.* Since $\hat Y=h(Z)$ and $Z$ has the same law in both domains, $P_S(\hat Y=1)=P_T(\hat Y=1)=:a$. For either domain, $\epsilon_D=P_D(\hat Y\ne Y)\ge\lvert P_D(\hat Y=1)-P_D(Y=1)\rvert$, because $\lvert P(\hat Y=1)-P(Y=1)\rvert=\lvert P(\hat Y=1,Y=0)-P(\hat Y=0,Y=1)\rvert\le P(\hat Y\ne Y)$. Hence $\epsilon_S+\epsilon_T\ge\lvert a-P_S(Y=1)\rvert+\lvert a-P_T(Y=1)\rvert\ge\lvert P_S(Y=1)-P_T(Y=1)\rvert$ by the triangle inequality.

**Exercise 58.7.** In overparameterised least squares, show that gradient descent on task B from $w_A$ converges to $w_A+X_B^+(y_B-X_Bw_A)$.

*Solution.* Every gradient $X_B^\top(X_Bw-y_B)$ lies in the row space $R$ of $X_B$, so $w-w_A\in R$ throughout. For the objective $\Vert X_Bw-y_B\Vert^2/2$, let $L$ be the largest eigenvalue of $X_B^\top X_B$. If $L>0$, a fixed step $0< \eta<2/L$ contracts every nonzero-eigenvalue direction. The limit therefore satisfies the normal equations $X_B^\top(X_Bw-y_B)=0$. Write $\Delta=w-w_A$. In the row space, the unique least-squares correction is $\Delta=X_B^+(y_B-X_Bw_A)$. The superscript $+$ denotes the pseudoinverse: it inverts the nonzero singular values and sets the remaining ones to zero. A residual may remain. For example, with $X_B=(1,1)^\top$ and $y_B=(0,2)^\top$, the shared fitted value is 1 and the residual is $(1,-1)^\top$. If $L=0$, the gradient is identically zero and the parameter stays at $w_A$.

**Exercise 58.8.** For two tasks, derive MGDA's weight $\alpha^\ast$ and show that $d^\top g_1\ge\lVert d\rVert^2$ when $0< \alpha^\ast<1$.

*Solution.* $\frac{d}{d\alpha}\lVert\alpha g_1+(1-\alpha)g_2\rVert^2=2(g_1-g_2)^\top(\alpha g_1+(1-\alpha)g_2)=0$ gives $\alpha^\ast=(g_2-g_1)^\top g_2/\lVert g_1-g_2\rVert^2$. At an interior optimum, $(g_1-g_2)^\top d=0$, so $d^\top g_1=d^\top g_2$, and $\lVert d\rVert^2=\alpha^\ast d^\top g_1+(1-\alpha^\ast)d^\top g_2=d^\top g_1$: equality.

**Exercise 58.9.** With constant step $\eta$, single-pass SGD on least squares in one dimension, $w_{t+1}=w_t-\eta x_t(x_tw_t-y_t)$ with $x_t=1$ and $y_t=w^\ast+\sigma_t\varepsilon_t$, write the final error and explain why the order of the $\sigma_t$ matters.

*Solution.* $w_{t+1}-w^\ast=(1-\eta)(w_t-w^\ast)+\eta\sigma_t\varepsilon_t$, so $w_n-w^\ast=(1-\eta)^n(w_0-w^\ast)+\eta\sum_t(1-\eta)^{n-1-t}\sigma_t\varepsilon_t$, with variance $\eta^2\sum_t(1-\eta)^{2(n-1-t)}\sigma_t^2$. The weights grow toward the end, so putting the small $\sigma_t$ last minimises the final error; with $\eta_t=1/t$ the final iterate is the running mean, whose variance $\frac1{n^2}\sum\sigma_t^2$ does not depend on the order.

**Exercise 58.10.** A classifier trained at a site with balanced classes is moved to a site where positives are rare. A domain classifier easily distinguishes the sites, and the adaptation team wants to make the two feature distributions identical. What would you compare before changing the backbone?

*Solution.* Estimate whether the class proportions changed and whether the same class looks similar at the two sites. Compare the frozen probe, a prior adjustment under label shift, and the aligned encoder on the same target validation set. Keep another target slice for final evaluation. Track per-class recall and calibration as well as overall accuracy. Domain distinguishability alone cannot tell whether alignment will remove nuisance variation or information needed to predict the class.

**Exercise 58.11.** Show that maximum mean discrepancy with the linear kernel $k(a,b)=a^\top b$ equals the squared distance between the two means, and give two distributions it cannot tell apart.

*Solution.* With independent copies, $\mathbb E[x^\top x']=\mu_S^\top\mu_S$, $\mathbb E[y^\top y']=\mu_T^\top\mu_T$ and $\mathbb E[x^\top y]=\mu_S^\top\mu_T$, so $\mathrm{MMD}^2=\mu_S^\top\mu_S+\mu_T^\top\mu_T-2\mu_S^\top\mu_T=\lVert\mu_S-\mu_T\rVert^2$. Any two distributions with the same mean give zero, for example normal distributions with mean 0 and variances 1 and 4.

**Exercise 58.12.** In black-box shift estimation, the classifier predicts class 1 for every input. Show that the target prior cannot be recovered.

*Solution.* With balanced source classes, $C_{0j}=0$ and $C_{1j}=0.5$ for both $j$, so $C$ has rank one and is not invertible. On the target, $\mu=(0,1)$ whatever the class proportions are, and every $w$ with $0.5w_0+0.5w_1=1$ solves $Cw=\mu$. A classifier whose predictions do not depend on the class carries no information about the prior. In general, the estimate is reliable only if $C$ is well conditioned.

**Exercise 58.13.** A language model has 32 layers, and LoRA with rank 8 is applied to the query and value projections, each $4096\times4096$. How many trainable parameters does this add, and why is the rank of each update at most 8?

*Solution.* Each matrix adds $8\times(4096+4096)=65{,}536$ parameters, so the total is $65{,}536\times2\times32=4{,}194{,}304$, about 4.2 million. The update $BA$ maps through the 8-dimensional intermediate space of $A$, so its column space lies in the span of the 8 columns of $B$, and its rank is at most 8.

## Fundamentals and follow-up

### Forgetting in sequential learning

**Fundamentals.** A model scores 90% on Task A. After training on Task B, Task A accuracy is 75%. What is the measured drop?

**Follow-up.** Design an experiment to tell whether replay improves retention at an acceptable cost.

### Worked solutions

**Fundamentals.** It drops by 15 percentage points when both measurements use the same Task A evaluation.

**Follow-up.** Use matched initial checkpoints, the same Task B stream, and a stated memory and compute budget. Compare sequential training with and without replay. Evaluate old tasks and Task B on frozen holdouts after comparable update budgets. Report old-task retention, Task B performance, and the added memory or compute, so a trade-off is visible.

## Further reading

Kumar et al., "Fine-tuning can distort pretrained features and underperform out-of-distribution" (ICLR 2022). Wortsman et al., "Robust fine-tuning of zero-shot models" (WiSE-FT, CVPR 2022). Kornblith, Shlens, and Le, "Do better ImageNet models transfer better?" (CVPR 2019). Ben-David et al., "A theory of learning from different domains" (Machine Learning 2010). Ganin et al., "Domain-adversarial training of neural networks" (JMLR 2016). Sun and Saenko, "Deep CORAL" (2016). Zhao et al., "On learning invariant representations for domain adaptation" (ICML 2019). Wang et al., "TENT" (ICLR 2021). Gulrajani and Lopez-Paz, "In search of lost domain generalization" (ICLR 2021). Arjovsky et al., "Invariant risk minimization" (2019). Snell, Swersky, and Zemel, "Prototypical networks" (NeurIPS 2017). Finn, Abbeel, and Levine, "MAML" (ICML 2017). Nichol, Achiam, and Schulman, "On first-order meta-learning algorithms" (2018). Tian et al., "Rethinking few-shot image classification" (ECCV 2020). Garg et al., "What can Transformers learn in-context?" (NeurIPS 2022). Kirkpatrick et al., "Overcoming catastrophic forgetting in neural networks" (PNAS 2017). van de Ven and Tolias, "Three scenarios for continual learning" (2019). Rebuffi et al., "iCaRL" (CVPR 2017). Dohare et al., "Loss of plasticity in deep continual learning" (Nature 2024). Yu et al., "Gradient surgery for multi-task learning" (PCGrad, NeurIPS 2020). Xin et al., "Do current multi-task optimization methods in deep learning even help?" (NeurIPS 2022). Bengio et al., "Curriculum learning" (ICML 2009). Wu, Dyer, and Neyshabur, "When do curricula work?" (ICLR 2021). Florensa et al., "Reverse curriculum generation for reinforcement learning" (CoRL 2017). Murphy, *Probabilistic Machine Learning: Advanced Topics* ([B04](source:B04)), chapter on distribution shift, covers domain adaptation, test-time adaptation, meta-learning, and continual learning in one probabilistic framework. Stanford CS330 (Deep Multi-Task and Meta Learning, Chelsea Finn) publishes lecture slides and assignments online covering MAML, metric methods, and lifelong learning.

For the theory part: Kumar et al. ([arXiv:2202.10054](https://arxiv.org/abs/2202.10054)); Tripuraneni, Jin and Jordan, "Provable meta-learning of linear representations" ([arXiv:2002.11684](https://arxiv.org/abs/2002.11684)); Du et al., "Few-shot learning via learning the representation, provably" ([arXiv:2002.09434](https://arxiv.org/abs/2002.09434)); Mansour, Mohri and Rostamizadeh, "Domain adaptation: learning bounds and algorithms" ([arXiv:0902.3430](https://arxiv.org/abs/0902.3430)); Zhao et al., "On learning invariant representations for domain adaptation" ([arXiv:1901.09453](https://arxiv.org/abs/1901.09453)); Arjovsky et al., IRM ([arXiv:1907.02893](https://arxiv.org/abs/1907.02893)); Rosenfeld, Ravikumar and Risteski, "The risks of invariant risk minimization" ([arXiv:2010.05761](https://arxiv.org/abs/2010.05761)); Gulrajani and Lopez-Paz ([arXiv:2007.01434](https://arxiv.org/abs/2007.01434)); Rajeswaran et al., iMAML ([arXiv:1909.04630](https://arxiv.org/abs/1909.04630)); Nichol, Achiam and Schulman, Reptile ([arXiv:1803.02999](https://arxiv.org/abs/1803.02999)); Raghu et al., ANIL ([arXiv:1909.09157](https://arxiv.org/abs/1909.09157)); Evron et al. ([arXiv:2205.09588](https://arxiv.org/abs/2205.09588)); Lin et al. ([arXiv:2302.05836](https://arxiv.org/abs/2302.05836)); Huszár, "On quadratic penalties in elastic weight consolidation" ([arXiv:1712.03847](https://arxiv.org/abs/1712.03847)); Kunstner, Balles and Hennig, "Limitations of the empirical Fisher approximation" ([arXiv:1905.12558](https://arxiv.org/abs/1905.12558)); Biderman et al., "LoRA learns less and forgets less" ([arXiv:2405.09673](https://arxiv.org/abs/2405.09673)); Ibrahim et al. ([arXiv:2403.08763](https://arxiv.org/abs/2403.08763)); Gupta et al. ([arXiv:2308.04014](https://arxiv.org/abs/2308.04014)); Shenfeld, Pari and Agrawal, "RL's razor" ([arXiv:2509.04259](https://arxiv.org/abs/2509.04259)); Dohare et al. ([arXiv:2306.13812](https://arxiv.org/abs/2306.13812)); Lyle et al., "Understanding plasticity in neural networks" ([arXiv:2303.01486](https://arxiv.org/abs/2303.01486)); Ash and Adams, "On warm-starting neural network training" ([arXiv:1910.08475](https://arxiv.org/abs/1910.08475)); Kumar et al., regenerative regularisation ([arXiv:2308.11958](https://arxiv.org/abs/2308.11958)); Sener and Koltun ([arXiv:1810.04650](https://arxiv.org/abs/1810.04650)); Xin et al. ([arXiv:2209.11379](https://arxiv.org/abs/2209.11379)); Kurin et al. ([arXiv:2201.04122](https://arxiv.org/abs/2201.04122)); Royer et al. ([arXiv:2310.08910](https://arxiv.org/abs/2310.08910)); Weinshall, Cohen and Amir ([arXiv:1802.03796](https://arxiv.org/abs/1802.03796)); Saglietti et al. ([arXiv:2106.08068](https://arxiv.org/abs/2106.08068)); Mindermann et al., RHO-LOSS ([arXiv:2206.07137](https://arxiv.org/abs/2206.07137)); Xie et al., DoReMi ([arXiv:2305.10429](https://arxiv.org/abs/2305.10429)); Jiang et al., prioritized level replay ([arXiv:2010.03934](https://arxiv.org/abs/2010.03934)). The 2023–2025 papers were read at the level of their abstracts.

For the teaching sections: Houlsby et al., "Parameter-efficient transfer learning for NLP" (ICML 2019); Hu et al., "LoRA" ([arXiv:2106.09685](https://arxiv.org/abs/2106.09685)); Shimodaira, "Improving predictive inference under covariate shift" (J. Statistical Planning and Inference 2000); Lipton, Wang and Smola, "Detecting and correcting for label shift with black box predictors" (ICML 2018); Saerens, Latinne and Decaestecker, "Adjusting the outputs of a classifier to new a priori probabilities" (Neural Computation 2002); Gretton et al., "A kernel two-sample test" (JMLR 2012); Long et al., "Learning transferable features with deep adaptation networks" (ICML 2015); Sun, Feng and Saenko, "Return of frustratingly easy domain adaptation" (AAAI 2016); Li et al., "Adaptive batch normalization for practical domain adaptation" (Pattern Recognition 2018); Sagawa et al., "Distributionally robust neural networks" (ICLR 2020); Banerjee et al., "Clustering with Bregman divergences" (JMLR 2005); Vinyals et al., "Matching networks" (NeurIPS 2016); Sung et al., "Relation networks" (CVPR 2018); Chen et al., "A closer look at few-shot classification" (ICLR 2019); Antoniou, Edwards and Storkey, "How to train your MAML" (ICLR 2019); Vitter, "Random sampling with a reservoir" (ACM TOMS 1985); Lopez-Paz and Ranzato, "Gradient episodic memory" (NeurIPS 2017); Chaudhry et al., "Efficient lifelong learning with A-GEM" (ICLR 2019); Li and Hoiem, "Learning without forgetting" (ECCV 2016, TPAMI 2017); Caruana, "Multitask learning" (Machine Learning 1997); Kendall, Gal and Cipolla, "Multi-task learning using uncertainty to weigh losses" (CVPR 2018); Chen et al., "GradNorm" (ICML 2018); Désidéri, "Multiple-gradient descent algorithm for multiobjective optimization" (Comptes Rendus Mathématique 2012); Ma et al., "Modeling task relationships in multi-task learning with multi-gate mixture-of-experts" (KDD 2018); Tang et al., "Progressive layered extraction" (RecSys 2020); Ma et al., "Entire space multi-task model" (SIGIR 2018); Standley et al., "Which tasks should be learned together in multi-task learning?" (ICML 2020); Kumar, Packer and Koller, "Self-paced learning for latent variable models" (NeurIPS 2010); Sohn et al., "FixMatch" (NeurIPS 2020); Tarvainen and Valpola, "Mean teachers are better role models" (NeurIPS 2017); Elkan and Noto, "Learning classifiers from only positive and unlabeled data" (KDD 2008).
