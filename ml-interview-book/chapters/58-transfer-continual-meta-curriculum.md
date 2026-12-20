# Transfer, domain adaptation, meta-learning, continual learning, and curricula

An image classifier trained on indoor photographs may be useful for pictures taken outdoors, but it might also rely on lighting that never occurs in the new setting. Sometimes we can label a few new examples. Sometimes we have only unlabeled samples, or we must learn a new task while retaining an old one. This chapter works through what each setting lets us estimate and how to tell whether transfer actually helps.

## Transfer learning by fine-tuning

Start by deciding what can change. A linear probe freezes the backbone and learns a new prediction head on top of its features. Full fine-tuning updates both the head and the backbone. An adapter or a low-rank weight update gives the backbone some freedom to change while training fewer parameters. With a small target set, a frozen model is a useful baseline. It tests whether the features already distinguish the target labels, and its cost leaves room to compare several heads or regularization strengths.

Freezing parameters and fixing the feature function are separate operations. In a model with batch normalization, training mode can still update the running statistics even when no gradients are stored for its weights. Dropout can also change the extracted features between passes. When comparing a frozen probe with a fine-tuned model, say whether those layers ran in training or evaluation mode. If target batch statistics are deliberately used for adaptation, include that as its own configuration.

**Linear probing then fine-tuning.** Kumar et al. (2022) showed that full fine-tuning with a randomly initialized head can distort pretrained features. In early training, the random head sends large, essentially random gradients into the backbone, which changes features on the training distribution while features for out-of-distribution inputs, which receive no corrective signal, drift. The result can be worse out-of-distribution accuracy than linear probing, even with better in-distribution accuracy. Training the head first by linear probing and then fine-tuning everything (LP-FT) avoids the distortion and improves both. More generally, robustness to shift after fine-tuning benefits from weight averaging between the pretrained and fine-tuned models (WiSE-FT) and from model soups (averaging fine-tuned models with different hyperparameters).

**When does transfer help?** Transfer helps when source and target share useful structure, the target has limited data, and the pretrained representation covers the target's relevant variation. **Negative transfer** occurs when the source is dissimilar enough that its inductive bias hurts, or when alignment methods force away target-specific information. Training from scratch with adequate data is the baseline that establishes whether transfer helped. Scaling studies of transfer (Kornblith et al., 2019) found that better ImageNet models usually transfer better, except on tasks with very different statistics (fine-grained or medical images).

## Domain adaptation

### Identify which distribution changed

Write the source distribution as $p_S(x,y)$ and the target distribution as $p_T(x,y)$. Under **covariate shift**, the input distribution changes while $p(y\mid x)$ stays the same. A camera may produce different lighting conditions, for example, while the relationship between the image and the label stays the same. Reweighting source examples can estimate target risk under that assumption if source inputs cover the target region. With no source examples in a target region, the missing conditional error needs new labels or further assumptions.

Under **label shift**, the class proportions change while $p(x\mid y)$ stays fixed. Use Bayes' rule to rewrite the target posterior. Substitute $p(x\mid y)=p_S(y\mid x)p_S(x)/p_S(y)$ in its numerator. The factor $p_S(x)$ appears for every class and cancels in normalization:
$$
p_T(y\mid x)
=\frac{p_S(y\mid x)\,p_T(y)/p_S(y)}
 {\sum_c p_S(c\mid x)\,p_T(c)/p_S(c)}.
$$
This formula needs positive source prior for each class with positive target prior, an accurate source posterior and a target-prior estimate. [Lipton, Wang and Smola, 2018](https://proceedings.mlr.press/v80/lipton18a.html).

**Worked example.** The source has balanced classes, and a particular image gets source positive probability 0.8. The target positive prior is 0.1. The adjusted masses are $0.8(0.1/0.5)=0.16$ and $0.2(0.9/0.5)=0.36$. The normalized positive probability is $0.16/0.52=4/13\approx0.308$. Under equal decision costs this changes the predicted class. If within-class appearance also changes, using the target prior alone need not repair the probabilities.

When the relationship $p(y\mid x)$ changes in ways the assumed shift model cannot explain, a new label rule or conditional model may be needed. Unlabeled target inputs can show that input frequencies changed. They cannot establish that the label rule stayed the same.

### The setting and a bound

Suppose the source domain $S$ supplies labeled pairs $(X,Y)$ and the target domain $T$ supplies inputs without labels. In a binary classification problem, let $\mathcal H$ be the set of prediction rules we are willing to use. Write $\epsilon_D(h)=P_D(h(X)\ne Y)$ for the error of rule $h$ in domain $D$, and $\epsilon_D(h,g)=P_D(h(X)\ne g(X))$ for the disagreement of two rules on that domain's inputs. Disagreement can be observed without the labels.

Define the domain divergence using these disagreement events:

$$
d_{\mathcal H\Delta\mathcal H}(S,T)
=2\sup_{h,g\in\mathcal H}
 \left|\epsilon_S(h,g)-\epsilon_T(h,g)\right|.
$$

Let $h^*$ minimize $\epsilon_S(g)+\epsilon_T(g)$ over $g\in\mathcal H$, assuming a minimizer exists. Set $\lambda=\epsilon_S(h^*)+\epsilon_T(h^*)$. To bound the target error of $h$, first compare it with $h^*$. When $h$ is wrong, either $h^*$ is wrong too or the two rules disagree. It follows that $\epsilon_T(h)\le\epsilon_T(h^*)+\epsilon_T(h,h^*)$. Moving the disagreement term from target to source adds at most half the displayed divergence. In the source domain, whenever $h$ and $h^*$ disagree, at least one of them disagrees with the label. Thus $\epsilon_S(h,h^*)\le\epsilon_S(h)+\epsilon_S(h^*)$. Combining these steps gives

$$
\epsilon_T(h)\le\epsilon_S(h)+\tfrac12 d_{\mathcal H\Delta\mathcal H}(S,T)+\lambda.
$$

This is the population form of the domain-adaptation bound. Labels on the target are still needed to measure $\lambda$ directly. A small divergence tells us that the same disagreements have similar probabilities in both input populations. For example, suppose both domains have exactly the same input distribution, but every source example has label 0 and every target example has label 1. The divergence is zero, while a rule that predicts 0 everywhere has source error zero and target error one. The combined error of any rule is one, so $\lambda=1$. Aligning the input distributions cannot by itself resolve that change in the labels. [Ben-David et al., A theory of learning from different domains](https://link.springer.com/article/10.1007/s10994-009-5152-4)

### Alignment methods

**Domain-adversarial training** (DANN; Ganin et al., 2016) adds a domain classifier on top of the feature extractor and trains the extractor to fool it. A **gradient reversal layer** is the identity in the forward pass and multiplies the gradient by $-\lambda$ in the backward pass, so that one backward pass minimizes the label loss and maximizes the domain loss for the features, while the domain classifier minimizes its own loss. This is a minimax problem, and training can be unstable. **Discrepancy-based methods** minimize a statistical distance between feature distributions. Maximum mean discrepancy is the distance between kernel mean embeddings, $\mathrm{MMD}^2=\Vert\mathbb{E}_S\phi(x)-\mathbb{E}_T\phi(x)\Vert^2_{\mathcal{H}}$, estimated from kernel evaluations (Chapter 8). **CORAL** aligns second-order statistics by whitening source features and re-colouring them with the target covariance, $X_S\to X_SC_S^{-1/2}C_T^{1/2}$. Its deep version adds the Frobenius distance between covariances to the loss. **Normalization statistics.** Replacing BatchNorm's source statistics with statistics computed on target data (AdaBN) is a strong, cheap baseline for appearance shifts.

**Self-training.** Train on the source, predict target labels, keep confident predictions as pseudo-labels, and retrain, possibly iterating, with a teacher–student pair and consistency between weak and strong augmentations (FixMatch-style; Chapter 25). It exploits the cluster assumption, that decision boundaries should pass through low-density regions of the target. It amplifies its own errors if the initial pseudo-labels are systematically wrong, which calibration-aware thresholds and class-balanced selection mitigate.

**Test-time adaptation** adapts a deployed model on unlabelled test batches without source data. TENT (Wang et al., 2021) minimizes the entropy of predictions by updating only normalization parameters, and simpler methods just update the normalization statistics. Risks include collapse to confident wrong predictions under continual shift, dependence on batch composition (a batch of one class biases the statistics), and the absence of any label signal to detect failure.

### Test-time adaptation and the order of the stream

Test-time adaptation updates part of a trained model using unlabeled inputs received during evaluation or deployment. An example is updating normalization statistics from the target batch. The prediction for a particular input can then depend on the other inputs in its batch. An episodic protocol resets the model's adaptation state at each episode boundary. A continual protocol carries the state forward, so an unusual batch can influence later predictions. Compare those modes using the same ordered data, specify when an input is predicted relative to its update, and keep final labels for scoring. If production predicts one item at a time, tuning batch statistics on a shuffled held-out set measures a different deployment procedure.

### Domain generalization

Domain generalization trains on several source domains and must perform on an unseen target domain without any target data. Methods include invariant risk minimization (IRM, which seeks features whose optimal classifier is the same in all training domains), group DRO (minimizing worst-domain loss), data augmentation across styles, and meta-learning across domains. Gulrajani and Lopez-Paz (2021) showed that, with careful model selection that does not peek at the test domain, plain empirical risk minimization on pooled sources matched or beat most specialized methods on DomainBed. Their message was that model selection without target-domain information is part of the problem, and that improvements must be measured against a well-tuned ERM baseline.

### Practice with a gradient reversal layer

The task loss sends the encoder the gradient $(2,1)$, and the domain loss would send it $(4,-2)$ through an ordinary identity layer. Set the reversal factor to $\lambda=0.5$. The encoder receives $(2,1)-0.5(4,-2)=(0,2)$, so a gradient descent step of size $0.1$ changes its two weights by $(0,-0.2)$. A task head gradient of 3 still gives an update of $-0.3$. A domain head gradient of $-4$ still gives an update of $+0.4$. Only the derivative on the path from the domain head back to the encoder changes sign. Test this by checking forward outputs for equality and checking all three gradients separately. [Ganin et al., Domain-Adversarial Training of Neural Networks](https://www.jmlr.org/papers/v17/15-239.html).

## Few-shot learning and meta-learning

**The episodic setup.** Few-shot classification asks for a classifier of $N$ new classes from $K$ labelled examples each ($N$-way $K$-shot), given a large set of base classes for training. Meta-learning trains on **episodes** sampled from the base classes, each with a support set (the $K$ examples per class) and a query set, so that training mimics the test condition. Evaluation uses classes disjoint from training classes.

**Metric-based methods.** **Prototypical networks** (Snell et al., 2017) embed the examples with a network $f_\phi$, compute each class's prototype as the mean of its support embeddings, $c_k=\frac1K\sum_{i\in S_k}f_\phi(x_i)$, and classify queries by a softmax over negative squared distances, $p(y=k\mid x)\propto\exp(-\Vert f_\phi(x)-c_k\Vert^2)$. With squared Euclidean distance, this is a linear classifier in embedding space, since $-\Vert f-c_k\Vert^2=2c_k^\top f-\Vert c_k\Vert^2-\Vert f\Vert^2$, and the last term is shared by all classes. The mean is the right prototype for a Bregman divergence. Matching networks use attention over the support set, and relation networks learn the comparison. A strong later finding was that a good embedding pretrained with standard classification on all base classes, followed by a linear or nearest-centroid classifier, matches or beats sophisticated meta-learners (Tian et al., 2020). The representation does most of the work.

**MAML.** Model-agnostic meta-learning (Finn, Abbeel, and Levine, 2017) learns an initialization $\theta$ from which a few gradient steps on a task's support set produce good query performance. For a task $\mathcal{T}$ with one inner step,

$$
\theta'_{\mathcal{T}}=\theta-\alpha\nabla_\theta\mathcal{L}^{\text{supp}}_{\mathcal{T}}(\theta),\qquad\min_\theta\sum_{\mathcal{T}}\mathcal{L}^{\text{query}}_{\mathcal{T}}(\theta'_{\mathcal{T}}).
$$

By the chain rule, the meta-gradient is

$$
\nabla_\theta\mathcal{L}^{\text{query}}(\theta')=\big(I-\alpha\nabla^2_\theta\mathcal{L}^{\text{supp}}(\theta)\big)\nabla_{\theta'}\mathcal{L}^{\text{query}}(\theta'),
$$

which involves a Hessian–vector product, computed by differentiating through the inner update (Chapter 47). **First-order MAML** drops the Hessian term and uses $\nabla_{\theta'}\mathcal{L}^{\text{query}}(\theta')$ directly, which often performs similarly. **Reptile** (Nichol et al., 2018) moves $\theta$ toward the adapted parameters, $\theta\leftarrow\theta+\beta(\theta'_{\mathcal{T}}-\theta)$, after several inner steps, with no query set and no second derivatives. A Taylor expansion shows that this maximizes the inner product between gradients of different minibatches of the same task, which encourages within-task generalization. MAML is sensitive to inner learning rates, unstable with many inner steps (unrolled differentiation), and memory-hungry. Implicit MAML uses the implicit function theorem at the inner optimum to avoid unrolling.

**In-context learning as meta-learning.** Large language models adapt to a task from examples in the prompt without parameter updates (Chapter 33). Pretraining on diverse sequences acts as meta-training over implicit tasks, and the forward pass performs the adaptation. For simple function classes (linear regression), Transformers trained on in-context tasks implement algorithms close to least squares or gradient descent within their forward pass (Garg et al., 2022; von Oswald et al., 2023). In-context "few-shot" accuracy depends on the format, order, and choice of examples, and it gives no statistical guarantee comparable to fitting a model on $K$ examples.

### Practice with two examples per class

A frozen encoder maps the support examples in class A to $(0,0)$ and $(2,0)$, and those in class B to $(2,2)$ and $(4,2)$. The class prototypes are $(1,0)$ and $(3,2)$. A held-out query at $(1,1)$ has squared distances $1$ and $5$, so the model selects A. A query at $(2,1)$ has squared distance $2$ to each prototype, so a softmax over negative squared distances assigns probability $1/2$ to each class. If the classifier must emit one label, define the tie rule before evaluating it. The query vectors played no part in forming the prototypes. [Snell, Swersky and Zemel, Prototypical Networks for Few-shot Learning](https://arxiv.org/abs/1703.05175).

## Continual learning

### Catastrophic forgetting

Training sequentially on tasks $1,\dots,T$ with SGD overwrites the parameters that earlier tasks relied on, and performance on them collapses: catastrophic forgetting (McCloskey and Cohen, 1989). Three scenarios differ in difficulty (van de Ven and Tolias, 2019). In **task-incremental** learning, the task identity is given at test time, for example as separate heads. In **domain-incremental** learning, the same label space appears under a changing input distribution. In **class-incremental** learning, new classes accumulate in one head and the task identity is unknown, which is by far the hardest, because the model must also learn to discriminate between classes it never saw together. Metrics are computed from the matrix $a_{t,j}$ of accuracy on task $j$ after training on task $t$: the **average accuracy** $\frac1T\sum_ja_{T,j}$, **backward transfer** $\frac1{T-1}\sum_{j<T}(a_{T,j}-a_{j,j})$ (negative values mean forgetting), and forward transfer (gain on a task from having learned earlier ones, before training on it).

### Methods

**Regularization: elastic weight consolidation.** Kirkpatrick et al. (2017) treat learning task B after task A as Bayesian updating. The posterior after task A becomes the prior for task B: $\log p(\theta\mid\mathcal{D}_A,\mathcal{D}_B)=\log p(\mathcal{D}_B\mid\theta)+\log p(\theta\mid\mathcal{D}_A)+\text{const}$. Approximate $p(\theta\mid\mathcal{D}_A)$ by a Laplace approximation (Chapter 55) centred at $\theta_A^\ast$ with precision given by the diagonal of the Fisher information $F_A$, which equals the expected Hessian of the negative log-likelihood at the optimum. The loss for task B becomes

$$
\mathcal{L}(\theta)=\mathcal{L}_B(\theta)+\frac\lambda2\sum_iF_{A,i}\big(\theta_i-\theta^\ast_{A,i}\big)^2,
$$

a quadratic penalty that anchors each parameter in proportion to its importance for task A. The diagonal Fisher is estimated as the mean of squared per-example gradients of the log-likelihood (using labels sampled from the model, or, as an approximation, the true labels). Synaptic intelligence and memory-aware synapses estimate importance differently. These methods help in task-incremental settings, but they struggle in class-incremental settings, where the problem is the decision boundary between old and new classes, not only drift of old parameters.

**Replay.** Keep a small memory of past examples (reservoir sampling gives a uniform sample of the stream) and mix them into new training batches. Experience replay is simple and is the strongest baseline in most benchmarks, especially class-incremental ones. Generative replay samples pseudo-examples of old tasks from a generative model when storing data is not allowed. Dark experience replay also stores the old logits for distillation. GEM and A-GEM project gradients so that they do not increase the loss on the memory.

**Distillation.** Learning without forgetting (Li and Hoiem, 2017) uses the old model's outputs on new data as soft targets (Chapter 45) to preserve old behaviour without stored examples. iCaRL combines exemplars, distillation, and a nearest-mean classifier for class-incremental learning.

**Architectural methods.** Progressive networks add new columns per task with lateral connections, and PackNet prunes and freezes parameters per task. Forgetting is avoided at the cost of growth and of needing task identity at test time. For large pretrained models, continual fine-tuning with low learning rates, parameter-efficient adapters per task, and replay of pretraining data mitigate forgetting of general capabilities (Chapter 35). Continual pretraining of LLMs on new domains uses learning-rate re-warming and replay of the original data mix.

**The stability–plasticity trade-off.** Strong anchoring preserves old tasks but prevents learning new ones. Plasticity itself can be lost over long non-stationary training, as networks accumulate dead units and lose the ability to fit new targets (Dohare et al., 2024). Periodically reinitializing low-utility units (continual backpropagation) or regularizing toward the initialization restores it.

## Multitask learning

Training one network on several tasks with shared layers and task-specific heads regularizes the representation and can improve each task, or hurt some through interference. The total loss $\sum_kw_k\mathcal{L}_k$ needs weights. Uncertainty weighting learns $w_k\propto1/\sigma_k^2$ with a $\log\sigma_k$ penalty (Kendall et al., 2018), and GradNorm balances gradient magnitudes. **Gradient conflict** occurs when task gradients point in opposing directions. PCGrad projects each task's gradient onto the normal plane of any gradient it conflicts with, $g_i\leftarrow g_i-\frac{g_i^\top g_j}{\Vert g_j\Vert^2}g_j$ if $g_i^\top g_j<0$. Multi-objective methods (MGDA) find a common descent direction. Careful studies found that well-tuned scalarization with equal or simply tuned weights is often as good as these methods (Xin et al., 2022), so baseline tuning matters. Multitask architectures in recommendation (MMoE; Chapter 54) and in autonomous driving (shared backbones with detection, segmentation, and planning heads) are routine.

## Curriculum learning

Curriculum learning presents training examples in a meaningful order, typically from easy to hard (Bengio et al., 2009), inspired by human education. One explanation is that easy examples give clean gradient signal early, when the model cannot yet use hard examples, which steers optimization toward better regions. In a continuation-method view, a sequence of smoothed objectives is optimized from easy to hard. A curriculum requires a difficulty measure (loss under a reference model, label confidence, sequence length, or noise level) and a pacing function that controls when harder data enter. **Self-paced learning** lets the model choose examples whose current loss is below a threshold that rises over time. **Anti-curriculum** (hard first) and **hard-example mining** emphasize informative examples instead. Empirical results are mixed. Large studies found that curricula help mainly with limited training budgets or noisy labels, while with standard budgets random order is as good (Wu, Dyer, and Neyshabur, 2021).

In **reinforcement learning**, curricula matter more, because sparse rewards make hard tasks unlearnable from scratch. Methods include goal generation at the frontier of the agent's competence (automatic goal generation), **reverse curriculum** (start from states near the goal and move the start state backward), domain randomization with increasing ranges, and prioritized level replay. In **LLM training**, data schedules are curricula in practice: sequence-length warm-up, mixtures shifted toward high-quality and domain data late in training (annealing; Chapter 46), and staged pretraining. Failure modes include curricula that never reach the hard data, difficulty measures that correlate with spurious features, and gains that disappear when the baseline is tuned with the same budget.

## Semi-supervised learning as an assumption about unlabeled data

Self-supervised pretraining constructs targets from the inputs. Semi-supervised learning combines a small labeled sample with additional unlabeled observations for the same predictive task. Domain adaptation adds a difference between source and target distributions. These settings overlap, but their assumptions are not interchangeable. An unlabeled point carries information about $p(x)$; it does not reveal $p(y\mid x)$ without structure linking labels to the input distribution.

### Why unlabeled data can help, and why it can hurt

A cluster assumption says that high-density connected regions tend to share a label, making low-density boundaries plausible. A manifold assumption says that nearby points along a meaningful data manifold should have similar outputs. Augmentation-based consistency assumes that a transformation preserves the relevant label. None is a consequence of having many observations. If the true boundary crosses a dense cluster, entropy minimization can confidently move the boundary to the wrong place. If color determines a class, color-changing augmentation can destroy the target. If the unlabeled pool contains classes absent from the labeled task, forcing every point into an existing class can create systematic false supervision.

**A useful thought experiment.** Consider two clusters with no labels in the second. The unlabeled density reveals the second cluster perfectly, but cannot decide whether it should receive the same class as the first, a different existing class, or a new class. Any confident answer uses an assumption or prior. In an interview, stating this nonidentifiability is stronger than promising that more unlabeled data always improve performance.

### Derive the pseudo-label and consistency objective

Let $\mathcal D_l$ contain labeled examples and $\mathcal D_u$ unlabeled examples. For a weak augmentation $a_w$ and strong augmentation $a_s$, form teacher probabilities $q(u)$, confidence $c(u)=\max_kq_k(u)$, and pseudo-label $\hat y(u)=\arg\max_kq_k(u)$. A FixMatch-style objective is

$$
\begin{aligned}
L(\theta)&=L_l(\theta)+\lambda_uL_u(\theta),\\
L_u(\theta)&=\frac1{|\mathcal B_u|}\sum_{u\in\mathcal B_u}
\mathbb{1}[c(u)\ge\tau]\thinspace 
\mathrm{CE}(\hat y(u),p_\theta(\cdot\mid a_s(u))).
\end{aligned}
$$

The teacher can be the current model evaluated on the weak view with gradients stopped, or an EMA teacher with explicitly defined update timing. Do not backpropagate through the argmax or treat the teacher target as a second freely moving copy of the student prediction. The label-preserving transformation connects the two views; high confidence filters unreliable targets. The denominator above is the full unlabeled batch size. Dividing instead by the number accepted makes the effective unlabeled weight larger when few examples pass the threshold; that is a different algorithm, not an inconsequential implementation detail. Handle the zero-accepted case explicitly. See [Sohn et al., FixMatch](https://arxiv.org/abs/2001.07685).

With soft targets, replace the hard label by $q$ and minimize $-\sum_kq_k\log p_{\theta,k}$, or use a KL consistency term. Sharpening a teacher distribution, temperature scaling it, and truncating by confidence all change the target. Confidence is not correctness: an overconfident teacher can reinforce its own errors. A high threshold also excludes difficult classes disproportionately, so measure per-class acceptance and pseudo-label precision where a labeled diagnostic sample is available. Increasing the unlabeled loss weight can magnify confirmation bias rather than fix it.

### Evaluate the learning procedure, not the easiest subset

Keep a labeled validation set representative of the deployment population. Do not report only accuracy among confident pseudo-labels; the algorithm selected that subset. Compare a supervised-only baseline with matched architecture, augmentation, optimizer, tuning budget, and training compute. Then ablate the unlabeled examples, confidence filtering, strong augmentation, and teacher averaging separately. If the unlabeled data include validation images, disclose a transductive protocol rather than calling it ordinary inductive evaluation. Entity duplicates and near-duplicates across labeled and unlabeled splits can make apparent label efficiency misleading.

For **positive–unlabeled learning**, the observed label means "recorded positive", not "negative when absent". Under a selected-completely-at-random positive-label mechanism, $P(S=1\mid X)=cP(Y=1\mid X)$ with constant labeling probability $c$ for true positives. Recovering the desired posterior needs $c$ or additional identifiability assumptions. If the labeling chance depends on the features even among positives, that simple correction fails. Treating every unlabeled example as a negative learns the recording process, not automatically the underlying class. State the observation model before choosing a loss.

### Meta-learning: differentiate through the adaptation

For a task with support loss $L_s$ and query loss $L_q$, one-step MAML adapts $\theta'=\theta-\alpha\nabla L_s(\theta)$ and optimizes $L_q(\theta')$ over tasks. The outer gradient is

$$
\nabla_\theta L_q(\theta')
=\left(I-\alpha\nabla^2L_s(\theta)\right)^\top
\nabla_{\theta'}L_q(\theta').
$$

This is the chain rule through the optimizer. First-order MAML drops the Hessian factor; it is an approximation to the meta-gradient, not identical to jointly training on support and query data. Multiple inner steps produce a product of Jacobians and require retaining or recomputing the adaptation graph. Detaching adapted parameters too early silently removes the desired path. The outer objective must use query examples disjoint from the support examples; otherwise it rewards memorizing the adaptation sample.

In one dimension, take $L_s=(\theta-a)^2/2$ and $L_q=(\theta'-b)^2/2$. Then $\theta'=(1-\alpha)\theta+\alpha a$, and the exact outer gradient is $(1-\alpha)(\theta'-b)$. The first-order approximation is $\theta'-b$. At $\alpha=1$, the adapted parameter equals $a$ regardless of initialization, so the true outer gradient is zero; the first-order approximation can remain nonzero. This supplies an immediate counterexample to the claim that ignoring the Hessian is always harmless.

### Laboratory: acceptance weights and the meta-gradient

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
    theta, a, b, alpha = 0.3, 2., -1., 0.4
    def outer(t):
        adapted = t - alpha*(t-a)
        return 0.5*(adapted-b)**2
    adapted = theta-alpha*(theta-a)
    exact = (1-alpha)*(adapted-b)
    eps = 1e-6
    assert np.isclose((outer(theta+eps)-outer(theta-eps))/(2*eps), exact)
    assert not np.isclose(exact, adapted-b)
    assert (1-1.)*(a-b) == 0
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

## Theory in depth: transfer, adaptation and forgetting

The sections above name the methods and the bound of Ben-David et al. This part derives the results an expert is expected to reproduce: why fine-tuning distorts features, when a shared representation makes a new task cheap, why aligning marginal feature distributions can force error, what invariant risk minimisation computes on a linear problem, how the implicit meta-gradient is obtained, why linear models forget and when EWC is exact, what loss of plasticity looks like, what multi-objective descent and linear scalarisation can reach, and what order of examples helps stochastic gradient descent. Each section ends with a CPU laboratory using its own random generator; together they run in about 30 seconds.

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

Suppose $T$ source tasks are linear regressions $y=\theta_t^\top B^\top x+\varepsilon$ that share an unknown $k$-dimensional representation $B\in\mathbb R^{d\times k}$ with $k\ll d$. If $B$ were known, a new task would need about $k$ samples instead of $d$. Tripuraneni, Jin and Jordan (2021) and Du et al. (2021) show that $B$ can be estimated from the sources with error that decreases with the total number of source samples $Tn$ (not only $n$), provided the task vectors $\theta_t$ are diverse enough to span all $k$ directions, and that the target excess risk is then of order $k/n_{\text{target}}$ plus the subspace error times the signal. The conditions matter: without task diversity, some directions of $B$ are never identified, and without a truly shared structure, the estimated subspace imposes bias, which is negative transfer in its simplest form. A simple estimator stacks per-task least-squares solutions and keeps their top-$k$ left singular vectors.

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

$$
\epsilon_T(h)\le\epsilon_T(h^\ast)+\epsilon_T(h,h^\ast)\le\epsilon_T(h^\ast)+\epsilon_S(h,h^\ast)+\big\lvert\epsilon_T(h,h^\ast)-\epsilon_S(h,h^\ast)\big\rvert\le\epsilon_T(h^\ast)+\epsilon_S(h)+\epsilon_S(h^\ast)+\tfrac12d_{\mathcal H\Delta\mathcal H}(S,T),
$$

using the triangle inequality twice and the definition of the $\mathcal H\Delta\mathcal H$ divergence as twice the largest difference in disagreement probability between the domains. Collecting terms gives $\epsilon_T(h)\le\epsilon_S(h)+\frac12d_{\mathcal H\Delta\mathcal H}+\lambda$ with $\lambda=\epsilon_S(h^\ast)+\epsilon_T(h^\ast)$. Mansour, Mohri and Rostamizadeh (2009) give a discrepancy-distance version for general losses.

**A lower bound under label shift.** Zhao et al. (2019) show that alignment can be harmful. If a representation $Z=g(X)$ has the same distribution in both domains, then any prediction $\hat Y=h(Z)$ does too, so $P_S(\hat Y=1)=P_T(\hat Y=1)$. Since $\epsilon_D(h\circ g)\ge\lvert P_D(\hat Y=1)-P_D(Y=1)\rvert$,

$$
\epsilon_S+\epsilon_T\ge\big\lvert P_S(Y=1)-P_T(Y=1)\big\rvert ,
$$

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

$$
\nabla_\theta L_q(\phi^\ast(\theta))=\Big(I+\frac H\lambda\Big)^{-1}\nabla L_q(\phi^\ast).
$$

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

**Forgetting as projection.** In overparameterised linear regression, a task's solutions form an affine subspace, and gradient descent started at $w_A$ (a solution of task A) on task B converges to the point of B's solution set closest to $w_A$: $w_B=w_A+X_B^+(y_B-X_Bw_A)$, the orthogonal projection of $w_A$ onto that set, because gradients lie in the row space of $X_B$ and the component of $w-w_A$ orthogonal to it never changes. The forgetting of task A is $\lVert X_A(w_B-w_A)\rVert^2/n$, which is determined by how the row spaces of the two tasks are oriented relative to each other and to the true weights. Evron et al. (2022) derive exact expressions and bounds for sequences of tasks and connect continual learning in this setting to alternating projections and the Kaczmarz method; for $T$ tasks repeated cyclically $k$ times they bound forgetting by $T^2\min\lbrace1/\sqrt k,d/k\rbrace$ (abstract). Lin et al. (2023) analyse how task similarity and overparameterisation trade forgetting against generalisation.

**When EWC is exact.** If task A's loss is exactly quadratic, $L_A(w)=L_A(w_A)+\frac12(w-w_A)^\top H_A(w-w_A)$ with $H_A$ its Hessian, then minimising $L_B(w)+\frac12(w-w_A)^\top H_A(w-w_A)$ is minimising $L_A+L_B$ up to a constant: EWC with the full Hessian recovers the joint solution exactly. The approximations in practical EWC are therefore (i) the loss is not quadratic away from $w_A$, (ii) the Hessian is replaced by a diagonal Fisher, which ignores correlations between parameters, and (iii) the empirical Fisher (squared gradients at the observed labels) is used instead of the true Fisher, which Kunstner, Balles and Hennig (2019) show can differ badly from both the Fisher and the Hessian. For several tasks, Huszár (2018) points out that the Bayesian derivation gives a single cumulative penalty anchored at the latest solution, not one penalty per task anchored at each task's solution.

**Forgetting in large models.** In language models, LoRA fine-tuning learns less of the new domain than full fine-tuning but preserves more of the base model's capabilities (Biderman et al., 2024); continual pre-training on new data matches retraining from scratch on all data when the learning rate is re-warmed and re-decayed and a small fraction of old data is replayed (Ibrahim et al., 2024; Gupta et al., 2023); and Shenfeld, Pari and Agrawal (2025) report that on-policy RL fine-tuning forgets less than supervised fine-tuning at similar new-task performance, and that the amount of forgetting tracks the KL divergence between the fine-tuned and base policies on the new task, toward which on-policy RL is implicitly biased (abstracts).

In the laboratory, with $d=60$ and 20 examples per task, gradient descent on task B ended within $2\times10^{-14}$ of the projection formula in every case, and task A's loss rose from $10^{-28}$ to 11.835, 13.008 and 4.056 for three constructions of task B whose median principal angles to task A were 57, 48 and 20 degrees: forgetting falls when the tasks' row spaces are close, but one angle summary does not determine it. For ridge-regularised tasks, EWC with the full Hessian ended $4.7\times10^{-14}$ from the joint solution (task-A loss 0.035); diagonal EWC ended 2.90 away (task-A loss 6.035); fine-tuning on B alone ended 4.10 away (33.668).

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
        avg, bwt = cl_run(method, cls_inc, lam=100.0 if cls_inc else 1000.0)    # lam = 1000 diverges in the class-incremental case
        print(f"{'class' if cls_inc else 'task'}-incremental {method:8s}: average accuracy after all tasks {avg:.3f}, backward transfer {bwt:+.3f}")
```

**Measured results.** These are from one run on a CPU (about 40 s in total). The digits laboratory is small, so the numbers illustrate mechanisms rather than rank methods.

*Domain adaptation.* Each entry is the mean over three seeds of target accuracy on the 897 shifted digits. A source-only network reached 0.978 on held-out source digits but only $0.207\pm0.079$ on the target, close to chance. AdaBN, which only re-estimated the BatchNorm statistics on target inputs, reached $0.867\pm0.008$. It works so well here because the shift is mostly affine in pixel intensity ($0.5x+0.4$ after a blur), so after the first linear layer each unit's pre-activation is shifted and rescaled, and re-normalizing removes most of that. The same re-normalization costs source accuracy (0.697), since the network now uses target statistics. Self-training on top of AdaBN raised the target to $0.918\pm0.006$, while self-training from the source-only model stayed at $0.203\pm0.085$: confident pseudo-labels from a model at chance are confidently wrong, and retraining on them amplifies the error. The alignment losses were run with one forward pass over source and target together, so BatchNorm saw both domains. That shared normalization alone (the joint-BN ablation, with no alignment loss) gave $0.441\pm0.009$, which is the right baseline for them. CORAL improved on it to $0.689\pm0.021$. DANN gave $0.446\pm0.184$ with the usual schedule ($\lambda$ rising to 1) and $0.570\pm0.064$ with $\lambda$ rising to 0.1, with individual seeds between 0.24 and 0.69. Choosing $\lambda$ by looking at these target accuracies would use target labels, which unsupervised adaptation does not have. This is the model-selection problem that Gulrajani and Lopez-Paz identified, and the seed spread is the instability of the minimax game. The first version of this laboratory passed source and target through the network separately. BatchNorm's running statistics then mixed two different distributions, and DANN scored 0.113, below chance. A method can look broken because of a detail of normalization.

*Few-shot learning.* A prototypical network meta-trained on 3-way 5-shot episodes from half the examples of digits 0 to 4 reached 0.967 (1-shot) and 0.987 (5-shot) in 5-way episodes on held-out examples of those base classes, against 0.768 and 0.904 for nearest centroids on raw pixels. On the unseen digits 5 to 9 the order reversed. The learned embedding gave 0.411 and 0.517, raw pixels 0.721 and 0.887, and the network's hidden layer 0.653 and 0.830. With only five base classes, the output embedding specialized to distinctions among them and discarded what separates the novel classes, and earlier layers, which are more general, transferred better. This is negative transfer, and it shows why few-shot benchmarks use hundreds of base classes. It also shows why the raw-feature baseline must be reported.

*MAML.* On sinusoid regression with 10 support points, the MAML initialization reached query mean squared error 0.944 after one gradient step and 0.453 after ten, from 3.237 before adaptation. A network pretrained on all tasks jointly reached 2.416 and 1.685. Joint pretraining learns the average function, which is close to zero because the phases vary, and a few small steps from there are not enough. MAML learns a point from which one step fits a specific sinusoid, and it keeps improving with more steps than it was trained for.

*Continual learning.* In the task-incremental setting, sequential fine-tuning ended at average accuracy 0.881 with backward transfer $-0.103$. EWC with $\lambda=1000$ gave 0.932 and $-0.037$, and replay of 20 stored examples per task gave 0.919 and $-0.050$. In the class-incremental setting with one 10-way head, fine-tuning collapsed to 0.191 with backward transfer $-0.968$: after the last task, the model predicted only digits 8 and 9. EWC with $\lambda=100$ gave 0.187 and $-0.961$, no better, while replay gave 0.811 and $-0.177$ (0.822 with 50 examples per task). This matches the argument above. EWC protects parameters, but the failure in the class-incremental case is the missing boundary between old and new classes, which only joint training on old and new examples provides. The first version of this laboratory used $\lambda=5000$ and diverged with NaN losses. With SGD of step size $\eta$, the penalty adds curvature $\lambda F_i$ along parameter $i$, and gradient descent on a quadratic diverges when $\eta\lambda F_i>2$ (Chapter 5). The largest Fisher entries of the earlier tasks were about 0.025 in the task-incremental run and 0.12 in the class-incremental run. With $\eta=0.05$ the bounds are $\lambda<1600$ and $\lambda<340$, consistent with the divergence observed at $\lambda=5000$ and at $\lambda=1000$ respectively. The Fisher of the first task was very small (largest entry $4\times10^{-4}$), because a confident model has small score variance with sampled labels, so EWC barely protected task 1. The tuned $\lambda$ values were chosen by looking at the final accuracies, which is optimistic. A fair protocol tunes $\lambda$ on a separate stream of tasks.

## Interview questions with model answers

**"Linear probe or full fine-tuning?"** With little target data or a need for robustness under shift, start with a linear probe or parameter-efficient tuning. With ample in-distribution data, fine-tune fully at a low learning rate. LP-FT, which fits the head first and then fine-tunes, avoids the feature distortion caused by a random head.

**"State the domain adaptation bound and its warning."** Target error is at most source error plus a domain divergence plus the best joint error $\lambda$. Aligning features reduces the divergence, but if no hypothesis works on both domains, or alignment mismatches classes, target error stays high or increases.

**"Derive the MAML meta-gradient."** $\nabla_\theta\mathcal{L}^{q}(\theta-\alpha\nabla\mathcal{L}^s(\theta))=(I-\alpha\nabla^2\mathcal{L}^s(\theta))\nabla\mathcal{L}^q(\theta')$. First-order MAML drops the Hessian term.

**"How does EWC work, and when does it fail?"** It is a Laplace approximation of the old task's posterior with diagonal Fisher precision, giving a quadratic penalty on moving important weights. It fails in class-incremental settings and when the diagonal approximation or a single anchor misrepresents importance across many tasks. Replay is usually stronger.

**"How do you measure forgetting?"** Build the accuracy matrix over tasks after each training stage. Report average final accuracy and backward transfer, the change in each old task's accuracy since it was learned.

**"Does curriculum learning help?"** Sometimes: with limited budgets, noisy labels, or sparse-reward RL. With standard budgets for supervised learning, random order is usually as good. Compare against a tuned baseline with equal computation.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Transfer-learning questions are among the most practical in applied interviews: how to fine-tune without destroying what was pre-trained, and how to learn continually without forgetting.

**Q1 (depth). "Why can full fine-tuning hurt out-of-distribution performance, and what is LP-FT?"** Kumar et al. (2022) showed, theoretically for two-layer linear networks and empirically on vision benchmarks, that fine-tuning all layers starting from a randomly initialized head distorts the pre-trained features: early in training, the random head produces large, poorly directed gradients that change the features in the directions spanned by the fine-tuning data, while features for other directions, which matter out of distribution, are left unchanged and become misaligned with the new head. Fine-tuning then improves in-distribution accuracy but can do worse than linear probing out of distribution. LP-FT first trains a linear probe on frozen features, then fine-tunes everything starting from that head, so the initial gradients are small and the features change less; it obtained better accuracy both in and out of distribution in their experiments. Related practices are small learning rates for the backbone, layer-wise learning-rate decay (smaller rates for earlier layers), and weight averaging between the pre-trained and fine-tuned models (WiSE-FT).

**Q2 (math). "Show that a prototypical network is a linear classifier on the embeddings."** A prototypical network classifies a query embedding $z$ by the nearest class prototype under squared Euclidean distance, where the prototype $c_k$ is the mean embedding of class $k$'s support examples, with probabilities $\mathrm{softmax}_k(-\Vert z-c_k\Vert^2)$. Expanding, $-\Vert z-c_k\Vert^2=-\Vert z\Vert^2+2c_k^\top z-\Vert c_k\Vert^2$, and the first term is the same for every class, so it cancels in the softmax. The logits are therefore $w_k^\top z+b_k$ with $w_k=2c_k$ and $b_k=-\Vert c_k\Vert^2$: a linear classifier whose weights are set directly from class means rather than learned (Snell et al., 2017). This explains why prototypical networks work well with good embeddings and why fine-tuning a linear head initialized from the prototypes is a strong few-shot baseline. The laboratory checks the equivalence.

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

**Q7 (depth). "A domain-adversarial model aligns source and target features perfectly, yet target accuracy fell. How can that happen?"** If the label marginals differ, perfectly aligned features force the same prediction distribution in both domains, and $\epsilon_S+\epsilon_T\ge\lvert P_S(Y=1)-P_T(Y=1)\rvert$ (Zhao et al., 2019). Alignment may also map target class A onto source class B, violating the small-$\lambda$ assumption of the Ben-David bound. In the laboratory, aligning the marginal under a 0.5-to-0.8 label shift raised target error from 0.155 to 0.322, while correcting for the prior shift reduced it to 0.109. Estimate the target label distribution (BBSE or EM), align class-conditionally or with class weights, and validate on a labelled target sample.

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

*Solution.* $p(\theta\mid\mathcal{D}_A,\mathcal{D}_B)\propto p(\mathcal{D}_B\mid\theta)p(\theta\mid\mathcal{D}_A)$. Approximating $p(\theta\mid\mathcal{D}_A)\approx\mathcal{N}(\theta_A^\ast,\mathrm{diag}(F_A)^{-1})$ makes $-\log p(\theta\mid\mathcal{D}_A)=\frac12\sum_iF_{A,i}(\theta_i-\theta^\ast_{A,i})^2+\text{const}$. The scale $\lambda$ accounts for dataset size and tempering.

**Exercise 58.3.** Why does the gradient reversal layer implement a minimax objective with a single backward pass?

*Solution.* The domain classifier's parameters receive the ordinary gradient of the domain loss and minimize it. Gradients flowing into the feature extractor pass through the reversal and are negated, so the extractor follows the negative gradient direction for the domain loss, maximizing it, while still minimizing the label loss.

**Exercise 58.4.** In class-incremental learning with a single head, why is it hard to classify an old class against a new one even if no forgetting of old features occurs?

*Solution.* The old and new classes were never trained together, so the head never learned a boundary between them. The new classes' logits are calibrated against only each other and are typically larger (recency bias), so old-class inputs get assigned to new classes.

**Exercise 58.5.** Plain SGD with step size $\eta$ minimizes a task loss plus the EWC penalty $\frac\lambda2\sum_iF_i(\theta_i-\theta_i^\ast)^2$. Ignoring the task loss, for which values of $\lambda$ does the iteration converge? Use it to explain why a large $\lambda$ produces NaN losses.

*Solution.* The penalty's gradient along coordinate $i$ is $\lambda F_i(\theta_i-\theta_i^\ast)$, so one step maps $e_i=\theta_i-\theta_i^\ast$ to $(1-\eta\lambda F_i)e_i$. The iteration converges if and only if $\lvert1-\eta\lambda F_i\rvert<1$ for every $i$, that is, $\lambda<2/(\eta\max_iF_i)$. Beyond that bound, the coordinate with the largest Fisher entry oscillates with growing amplitude, the penalty grows geometrically, and floating point overflows to infinity and then NaN. The fix is a smaller $\lambda$ or $\eta$, or an optimizer such as Adam whose per-coordinate scaling bounds the step. With the laboratory's values ($\eta=0.05$, $\max F\approx0.12$), the bound is $\lambda<340$.

**Exercise 58.6.** Prove the Zhao et al. lower bound $\epsilon_S+\epsilon_T\ge\lvert P_S(Y=1)-P_T(Y=1)\rvert$ for any classifier on a representation with equal distributions in both domains.

*Solution.* Since $\hat Y=h(Z)$ and $Z$ has the same law in both domains, $P_S(\hat Y=1)=P_T(\hat Y=1)=:a$. For either domain, $\epsilon_D=P_D(\hat Y\ne Y)\ge\lvert P_D(\hat Y=1)-P_D(Y=1)\rvert$, because $\lvert P(\hat Y=1)-P(Y=1)\rvert=\lvert P(\hat Y=1,Y=0)-P(\hat Y=0,Y=1)\rvert\le P(\hat Y\ne Y)$. Hence $\epsilon_S+\epsilon_T\ge\lvert a-P_S(Y=1)\rvert+\lvert a-P_T(Y=1)\rvert\ge\lvert P_S(Y=1)-P_T(Y=1)\rvert$ by the triangle inequality.

**Exercise 58.7.** In overparameterised least squares, show that gradient descent on task B from $w_A$ converges to $w_A+X_B^+(y_B-X_Bw_A)$.

*Solution.* Every gradient $X_B^\top(X_Bw-y_B)$ lies in the row space $R$ of $X_B$, so $w-w_A\in R$ throughout. Gradient descent with a small enough step converges to a solution of $X_Bw=y_B$, and the unique solution with $w-w_A\in R$ is $w_A+X_B^+(y_B-X_Bw_A)$, the projection of $w_A$ onto the solution set.

**Exercise 58.8.** For two tasks, derive MGDA's weight $\alpha^\ast$ and show that $d^\top g_1\ge\lVert d\rVert^2$ when $0<\alpha^\ast<1$.

*Solution.* $\frac{d}{d\alpha}\lVert\alpha g_1+(1-\alpha)g_2\rVert^2=2(g_1-g_2)^\top(\alpha g_1+(1-\alpha)g_2)=0$ gives $\alpha^\ast=(g_2-g_1)^\top g_2/\lVert g_1-g_2\rVert^2$. At an interior optimum, $(g_1-g_2)^\top d=0$, so $d^\top g_1=d^\top g_2$, and $\lVert d\rVert^2=\alpha^\ast d^\top g_1+(1-\alpha^\ast)d^\top g_2=d^\top g_1$: equality.

**Exercise 58.9.** With constant step $\eta$, single-pass SGD on least squares in one dimension, $w_{t+1}=w_t-\eta x_t(x_tw_t-y_t)$ with $x_t=1$ and $y_t=w^\ast+\sigma_t\varepsilon_t$, write the final error and explain why the order of the $\sigma_t$ matters.

*Solution.* $w_{t+1}-w^\ast=(1-\eta)(w_t-w^\ast)+\eta\sigma_t\varepsilon_t$, so $w_n-w^\ast=(1-\eta)^n(w_0-w^\ast)+\eta\sum_t(1-\eta)^{n-1-t}\sigma_t\varepsilon_t$, with variance $\eta^2\sum_t(1-\eta)^{2(n-1-t)}\sigma_t^2$. The weights grow toward the end, so putting the small $\sigma_t$ last minimises the final error; with $\eta_t=1/t$ the final iterate is the running mean, whose variance $\frac1{n^2}\sum\sigma_t^2$ does not depend on the order.

**Exercise 58.10.** A classifier trained at a site with balanced classes is moved to a site where positives are rare. A domain classifier easily distinguishes the sites, and the adaptation team wants to make the two feature distributions identical. What would you compare before changing the backbone?

*Solution.* Estimate whether the class proportions changed and whether the same class looks similar at the two sites. Compare the frozen probe, a prior adjustment under label shift, and the aligned encoder on the same target validation set. Keep another target slice for final evaluation. Track per-class recall and calibration as well as overall accuracy. Domain distinguishability alone cannot tell whether alignment will remove nuisance variation or information needed to predict the class.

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
