# Computer vision: detection, segmentation, and modern visual models

Chapter 14 developed convolutional networks and their properties, and Chapter 25 developed self-supervised visual representations. This chapter covers the tasks that structure most computer-vision interviews: image classification and the training recipes behind it, object detection, semantic, instance, and panoptic segmentation, keypoints and tracking, and the large pretrained models that now underlie them (vision Transformers, CLIP-style encoders, and promptable segmentation). For each task, it specifies the output geometry, the loss, the matching between predictions and ground truth, and the evaluation metric, because interview questions on vision are mostly about these details. The derivations include box parameterizations and their gradients, IoU and generalized IoU, focal loss, non-maximum suppression, the Hungarian set loss of DETR, average precision, and the Dice loss. The later theory sections derive logit adjustment for long-tailed recognition and the label-smoothing optimum; label assignment (adaptive thresholds, optimal transport), why one-to-many training produces duplicates, why DETR trains slowly and the real-time end-to-end detectors of 2023–2025; the geometry of overlap losses, the focal gradient and distributional box regression; what Dice optimises and how to threshold for it, and mask classification; open-vocabulary and concept segmentation; and tracking association with the MOTA and HOTA metrics. The laboratories check each claim against library implementations, brute force or exact optima, and a small U-Net is trained on synthetic segmentation data (on the GPU when one is present, otherwise on the CPU).

## The task determines the output

**Classification** maps an image to a distribution over $K$ labels: one vector per image. **Detection** outputs a variable-size set of boxes with class labels and confidences. **Semantic segmentation** outputs a class for every pixel, without distinguishing instances. **Instance segmentation** outputs a mask, class, and score per object. **Panoptic segmentation** assigns every pixel a class and, for countable "thing" classes, an instance identity, unifying the two. **Keypoint estimation** outputs coordinates of landmarks such as body joints. **Depth estimation** outputs a scalar per pixel (Chapter 51). Video adds time: action recognition, temporal localization, and tracking. Each output geometry calls for its own architecture head, loss, and metric. A variable-size set output, in particular, requires either a fixed set of candidate predictions with post-processing (dense detectors) or a set loss with matching (DETR).

## Classification training recipes

Modern image classifiers, whether ResNets, ConvNeXts, or ViTs, depend heavily on their training recipe. Data augmentation includes random resized crops, horizontal flips, colour jitter, RandAugment or TrivialAugment (random sequences of photometric and geometric operations), **mixup** (training on convex combinations $\lambda x_i+(1-\lambda)x_j$ with labels mixed in the same proportion, $\lambda\sim\mathrm{Beta}(\alpha,\alpha)$), **CutMix** (pasting a rectangle from one image into another, with labels mixed by area), and random erasing. Regularization includes label smoothing (targets $1-\epsilon$ for the true class and $\epsilon/(K-1)$ elsewhere), stochastic depth, and weight decay. Optimization uses AdamW or SGD with momentum, cosine schedules with warm-up, and exponential moving averages of the weights. Test-time augmentation and evaluation at slightly higher resolution than training ("FixRes") add accuracy. Wightman et al. (2021) showed that a ResNet-50 trained with a modern recipe reaches 80.4% top-1 on ImageNet, against the original 76.1%, so architecture comparisons must control for the recipe.

## Object detection

### Boxes and IoU

A box is $(x_1,y_1,x_2,y_2)$ or (centre, width, height). The **intersection over union** of two boxes is $\mathrm{IoU}=|B_p\cap B_g|/|B_p\cup B_g|$. It is scale-invariant and equals 0 for disjoint boxes, however far apart they are, so as a loss it gives no gradient for non-overlapping predictions. **Generalized IoU** subtracts the fraction of the smallest enclosing box $C$ not covered by the union, $\mathrm{GIoU}=\mathrm{IoU}-|C\setminus(B_p\cup B_g)|/|C|$, which lies in $(-1,1]$ and decreases as disjoint boxes move apart. DIoU and CIoU add centre-distance and aspect-ratio penalties.

### Box parameterization and regression

Detectors predict boxes relative to a reference (an anchor or a location) rather than in absolute pixels. With an anchor $(x_a,y_a,w_a,h_a)$, the targets are

$$
t_x=\frac{x-x_a}{w_a},\quad t_y=\frac{y-y_a}{h_a},\quad t_w=\log\frac{w}{w_a},\quad t_h=\log\frac{h}{h_a}.
$$

Offsets are normalized by the anchor size so that errors are scale-relative. The logarithm makes width and height positive after decoding ($w=w_ae^{t_w}$) and makes the error symmetric in ratio: predicting $2w$ and $w/2$ are equally wrong. The derivative of the decoded width, $\partial w/\partial t_w=w$, means the gradient of a pixel-space loss grows with box size. Regressing in $t$-space with a smooth L1 (Huber) loss balances objects of different scales. Smooth L1 is quadratic for small errors and linear for large ones, so outlier boxes do not dominate.

### Two-stage, one-stage, and anchor-free detectors

**Two-stage detectors** (Faster R-CNN; Ren et al., 2015) use a region proposal network to score anchors at every feature-map location as object or background and regress them into proposals. RoIAlign then pools features for each proposal by bilinear sampling, without the quantization of RoIPool that misaligns small objects, and a second head classifies each proposal and refines its box. **Feature pyramid networks** (FPN) add a top-down pathway with lateral connections so that every scale has semantically strong features, and assign objects to pyramid levels by size. **One-stage detectors** (SSD, YOLO, and RetinaNet) predict classes and boxes densely at every location and anchor in one pass. They are faster, but they face extreme class imbalance: about 100,000 candidate locations against a handful of objects, most of them easy background. **Anchor-free** detectors (FCOS, and CenterNet, which predicts object-centre heatmaps) predict boxes from points, avoiding anchor hyperparameters. Modern real-time detectors (recent YOLO versions and RT-DETR) combine these ideas.

### Focal loss

RetinaNet's **focal loss** (Lin et al., 2017) down-weights easy examples. With $p_t$ the predicted probability of the true class,

$$
\mathrm{FL}(p_t)=-\alpha_t(1-p_t)^\gamma\log p_t .
$$

With $\gamma=2$, an easy background example with $p_t=0.99$ gets weight $10^{-4}$ relative to cross-entropy, while a hard example with $p_t=0.5$ gets weight 0.25. The total loss is no longer dominated by the mass of easy negatives. $\alpha_t$ (0.25 for the positive class in the paper) further balances classes. The classifier's bias is initialized so that the initial foreground probability is about 0.01, which avoids a large, destabilizing loss at the start of training.

### Non-maximum suppression

Dense detectors produce many overlapping detections of the same object. Greedy **NMS** sorts detections by score, keeps the highest, removes all remaining detections of the same class whose IoU with it exceeds a threshold (for example 0.5), and repeats. NMS is not differentiable, it has a hyperparameter, and it suppresses true detections of overlapping objects, as in crowds. Soft-NMS decays scores instead of removing detections. Set-prediction detectors avoid NMS altogether.

### DETR and set prediction

DETR (Carion et al., 2020) uses a CNN or ViT backbone and a Transformer encoder–decoder in which $N$ learned object queries (for example $N=100$) each attend to the image features and output a class (including "no object") and a box. Training requires matching the $N$ predictions to the $M\le N$ ground-truth objects. The **Hungarian algorithm** finds the permutation $\hat\sigma$ minimizing the total matching cost,

$$
\hat\sigma=\arg\min_\sigma\sum_{i=1}^M\Big(-\hat p_{\sigma(i)}(c_i)+\lambda_{\text{L1}}\Vert b_i-\hat b_{\sigma(i)}\Vert_1+\lambda_{\text{giou}}\big(1-\mathrm{GIoU}(b_i,\hat b_{\sigma(i)})\big)\Big),
$$

in $O(N^3)$ time. The loss is then computed on matched pairs, with unmatched queries trained to predict "no object". The one-to-one matching makes duplicates costly, so no NMS is needed. The loss is invariant to the order of the queries. Original DETR converged slowly (500 epochs). Deformable DETR (attention to a few sampled points around reference locations, across scales), DN-DETR and DINO (denoising of noised ground-truth boxes as extra queries), and better query initialization made it competitive and fast to train.

### Average precision

For one class, sort the detections by confidence. Each detection is a true positive if it matches an unmatched ground-truth box with IoU above a threshold, and a false positive otherwise (including duplicates). Sweeping the confidence threshold traces a precision–recall curve. **Average precision** is the area under the interpolated curve: precision at recall $r$ is replaced by the maximum precision at any recall $\ge r$, which makes the curve monotone, and AP sums the precision over recall increments. **mAP** averages AP over classes. COCO's primary metric averages AP over IoU thresholds from 0.50 to 0.95 in steps of 0.05, rewarding precise localization, and reports AP for small, medium, and large objects separately. Common pitfalls include confusing COCO AP with VOC AP at IoU 0.5, matching each ground truth more than once, mishandling "crowd" and "difficult" annotations, and comparing models evaluated with different maximum numbers of detections per image.

## Segmentation

**Fully convolutional networks** replace classification heads with convolutions and upsample coarse predictions to full resolution. **U-Net** (Ronneberger et al., 2015) combines a contracting encoder that gathers context with an expanding decoder that recovers resolution, with skip connections that concatenate encoder features at each scale into the decoder. The skips restore the spatial detail lost to downsampling. U-Net remains standard in medical imaging and is the backbone of pixel-space diffusion models (Chapter 24). **DeepLab** uses dilated (atrous) convolutions to enlarge receptive fields without downsampling, and atrous spatial pyramid pooling for multiple scales. **Mask R-CNN** adds a mask head to Faster R-CNN that predicts a binary mask per detected box (decoupled from classification, with a per-class sigmoid). **Mask2Former** unifies semantic, instance, and panoptic segmentation as mask classification with Transformer queries and masked attention.

**Losses.** Pixel-wise cross-entropy treats every pixel equally, so small structures in large backgrounds contribute little. The **Dice loss** optimizes a differentiable overlap:

$$
\mathcal{L}_{\text{Dice}}=1-\frac{2\sum_ip_ig_i+\epsilon}{\sum_ip_i+\sum_ig_i+\epsilon},
$$

with predicted probabilities $p_i$ and binary targets $g_i$. It is normalized by the size of the object and so is insensitive to the foreground fraction, at the cost of noisier gradients. Combinations of cross-entropy and Dice are common. Lovász-softmax directly optimizes a surrogate of IoU. Boundary losses emphasize edges.

**Metrics.** Semantic segmentation reports mean IoU over classes, computed from a confusion matrix accumulated over the whole dataset (not averaged per image, which weights images unequally). Panoptic quality is $\mathrm{PQ}=\frac{\sum_{\text{TP}}\mathrm{IoU}}{|\text{TP}|+\frac12|\text{FP}|+\frac12|\text{FN}|}$, with segments matched at IoU above 0.5, which makes the matching unique. It factors into segmentation quality (mean IoU of matches) times recognition quality (an F1 score).

**Promptable segmentation.** The Segment Anything Model (Kirillov et al., 2023) combines a heavy ViT image encoder, run once per image, with a lightweight prompt encoder (points, boxes, or masks) and mask decoder that runs in milliseconds per prompt. It outputs multiple masks to resolve ambiguity, such as whether a point on a shirt means the shirt or the person. It was trained on 1.1 billion masks collected with a model-in-the-loop data engine. SAM 2 extends this to video with a memory of past frames.

## Keypoints, tracking, and video

**Pose estimation** predicts a heatmap per keypoint, with a Gaussian placed at the true location as the target. The coordinate is decoded by an argmax with sub-pixel refinement. Top-down methods detect people and then estimate their keypoints. Bottom-up methods detect all keypoints and group them (part affinity fields). **Multi-object tracking** links detections across frames. In SORT and DeepSORT, a Kalman filter predicts each track's box (Chapter 48), the Hungarian algorithm matches predictions to new detections using IoU and appearance-embedding costs, and unmatched detections start new tracks. Evaluation uses MOTA and HOTA. **Video recognition** uses 3D convolutions (I3D and SlowFast, the latter with two pathways at different frame rates) or video Transformers with factorized space–time attention (TimeSformer, ViViT) to make attention over thousands of tokens affordable. Video masked autoencoders exploit temporal redundancy with masking ratios of 90%.

## Vision Transformers and visual foundation models

A ViT tokenizes an image into $P\times P$ patches. The patch embedding is a convolution with kernel size and stride $P$, which the laboratory checks. It adds position embeddings (interpolated when the resolution changes) and processes the tokens with a Transformer, using a class token or average pooling for classification (Chapter 14 compares ViTs with CNNs). Hierarchical designs (Swin, with attention within shifted local windows and patch merging between stages) restore multi-scale feature maps for dense prediction at linear cost in image size. Pretraining determines quality. Supervised training on large labelled sets (JFT), contrastive image–text training (CLIP and SigLIP; Chapter 26), self-distillation (DINOv2, whose features support dense tasks with linear probes), and masked image modelling (MAE; Chapter 25) are the main routes. Registers (extra tokens) remove attention-map artifacts in large ViTs. Vision–language models connect such encoders to language models for captioning, visual question answering, and grounding (Chapter 26).

**Practical failure modes.** Vision models fail under distribution shift: new cameras, lighting, weather, and geography (Chapter 57). They rely on texture and background shortcuts. Small objects suffer from downsampling and need high-resolution features. Long-tailed classes are rare in training. Annotation conventions are inconsistent (box tightness, occlusion handling). Evaluation should stratify by object size, occlusion, and domain, and report confidence intervals.

## Detection depth: matching, gradients, and what AP measures

### Why the matching rule is part of the objective

A set detector emits more candidate slots than the number of objects. Its labels are an unordered set, so imposing an arbitrary ordering on ground-truth objects would punish an equally correct permutation. DETR chooses a minimum-cost one-to-one assignment between predicted slots and targets, using a cost built from class and box compatibility. After that assignment, matched slots receive classification and localization losses and unmatched slots receive a no-object loss. One-to-one assignment discourages duplicate explanations of the same object.

The assignment is discrete. For a unique optimal assignment, the loss is locally the loss of that active matching, and differentiating its selected prediction terms is appropriate; one does not differentiate through the integer index as if it were a smooth coordinate. At matching ties, the objective can be nonsmooth. Costs used for matching and losses used after matching should be specified separately, since practical implementations need not use exactly the same weights. Padding targets, empty images, and no-object weighting can change gradients substantially without changing tensor shapes.

Dense detectors solve assignment differently: anchor overlap rules, center regions, or dynamic quality-aware assignment select positive predictions. The number and difficulty of negatives make focal loss useful. Differentiating its modulating factor matters; multiplying cross-entropy by a detached weight computed from confidence implements a different gradient. Box-regression parameterization and feature-map stride determine whether small objects are representable at all, so an architecture comparison should match image resolution and augmentation as well as parameter count.

### A worked precision-recall calculation

Suppose there are two ground-truth objects and detections sorted by score have outcomes true positive, false positive, true positive under a fixed IoU threshold and one-to-one matching. Recall values are $1/2,1/2,1$ and precision values are $1,1/2,2/3$. With an all-points interpolated precision envelope, AP is

$$
\frac12\times1+\frac12\times\frac23=\frac56.
$$

Specify the interpolation convention: a benchmark that samples recall at fixed grid points can produce a slightly different value. A second detection of an already matched object is a false positive, even if its box overlaps perfectly. Class labels, crowd regions, ignored objects, maximum detection counts, and object-size strata also affect benchmark matching; "area under a PR curve" is not a complete reproducibility specification.

A strictly increasing transformation of confidence preserves the order and therefore this AP calculation, while changing thresholded precision and the interpretation of probabilities. Improving AP50 without improving AP at stricter IoU thresholds can mean more correct coarse detections without better localization. A detector can also improve average AP while worsening small-object recall. Diagnose which error changed: missed objects, class confusion, localization, duplicates, or background false positives.

### Avoid evaluating an easier imaging problem

Frames from one video, patches from one image, repeated scans of one patient, or near-identical product views can leak across a random split. Choose the independent unit for the intended generalization target. Evaluate transformations on both images and coordinates: a correct image flip paired with unchanged box coordinates teaches incorrect localization. Resizing and letterboxing need a reversible coordinate map for reporting boxes in original pixels.

For segmentation, state whether a metric is averaged over pixels, objects, images, or classes. Pixel accuracy can be dominated by background. Dice and IoU are related for the same binary set, $\mathrm{Dice}=2\mathrm{IoU}/(1+\mathrm{IoU})$, but averaging before this nonlinear transformation differs from transforming an average. Empty targets require an explicit convention. A model that segments known-camera images well may fail after a change in optics, lighting, or annotation policy; confidence calibration cannot reconstruct missing visual evidence.

### Laboratory: AP envelope and overlap metrics

```python
def vision_depth_checks():
    import numpy as np
    outcomes = np.array([1, 0, 1])
    tp = np.cumsum(outcomes)
    precision = tp/np.arange(1, 4)
    recall = tp/2
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    ap = np.sum(np.diff(np.r_[0., recall])*envelope)
    assert np.isclose(ap, 5/6)
    intersection, union = 3., 7.
    iou = intersection/union
    dice = 2*intersection/(union+intersection)
    assert np.isclose(dice, 2*iou/(1+iou))
    assert not np.isclose(np.mean(2*np.array([0., 1.])/(1+np.array([0., 1.]))),
                          2*0.5/(1+0.5))
    print("vision depth: interpolated AP and nonlinear metric averaging passed")
vision_depth_checks()
```

## Training recipes and long-tailed recognition, derived

The recipe paragraph above lists the ingredients. Interviews ask what each one does to the learned decision rule, and the most useful derivations concern class imbalance, label smoothing and resolution.

**Long tails and logit adjustment.** Real label distributions are long-tailed, and the metric that matters is often the **balanced error**, the average of per-class error rates, which weights a rare class as much as a frequent one. Write the training distribution as $p(x,y)=\pi_yp(x\mid y)$ with class priors $\pi_y$. The balanced error is the error under equal priors, so its Bayes-optimal rule is

$$
\hat y(x)=\arg\max_yp(x\mid y)=\arg\max_y\frac{p(y\mid x)}{\pi_y}=\arg\max_y\big(f_y(x)-\log\pi_y\big),
$$

where $f_y$ are logits of a calibrated model of $p(y\mid x)$, defined up to a shared constant. A classifier trained by cross-entropy on imbalanced data estimates $p(y\mid x)$ under the training priors, and its argmax is biased toward frequent classes; subtracting $\tau\log\pi_y$ from the logits with $\tau=1$ removes exactly that bias (Menon et al., 2020). The same correction can be built into training as a **logit-adjusted loss**, cross-entropy on $f_y(x)+\tau\log\pi_y$, which makes the raw logits estimate the balanced rule directly. Reweighting the loss by $1/\pi_y$ targets the same rule but inflates the variance of the gradient and interacts badly with overparameterised models that can fit the training set; Cui et al. (2019) proposed weighting by the inverse "effective number" $(1-\beta^{n_y})/(1-\beta)$ to temper it. The correction assumes the class-conditional distributions are the same at training and test time; it is a prior-shift correction, not a fix for representation quality on rare classes.

**Label smoothing.** With smoothed targets $q_y=1-\epsilon+\epsilon/K$ for the true class and $\epsilon/K$ for the others, cross-entropy is minimised when the softmax equals $q$, so the optimal logit gap between the true class and any other is finite:

$$
z_y-z_k=\log\frac{1-\epsilon+\epsilon/K}{\epsilon/K}.
$$

Plain cross-entropy pushes this gap to infinity, which grows the weights and makes the network overconfident; label smoothing bounds it. Müller, Kornblith and Hinton (2019) showed that it also pulls penultimate-layer representations of a class into tight, equidistant clusters, which improves calibration (and beam search) but erases information in the logits about resemblances between classes, so that distillation from a teacher trained with label smoothing is much less effective (from their abstract).

**Mixup and resolution.** Mixup trains on convex combinations of pairs of inputs and labels, which replaces the empirical distribution by a "vicinal" distribution along the segments between examples (Zhang et al., 2017); it encourages linear behaviour between classes and tends to improve calibration. The resolution effect has a geometric explanation: random-resized-crop augmentation enlarges the apparent size of objects during training, while centre-crop evaluation at the same resolution shows them smaller, so a model evaluated at a slightly higher resolution than it was trained at sees objects at the sizes it learned (Touvron et al., 2019), which is the reason behind the "train low, test high" practice and the position-embedding interpolation of Q4.

### Laboratory: logit adjustment and the smoothed optimum

The laboratory draws a three-class Gaussian problem with training priors $(0.90,0.09,0.01)$, fits a logistic regression on 20,000 imbalanced samples and evaluates on a balanced set. Without adjustment the balanced accuracy was 0.426, with per-class recalls 0.987, 0.269 and 0.022; subtracting $0.5\log\pi$ gave 0.575; subtracting $\log\pi$ gave 0.704, equal to the Bayes-optimal balanced accuracy computed from the true class-conditional densities; over-adjusting with $\tau=1.5$ dropped it to 0.609 by sacrificing the head class (recall 0.154). Gradient descent on cross-entropy with smoothed targets ($\epsilon=0.1$, $K=10$) converged to a logit gap of 4.5109, equal to the formula.

```python
def chapter50_recipe_lab():
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(5001)
    prior = np.array([0.90, 0.09, 0.01]); means = np.array([[0.0, 0.0], [1.6, 0.0], [0.0, 1.6]])
    def draw(n, p):
        y = rng.choice(3, n, p=p); return means[y] + rng.normal(size=(n, 2)), y
    Xtr, ytr = draw(20000, prior); Xte, yte = draw(30000, np.ones(3) / 3)            # balanced test set
    clf = LogisticRegression(C=1e3, max_iter=2000).fit(Xtr, ytr)
    logits = clf.decision_function(Xte)
    def balanced_acc(pred): return np.mean([np.mean(pred[yte == k] == k) for k in range(3)])
    pi_hat = np.bincount(ytr, minlength=3) / len(ytr)
    for tau in (0.0, 0.5, 1.0, 1.5):
        pred = (logits - tau * np.log(pi_hat)).argmax(1)
        print(f"logit adjustment tau={tau:.1f}: balanced accuracy {balanced_acc(pred):.3f}, recall per class "
              f"{[round(float(np.mean(pred[yte == k] == k)), 3) for k in range(3)]}")
    # Bayes rule for the balanced error: argmax p(x|y) (equal priors), from the true Gaussians.
    ll = -0.5 * ((Xte[:, None, :] - means[None]) ** 2).sum(-1)
    print(f"Bayes-optimal balanced accuracy (true class-conditionals): {balanced_acc(ll.argmax(1)):.3f}")
    # Label smoothing: the cross-entropy minimiser has a finite logit gap log((1 - eps + eps/K) / (eps/K)).
    K, eps = 10, 0.1
    target = np.full(K, eps / K); target[0] += 1 - eps
    z = np.zeros(K)
    for _ in range(5000):
        p = np.exp(z - z.max()); p /= p.sum(); z -= 1.0 * (p - target)
    print(f"label smoothing eps={eps}, K={K}: learned logit gap {z[0] - z[1]:.4f}, formula {np.log((1 - eps + eps / K) / (eps / K)):.4f}")
chapter50_recipe_lab()
```

## Label assignment and the origin of duplicate detections

A dense detector must decide, for each ground-truth object, which of its tens of thousands of predictions are trained as positives. Zhang et al. (2019) showed that this choice, not whether a detector regresses from anchors or from points, explains most of the accuracy gap between anchor-based and anchor-free detectors: with the same definition of positives and negatives, the two perform alike (from their abstract). Assignment rules have evolved from fixed thresholds to adaptive and global ones.

**Fixed and adaptive thresholds.** Classical rules label an anchor positive if its IoU with some object exceeds a threshold (0.5 in RetinaNet) and negative below another (0.4), ignoring the band between. A fixed threshold gives large objects many positives and small or oddly shaped objects few or none. **ATSS** selects, for each object, the $k$ anchors per pyramid level whose centres are closest to the object's centre, and sets the object's IoU threshold to the mean plus the standard deviation of their IoUs, keeping candidates above it whose centres lie inside the box. An object whose candidates all overlap well gets a high threshold; one whose candidates overlap poorly gets a low one, so every object receives some positives.

**Assignment as optimal transport.** OTA (Ge et al., 2021) treats assignment globally. Each ground-truth object is a supplier of $k_i$ positive labels, the background supplies the remaining labels, each anchor demands one label, and the cost of giving object $i$'s label to anchor $j$ is the classification plus weighted regression loss of that pairing. The minimum-cost transport plan resolves conflicts between nearby objects jointly instead of greedily. Adding an entropy term $\epsilon\sum P_{ij}\log P_{ij}$ makes the problem solvable by **Sinkhorn iterations**, alternate rescalings of the rows and columns of $e^{-C/\epsilon}$ to the required marginals (Cuturi, 2013); as $\epsilon\to0$ the plan approaches the exact optimum. OTA chooses $k_i$ dynamically from the sum of the object's top IoUs, and SimOTA approximates the plan by taking the $k_i$ cheapest anchors per object.

**Why one-to-many assignment needs NMS.** Every rule above makes several neighbouring predictions positive for the same object, so the trained detector fires several times on it, and greedy NMS removes the duplicates at test time. One-to-one assignment, Hungarian matching as in DETR, trains exactly one prediction per object to fire and pushes the others to "no object". That only works if predictions can see each other: in DETR the decoder's self-attention between queries lets a query lower its score when another query already explains the object, while a convolutional head whose neighbouring outputs do not interact cannot learn this suppression. One-to-one training has a cost: each object supplies a single positive, so the encoder and backbone receive sparse supervision. **Co-DETR** (Zong et al., 2022) adds auxiliary heads trained with one-to-many assignments (ATSS, Faster R-CNN rules) to supervise the encoder densely and discards them at inference, so no NMS or extra cost remains (from the abstract); Group DETR trains several groups of queries with one-to-one matching each. **YOLOv10** (Wang et al., 2024) brought the idea to convolutional detectors with "consistent dual assignments": a one-to-many head for rich supervision during training and a one-to-one head used at inference, trained with a consistent matching metric so that the one-to-one head's choice agrees with the best one-to-many prediction.

**Why DETR trains slowly.** Two mechanisms are usually cited. The Hungarian assignment is discrete and unstable early in training: when two queries are near the same object their costs are nearly tied, and small parameter changes flip which one is matched, so each query's target changes from step to step (Sun et al., 2020, studied this and the cross-attention's slow convergence). And each object provides one positive per image, as above. **Denoising training** (DN-DETR, DINO) adds noised copies of the ground-truth boxes as extra queries whose targets are known without matching, which gives stable, dense supervision of box refinement. **Deformable attention** (Zhu et al., 2020) replaces attention over all $N$ feature-map positions by attention over a few learned sampling points around a reference point, at each of several pyramid levels, reducing the cost of encoder self-attention from $O(N^2)$ to $O(NLK)$ for $L$ levels and $K$ points.

**Real-time end-to-end detectors, 2023–2025.** RT-DETR (Zhao et al., 2023) made DETRs competitive at real-time speeds, arguing that NMS hurts both the speed and the accuracy of YOLO-style detectors. D-FINE (Peng et al., 2024) recast box regression as iterative refinement of probability distributions over edge offsets (below) and reported 54.0 and 55.8 COCO AP for its L and X models at 124 and 78 frames per second on an NVIDIA T4, and 57.1 and 59.3 AP with Objects365 pretraining (from the abstract). RF-DETR (Robinson et al., 2025) used weight-sharing architecture search over a pretrained detector to find accuracy–latency trade-offs per target dataset and reported the first real-time detector above 60 COCO AP, a nano model at 48.0 AP, 5.3 points above D-FINE's nano model at similar latency, and a 2x-large model 1.2 AP above GroundingDINO-tiny on the out-of-distribution Roboflow100-VL benchmark while running 20 times faster (from the abstract). These figures are the authors' measurements on their hardware; they show the direction of the field (end-to-end, NMS-free, strongly pretrained backbones), not a ranking that holds on every dataset.

### Laboratory: Sinkhorn assignment, adaptive thresholds and matching instability

With $\epsilon=0.01$, Sinkhorn on a random $6\times6$ cost matrix rounded to the Hungarian assignment, with transported cost 1.2182 against the optimum 1.2177. In an OTA-style problem with three objects each supplying four positives among 30 anchors and a background row supplying the rest, rounding the plan gave 3, 4 and 5 positives to the three objects (the plan itself is fractional) and 18 background anchors. ATSS on nine candidates with random IoUs set a threshold of 0.478 and kept one positive. With ten queries scattered around five objects, two near each, a perturbation of a quarter of the queries' spread changed the Hungarian matching in 50% of trials at spread 0.02 and 69% at spread 0.1: near-ties make the target of a query unstable from step to step. Dense attention over a $100\times150$ feature map has $2.25\times10^8$ score entries per head, against $2.4\times10^5$ sampled points for deformable attention with 4 levels and 4 points.

```python
def chapter50_assignment_lab():
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    from scipy.special import logsumexp
    rng = np.random.default_rng(5002)
    def sinkhorn(C, supply, demand, eps, iters=3000):
        logK = -C / eps; f = np.zeros(len(supply)); g = np.zeros(len(demand))
        for _ in range(iters):
            f = eps * (np.log(supply) - logsumexp((g[None, :] - C) / eps, axis=1))
            g = eps * (np.log(demand) - logsumexp((f[:, None] - C) / eps, axis=0))
        return np.exp((f[:, None] + g[None, :] - C) / eps)
    # 1. One-to-one: entropic OT with small eps recovers the Hungarian assignment.
    C = rng.random((6, 6))
    r, c = linear_sum_assignment(C)
    plan = sinkhorn(C, np.ones(6), np.ones(6), eps=0.01)
    print("Sinkhorn (eps=0.01) rounds to the Hungarian assignment:", np.array_equal(plan.argmax(1), c),
          "| transported cost", round(float((plan * C).sum()), 4), "vs optimum", round(float(C[r, c].sum()), 4))
    # 2. OTA-style one-to-many: each of 3 objects supplies k=4 positive labels, background absorbs the rest of 30 anchors.
    n_anchor, n_gt, k = 30, 3, 4
    cost = rng.random((n_gt, n_anchor)) * 2
    for g_ in range(n_gt): cost[g_, g_ * 10:g_ * 10 + 6] *= 0.2                  # anchors near each object are cheap
    Cfull = np.vstack([cost, np.full((1, n_anchor), 1.0)])                        # last row: background
    supply = np.array([k] * n_gt + [n_anchor - k * n_gt], float)
    plan = sinkhorn(Cfull, supply, np.ones(n_anchor), eps=0.05)
    owner = plan.argmax(0)
    print("OTA-style assignment: positives per object", [int(np.sum(owner == g_)) for g_ in range(n_gt)],
          "| background anchors", int(np.sum(owner == n_gt)))
    # 3. ATSS: threshold = mean + std of the candidate IoUs, per object.
    ious = rng.beta(2, 5, 9) * 0.9; thr = ious.mean() + ious.std()
    print(f"ATSS on 9 candidates: IoU threshold {thr:.3f}, positives {int(np.sum(ious >= thr))}")
    # 4. Matching instability: small changes of near-tied predictions flip the Hungarian assignment.
    gt = rng.random((5, 2)); flips = []
    for noise in (0.02, 0.1):
        changed = 0
        for _ in range(500):
            pred = gt[rng.permutation(5)] + rng.normal(0, noise, (5, 2))
            pred = np.vstack([pred, gt + rng.normal(0, noise, (5, 2))])           # 10 queries, two near each object
            a = linear_sum_assignment(np.linalg.norm(pred[:, None] - gt[None], axis=-1).T)[1]
            pred2 = pred + rng.normal(0, noise / 4, pred.shape)
            b = linear_sum_assignment(np.linalg.norm(pred2[:, None] - gt[None], axis=-1).T)[1]
            changed += not np.array_equal(a, b)
        flips.append(changed / 500)
    print(f"fraction of steps whose matching changes under a small perturbation: noise 0.02 -> {flips[0]:.2f}, 0.1 -> {flips[1]:.2f}")
    # 5. Attention cost: dense self-attention over a 100x150 feature map vs deformable attention (8 heads, 4 levels, 4 points).
    N = 100 * 150
    print(f"dense encoder attention score entries {N * N:.2e} per head; deformable sampled points {N * 4 * 4:.2e} per head")
chapter50_assignment_lab()
```

## Box regression: overlap losses, quality and distributions

**Overlap losses.** Regressing $1-\mathrm{IoU}$ directly is scale-invariant, unlike $\ell_1$ on coordinates, but it is flat whenever the boxes do not overlap, which motivated GIoU. GIoU has its own flat region: when one box contains the other, the smallest enclosing box is the larger box and equals the union, so the penalty term vanishes and $\mathrm{GIoU}=\mathrm{IoU}$; moving a small predicted box around inside a large target changes neither, and both give zero gradient with respect to its position. DIoU (Zheng et al., 2019) subtracts $\rho^2/c^2$, the squared distance between the box centres over the squared diagonal of the enclosing box, which keeps a gradient toward the target centre in every configuration; CIoU adds an aspect-ratio term. Modern detectors combine an IoU-type loss with $\ell_1$ on normalised coordinates, as DETR does, because the two have complementary flat regions.

**The focal-loss gradient and prior initialisation.** For a positive anchor with probability $p=\sigma(z)$, differentiating $\mathrm{FL}=-(1-p)^\gamma\log p$ with $dp/dz=p(1-p)$ gives

$$
\frac{\partial\mathrm{FL}}{\partial z}=(1-p)^\gamma\big(\gamma p\log p-(1-p)\big),
$$

against $-(1-p)$ for cross-entropy. The ratio is $(1-p)^{\gamma}\big(1-\gamma p\log p/(1-p)\big)$, which for $\gamma=2$ is about 0.6 at $p=0.5$ and 0.03 at $p=0.9$: well-classified examples stop contributing gradient, not only loss. The prior initialisation follows from the class balance at the start: with about $10^5$ anchors and a handful of objects, a classifier initialised at $p=0.5$ starts with a summed loss near $10^5\log2$, almost all from negatives, and its first updates are dominated by pushing every anchor toward background. Setting the bias to $b=-\log\big((1-\pi)/\pi\big)$ makes every anchor start at $p=\pi$, about the true foreground rate.

**Quality and distributional regression.** Ranking detections by classification confidence alone mixes "is this an object?" with "is this box accurate?". Generalized focal loss (Li et al., 2020) trains the classification score to predict the IoU of the predicted box (a soft target in place of 1) so that one score ranks by localisation quality, and replaces the single regressed coordinate of each box edge by a discrete distribution $S$ over bins $y_0<y_1<\dots$, decoded by its expectation. The **distribution focal loss** for a target $y\in[y_i,y_{i+1}]$ is $-\big[(y_{i+1}-y)\log S_i+(y-y_i)\log S_{i+1}\big]$ (with unit bin width). Its unconstrained minimiser puts mass $y_{i+1}-y$ on bin $i$ and $y-y_i$ on bin $i+1$, whose expectation is exactly $y$, so the loss is consistent for the decoded value while letting the network express ambiguity (an occluded edge yields a flat distribution). D-FINE's fine-grained distribution refinement iterates this across decoder layers, refining offset distributions instead of coordinates.

### Laboratory: containment, the focal gradient and distributional targets

A $2\times2$ box inside a $10\times10$ target had IoU and GIoU both 0.040 and zero gradient with respect to horizontal position, while DIoU was $-0.0050$ with gradient $-0.0300$ toward the centre. The focal gradient matched its formula at $p=0.5$, 0.9 and 0.99 and was 0.597, 0.029 and 0.0003 times the cross-entropy gradient. With $10^5$ anchors and 10 positives, the summed initial cross-entropy was 69,315 at $p=0.5$ (100.0% from negatives to the printed precision) and 1,051 at $p=0.01$. Minimising the distribution focal loss for a target 5.3 over a softmax on 17 bins put masses 0.700 and 0.300 on bins 5 and 6, with expectation 5.3025 after 4,000 gradient steps.

```python
def chapter50_regression_lab():
    import numpy as np
    def ious(p, t):
        ix = max(0.0, min(p[2], t[2]) - max(p[0], t[0])); iy = max(0.0, min(p[3], t[3]) - max(p[1], t[1]))
        inter = ix * iy; ap = (p[2] - p[0]) * (p[3] - p[1]); at = (t[2] - t[0]) * (t[3] - t[1]); union = ap + at - inter
        cw = max(p[2], t[2]) - min(p[0], t[0]); ch = max(p[3], t[3]) - min(p[1], t[1])
        iou = inter / union; giou = iou - (cw * ch - union) / (cw * ch)
        rho2 = ((p[0] + p[2]) / 2 - (t[0] + t[2]) / 2) ** 2 + ((p[1] + p[3]) / 2 - (t[1] + t[3]) / 2) ** 2
        diou = iou - rho2 / (cw ** 2 + ch ** 2)
        return iou, giou, diou
    target = np.array([0.0, 0.0, 10.0, 10.0])
    def grad_center(box, which, h=1e-5):                      # derivative of 1 - metric w.r.t. moving the box in x
        e = np.array([h, 0, h, 0]); return -(ious(box + e, target)[which] - ious(box - e, target)[which]) / (2 * h)
    small = np.array([1.0, 4.0, 3.0, 6.0])                    # inside the target, off-centre
    i, g, d = ious(small, target)
    print(f"contained box: IoU {i:.3f}, GIoU {g:.3f}, DIoU {d:.4f}; d(1-metric)/dx: IoU {abs(grad_center(small, 0)):.1e}, "
          f"GIoU {abs(grad_center(small, 1)):.1e}, DIoU {grad_center(small, 2):+.4f}")
    # Distribution focal loss: minimise -[(y_{i+1}-y) log S_i + (y-y_i) log S_{i+1}] over a softmax on bins 0..16.
    bins = np.arange(17.0); y = 5.3; i0 = int(np.floor(y))
    z = np.zeros(17)
    for _ in range(4000):
        S = np.exp(z - z.max()); S /= S.sum()
        target_dist = np.zeros(17); target_dist[i0] = i0 + 1 - y; target_dist[i0 + 1] = y - i0
        z -= 0.5 * (S - target_dist)
    S = np.exp(z - z.max()); S /= S.sum()
    print(f"distribution focal loss: expectation of the learned distribution {S @ bins:.4f} for target {y}; mass on bins 5,6: {S[5]:.3f}, {S[6]:.3f}")
    # Focal-loss gradient for a positive with p = sigmoid(z): (1-p)^gamma (gamma p log p - (1 - p)).
    for p in (0.5, 0.9, 0.99):
        zz = np.log(p / (1 - p)); h = 1e-6
        fl = lambda z: -(1 - 1 / (1 + np.exp(-z))) ** 2 * np.log(1 / (1 + np.exp(-z)))
        fd = (fl(zz + h) - fl(zz - h)) / (2 * h); formula = (1 - p) ** 2 * (2 * p * np.log(p) - (1 - p))
        print(f"p={p}: focal gradient {fd:+.3e} (formula {formula:+.3e}), cross-entropy gradient {-(1 - p):+.3e}, ratio {fd / -(1 - p):.4f}")
    # Prior initialisation: with 100,000 anchors of which 10 are positive, the initial loss with b=0 vs b=-log((1-pi)/pi).
    n, pos = 100_000, 10
    for pi in (0.5, 0.01):
        b = -np.log((1 - pi) / pi); p0 = 1 / (1 + np.exp(-b))
        loss = -(pos * np.log(p0) + (n - pos) * np.log(1 - p0))
        print(f"initial foreground probability {p0:.2f}: summed cross-entropy {loss:,.0f} (negatives contribute {-(n - pos) * np.log(1 - p0) / loss:.1%})")
chapter50_regression_lab()
```

## Segmentation: what the losses optimise and how to decide

**The Dice gradient.** For the soft Dice loss $1-2I/S$ with $I=\sum_ip_ig_i$ and $S=\sum_ip_i+\sum_ig_i$,

$$
\frac{\partial\mathcal L_{\mathrm{Dice}}}{\partial p_i}=-\frac{2(g_iS-I)}{S^2}.
$$

True negatives ($g_i=0$, $p_i=0$) appear nowhere in $I$ or $S$, so adding any number of easy background pixels leaves the loss unchanged, and each predicted background pixel receives the same positive gradient $2I/S^2$ regardless of how many there are. That is the precise sense in which Dice is "insensitive to class imbalance", in contrast with mean cross-entropy, whose value is diluted by easy negatives. The gradient scales as $1/S$, so for small objects it is large and noisy, which is the practical reason Dice is combined with cross-entropy. The Lovász-softmax loss (Berman, Triki and Blaschko, 2017) optimises the Jaccard index more directly: the Jaccard loss as a function of the set of mispredicted pixels is submodular, and its **Lovász extension**, the tight convex extension of a submodular set function to the unit cube, is piecewise linear and computed by sorting the pixel errors; it gives a convex surrogate for the IoU of each class. Dice semimetric losses (Wang and Blaschko, 2023) extend the soft Dice loss to soft labels, which matters when targets are averaged annotations or distilled probabilities.

**Decisions for overlap metrics.** Training a calibrated model does not settle how to turn probabilities into a mask. Thresholding at 0.5 minimises expected pixel error, not expected Dice. Suppose the pixel posteriors $q_i$ are calibrated and independent. Then among masks of a given size $k$, including the $k$ most probable pixels maximises expected overlap, so the expected-Dice-optimal mask is a top-$k$ set, that is, a threshold. Lipton, Elkan and Narayanaswamy (2014) proved that for F1 (which equals Dice) and calibrated scores, the optimal threshold is half the optimal achievable F1 (in the population limit). For small, uncertain structures the optimal F1 is low, so the optimal threshold is far below 0.5; for large, confident ones it is near 0.5 and the choice hardly matters. The independence assumption is false for real masks, and the result is about expected Dice over the posterior, not about any particular image; it explains why tuning the threshold per structure on validation data is standard in medical segmentation.

**Mask classification.** MaskFormer and Mask2Former (Cheng et al., 2021) treat every segmentation task as predicting a set of $N$ (class, mask) pairs. Each query embedding is mapped to a class distribution (including "no object") and to a mask embedding whose dot product with per-pixel embeddings gives a mask; training uses Hungarian matching with a class-plus-mask cost, as in DETR. Semantic segmentation is recovered by marginalising, $p(c\mid\text{pixel})=\sum_qp_q(c)\thinspace m_q(\text{pixel})$; instance and panoptic outputs keep the queries separate. **Masked attention** restricts each query's cross-attention to the foreground of its current mask prediction, which speeds convergence. The formulation unifies the three tasks in one architecture and loss.

### Laboratory: Dice gradients and expected-Dice decisions

The soft Dice loss of a four-pixel example was 0.2105 before and after adding 10,000 background pixels predicted at zero, while the mean cross-entropy fell from 0.2362 to 0.000094; the analytic gradient matched finite differences. For a small, uncertain object (40 foreground pixels with posteriors drawn from Beta(2,3) among 2,000 background pixels), thresholding at 0.5 gave an expected Dice of 0.185 with 13 pixels, while the best top-$k$ mask, 56 pixels, gave 0.290 at an implied threshold of 0.14, close to half the optimal Dice, as Lipton et al.'s result predicts. For a large, confident object (400 pixels from Beta(8,2)), threshold 0.5 gave 0.819 and the best top-$k$ mask 0.818 at threshold 0.49: the choice did not matter.

```python
def chapter50_dice_lab():
    import numpy as np
    rng = np.random.default_rng(5003)
    # Soft Dice ignores true negatives: adding background pixels predicted at 0 leaves it unchanged; mean CE does not.
    p = np.array([0.9, 0.6, 0.2, 0.1]); g = np.array([1, 1, 0, 0.0])
    dice = lambda p, g: 1 - 2 * (p * g).sum() / (p.sum() + g.sum())
    ce = lambda p, g: -np.mean(g * np.log(np.clip(p, 1e-12, 1)) + (1 - g) * np.log(np.clip(1 - p, 1e-12, 1)))
    p_big = np.r_[p, np.zeros(10000)]; g_big = np.r_[g, np.zeros(10000)]
    print(f"soft Dice loss {dice(p, g):.4f} -> {dice(p_big, g_big):.4f} after adding 10,000 easy negatives; "
          f"mean cross-entropy {ce(p, g):.4f} -> {ce(p_big, g_big):.6f}")
    I, S = (p * g).sum(), p.sum() + g.sum()
    grad = -2 * (g * S - I) / S ** 2
    h = 1e-6; fd = np.array([(dice(p + h * e, g) - dice(p - h * e, g)) / (2 * h) for e in np.eye(4)])
    print("soft Dice gradient (formula vs finite difference):", np.round(grad, 4), np.round(fd, 4))
    # Expected Dice under calibrated, independent pixel posteriors: threshold 0.5 vs the best top-k mask.
    def expected_dice(mask, q, draws=4000):
        G = rng.random((draws, len(q))) < q
        inter = (G & mask).sum(1); denom = G.sum(1) + mask.sum()
        return np.mean(np.where(denom > 0, 2 * inter / np.maximum(denom, 1), 1.0))
    for name, q in (("small, uncertain object", np.r_[rng.beta(2, 3, 40), rng.beta(1, 30, 2000)]),
                    ("large, confident object", np.r_[rng.beta(8, 2, 400), rng.beta(1, 30, 2000)])):
        order = np.argsort(-q); best_k, best = 0, -1.0
        for kk in range(2, 600, 2):
            m = np.zeros(len(q), bool); m[order[:kk]] = True; v = expected_dice(m, q, 1500)
            if v > best: best, best_k = v, kk
        m_best = np.zeros(len(q), bool); m_best[order[:best_k]] = True
        thr_best = q[order[best_k - 1]]
        print(f"{name}: expected Dice at threshold 0.5 {expected_dice(q > 0.5, q):.3f} ({int((q > 0.5).sum())} pixels); "
              f"best top-k {expected_dice(m_best, q):.3f} ({best_k} pixels, implied threshold {thr_best:.2f})")
chapter50_dice_lab()
```

## Open-vocabulary, promptable and concept segmentation

A closed-set detector's last layer is a matrix of class weights. **Open-vocabulary detection** replaces that matrix by text embeddings of class names, so a region is classified by its similarity to the embedding of any phrase. OWL-ViT (Minderer et al., 2022) transfers a contrastively pretrained image–text model to detection with minimal changes: each output token of a ViT image encoder predicts a box and an embedding, the embedding is compared with text-encoder embeddings of the queries, and the model is fine-tuned end to end on detection data; the authors found that more image-level pretraining and larger models gave consistent gains (from the abstract). Grounding DINO (Liu et al., 2023) fuses language into a DETR-style detector at three points (a feature enhancer, language-guided query selection and a cross-modality decoder) and is pretrained on grounding data, so prompts can be category names or referring expressions. YOLO-World (Cheng et al., 2024) brings vision–language fusion and a region–text contrastive loss to a real-time YOLO detector. The mechanism shared by all three is region–text contrastive alignment (Chapter 26), and their characteristic failure is the same as CLIP's: phrases that are rare or compositional in the pretraining data, and hard negatives that are visually similar to the prompt. Evaluation therefore separates frequent and rare categories (for example rare-class AP on LVIS) and reports zero-shot transfer to new domains, where RF-DETR's results above suggest that a small detector fine-tuned on the target domain can still beat a large open-vocabulary one.

**From promptable to concept segmentation.** SAM, described above, segments the object indicated by a point, box or mask. SAM 2 (Ravi et al., 2024) extends it to video with a streaming memory of past frames and predictions, reporting better video accuracy with three times fewer interactions and image segmentation six times faster than SAM (from the abstract). SAM 3 (Carion et al., 2025) changes the task: given a **concept prompt**, a short noun phrase such as "yellow school bus" or image exemplars, it must return masks and identities for *all* matching instances in an image or video. According to its abstract, it was trained with a data engine that produced 4 million unique concept labels including hard negatives, combines an image-level detector with a memory-based video tracker on a shared backbone, and decouples recognition from localisation with a **presence head**; the authors report doubling the accuracy of existing systems on promptable concept segmentation. The presence head addresses a structural problem of query-based detectors under open vocabularies: each query must otherwise decide both whether the concept appears anywhere in the image and whether it is at that query's location, and a single global presence score that multiplies the per-query scores separates the two decisions, which matters most for hard negatives (prompts for concepts that are absent). This interpretation is ours, offered as the mechanism the design targets.

## Multi-object tracking: association and its metrics

Tracking by detection predicts each track forward (a Kalman filter on box state, Chapter 48), builds a cost between predicted tracks and new detections from IoU and appearance-embedding distance, **gates** implausible pairs (for example, a Mahalanobis distance above a chi-square quantile), and solves the assignment with the Hungarian algorithm. ByteTrack (Zhang et al., 2021) observed that discarding low-score detections throws away occluded objects and fragments trajectories, and associates them in a second stage with the tracks left unmatched by high-score detections, using their similarity to tracks to separate true objects from background (from the abstract). Chapter 154 develops tracking of people in depth, and Chapter 156 the real-time systems that run it.

The metrics weight errors differently, and a model can win on one and lose on the other. **MOTA** (Bernardin and Stiefelhagen, 2008) is $1-(\mathrm{FN}+\mathrm{FP}+\mathrm{IDSW})/\mathrm{GT}$, summed over frames, where an identity switch counts once at the frame where it happens. Because detection errors accrue every frame and an identity error only once, MOTA is dominated by detection. IDF1 instead matches whole trajectories and scores identity consistency. **HOTA** (Luiten et al., 2020) balances the two: for a localisation threshold $\alpha$, detection accuracy is $\mathrm{DetA}=\vert\mathrm{TP}\vert/(\vert\mathrm{TP}\vert+\vert\mathrm{FN}\vert+\vert\mathrm{FP}\vert)$; for each true positive $c$ pairing ground-truth track $g$ with predicted identity $p$, the association score is $\mathcal A(c)=\vert\mathrm{TPA}\vert/(\vert\mathrm{TPA}\vert+\vert\mathrm{FNA}\vert+\vert\mathrm{FPA}\vert)$, counting matches between $g$ and $p$ over the whole sequence against detections of $g$ not matched to $p$ and detections labelled $p$ not matched to $g$; $\mathrm{AssA}$ averages $\mathcal A$ over true positives; and $\mathrm{HOTA}_\alpha=\sqrt{\mathrm{DetA}\cdot\mathrm{AssA}}$, averaged over $\alpha$. The geometric mean means neither component can be traded away.

### Laboratory: MOTA and HOTA disagree

Two ground-truth tracks were followed for 20 frames. A tracker that detected every object but swapped the two identities halfway (one swap, two ID switches) scored MOTA 0.950 but HOTA 0.577 (DetA 1.000, AssA 0.333). A tracker that missed 30% of detections but never confused identities scored MOTA 0.650 and HOTA 0.658 (DetA 0.650, AssA 0.665). MOTA ranks the first tracker far ahead; HOTA ranks the second slightly ahead, because half of the first tracker's trajectory carries the wrong identity.

```python
def chapter50_tracking_metrics_lab():
    import numpy as np
    from collections import Counter
    # Two ground-truth tracks over 20 frames; matches between ground truth and predictions are given (IoU above threshold).
    frames = 20; gts = ["A", "B"]
    def tracker_switch():                      # detects everything; predicted IDs swap halfway through
        return {(t, g): (("1" if g == "A" else "2") if t < 10 else ("2" if g == "A" else "1")) for t in range(frames) for g in gts}
    def tracker_misses():                      # misses 30% of detections, never confuses identities
        rng = np.random.default_rng(5004)
        return {(t, g): ("1" if g == "A" else "2") for t in range(frames) for g in gts if rng.random() > 0.3}
    def metrics(match, fp=0):
        n_gt = frames * len(gts); tp = len(match); fn = n_gt - tp
        idsw = 0
        for g in gts:
            prev = None
            for t in range(frames):
                if (t, g) in match:
                    if prev is not None and match[(t, g)] != prev: idsw += 1
                    prev = match[(t, g)]
        mota = 1 - (fn + fp + idsw) / n_gt
        det_a = tp / (tp + fn + fp)
        pair_count = Counter((g, p) for (t, g), p in match.items())
        gt_count = {g: frames for g in gts}
        pr_count = Counter(match.values())
        ass = [pair_count[(g, p)] / (gt_count[g] + pr_count[p] - pair_count[(g, p)]) for (t, g), p in match.items()]
        ass_a = np.mean(ass)
        return mota, det_a, ass_a, np.sqrt(det_a * ass_a), idsw
    for name, m in (("one identity switch, no misses", tracker_switch()), ("30% misses, no switches", tracker_misses())):
        mota, det_a, ass_a, hota, idsw = metrics(m)
        print(f"{name}: MOTA {mota:.3f} (ID switches {idsw}); DetA {det_a:.3f}, AssA {ass_a:.3f}, HOTA {hota:.3f}")
chapter50_tracking_metrics_lab()
```

## Research state, 2024–2026

Detection has converged on end-to-end, NMS-free designs. Convolutional detectors (YOLOv10's dual assignments) and transformer detectors (RT-DETR, D-FINE, RF-DETR) both train with one-to-one matching for inference and add one-to-many supervision during training, and the leading real-time models report above 60 COCO AP. Box regression has moved from coordinates to distributions over edge offsets. Backbones are increasingly large self-supervised encoders: DINOv3 (Siméoni et al., 2025) scales data and model size and introduces "Gram anchoring" to stop dense feature maps from degrading during long training, reporting dense features that surpass specialised models across tasks without fine-tuning (from the abstract; Chapter 25 discusses the method). Segmentation has moved from promptable to concept-level prompts (SAM 3), and open-vocabulary detectors are standard components of data engines that label new categories. Two cautions are standard in interviews. Results on COCO do not transfer automatically to new domains; benchmarks such as Roboflow100-VL were built to measure that. And the gains of large pretrained models are partly gains of training data; a fair comparison holds the data, resolution and training schedule fixed.

## Implementation laboratory

```python
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, torchvision
from torchvision.ops import box_iou, generalized_box_iou, nms
from scipy.optimize import linear_sum_assignment
torch.manual_seed(0); dev = "cuda" if torch.cuda.is_available() else "cpu"
if dev == "cpu": torch.set_num_threads(2)
print("vision laboratory device:", dev)

def rand_boxes(n, size=100.):
    xy = torch.rand(n, 2) * size; wh = torch.rand(n, 2) * 40 + 5; return torch.cat([xy, xy + wh], 1)
def iou(a, b):                                                                    # pairwise IoU, (n,4) x (m,4)
    lt = torch.maximum(a[:, None, :2], b[None, :, :2]); rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1); area = lambda x: (x[:, 2:] - x[:, :2]).prod(-1)
    union = area(a)[:, None] + area(b)[None] - inter; return inter / union, union
def giou(a, b):
    i, union = iou(a, b)
    lt = torch.minimum(a[:, None, :2], b[None, :, :2]); rb = torch.maximum(a[:, None, 2:], b[None, :, 2:]); C = (rb - lt).prod(-1)
    return i - (C - union) / C
A, B = rand_boxes(50), rand_boxes(40)
print(f"IoU vs torchvision {(iou(A, B)[0] - box_iou(A, B)).abs().max():.1e}; GIoU vs torchvision {(giou(A, B) - generalized_box_iou(A, B)).abs().max():.1e}")
far = torch.tensor([[0., 0, 10, 10]]); boxes = torch.tensor([[20., 0, 30, 10], [60., 0, 70, 10]])
print("disjoint boxes: IoU", iou(far, boxes)[0].tolist(), "GIoU", giou(far, boxes).tolist(), "(GIoU decreases with distance)")

# Box encoding / decoding round trip.
def encode(b, a):
    cx, cy, w, h = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    ax, ay, aw, ah = (a[:, 0] + a[:, 2]) / 2, (a[:, 1] + a[:, 3]) / 2, a[:, 2] - a[:, 0], a[:, 3] - a[:, 1]
    return torch.stack([(cx - ax) / aw, (cy - ay) / ah, torch.log(w / aw), torch.log(h / ah)], 1)
def decode(t, a):
    ax, ay, aw, ah = (a[:, 0] + a[:, 2]) / 2, (a[:, 1] + a[:, 3]) / 2, a[:, 2] - a[:, 0], a[:, 3] - a[:, 1]
    cx, cy, w, h = t[:, 0] * aw + ax, t[:, 1] * ah + ay, aw * t[:, 2].exp(), ah * t[:, 3].exp()
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
anc = rand_boxes(50); print("box encode/decode round-trip error:", (decode(encode(A, anc), anc) - A).abs().max().item())

# Greedy NMS vs torchvision.
def greedy_nms(b, s, thr):
    order = s.argsort(descending=True); keep = []
    while len(order):
        i = order[0]; keep.append(int(i))
        if len(order) == 1: break
        order = order[1:][iou(b[i:i + 1], b[order[1:]])[0][0] <= thr]
    return keep
S = torch.rand(50)
print("greedy NMS equals torchvision.ops.nms:", greedy_nms(A, S, 0.5) == nms(A, S, 0.5).tolist())

# Focal loss: relative weight of easy vs hard examples.
for p in (0.99, 0.9, 0.5, 0.1):
    print(f"p_t={p:4.2f}: CE {-np.log(p):.4f}, focal(gamma=2) {-(1 - p) ** 2 * np.log(p):.6f}, ratio {(1 - p) ** 2:.4f}")

# Hungarian matching (DETR) vs brute force over permutations for a small case.
import itertools
cost = torch.rand(5, 3)                                                             # 5 queries x 3 ground-truth objects
r, c = linear_sum_assignment(cost.T.numpy())                                       # ground truth -> query
best = min(itertools.permutations(range(5), 3), key=lambda q: sum(cost[q[g], g] for g in range(3)))
print("Hungarian:", [int(x) for x in c], "brute force:", list(best), "| cost", cost[c, r].sum().item(), "vs", sum(cost[best[g], g] for g in range(3)).item())

# Average precision (all-point interpolation) for one class.
def average_precision(scores, is_tp, n_gt):
    o = np.argsort(-scores); tp = np.cumsum(is_tp[o]); fp = np.cumsum(~is_tp[o])
    rec, prec = tp / n_gt, tp / (tp + fp)
    mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[0], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1): mpre[i] = max(mpre[i], mpre[i + 1])       # monotone envelope
    idx = np.where(mrec[1:] != mrec[:-1])[0]; return np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])
sc = np.array([0.95, 0.9, 0.8, 0.7, 0.6, 0.5]); tpv = np.array([True, False, True, True, False, True])
print("AP with 5 ground-truth objects:", round(average_precision(sc, tpv, 5), 4),
      "(hand computation: 1*0.2 + 0.75*0.2 + 0.75*0.2 + 0.667*0.2 = 0.6333)")

# ViT patch embedding is a convolution with kernel = stride = patch size.
img = torch.randn(2, 3, 32, 32); conv = nn.Conv2d(3, 64, 8, 8)
patches = img.unfold(2, 8, 8).unfold(3, 8, 8).permute(0, 2, 3, 1, 4, 5).reshape(2, 16, 3 * 64)
lin = patches @ conv.weight.reshape(64, -1).T + conv.bias
print("patchify+linear vs conv:", (lin - conv(img).flatten(2).transpose(1, 2)).abs().max().item())

# Tiny U-Net on synthetic segmentation (one small noisy disc per image, about 2% foreground), CE vs CE+Dice.
def make_batch(n, H=64):
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(H), indexing="ij")
    c = torch.rand(n, 2) * (H - 16) + 8; r = torch.rand(n) * 4 + 3
    m = (((yy[None] - c[:, 0, None, None]) ** 2 + (xx[None] - c[:, 1, None, None]) ** 2) < r[:, None, None] ** 2).float()
    return (m + 0.8 * torch.randn(n, H, H))[:, None].to(dev), m.long().to(dev)
class UNet(nn.Module):
    def __init__(s, c=16):
        super().__init__(); blk = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1), nn.ReLU())
        s.e1, s.e2, s.b = blk(1, c), blk(c, 2 * c), blk(2 * c, 4 * c)
        s.u2, s.d2 = nn.ConvTranspose2d(4 * c, 2 * c, 2, 2), blk(4 * c, 2 * c)
        s.u1, s.d1 = nn.ConvTranspose2d(2 * c, c, 2, 2), blk(2 * c, c); s.out = nn.Conv2d(c, 2, 1)
    def forward(s, x):
        e1 = s.e1(x); e2 = s.e2(F.max_pool2d(e1, 2)); b = s.b(F.max_pool2d(e2, 2))
        d2 = s.d2(torch.cat([s.u2(b), e2], 1)); d1 = s.d1(torch.cat([s.u1(d2), e1], 1)); return s.out(d1)
def dice_loss(logits, y, eps=1.0):
    p = logits.softmax(1)[:, 1]; g = (y == 1).float()
    return 1 - (2 * (p * g).sum() + eps) / (p.sum() + g.sum() + eps)
xte, yte = make_batch(256)
for use_dice in (False, True):
    torch.manual_seed(0); net = UNet().to(dev); opt = torch.optim.Adam(net.parameters(), 1e-3)
    for step in range(300):
        x, y = make_batch(32); out = net(x); loss = F.cross_entropy(out, y) + (dice_loss(out, y) if use_dice else 0)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): pred = net(xte).argmax(1)
    inter = ((pred == 1) & (yte == 1)).sum().item(); union = ((pred == 1) | (yte == 1)).sum().item()
    print(f"U-Net {'CE+Dice' if use_dice else 'CE     '}: foreground IoU {inter / union:.3f} (foreground fraction {yte.float().mean().item():.3f})")
```

**Measured results.** The IoU and GIoU implementations matched torchvision exactly. For two disjoint boxes, IoU was 0 for both, while GIoU was $-0.33$ for the nearer and $-0.71$ for the farther, which gives the gradient signal IoU lacks. Box encoding and decoding round-tripped to float32 rounding, and greedy NMS returned the same indices as `torchvision.ops.nms`. The focal-loss table reproduced the down-weighting factors $(1-p_t)^2$: $10^{-4}$ at $p_t=0.99$ and 0.25 at $0.5$. The Hungarian assignment matched brute-force search over all injective assignments. The AP routine returned 0.6333, equal to the hand computation. The patchify-plus-linear embedding matched the strided convolution to $10^{-6}$. In the CPU rerun, the U-Net reached a foreground IoU of 0.856 with cross-entropy and 0.854 with cross-entropy plus Dice on held-out images with about 2% foreground, after 300 steps. In this easy synthetic task, adding Dice made no difference, so the advantage described above for small structures is not demonstrated here. It typically appears with severe imbalance, many classes, or thin structures, and it depends on the training length.

## Interview questions with model answers

**"Why regress $\log(w/w_a)$ instead of $w$?"** It keeps widths positive after decoding, makes errors relative to the anchor's scale, and treats over- and under-estimation by the same factor symmetrically.

**"What problem does focal loss solve?"** Dense detectors see vastly more easy negatives than positives. The factor $(1-p_t)^\gamma$ shrinks the loss of well-classified examples, so training focuses on hard ones. Initializing the foreground bias to a low prior avoids early instability.

**"How does DETR avoid NMS?"** It predicts a fixed set of outputs and trains with a one-to-one Hungarian matching to the ground truth, so a duplicate prediction is matched to "no object" and penalized. The model learns to produce at most one prediction per object.

**"Explain COCO mAP."** For each class and IoU threshold from 0.5 to 0.95, compute the area under the interpolated precision–recall curve of confidence-ranked detections matched greedily to unmatched ground truths. Average over classes and thresholds.

**"Dice or cross-entropy for segmentation of small structures?"** Cross-entropy is dominated by the background when the foreground is tiny. Dice normalizes by object size and directly targets overlap, but its gradients are noisier. A combination is usually best.

**"Why does U-Net have skip connections?"** The encoder's downsampling discards spatial detail needed for precise boundaries. Skip connections give the decoder high-resolution features at each scale, while the bottleneck provides context.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Vision interviews for applied and robotics roles often include implementing a box utility live and reasoning about the cost of resolution.

**Q1 (math). "Implement IoU and non-maximum suppression. What is the complexity, and what goes wrong with crowded scenes?"** For boxes $(x_1,y_1,x_2,y_2)$, the intersection has width $\max(0,\min(x_2,x_2')-\max(x_1,x_1'))$ and similarly for height, and $\mathrm{IoU}=\vert A\cap B\vert/(\vert A\vert+\vert B\vert-\vert A\cap B\vert)$. Greedy NMS sorts detections by score, keeps the best, removes all remaining boxes with IoU above a threshold (often $0.5$) with it, and repeats; with $n$ boxes it costs $O(n^2)$ IoU computations in the worst case, usually much less, and is vectorized on GPUs. In crowded scenes, two true objects that overlap heavily (pedestrians in a crowd) are suppressed into one detection, so recall drops; soft-NMS decays the scores of overlapping boxes instead of removing them, and set-prediction detectors such as DETR avoid NMS altogether (the short questions above). The laboratory implements both functions and shows the crowded-scene failure.

**Q2 (math). "Why use a generalized IoU loss instead of $1-\mathrm{IoU}$?"** When a predicted box does not overlap the target, IoU is zero whatever the distance between them, so $1-\mathrm{IoU}$ has zero gradient and cannot pull the prediction towards the target. GIoU subtracts a penalty based on the smallest enclosing box $C$: $\mathrm{GIoU}=\mathrm{IoU}-\vert C\setminus(A\cup B)\vert/\vert C\vert$, which lies in $(-1,1]$ and decreases as non-overlapping boxes move apart, providing a gradient (Rezatofighi et al., 2019). DIoU and CIoU add penalties on the distance between centres and on aspect-ratio differences, which converge faster. These losses are scale-invariant, unlike $\ell_1$ or $\ell_2$ losses on coordinates, which weight errors on large boxes more than on small ones; detectors often combine an IoU-type loss with $\ell_1$ regression, as DETR does.

**Q3 (stats). "Explain the difference between AP50 and COCO's AP, and what a detector that improves AP50 but not AP has done."** Average precision is the area under the precision–recall curve for one class, with detections counted as true positives if their IoU with an unmatched ground-truth box exceeds a threshold. AP50 uses the threshold $0.5$; COCO's primary metric averages AP over ten thresholds from $0.5$ to $0.95$ in steps of $0.05$, then over classes. A detector that improves AP50 but not the averaged AP finds more objects roughly but does not localize them more precisely, since precise localization is what high thresholds reward. Other pitfalls: AP is computed per class and averaged, so rare classes count as much as frequent ones; COCO also reports AP for small, medium, and large objects, which often reveals that gains come from large objects; and the maximum number of detections per image (100 in COCO) affects results for crowded images.

**Q4 (math). "How does the cost of a Vision Transformer scale with image resolution, and how do you fine-tune at a higher resolution?"** With patch size $p$, an image of size $H\times W$ yields $HW/p^2$ tokens: $196$ for $224\times224$ with $p=16$, and $576$ for $384\times384$. The linear layers' cost grows linearly in the number of tokens and attention's quadratically, so going from 224 to 384 pixels multiplies the MLP and projection cost by about $2.9$ and the attention-score cost by about $8.6$. Learned absolute position embeddings exist only for the pre-training grid, so fine-tuning at higher resolution interpolates them bicubically in two dimensions, which works well in practice (Dosovitskiy et al., 2021; Touvron et al., 2019, found that fine-tuning at a higher resolution than pre-training improves accuracy). Hierarchical models (Swin) with windowed attention, and convolutional stems, keep the cost closer to linear for dense prediction at high resolution.

**Q5 (debugging). "After adding random crops and flips, your detector's accuracy dropped. What might be wrong?"** The bounding boxes may not be transformed consistently with the image: a horizontal flip must map $x_1\to W-x_2$ and $x_2\to W-x_1$, crops must shift and clip boxes and remove those that fall mostly outside the crop, and resizing must scale coordinates. A common bug is flipping the image and the boxes with different random draws, or forgetting to swap $x_1$ and $x_2$, producing boxes with negative width. Some classes are not flip-invariant (text, left and right road signs, laterality in medical images), and a flipped "turn left" sign is a "turn right" sign. Visualize augmented samples with their boxes before training; it takes minutes and catches most of these errors. The same discipline applies to segmentation masks and keypoints, where flips also require swapping left and right keypoint labels.

**Q6 (depth). "How can you adapt a classifier to a new domain at test time without labels?"** Test-time adaptation methods use the unlabelled test stream. The simplest re-estimates batch-normalization statistics on test batches, which corrects much of the covariate shift caused by changes in image statistics such as weather, sensor, or compression (Schneider et al., 2020). TENT (Wang et al., 2021) additionally updates the normalization layers' affine parameters to minimize the entropy of predictions on test batches. These methods can fail badly: entropy minimization can collapse to confident wrong predictions, adaptation with small or class-imbalanced test batches estimates statistics poorly, and continual adaptation over a changing stream can drift. They also change model behaviour in deployment without labels to check it, so they need monitoring and a way to reset. For safety-critical systems, detecting the shift and falling back to a conservative behaviour may be preferable to adapting silently.

**Q7 (math). "A classifier trained on long-tailed data has almost no recall on rare classes, and you are evaluated on balanced accuracy. Derive the fix."** Balanced accuracy is accuracy under equal class priors, whose Bayes rule is $\arg\max_yp(x\mid y)=\arg\max_yp(y\mid x)/\pi_y$. A cross-entropy model estimates $p(y\mid x)$ under the training priors, so subtract $\log\pi_y$ from its logits at test time, or train with logits shifted by $+\log\pi_y$ so that the raw logits already estimate the balanced rule. In the laboratory, balanced accuracy rose from 0.426 to 0.704, the Bayes-optimal value, and over-correcting with $1.5\log\pi_y$ lowered it to 0.609. Loss reweighting targets the same rule with higher variance. The fix assumes $p(x\mid y)$ does not change between training and test; it does not help a representation that cannot separate rare classes.

**Q8 (depth). "Why do YOLO-style detectors need NMS while DETR does not, and can a convolutional detector be NMS-free?"** NMS removes duplicates, and duplicates are trained in: one-to-many assignment (IoU thresholds, ATSS, OTA) makes several neighbouring predictions positive for each object, so all of them fire at test time. DETR's Hungarian matching trains exactly one prediction per object and the rest as "no object", and the decoder's self-attention between queries lets them coordinate which one responds. A convolutional head can be trained one-to-one, but its neighbouring outputs have little way to know what the others predict, and one-to-one supervision is sparse; YOLOv10 resolves this with dual heads, one-to-many for training signal and one-to-one for inference, under a consistent matching metric. The trade-offs are slower convergence for one-to-one training (mitigated by denoising queries and auxiliary one-to-many heads) against removing a hand-tuned, latency-adding post-processing step that fails in crowds.

**Q9 (math). "Your GIoU loss stops improving predicted boxes that lie inside their targets. Why?"** When the prediction is contained in the target, the smallest enclosing box is the target, which equals the union, so the GIoU penalty is zero and GIoU equals IoU. IoU is then the ratio of the two areas, which does not change when the small box moves, so the gradient with respect to its position is zero; the laboratory measured exactly zero for both. DIoU's centre-distance term $\rho^2/c^2$ keeps a gradient toward the target centre (here $-0.03$ per pixel), and an additional $\ell_1$ loss on coordinates does the same. The width and height gradients of IoU do not vanish in containment, so the box still grows, but its position is unconstrained until it touches the target's boundary.

**Q10 (stats). "Your segmentation network is well calibrated. How should you threshold it to maximise Dice?"** Not at 0.5, which minimises expected pixel error. With calibrated, independent pixel posteriors, the expected-Dice-optimal mask takes the most probable pixels, so it is a threshold, and for F1 (equal to Dice) Lipton et al. proved the optimal threshold is half the best achievable score. For a small, uncertain lesion with optimal expected Dice around 0.29, the threshold should be near 0.14; the laboratory measured expected Dice 0.185 at threshold 0.5 against 0.290 at the optimum. For large, confident structures the choice hardly matters. In practice, tune the threshold per class on validation data, and check that calibration holds on the deployment distribution.

**Q11 (debugging). "MOTA went up after a detector upgrade, but users report more identity swaps. How can both be true?"** MOTA counts misses and false positives every frame but an identity switch once, so a better detector raises MOTA even if association gets worse. HOTA's association accuracy averages, over every true positive, the fraction of its track's detections that carry the same predicted identity, so a swap halfway along a track costs half of that track's association score. In the laboratory, a tracker with perfect detection and one swap scored MOTA 0.950 and HOTA 0.577, while one with 30% misses and no swaps scored 0.650 and 0.658. Report DetA and AssA separately, and IDF1, and look at swaps near occlusions, where appearance embeddings and gating decide.

```python
# Checks for the interview answers of this section.
import numpy as np, torch
def iou(a, b):
    ix = np.maximum(0, np.minimum(a[2], b[:, 2]) - np.maximum(a[0], b[:, 0])); iy = np.maximum(0, np.minimum(a[3], b[:, 3]) - np.maximum(a[1], b[:, 1]))
    inter = ix * iy; area = lambda r: (r[..., 2] - r[..., 0]) * (r[..., 3] - r[..., 1]); return inter / (area(a) + area(b) - inter)
def nms(boxes, scores, thr=0.5):
    order = np.argsort(-scores); keep = []
    while order.size:
        i = order[0]; keep.append(int(i)); rest = order[1:]; order = rest[iou(boxes[i], boxes[rest]) <= thr]
    return keep

# Q1: NMS keeps one box per isolated object, but merges two heavily overlapping true objects.
boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60], [20, 0, 30, 10], [22, 0, 32, 10]], float)
scores = np.array([0.9, 0.8, 0.7, 0.95, 0.85])      # boxes 3 and 4 are two different people standing close together
print("Q1 IoU of boxes 3 and 4:", round(float(iou(boxes[3], boxes[4:5])[0]), 3), " kept by NMS at 0.5:", nms(boxes, scores))

# Q2: IoU is zero for disjoint boxes regardless of distance; GIoU decreases with distance and has a gradient.
def giou(p, t):
    ix = torch.clamp(torch.min(p[2], t[2]) - torch.max(p[0], t[0]), min=0); iy = torch.clamp(torch.min(p[3], t[3]) - torch.max(p[1], t[1]), min=0)
    inter = ix * iy; ap = (p[2] - p[0]) * (p[3] - p[1]); at = (t[2] - t[0]) * (t[3] - t[1]); union = ap + at - inter
    cw = torch.max(p[2], t[2]) - torch.min(p[0], t[0]); ch = torch.max(p[3], t[3]) - torch.min(p[1], t[1]); C = cw * ch
    return inter / union, inter / union - (C - union) / C
t = torch.tensor([0.0, 0.0, 1.0, 1.0])
for shift in (2.0, 5.0):
    p = torch.tensor([shift, 0.0, shift + 1, 1.0], requires_grad=True); i_, g_ = giou(p, t); (1 - g_).backward()
    print(f"Q2 shift {shift}: IoU {i_.item():.2f}, GIoU {g_.item():.3f}, gradient on x1 {p.grad[0].item():+.3f}")

# Q4: token counts and cost ratios.
for r in (224, 384):
    print(f"Q4 {r}px, patch 16: {(r // 16) ** 2} tokens")
print("Q4 cost ratios 384 vs 224: linear", round(576 / 196, 2), " attention", round((576 / 196) ** 2, 2))

# Q5: a correct horizontal flip of a box.
W = 100; box = np.array([10, 20, 30, 40]); flipped = np.array([W - box[2], box[1], W - box[0], box[3]])
print("Q5 flipped box:", flipped.tolist(), " width stays positive:", flipped[2] - flipped[0] > 0)
```

## Exercises

**Exercise 50.1.** Compute the IoU of boxes $[0,0,2,2]$ and $[1,1,3,3]$, and their GIoU.

*Solution.* The intersection is 1, and the union is $4+4-1=7$, so IoU is $1/7\approx0.143$. The enclosing box is $[0,0,3,3]$ with area 9, so GIoU is $1/7-(9-7)/9=0.143-0.222=-0.079$.

**Exercise 50.2.** Under focal loss with $\gamma=2$, by what factor is a background example with $p_t=0.999$ down-weighted relative to cross-entropy?

*Solution.* $(1-0.999)^2=10^{-6}$.

**Exercise 50.3.** Detections sorted by score are TP, FP, TP, and there are 2 ground truths. Compute AP.

*Solution.* Precision and recall after each detection are $(1,0.5)$, $(0.5,0.5)$, and $(0.667,1.0)$. The interpolated precision is 1 at recall up to 0.5 and 0.667 at recall from 0.5 to 1. AP is $0.5\cdot1+0.5\cdot0.667=0.833$.

**Exercise 50.4.** Why is RoIAlign better than RoIPool for small objects?

*Solution.* RoIPool rounds proposal coordinates and bin boundaries to the feature-map grid, which misaligns features by up to a stride (for example 16 pixels), a large fraction of a small object. RoIAlign samples features bilinearly at exact positions.

**Exercise 50.5.** A binary classifier is trained with priors 0.99 and 0.01. By how much must the rare class's logit be raised to obtain the balanced-error rule?

*Solution.* Subtract $\log\pi_y$ from each logit: the difference between the two shifts is $\log(0.99/0.01)=\log99\approx4.60$ in favour of the rare class.

**Exercise 50.6.** With label smoothing $\epsilon=0.1$ and $K=1000$ classes, what logit gap does cross-entropy drive toward?

*Solution.* $\log\big((1-\epsilon+\epsilon/K)/(\epsilon/K)\big)=\log(0.9001/0.0001)=\log9001\approx9.11$.

**Exercise 50.7.** What bias initialises a sigmoid classifier at foreground probability $\pi=0.01$?

*Solution.* $b=-\log\big((1-\pi)/\pi\big)=-\log99\approx-4.60$.

**Exercise 50.8.** A tracker has DetA 0.8 and AssA 0.5 at every localisation threshold. What is its HOTA, and how much would doubling AssA to 1.0 raise it compared with raising DetA to 1.0?

*Solution.* $\sqrt{0.4}\approx0.632$. With AssA 1.0 it becomes $\sqrt{0.8}\approx0.894$; with DetA 1.0, $\sqrt{0.5}\approx0.707$. The geometric mean rewards fixing the weaker component.

## Fundamentals and follow-up

### Intersection over union

**Fundamentals.** A predicted mask has area 12 and the target has area 10. They overlap on 6 pixels. Find their intersection over union.

**Follow-up.** Two equally confident predicted masks each overlap the same target at intersection over union above the threshold. In a one-to-one evaluation, what can happen to precision and recall if both predictions are kept?

### Worked solutions

**Fundamentals.** The union contains $12+10-6=16$ pixels. The intersection-over-union score is $6/16=0.375$.

**Follow-up.** Only one mask can match the target. Keeping both produces one true positive and one false positive, so precision is $1/2$ and recall for that one target is 1. Removing the duplicate would give precision 1 at the same recall, provided the retained mask still matches.

## Further reading

Ren et al., "Faster R-CNN" (NeurIPS 2015). Lin et al., "Feature pyramid networks" (CVPR 2017) and "Focal loss for dense object detection" (ICCV 2017). He et al., "Mask R-CNN" (ICCV 2017). Redmon et al., "YOLO" (CVPR 2016). Tian et al., "FCOS" (ICCV 2019). Carion et al., "End-to-end object detection with Transformers" (ECCV 2020). Zhu et al., "Deformable DETR" (ICLR 2021). Rezatofighi et al., "Generalized IoU" (CVPR 2019). Ronneberger, Fischer, and Brox, "U-Net" (MICCAI 2015). Chen et al., "DeepLab" (TPAMI 2018). Kirillov et al., "Panoptic segmentation" (CVPR 2019) and "Segment Anything" (ICCV 2023). Cheng et al., "Mask2Former" (CVPR 2022). Dosovitskiy et al., "An image is worth 16x16 words" (ICLR 2021). Liu et al., "Swin Transformer" (ICCV 2021). Oquab et al., "DINOv2" (2024). Wightman, Touvron, and Jégou, "ResNet strikes back" (2021). Bewley et al., "SORT" (2016). Menon et al., "Long-tail learning via logit adjustment" ([arXiv:2007.07314](https://arxiv.org/abs/2007.07314)). Cui et al., class-balanced loss ([arXiv:1901.05555](https://arxiv.org/abs/1901.05555)). Müller, Kornblith and Hinton, "When does label smoothing help?" ([arXiv:1906.02629](https://arxiv.org/abs/1906.02629)). Zhang et al., mixup ([arXiv:1710.09412](https://arxiv.org/abs/1710.09412)). Zhang et al., ATSS ([arXiv:1912.02424](https://arxiv.org/abs/1912.02424)). Ge et al., OTA ([arXiv:2103.14259](https://arxiv.org/abs/2103.14259)). Cuturi, "Sinkhorn distances" ([arXiv:1306.0895](https://arxiv.org/abs/1306.0895)). Sun et al., "Rethinking transformer-based set prediction" ([arXiv:2011.10881](https://arxiv.org/abs/2011.10881)). Zhang et al., DINO-DETR ([arXiv:2203.03605](https://arxiv.org/abs/2203.03605)). Zong et al., Co-DETR ([arXiv:2211.12860](https://arxiv.org/abs/2211.12860)). Chen et al., Group DETR ([arXiv:2207.13085](https://arxiv.org/abs/2207.13085)). Zhao et al., RT-DETR ([arXiv:2304.08069](https://arxiv.org/abs/2304.08069)). Wang et al., YOLOv10 ([arXiv:2405.14458](https://arxiv.org/abs/2405.14458)). Peng et al., D-FINE ([arXiv:2410.13842](https://arxiv.org/abs/2410.13842)). Robinson et al., RF-DETR ([arXiv:2511.09554](https://arxiv.org/abs/2511.09554)). Zheng et al., DIoU and CIoU ([arXiv:1911.08287](https://arxiv.org/abs/1911.08287)). Li et al., generalized focal loss ([arXiv:2006.04388](https://arxiv.org/abs/2006.04388)). Berman, Triki and Blaschko, Lovász-softmax ([arXiv:1705.08790](https://arxiv.org/abs/1705.08790)). Wang and Blaschko, Dice semimetric losses ([arXiv:2303.16296](https://arxiv.org/abs/2303.16296)). Lipton, Elkan and Narayanaswamy, "Thresholding classifiers to maximize F1 score" ([arXiv:1402.1892](https://arxiv.org/abs/1402.1892)). Minderer et al., OWL-ViT ([arXiv:2205.06230](https://arxiv.org/abs/2205.06230)). Liu et al., Grounding DINO ([arXiv:2303.05499](https://arxiv.org/abs/2303.05499)). Cheng et al., YOLO-World ([arXiv:2401.17270](https://arxiv.org/abs/2401.17270)). Ravi et al., SAM 2 ([arXiv:2408.00714](https://arxiv.org/abs/2408.00714)). Carion et al., SAM 3 ([arXiv:2511.16719](https://arxiv.org/abs/2511.16719)). Zhang et al., ByteTrack ([arXiv:2110.06864](https://arxiv.org/abs/2110.06864)). Luiten et al., HOTA ([arXiv:2009.07736](https://arxiv.org/abs/2009.07736)). Bernardin and Stiefelhagen, CLEAR MOT metrics (2008). Siméoni et al., DINOv3 ([arXiv:2508.10104](https://arxiv.org/abs/2508.10104)). The vision chapters of [D2L](source:B02) and [UDL](source:B01) provide implementations and figures.
