# Explainable and robust multimodal reasoning: attribution, mechanisms, neuro-symbolic grounding and adversarial defence

Research roles in explainable and trustworthy AI ask for methods that make multimodal and agentic models interpretable, transparent and aligned; that check whether user-facing explanations match what the model actually does; that reverse-engineer networks; that attribute predictions to training data; that use knowledge graphs and other neuro-symbolic techniques to ground reasoning; that build benchmarks for reasoning, explanation quality and reliability; that defend against jailbreaks, prompt injection and adversarial attacks on planning and tool use; and that detect AI-generated content. Chapter 59 introduced interpretability (attribution methods, Shapley values, probing, influence functions, a first look at mechanistic interpretability and frontier-model evaluation) and fairness; Chapter 35 covers RLHF, RLAIF and constitutional AI; Chapter 67 activation patching in research practice; Chapters 88, 92 and 97 the system-level security of assistants and agents. This chapter goes deeper on the research methods and connects them: the toy model of superposition and its phase change; SAE variants and their failure modes (shrinkage, dead latents, splitting, absorption) and evaluation; transcoders, attribution graphs and crosscoders; induction heads, path patching, ACDC, causal scrubbing and causal abstraction; probing with control tasks and steering evaluation; EK-FAC and TRAK; adversarial examples with gradient masking, adaptive attacks and randomised smoothing; GCG; watermark detection power; and the relation patterns of knowledge-graph embeddings, with a laboratory that checks attribution against retraining, recovers superposed features with a sparse autoencoder, compares activation patching with its gradient approximation, trains knowledge-graph embeddings, and quantifies robustness and detection claims.

```python
import math
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
torch.set_num_threads(4)
rng = np.random.default_rng(160)
```

## What an explanation must satisfy

Explanations serve different users. A **user-facing** explanation tells a person why a system reached a conclusion in terms they can act on (the evidence it used, the rule it applied). A **mechanistic** explanation tells a researcher how the computation inside the network produced the output. A **data** explanation tells a developer which training examples were responsible. All three can be **plausible** without being **faithful**: an explanation is faithful when it reflects the factors that actually caused the output, which is tested by intervention (removing the cited evidence should change the answer; editing the identified mechanism should change the behaviour; removing the identified training data should change the prediction). Much of this chapter is about methods that test faithfulness rather than assume it, because models, especially language models asked to explain themselves, readily produce plausible but unfaithful rationales.

## Attributing predictions to training data

The ground truth for "how much did training example $i$ matter for this prediction" is **leave-one-out retraining**: retrain without $i$ and measure the change in the test loss. It is exact but costs one training run per example. **Influence functions** (Koh and Liang, 2017) approximate it with a first-order expansion around the trained parameters $\hat\theta$: removing example $i$ from an average loss over $n$ examples changes the parameters by about $\frac1nH^{-1}\nabla_\theta\ell(z_i,\hat\theta)$, where $H$ is the Hessian of the training objective, so the test loss changes by about

$$
\Delta\ell(z_{\mathrm{test}})\approx\frac1n\nabla_\theta\ell(z_{\mathrm{test}},\hat\theta)^\top H^{-1}\nabla_\theta\ell(z_i,\hat\theta).
$$

For convex, well-regularised models the approximation is very accurate: in the laboratory, for L2-regularised logistic regression on 300 points, the influence estimates have rank correlation 1.000 with leave-one-out retraining, and even the plain gradient dot product (no Hessian) reaches 0.980. Attribution is useful for debugging: of the 10 training points whose removal most reduces the loss on one test prediction, 3 are among the 15 deliberately mislabelled points, against 0.5 expected by chance.

```python
n, d, lam = 300, 10, 1e-2
X = rng.normal(size=(n, d)); w_true = rng.normal(size=d)
y = (rng.random(n) < 1 / (1 + np.exp(-X @ w_true))).astype(float)
y[:15] = 1 - y[:15]                                       # some mislabelled points
def fit(Xs, ys, iters=50):
    w = np.zeros(d)
    for _ in range(iters):                                # Newton's method on L2-regularised log loss
        p = 1 / (1 + np.exp(-Xs @ w))
        g = Xs.T @ (p - ys) / len(ys) + lam * w
        H = (Xs * (p * (1 - p))[:, None]).T @ Xs / len(ys) + lam * np.eye(d)
        w -= np.linalg.solve(H, g)
    return w, H
w, H = fit(X, y)
x_test = rng.normal(size=d); y_test = 1.0
loss_test = lambda w: np.log1p(np.exp(-(2 * y_test - 1) * x_test @ w))
g_test = -(2 * y_test - 1) * x_test / (1 + np.exp((2 * y_test - 1) * x_test @ w))
p = 1 / (1 + np.exp(-X @ w)); g_train = (p - y)[:, None] * X + lam * w
loo = np.array([loss_test(fit(np.delete(X, i, 0), np.delete(y, i))[0]) - loss_test(w) for i in range(n)])
influence = g_train @ np.linalg.solve(H, g_test) / n       # predicted change in test loss from removing point i
grad_dot = g_train @ g_test                               # TracIn-style, final checkpoint only, no Hessian
print("rank correlation with leave-one-out retraining: influence function %.3f, gradient dot product %.3f"
      % (spearmanr(loo, influence)[0], spearmanr(loo, grad_dot)[0]))
harmful = np.argsort(loo)[:10]                             # removing them lowers the test loss most
print("mislabelled points among the 10 most harmful for this prediction: %d (0.5 expected by chance)"
      % np.isin(harmful, np.arange(15)).sum())
```

Deep networks break the assumptions: the loss is non-convex, training is stopped before convergence, and the Hessian is huge and indefinite. Influence estimates for deep networks can correlate poorly with retraining (Basu et al., 2021). Practical methods adapt in different ways. **TracIn** (Pruthi et al., 2020) sums gradient dot products over checkpoints along training, attributing to examples whose gradient steps reduced the test loss. **TRAK** (Park et al., 2023) linearises the network around trained checkpoints, projects gradients randomly to low dimension, and averages over several independently trained models, achieving useful correlation with retraining at a fraction of the cost. **Datamodels** (Ilyas et al., 2022) fit a linear model from subset membership to outputs over many models trained on random subsets, the most faithful and most expensive approach. For large language models, influence functions with Kronecker-factored approximations of the curvature have been scaled to billions of parameters to study which documents shape behaviour (Grosse et al., 2023). Evaluating attribution methods requires counterfactual ground truth on a smaller scale: the **linear datamodeling score** measures how well attributions predict the outputs of models trained on random subsets. Multimodal attribution (which image–caption pairs influenced a vision–language model's answer) uses the same methods with embeddings or gradients from both modalities, and matters for copyright, for detecting contamination, and for finding the data that produce a bias.

**Scaling the curvature: EK-FAC and TRAK, derived.** The influence formula needs $H^{-1}g$ for a Hessian with as many rows as the model has parameters. Two approximations make this feasible. **K-FAC and EK-FAC** approximate the Gauss–Newton (Fisher) curvature of each linear layer separately. For a layer $s=Wa$ with input activations $a$ and output gradients $\delta=\partial\ell/\partial s$, the per-example gradient with respect to $W$ is $\delta a^\top$, so the layer's Fisher block is $\mathbb E[(a a^\top)\otimes(\delta\delta^\top)]$, which K-FAC approximates by $\mathbb E[aa^\top]\otimes\mathbb E[\delta\delta^\top]=A\otimes G$, assuming activations and gradients independent. Its inverse is $A^{-1}\otimes G^{-1}$, and applying it to a gradient matrix $V$ costs two small matrix products, $G^{-1}VA^{-1}$. EK-FAC (George et al., 2018) keeps the Kronecker eigenbasis $Q_A\otimes Q_G$ but re-estimates the eigenvalues from the actual per-example gradients projected into that basis, which corrects much of the independence assumption's error; Grosse et al. (2023) used it to compute influence in language models with up to tens of billions of parameters. **TRAK** (Park et al., 2023) instead linearises the model's output around the trained parameters, $f(z;\theta)\approx f(z;\hat\theta)+\nabla_\theta f(z;\hat\theta)^\top(\theta-\hat\theta)$, which turns the network into a linear (logistic) model in the features $\phi(z)=P^\top\nabla_\theta f(z;\hat\theta)$, where $P$ is a random projection to $k$ dimensions that approximately preserves inner products (the Johnson–Lindenstrauss lemma). The influence of training example $i$ on test example $z$ is then the closed-form influence of the linear model, $\phi(z)^\top(\Phi^\top\Phi)^{-1}\phi(z_i)$ times a residual weight, averaged over several models trained with different seeds to reduce variance. The laboratory measures the effect of the projection alone: for regularised logistic regression with 200 parameters, projecting the gradients to $k$ dimensions and using the curvature restricted to that subspace gives rank correlations with exact influence of 0.210, 0.363 and 0.750 for $k$ = 8, 32 and 128 (averaged over five projections), and 1.000 at $k=400$, when the projection loses nothing; TRAK's practical $k$ (thousands) is set by this trade-off between fidelity and the cost of storing a $k$-dimensional feature for every training example. The **linear datamodeling score** evaluates any of these methods: train many models on random subsets, predict each model's output on a test example as the sum of the attribution scores of its subset, and report the rank correlation with the actual outputs.

```python
def trak_lab():
    rt = np.random.default_rng(1606); n, d, lam = 400, 200, 1e-2
    X = rt.normal(size=(n, d)) / math.sqrt(d) * 3; w0 = rt.normal(size=d)
    y = (rt.random(n) < 1 / (1 + np.exp(-X @ w0))).astype(float)
    w = np.zeros(d)
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ w)); g = X.T @ (p - y) / n + lam * w
        Hm = (X * (p * (1 - p))[:, None]).T @ X / n + lam * np.eye(d); w -= np.linalg.solve(Hm, g)
    xt = rt.normal(size=d) / math.sqrt(d) * 3; pt = 1 / (1 + np.exp(-xt @ w)); g_test = (pt - 1.0) * xt
    G = (p - y)[:, None] * X                                                     # per-example gradients
    exact = G @ np.linalg.solve(Hm, g_test)
    for k in (8, 32, 128, 400):
        cors = []
        for rep in range(5):
            Pm = rt.normal(size=(d, k)) / math.sqrt(k)                            # random projection of gradients
            Phi = G @ Pm
            Hk = Pm.T @ Hm @ Pm                                                    # curvature restricted to the projected subspace
            approx = Phi @ np.linalg.pinv(Hk) @ (g_test @ Pm)
            cors.append(spearmanr(exact, approx)[0])
        print("TRAK-style projection to %3d of %d dimensions: rank correlation with exact influence %.3f +- %.3f" % (k, d, np.mean(cors), np.std(cors)))
trak_lab()
```

## Reverse-engineering networks

### Features in superposition

Mechanistic interpretability seeks the variables a network computes and the circuits that compute them. A difficulty is that neurons are often **polysemantic**: one neuron responds to several unrelated concepts. The **superposition hypothesis** (Elhage et al., 2022) explains this: a layer of width $d$ can represent many more than $d$ sparse features as nearly orthogonal directions, accepting a little interference because features are rarely active together. Principal components cannot recover such features, because there are more features than dimensions and they are not orthogonal: in the laboratory, 64 sparse features stored in 16 dimensions produce no principal direction matching any feature with cosine above 0.9.

**The toy model of superposition, analysed.** Elhage et al. (2022) study the smallest setting in which superposition can be computed. $n$ features $x\in[0,1]^n$, each zero with probability $S$ (the sparsity) and uniform otherwise, with importances $I_i$, are compressed to $m<n$ dimensions and reconstructed by $\hat x=\mathrm{ReLU}(W^\top Wx+b)$, trained to minimise $\sum_iI_i(x_i-\hat x_i)^2$. The reconstruction of feature $i$ is $\lVert W_i\rVert^2x_i+\sum_{j\ne i}(W_i\cdot W_j)x_j+b_i$: storing more features than dimensions makes the directions overlap, and the overlap terms are *interference*. When features are dense, interference occurs on almost every input and costs more than the feature is worth, so the model represents the $m$ most important features orthogonally and ignores the rest, exactly as principal component analysis would. When features are sparse, two features are rarely active together; interference then costs little, the ReLU and a negative bias remove the small positive interference that remains, and it pays to store more features than dimensions. The transition between the regimes is sharp, a phase change, and the geometry of the sparse solution is predictable: in two dimensions, two features are stored as an antipodal pair (interference $-1$, removed by the ReLU when only one is active), and five as a regular pentagon. The laboratory trains the model with five features of geometrically decreasing importance in two dimensions. At sparsity 0 it stores 2 features with no interference; at 0.7 and 0.9, four features as two antipodal pairs (largest interference magnitude 1.00); at 0.97, all five, with largest interference magnitude 0.82, close to the pentagon's $\lvert\cos 144°\rvert=0.81$. The predictions that carry over to real networks are that the number of stored features grows with sparsity, that stored features are not orthogonal, and that neurons, which are axis-aligned, will mix features, which is polysemanticity.

```python
def superposition_lab():
    n, m = 5, 2
    imp = 0.9 ** torch.arange(n, dtype=torch.float32)                         # feature importances
    for S in (0.0, 0.7, 0.9, 0.97):                                           # probability that a feature is zero
        torch.manual_seed(1601)
        W = torch.nn.Parameter(torch.randn(m, n) * 0.1); b = torch.nn.Parameter(torch.zeros(n))
        opt = torch.optim.Adam([W, b], 1e-2)
        for _ in range(3000):
            x = torch.rand(1024, n) * (torch.rand(1024, n) > S)
            xh = F.relu(x @ W.T @ W + b)
            loss = (imp * (xh - x) ** 2).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        norms = W.norm(dim=0).detach()
        Wn = F.normalize(W.detach(), dim=0); inter = (Wn.T @ Wn - torch.eye(n)).abs()[norms > 0.5][:, norms > 0.5]
        print("sparsity %.2f: features represented (|W_i| > 0.5) %d of %d in %d dims; max interference between represented features %.2f"
              % (S, int((norms > 0.5).sum()), n, m, inter.max().item() if inter.numel() else 0.0))
superposition_lab()
```

### Sparse autoencoders

A **sparse autoencoder** (SAE) learns an overcomplete dictionary: an encoder maps an activation $x\in\mathbb{R}^d$ to a sparse code $a\in\mathbb{R}^m$ with $m\gg d$, and a decoder reconstructs $\hat x=W_da$, trained to minimise reconstruction error under a sparsity constraint (an L1 penalty, or keeping the top $k$ activations as in TopK SAEs; Gao et al., 2024), with decoder columns normalised. Each latent is then a candidate feature, interpreted by its most activating inputs and validated by intervention (steering with the decoder direction should produce the behaviour the interpretation predicts). In the laboratory, an SAE with 256 latents and top-3 sparsity trained for 6,000 steps recovers all 64 true features with cosine above 0.9 (12 percent of variance unexplained), while one with 128 latents, top-4 and 4,000 steps recovers 34: results depend strongly on dictionary size, sparsity and training length, which is also true at scale. SAE evaluation therefore reports reconstruction error, sparsity, the increase in the model's loss when SAE reconstructions replace the activations, the fraction of dead (never active) latents, and the interpretability of latents judged by people or models; work on large models (Bricken et al., 2023; Templeton et al., 2024) found many interpretable features alongside reconstruction errors that remain substantial, so SAE features are a useful but incomplete description.

```python
torch.manual_seed(0)
n_feat, d_model = 64, 16
true_dirs = F.normalize(torch.randn(n_feat, d_model), dim=1)
def sample(batch):
    active = (torch.rand(batch, n_feat) < 0.03).float()
    return (active * torch.rand(batch, n_feat)) @ true_dirs
class SAE(torch.nn.Module):
    def __init__(self, m=128, k=4):
        super().__init__(); self.enc = torch.nn.Linear(d_model, m); self.dec = torch.nn.Linear(m, d_model, bias=False); self.k = k
    def forward(self, x):
        a = F.relu(self.enc(x)); thr = a.topk(self.k, dim=1).values[:, -1:]
        a = a * (a >= thr)                                # TopK sparsity
        return self.dec(a), a
for m, k, steps in ((128, 4, 4000), (256, 3, 6000)):
    torch.manual_seed(0)
    sae = SAE(m, k); opt = torch.optim.Adam(sae.parameters(), lr=3e-3)
    for step in range(steps):
        x = sample(512); xh, a = sae(x)
        loss = ((xh - x) ** 2).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): sae.dec.weight.data = F.normalize(sae.dec.weight.data, dim=0)
    dec = F.normalize(sae.dec.weight.data.T, dim=1)
    best = (true_dirs @ dec.T).max(1).values
    x = sample(4096); xh, a = sae(x)
    print("SAE %d latents, top-%d, %d steps: %d of %d true features matched with cosine > 0.9; unexplained variance %.3f"
          % (m, k, steps, (best > 0.9).sum().item(), n_feat, (((xh - x) ** 2).sum() / ((x - x.mean(0)) ** 2).sum()).item()))
pca = torch.linalg.svd(sample(8192) - 0, full_matrices=False).Vh
print("PCA directions matching a true feature with cosine > 0.9: %d (at most %d directions exist)"
      % (((true_dirs @ pca.T).abs().max(1).values > 0.9).sum().item(), d_model))
```

**SAE variants and their failure modes.** An L1 penalty has a known bias: for a single active feature the L1-penalised code is the soft-thresholded value, $\max(0,\langle w,x\rangle-\lambda)$ for a unit decoder direction, so every active latent is shrunk towards zero by $\lambda$ and reconstructions underestimate magnitudes. Three fixes are used. *Gated* SAEs separate the decision whether a latent is active (a gate trained with the sparsity penalty) from its magnitude (estimated without it). *JumpReLU* SAEs (Rajamanoharan et al., 2024) use a ReLU with a learned threshold below which the latent is zero, trained with a straight-through estimator and an L0-like penalty. *TopK* SAEs keep the $k$ largest pre-activations and penalise nothing else. Three further failure modes apply to all variants. **Dead latents** never fire; they waste capacity and are revived by resampling them towards inputs that the SAE reconstructs badly, or avoided by auxiliary losses. **Feature splitting**: as the dictionary grows, one feature in a small SAE becomes several more specific ones in a large SAE, so "the" feature for a concept depends on the dictionary size. **Feature absorption** (Chanin et al., 2024): when a general feature (a parent) is always present together with a specific one (a child), sparsity is cheaper if the child's latent absorbs the parent's direction and the parent's latent stays silent whenever the child is active, so the parent latent has false negatives exactly where it should fire. The laboratory shows both mechanisms with a parent feature that is on whenever one of three children is. With L1 weights 0.03, 0.3 and 1.0, the average reconstructed norm of single-feature inputs is 0.95, 0.72 and 0.33 of the true norm (shrinkage), and the parent's latent fires on 0.92, 0.89 and 0.49 of the inputs where a child is also active, against 0.94, 0.95 and 0.82 on parent-only inputs (absorption grows with the penalty); a TopK SAE with $k=2$ shrinks less (0.89) but absorbs as well (0.51 against 0.72) and leaves 20 of its 40 latents dead. **Evaluation** suites (SAEBench; Karvonen et al., 2025) therefore measure more than reconstruction and sparsity: the increase in the model's loss when SAE outputs replace activations, absorption rates, how well individual latents serve as probes, whether ablating latents removes targeted concepts without side effects, and interpretability. Reports from large-scale practice are mixed: SAEs find many interpretable features, but on some downstream tasks such as detecting harmful intent, simple linear probes have been reported to work better, so SAEs are a tool for discovery rather than a guaranteed decomposition.

```python
def sae_lab():
    g = torch.Generator().manual_seed(1602); d = 16; n_feat = 32
    dirs = F.normalize(torch.randn(n_feat, d, generator=g), dim=1)
    def sample(batch):
        act = (torch.rand(batch, n_feat, generator=g) < 0.04).float()
        act[:, 0] = torch.maximum(act[:, 0], act[:, 1:4].max(1).values)       # feature 0 (parent) is on whenever a child 1-3 is on
        return act * (0.5 + torch.rand(batch, n_feat, generator=g)), act
    for kind, lam in (("L1", 0.03), ("L1", 0.3), ("L1", 1.0), ("TopK", 0.0)):
        torch.manual_seed(1603)
        enc = torch.nn.Linear(d, 40); dec = torch.nn.Linear(40, d, bias=False)
        opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), 3e-3)
        def code(x):
            a = F.relu(enc(x))
            if kind == "TopK":
                thr = a.topk(2, dim=1).values[:, -1:]; a = a * (a >= thr)
            return a
        for step in range(4000):
            c, _ = sample(512); x = c @ dirs; a = code(x)
            loss = ((dec(a) - x) ** 2).sum(1).mean() + lam * a.abs().sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad(): dec.weight.data = F.normalize(dec.weight.data, dim=0)
        with torch.no_grad():
            c, act = sample(20000); x = c @ dirs; a = code(x); xh = dec(a)
            single = act.sum(1) == 1
            shrink = (xh[single].norm(dim=1) / x[single].norm(dim=1)).mean().item()
            D = F.normalize(dec.weight.T, dim=1); parent_lat = int((D @ dirs[0]).argmax())
            only_parent = (act[:, 0] == 1) & (act[:, 1:4].sum(1) == 0); with_child = act[:, 1:4].sum(1) > 0
            fire_p = (a[only_parent, parent_lat] > 0).float().mean().item(); fire_c = (a[with_child, parent_lat] > 0).float().mean().item()
            child_cos = max(((D @ dirs[j]).max().item(), j) for j in (1, 2, 3))[0]
            dead = int((a.max(0).values == 0).sum())
            print("%-4s SAE%s: single-feature reconstruction norm ratio %.2f; parent latent fires on parent-only inputs %.2f, with a child active %.2f; dead latents %d"
                  % (kind, " (L1 weight %.2f)" % lam if kind == "L1" else " (top-2)          ", shrink, fire_p, fire_c, dead))
sae_lab()
```

### Transcoders, attribution graphs and crosscoders

An SAE describes *what* a layer represents, not *how* one layer's features produce the next. **Transcoders** (Dunefsky et al., NeurIPS 2024) replace an MLP with a sparse, interpretable approximation of its input–output map: a wide sparse layer reads the MLP's input and writes a prediction of the MLP's output, trained to match it. Because features then connect to features through linear decoders and encoders, the effect of one feature on another can be computed directly. **Cross-layer transcoders** let a feature read from one layer and write to all later layers, which removes much of the redundancy of features copied across layers. Anthropic's circuit-tracing work (Ameisen et al., 2025, with the case studies of Lindsey et al., 2025) builds a **replacement model** in which every MLP is replaced by cross-layer transcoder features, while attention patterns and normalisation denominators are frozen at their values for a given prompt; with those frozen, the replacement model is linear in the features, and the direct effect of each feature on each other feature and on the output logits can be read off as an **attribution graph**. The difference between the replacement model's and the real model's activations is kept as **error nodes**, which show how much of the computation the graph does not explain, and the graph is pruned to the nodes and edges that carry most of the attribution to the output. Hypotheses read from a graph (for example, that a model computes an intermediate fact before answering a two-hop question) are then tested by intervening on the corresponding features in the real model. The method's limits are stated by its authors: frozen attention hides how attention patterns are computed, error nodes can be large, and graphs are per-prompt. **Crosscoders** (Lindsey et al., 2024) train one dictionary jointly on activations from two models (or several layers), so that each latent has a decoder for each model; latents whose decoder norm is large in one model and near zero in the other are candidates for what fine-tuning added or removed, which makes them a tool for **model diffing**.

### Causal interventions

Correlation between an internal variable and behaviour does not show that the variable causes it. **Activation patching** tests causation: run the model on a clean input and a corrupted one that changes the answer, then copy ("patch") one internal activation from the clean run into the corrupted run and measure how much of the clean behaviour is restored. Components whose patching restores the behaviour are causally involved; **path patching** restricts the patch to particular paths between components, and circuits such as the one for indirect-object identification in GPT-2 small (Wang et al., 2023) were found this way. Patching every component is expensive, so **attribution patching** (Nanda, 2023; Syed et al., 2023) approximates the effect of patching component $h$ by a first-order expansion, $\nabla_h\mathcal M\cdot(h_{\mathrm{clean}}-h_{\mathrm{corrupt}})$, computed for all components from one forward and one backward pass. In the laboratory's small trained network, patching each of 32 hidden units individually and the gradient approximation rank the units identically (Spearman 1.00) and agree on the most important unit; in large models the approximation fails where activations saturate or effects are strongly nonlinear, so its candidates are confirmed by actual patching.

```python
torch.manual_seed(1)
net = torch.nn.Sequential(torch.nn.Linear(6, 32), torch.nn.Tanh(), torch.nn.Linear(32, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1))
Xn = torch.randn(4000, 6); yn = (Xn[:, 0] * Xn[:, 1] > 0).float() * 2 - 1 + 0.3 * Xn[:, 2]
o = torch.optim.Adam(net.parameters(), lr=1e-2)
for _ in range(1500):
    o.zero_grad(); ((net(Xn).squeeze() - yn) ** 2).mean().backward(); o.step()
clean = torch.tensor([[1.0, 1.0, 0.5, 0, 0, 0]]); corrupt = torch.tensor([[1.0, -1.0, 0.5, 0, 0, 0]])
def run_with_patch(x, layer_idx, unit, value):
    h = x
    for i, m in enumerate(net):
        h = m(h)
        if i == layer_idx and unit is not None: h = h.clone(); h[0, unit] = value
    return h.item()
h_clean = net[:4](clean); h_cor = net[:4](corrupt)           # hidden layer 2 activations (after Tanh)
base = run_with_patch(corrupt, 3, None, None)
effects = np.array([run_with_patch(corrupt, 3, u, h_clean[0, u].item()) - base for u in range(32)])
hc = h_cor.detach().requires_grad_(True); out = net[4:](hc); out.backward()
attrib = (hc.grad * (h_clean - h_cor)).detach().numpy()[0]  # attribution patching: first-order estimate
print("clean output %.2f, corrupted %.2f; per-unit patching effects vs gradient estimates: Spearman %.2f; top unit agrees: %s"
      % (net(clean).item(), base, spearmanr(effects, attrib)[0], np.argmax(np.abs(effects)) == np.argmax(np.abs(attrib))))
```

**Circuits found by intervention: induction heads, path patching and automated discovery.** The best-understood circuit is the **induction head** (Olsson et al., 2022): in a sequence "... A B ... A", it predicts B. It needs two attention heads in different layers. A *previous-token head* in an earlier layer writes, at each position, information about the token before it; an *induction head* in a later layer uses this through **K-composition**: its keys at position $j$ contain "the token before $j$ was A", its query at the current A matches them, so it attends to the position after the earlier A, and its output-value circuit copies that token (B) into the prediction. Induction heads appear abruptly during training, together with a sharp improvement in in-context learning, and are a mechanism for copying from context in general. The laboratory trains a two-layer attention-only transformer on sequences in which a random 10-token segment appears twice at varying offsets, so that the second copy can only be predicted by finding the first copy by content, not by position. The loss on the predictable tokens of the second copy falls from chance (3.40) to 0.18. Both heads of the second layer attend from each token of the second copy to the token after its earlier occurrence (induction scores 0.71 and 0.72, the average attention weight on that position); ablating either head raises the loss to 1.09 or 1.19. For a causal test, the first copy is replaced by random tokens, which drops copy accuracy from 0.94 to 0.03; patching one head's output from the clean run into the corrupted run restores 0.56, and patching both heads restores 0.94, the clean value: the two heads carry the behaviour between them.

**Path patching** restricts a patch to one path, for example only the effect of head A's output on head B's keys, which distinguishes direct effects from effects mediated by other components; it was the main tool in finding the indirect-object-identification circuit in GPT-2 small (Wang et al., 2023), whose name-mover, S-inhibition, induction and duplicate-token heads were each identified by patching specific paths. **ACDC** (Conmy et al., NeurIPS 2023) automates this: starting from the full computational graph, it visits edges from the output backwards and removes each edge whose patching (replacing its activation with the corrupted-run value) changes a task metric by less than a threshold, leaving a sparse subgraph; attribution patching can approximate the same edge scores in one backward pass. **Causal scrubbing** (Chan et al., 2022) tests a stated hypothesis about a circuit by resampling every activation the hypothesis says is irrelevant from other inputs that agree on the variables it says matter, and measuring how much performance survives; it makes the hypothesis precise enough to be falsified. **Causal abstraction** (Geiger et al.) formalises what it means for a network to implement a high-level algorithm: there must be an alignment between the algorithm's variables and parts of the network's state such that *interchange interventions* (setting a variable's value to its value on another input) have the same effect in both. **Distributed alignment search** learns that alignment as a rotation of the representation space, so variables can be encoded in directions rather than individual neurons, and the interchange-intervention accuracy measures how well the network implements the algorithm. The common assumption of these methods is that the corrupted or resampled inputs probe the right counterfactuals; results depend on the choice of corruption, and conclusions are only as general as the input distribution used.

**Probing and its pitfalls.** A probe is a classifier trained to read a property from a representation (Chapter 59 covers linear probes and the logit and tuned lenses). High probe accuracy shows that the property is decodable, not that the model uses it, and a powerful probe can learn the task itself from rich features. **Control tasks** (Hewitt and Liang, 2019) quantify this: assign each word type a random label, which no representation encodes as such, and measure how well the probe learns it; **selectivity** is task accuracy minus control accuracy. The laboratory builds representations that encode a property linearly and also encode word identity: a linear probe reaches 0.92 on the property and 0.59 on the control task (selectivity 0.32), an MLP probe with 256 hidden units 0.81 and 0.54 (selectivity 0.27); the control accuracy above 0.5 shows that both probes partly memorise word identities, and a probe should be judged by its selectivity, not its accuracy. Interventions settle use: **amnesic probing** removes the probed direction (by projection) and measures whether the model's behaviour changes, and steering along it tests whether it has the predicted effect.

**Steering, evaluated.** **Contrastive activation addition** (Panickssery et al., 2024) computes a steering vector as the mean difference of residual-stream activations between prompts that do and do not exhibit a behaviour (for example, sycophantic versus non-sycophantic answers to the same questions) and adds a multiple of it during generation; **representation engineering** (Zou et al., 2023) reads and controls concepts such as honesty with similar directions. Evaluation must measure four things: the behaviour change on held-out prompts, its dependence on the multiplier, side effects on general capability (benchmarks, perplexity) and fluency, and whether open-ended generation changes as multiple-choice evaluations suggest, since steering effects measured on forced-choice probes often transfer weakly to free generation.

```python
def induction_lab():
    torch.manual_seed(1604); V, seg, dm, H, L = 30, 10, 64, 2, 32
    class Attn(torch.nn.Module):
        def __init__(s): super().__init__(); s.qkv = torch.nn.Linear(dm, 3 * dm, bias=False); s.o = torch.nn.Linear(dm, dm, bias=False)
        def forward(s, x, ablate=None, patch=None):
            B, T, _ = x.shape; q, k, v = s.qkv(x).view(B, T, 3, H, dm // H).unbind(2)
            att = torch.einsum('bthd,bshd->bhts', q, k) / math.sqrt(dm // H)
            att = att.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), 1), -1e9).softmax(-1)
            out = torch.einsum('bhts,bshd->bthd', att, v)
            if ablate is not None: out = out.clone(); out[:, :, ablate] = 0
            if patch is not None: out = out.clone(); out[:, :, patch[0]] = patch[1]
            s.last_att, s.last_out = att, out
            return s.o(out.reshape(B, T, dm))
    emb = torch.nn.Embedding(V, dm); pos = torch.nn.Parameter(torch.randn(L, dm) * 0.1)
    l1, l2 = Attn(), Attn(); unemb = torch.nn.Linear(dm, V, bias=False)
    params = list(emb.parameters()) + [pos] + list(l1.parameters()) + list(l2.parameters()) + list(unemb.parameters())
    opt = torch.optim.Adam(params, 3e-3)
    def batch(B, g=None):
        # random filler, a segment of 10 tokens, more filler, the same segment again; the offsets vary per sequence
        x = torch.randint(0, V, (B, L), generator=g); s0 = torch.randint(0, 6, (B,), generator=g); gap = torch.randint(0, 6, (B,), generator=g)
        s1 = s0 + seg + gap; segs = torch.randint(0, V, (B, seg), generator=g)
        mask = torch.zeros(B, L, dtype=torch.bool)
        for i in range(B):
            x[i, s0[i]:s0[i] + seg] = segs[i]; x[i, s1[i]:s1[i] + seg] = segs[i]; mask[i, s1[i] + 1:s1[i] + seg] = True
        return x, mask, s0, s1
    def forward(x, ablate2=None, patch2=None):
        h = emb(x) + pos; h = h + l1(h); h = h + l2(h, ablate2, patch2); return unemb(h)
    def copy_loss(x, mask, **kw):                                             # loss on the predictable tokens of the second copy
        lg = forward(x, **kw)[:, :-1]; return F.cross_entropy(lg[mask[:, 1:]], x[:, 1:][mask[:, 1:]]).item()
    for step in range(2500):
        x, mask, _, _ = batch(64); lg = forward(x)
        loss = F.cross_entropy(lg[:, :-1][mask[:, 1:]], x[:, 1:][mask[:, 1:]])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        g = torch.Generator().manual_seed(1605); x, mask, s0, s1 = batch(256, g); base = copy_loss(x, mask)
        att = l2.last_att; scores = torch.zeros(H); cnt = 0
        for i in range(256):                                                   # induction score: attention to the token after the earlier copy
            for j in range(1, seg - 1):
                t = s1[i] + j; scores += att[i, :, t, s0[i] + j + 1]; cnt += 1
        scores = (scores / cnt).numpy()
        abl = [copy_loss(x, mask, ablate2=h) for h in range(H)]
        ih = int(np.argmax(scores))
        forward(x); clean_out = l2.last_out[:, :, ih].clone()
        xc = x.clone()
        for i in range(256): xc[i, s0[i]:s0[i] + seg] = torch.randint(0, V, (seg,), generator=g)   # corrupt the first copy only
        def acc(lg): return (lg[:, :-1][mask[:, 1:]].argmax(-1) == x[:, 1:][mask[:, 1:]]).float().mean().item()
        forward(x); clean_both = l2.last_out.clone()
        acc_clean, acc_cor, acc_patch = acc(forward(x)), acc(forward(xc)), acc(forward(xc, patch2=(ih, clean_out)))
        acc_both = acc(forward(xc, patch2=([0, 1], clean_both)))
    print("induction lab: chance loss %.2f; loss on the second copy %.2f; induction score of the two layer-2 heads %s" % (math.log(V), base, np.round(scores, 2)))
    print("  ablating each layer-2 head raises that loss to %s; copy accuracy clean %.2f, with the first copy corrupted %.2f, "
          "corrupted but with head %d's clean output patched in %.2f, with both heads' outputs patched in %.2f" % (np.round(abl, 2), acc_clean, acc_cor, ih, acc_patch, acc_both))
induction_lab()
```

```python
def probe_lab():
    rp = np.random.default_rng(1605); n, d = 600, 50
    rep = rp.normal(size=(n, d)); label = (rep[:, 0] + 0.5 * rep[:, 1] > 0).astype(int)         # property linearly present
    word = rp.integers(0, 60, n); control = rp.integers(0, 2, 60)[word]                       # control task: random label per word type
    rep[:, 2:12] += np.eye(60)[word] @ rp.normal(size=(60, 10))                               # word identity is also encoded
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    tr, te = np.arange(400), np.arange(400, 600)
    for name, mdl in (("linear probe", LogisticRegression(max_iter=2000, C=1.0)),
                      ("MLP probe, 256 units", MLPClassifier((256,), max_iter=2000, alpha=1e-5, random_state=0))):
        a_task = mdl.fit(rep[tr], label[tr]).score(rep[te], label[te]); a_ctrl = mdl.fit(rep[tr], control[tr]).score(rep[te], control[te])
        print("%-21s task accuracy %.2f, control-task accuracy %.2f, selectivity %.2f" % (name, a_task, a_ctrl, a_task - a_ctrl))
probe_lab()
```

### Editing and steering

Interventions also change behaviour. **Steering vectors** added to the residual stream shift outputs along a concept direction (Chapter 59); **model editing** methods such as ROME and MEMIT (Meng et al., 2022) locate factual associations in mid-layer MLPs and update them with rank-one or low-rank edits. Edits often generalise less well than hoped (paraphrases and related facts are not updated consistently) and can have side effects, so they are evaluated on efficacy, generalisation to paraphrases, specificity (unrelated facts unchanged) and fluency.

The mechanism behind ROME illustrates how interpretability findings become interventions. Causal tracing (activation patching over layers and token positions) showed that factual recall of the form "subject → attribute" depends strongly on MLP layers in the middle of the network at the last subject token. Treating such an MLP's output projection $W$ as a linear associative memory that maps a key $k$ (the subject's representation) to a value $v$, ROME computes the rank-one update $\hat W=W+\Lambda(C^{-1}k_*)^\top$ that makes $W$ map the subject key $k_*$ to a new value $v_*$ chosen to produce the new attribute, while minimally disturbing other keys, using the covariance $C$ of keys estimated from text. MEMIT spreads many such edits over several layers. Evaluations later found that edits can succeed on the edited prompt and fail on multi-hop questions that depend on the edited fact, and that causal tracing localisation does not always predict where editing works best, which is a useful caution: localisation and intervention are related but separate claims, each needing its own evidence. Continual-learning methods (Chapter 58) address the broader problem of updating models without forgetting.

## Explanations of reasoning and their faithfulness

A model's chain of thought looks like an explanation, but it need not be the computation that produced the answer. Tests of **chain-of-thought faithfulness** intervene on the reasoning (Lanham et al., 2023): truncate it and see whether the answer changes ("early answering"; if the answer is fixed before the reasoning, the reasoning is post hoc), insert a mistake and see whether the answer follows it, or paraphrase it and check that the answer is unchanged. Biasing features in the prompt (for example, the correct answer always being "A" in few-shot examples) can change answers while the stated reasoning never mentions the bias (Turpin et al., 2023), a direct demonstration of unfaithful explanation. For monitoring, chains of thought are valuable because they often do reveal intentions such as reward hacking, but optimising the model against a chain-of-thought monitor can teach it to hide those intentions while continuing the behaviour (Baker et al., 2025), so monitors should be used for detection rather than as training targets. **Consistency between user-facing explanations and internal behaviour** can be measured by counterfactual simulatability (does the explanation let an observer predict the model's behaviour on related inputs?) and by intervention (does removing the evidence the explanation cites change the answer?). For multimodal models, a faithful explanation of a visual answer should point to image regions whose occlusion changes the answer; attention maps alone are not evidence of this.

## Neuro-symbolic reasoning and knowledge graphs

Neural models are flexible but hard to verify; symbolic systems are verifiable but brittle. Neuro-symbolic methods combine them. **Knowledge graphs** store facts as (head, relation, tail) triples. **Embedding models** such as TransE (Bordes et al., 2013) represent entities and relations as vectors with $e_h+r\approx e_t$ for true triples, trained by a margin loss against corrupted triples, and support link prediction (completing missing facts). In the laboratory, TransE trained on a small family tree with "parent of" and "child of" relations ranks the correct tail first for 64 percent of training triples (mean rank 1.43 among 8 entities), and the two relation vectors approximately cancel, $|r_{\mathrm{parent}}+r_{\mathrm{child}}|=0.51$ against $|r_{\mathrm{parent}}|=0.61$, reflecting that the relations are inverses; TransE cannot represent symmetric or one-to-many relations exactly, which later models (RotatE, ComplEx) address. Graph neural networks over knowledge graphs, and retrieval of subgraphs or triples for language models (graph retrieval-augmented generation), ground generated answers in explicit facts that can be cited and checked.

```python
people = ["ann", "bob", "cat", "dan", "eve", "fay", "gus", "hal"]
parent = [("ann", "bob"), ("ann", "cat"), ("bob", "dan"), ("bob", "eve"), ("cat", "fay"), ("cat", "gus"), ("dan", "hal")]
ents = {p: i for i, p in enumerate(people)}
triples = [(ents[a], 0, ents[b]) for a, b in parent] + [(ents[b], 1, ents[a]) for a, b in parent]
torch.manual_seed(2)
E = torch.nn.Embedding(8, 16); Rr = torch.nn.Embedding(2, 16)
opt = torch.optim.Adam(list(E.parameters()) + list(Rr.parameters()), lr=0.02)
T_ = torch.tensor(triples)
for _ in range(600):
    h, r, t = T_[:, 0], T_[:, 1], T_[:, 2]
    t_neg = torch.randint(0, 8, t.shape)
    pos = (E(h) + Rr(r) - E(t)).norm(dim=1); neg = (E(h) + Rr(r) - E(t_neg)).norm(dim=1)
    loss = F.relu(1.0 + pos - neg).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): E.weight.data = F.normalize(E.weight.data, dim=1)
def rank_tail(h, r, t):
    s = (E.weight[h] + Rr.weight[r] - E.weight).norm(dim=1)
    return int((s < s[t]).sum()) + 1
ranks = [rank_tail(h, r, t) for h, r, t in triples]
print("TransE on the training triples: mean rank %.2f, hits@1 %.2f (8 entities)" % (np.mean(ranks), np.mean(np.array(ranks) == 1)))
print("embedding check: parent_of + child_of ~ 0 ? |r0 + r1| = %.2f vs |r0| = %.2f" % ((Rr.weight[0] + Rr.weight[1]).norm().item(), Rr.weight[0].norm().item()))
```

**What relation patterns an embedding can express.** Whether a knowledge-graph embedding can represent a relation is a matter of algebra. **TransE** models a relation as a translation, $e_h+r\approx e_t$. It cannot represent a symmetric relation (Exercise 160.3), and it cannot represent a relation that forms a cycle: if $e_{a_1}+r=e_{a_2},\dots,e_{a_n}+r=e_{a_1}$, adding all $n$ equations gives $nr=0$, so $r=0$ and all entities in the cycle coincide. **RotatE** (Sun et al., 2019) embeds entities in $\mathbb C^k$ and models a relation as an element-wise rotation, $t=h\circ r$ with $\lvert r_i\rvert=1$, so $r_i=e^{i\theta_i}$. Symmetry is $r_i=\pm1$ (rotation by 0 or $\pi$); inversion is the complex conjugate ($\theta\to-\theta$); composition is multiplication (angles add); and a cycle of length $n$ needs $n\theta_i\equiv0\pmod{2\pi}$, which rotations by multiples of $2\pi/n$ satisfy. **ComplEx** (Trouillon et al., 2016) scores $\mathrm{Re}(\langle h,r,\bar t\rangle)$, whose real part of $r$ models symmetric and imaginary part antisymmetric interactions, but it does not model composition as directly. The laboratory trains both TransE and RotatE (with RotatE's logistic loss and 16 negatives per positive) on a graph of 40 entities with a symmetric relation (spouse), a relation forming a cycle (next), its inverse (previous) and its composition with itself (next-next), holding out 25 triples. RotatE fits every training triple (hits@1 of 1.00 for all four relations) and answers every held-out triple correctly; TransE reaches hits@1 of 0.00 everywhere, because every relation in this graph involves a cycle or a symmetry, so its translations shrink towards zero and every head ranks itself first. Graph neural networks over knowledge graphs, and retrieval of subgraphs for language models (graph RAG), inherit these questions in another form: which relational patterns the retrieval and the model can compose.

```python
def kg_lab():
    rk = np.random.default_rng(1611); n_e = 40
    triples = []
    pairs = rk.permutation(n_e)[:30].reshape(15, 2)
    for a, b in pairs: triples += [(a, 0, b), (b, 0, a)]                               # relation 0: spouse (symmetric)
    for a in range(n_e):
        b = (a + 1) % n_e; triples += [(a, 1, b), (b, 2, a)]                          # 1: next on a cycle, 2: previous (its inverse)
        triples += [(a, 3, (a + 2) % n_e)]                                            # 3: next-next = next composed with next
    triples = torch.tensor(triples); perm = torch.randperm(len(triples), generator=torch.Generator().manual_seed(1612))
    test = triples[perm[:25]]; train = triples[perm[25:]]
    for model in ("TransE", "RotatE"):
        torch.manual_seed(1613); k = 16
        Ent = torch.nn.Parameter(torch.randn(n_e, 2 * k) * 0.5)
        Rel = torch.nn.Parameter(torch.randn(4, 2 * k) * 0.5 if model == "TransE" else torch.rand(4, k) * 2 * math.pi)
        opt = torch.optim.Adam([Ent, Rel], 0.02)
        def dist(h, r, t):
            if model == "TransE": return (Ent[h] + Rel[r] - Ent[t]).norm(dim=-1)
            hr, hi = Ent[h][..., :k], Ent[h][..., k:]; tr_, ti = Ent[t][..., :k], Ent[t][..., k:]
            c, s = torch.cos(Rel[r]), torch.sin(Rel[r])                                 # a unit-modulus complex rotation per dimension
            return torch.sqrt((hr * c - hi * s - tr_) ** 2 + (hr * s + hi * c - ti) ** 2 + 1e-9).sum(-1)
        gamma = 6.0
        for _ in range(3000):
            h, r, t = train[:, 0], train[:, 1], train[:, 2]; tn = torch.randint(0, n_e, (len(t), 16))
            loss = -F.logsigmoid(gamma - dist(h, r, t)).mean() - F.logsigmoid(dist(h[:, None], r[:, None], tn) - gamma).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            def hits(trip):
                h, r, t = trip[:, 0], trip[:, 1], trip[:, 2]
                allt = dist(h[:, None], r[:, None], torch.arange(n_e)[None])
                return ((allt < allt.gather(1, t[:, None])).sum(1) == 0).float().mean().item()
            fit = [hits(train[train[:, 1] == r]) for r in range(4)]
        print("%-7s training-triple hits@1 by relation (spouse, next, previous, next-next) %s; held-out hits@1 %.2f"
              % (model, np.round(fit, 2), hits(test)))
kg_lab()
```

**Program-based reasoning** translates a question into a program executed by a symbolic engine: arithmetic and data analysis in Python, database queries in SQL, logical constraints in a solver. For visual questions, **visual programming** (VisProg, Gupta and Kembhavi, 2023; ViperGPT, Surís et al., 2023) has a language model write a program that calls vision modules (detect, crop, count, compare) and executes it, giving an explanation that is the program itself and whose steps can be inspected and tested. Neural module networks earlier composed learned modules according to a parse. The benefits are verifiability, compositional generalisation and inspectable failure; the costs are brittleness when modules fail, the difficulty of expressing perception in symbols, and errors in translating questions into programs. For cultural and world knowledge, knowledge graphs provide coverage that models lack for less-represented cultures, but their own coverage is uneven, which must be measured.

## Alignment of multi-step reasoning and agents

The alignment methods of Chapters 35–36 (reinforcement learning from human or AI feedback, constitutional AI with written principles, direct preference optimisation) extend to reasoning and agents with specific concerns. **Process supervision** rewards correct intermediate steps rather than only final answers; process reward models trained on step-level labels outperformed outcome supervision for mathematical reasoning (Lightman et al., 2023) and make reasoning more inspectable. **Specification** of desired behaviour for agents (which actions are permitted, when to ask, how to handle uncertainty) is written as policies or constitutions and enforced partly by training and partly by code (Chapter 92). **Reward hacking** in reasoning (exploiting verifiers, producing reasoning that games a judge) is detected by monitoring and by held-out evaluation with different graders. Alignment claims are evaluated with behavioural tests designed to elicit failures, including adversarial ones, and with interpretability where available.

## Adversarial robustness of models that plan and use tools

**Jailbreaks** are inputs that make a model violate its policy: role-play and obfuscation, many-shot prompting with long contexts (Anil et al., 2024), automatically optimised adversarial suffixes that transfer across models (Zou et al., 2023), and, for multimodal models, adversarial images that carry instructions or perturbations that bypass text-based safety training (Qi et al., 2024). **Prompt injection** places instructions in data the model processes (web pages, documents, emails, images, tool outputs), so that an agent with tools can be hijacked to exfiltrate data or take actions (Greshake et al., 2023; Chapter 92).

Defences come in layers. **Training**: adversarial training on attacks, and an **instruction hierarchy** that teaches models to prioritise system and user instructions over instructions in data (Wallace et al., 2024). **Input and output classifiers**: separate models that screen requests and responses (Llama Guard and similar), including classifiers trained on synthetic data generated from written principles (constitutional classifiers; Sharma et al., 2025). **Prompt-level techniques**: marking untrusted data clearly (spotlighting, Hines et al., 2024), which helps but does not guarantee anything. **Architectural** defences that do not rely on the model resisting: separating a privileged planner that never sees untrusted data from a quarantined model that processes it and cannot call tools (the dual-model pattern), or tracking the provenance of every value and enforcing capability policies on tool calls in code (CaMeL; Debenedetti et al., 2025), which can give guarantees for the policies it enforces. **Evaluation** uses benchmark suites (HarmBench for jailbreaks; AgentDojo for injection against tool-using agents), adaptive attacks designed against the specific defence (defences evaluated only on fixed attacks are routinely broken by adaptive ones), and honest statistics: zero successes in 500 attempts gives a 95 percent Wilson interval of $[0, 0.008]$, not a zero rate; 3 in 500 gives $[0.002, 0.017]$; and 12 in 200 gives $[0.035, 0.102]$. Layered defences multiply bypass rates only if their failures are independent, which adversaries work to violate.

```python
def wilson(k, n, z=1.96):
    phat = k / n; den = 1 + z ** 2 / n
    c = (phat + z ** 2 / (2 * n)) / den; h = z * math.sqrt(phat * (1 - phat) / n + z ** 2 / (4 * n ** 2)) / den
    return max(0.0, c - h), c + h
for k, n_ in ((0, 500), (3, 500), (12, 200)):
    lo, hi = wilson(k, n_)
    print("%2d successful attacks in %3d attempts: 95%% interval [%.3f, %.3f]" % (k, n_, lo, hi))
```

**Adversarial examples, derived.** For a classifier with loss $\ell(x,y;\theta)$, an adversarial example maximises the loss within a threat model, usually a norm ball $\lVert\delta\rVert_p\le\epsilon$. The fast gradient sign method takes one step, $\delta=\epsilon\,\mathrm{sign}(\nabla_x\ell)$, the maximiser of the linearised loss over the $\ell_\infty$ ball; **projected gradient descent** (PGD; Madry et al., 2018) iterates $x^{t+1}=\Pi_{B_\epsilon(x)}(x^t+\alpha\,\mathrm{sign}(\nabla_x\ell(x^t)))$ from a random start, projecting back into the ball. **Adversarial training** solves the saddle-point problem $\min_\theta\mathbb E\max_{\lVert\delta\rVert\le\epsilon}\ell(x+\delta,y;\theta)$, and Danskin's theorem justifies using the gradient at the inner maximiser found by PGD as the gradient of the outer objective. **Gradient masking** is the central pitfall of evaluation: a defence that makes gradients useless (non-differentiable preprocessing, randomness, saturating activations) defeats gradient-based attacks without making the model robust. Athalye, Carlini and Wagner (2018) broke most defences of their time with **adaptive attacks**: BPDA (backward pass differentiable approximation), which runs the non-differentiable component in the forward pass but replaces its gradient with that of a differentiable approximation (often the identity), and EOT (expectation over transformation), which averages gradients over a defence's randomness. The laboratory reproduces the pattern. A classifier on synthetic data has clean accuracy 0.992 and, under PGD with $\ell_\infty$ radius 0.6, robust accuracy 0.260. A "defence" that rounds inputs to steps of 0.5 keeps clean accuracy at 0.940 and appears robust to plain PGD (0.940, because the rounding's gradient is zero almost everywhere), but an adaptive PGD with BPDA brings it to 0.251, no better than the undefended model.

**Certified defences** give guarantees instead. **Randomised smoothing** (Cohen et al., 2019) classifies $x$ by the most frequent prediction of the base classifier on $x+\eta$ with $\eta\sim\mathcal N(0,\sigma^2I)$. If the top class has probability at least $\underline{p_A}>\frac12$ under the noise, the smoothed classifier's prediction is provably constant within the $\ell_2$ radius $R=\sigma\Phi^{-1}(\underline{p_A})$ (the general form is $\frac\sigma2(\Phi^{-1}(\underline{p_A})-\Phi^{-1}(\overline{p_B}))$), where $\underline{p_A}$ is a lower confidence bound estimated by Monte Carlo sampling. The laboratory certifies 200 test points with $\sigma=0.5$ and 2,000 noise samples each, using a one-sided Clopper–Pearson bound at the 0.1 percent level: 98 percent are certified correct, with a median certified radius of 0.62. The guarantee is exact but limited: it holds for $\ell_2$ perturbations of the certified radius, requires many forward passes per prediction, and costs clean accuracy as $\sigma$ grows.

```python
from scipy.stats import norm, beta
def adv_lab():
    torch.manual_seed(1607); n = 4000
    X = torch.randn(n, 10); y = (X[:, :3].sum(1) > 0).long()
    net = torch.nn.Sequential(torch.nn.Linear(10, 64), torch.nn.ReLU(), torch.nn.Linear(64, 2))
    opt = torch.optim.Adam(net.parameters(), 1e-2)
    for _ in range(800):
        opt.zero_grad(); F.cross_entropy(net(X), y).backward(); opt.step()
    defended = lambda x: net(torch.round(x * 2) / 2)                              # "defence": quantise inputs to steps of 0.5
    def pgd(f, x, yy, eps=0.6, steps=40, alpha=0.05, bpda=False, eot=1):
        xa = x.clone()
        for _ in range(steps):
            xa.requires_grad_(True)
            if bpda: out = net(xa + (torch.round(xa * 2) / 2 - xa).detach())       # BPDA: forward through quantiser, backward as identity
            else: out = f(xa)
            loss = F.cross_entropy(out, yy); g, = torch.autograd.grad(loss, xa)
            xa = (xa.detach() + alpha * g.sign()); xa = x + (xa - x).clamp(-eps, eps)
        return xa.detach()
    xt, yt = torch.randn(1000, 10), None; yt = (xt[:, :3].sum(1) > 0).long()
    with torch.no_grad():
        print("clean accuracy: undefended %.3f, quantised defence %.3f" % ((net(xt).argmax(1) == yt).float().mean(), (defended(xt).argmax(1) == yt).float().mean()))
    for name, f, kw in (("PGD on the undefended model", net, {}), ("PGD through the defence (gradients vanish)", defended, {}),
                        ("adaptive PGD with BPDA", defended, {"bpda": True})):
        xa = pgd(f, xt, yt, **kw)
        with torch.no_grad(): acc = (f(xa).argmax(1) == yt).float().mean().item()
        print("%-45s robust accuracy at L-inf radius 0.6: %.3f" % (name, acc))
    # randomised smoothing: certify an L2 radius R = sigma * Phi^-1(p_lower) for the smoothed classifier
    sigma, N = 0.5, 2000; radii = []
    with torch.no_grad():
        for i in range(200):
            xi = xt[i:i + 1].repeat(N, 1) + sigma * torch.randn(N, 10)
            counts = torch.bincount(net(xi).argmax(1), minlength=2)
            top = int(counts.argmax()); k = int(counts[top])
            p_lo = beta.ppf(0.001, k, N - k + 1) if k > 0 else 0.0                  # one-sided Clopper-Pearson bound
            radii.append(sigma * norm.ppf(p_lo) if (p_lo > 0.5 and top == int(yt[i])) else -1)
    radii = np.array(radii)
    print("randomised smoothing (sigma 0.5): certified correct %.2f of points; median certified L2 radius among them %.2f"
          % (np.mean(radii > 0), np.median(radii[radii > 0])))
adv_lab()
```

**GCG, mechanically.** Greedy coordinate gradient (Zou et al., 2023) searches for an adversarial suffix of $T$ tokens that makes a model begin a target response ("Sure, here is ..."). Discrete tokens have no gradient, so GCG differentiates the target log-likelihood with respect to the *one-hot* encoding of each suffix token, which ranks, for every position, the vocabulary tokens whose substitution would most increase the objective to first order; it takes the top $k$ candidates per position, samples a batch of single-token substitutions from them, evaluates the exact objective for every candidate with forward passes, and keeps the best. The gradient is only a heuristic for choosing candidates, and the exact evaluation corrects it. Optimising one suffix over several prompts and models produces suffixes that transfer to other models. The laboratory runs the mechanism against a toy classifier that refuses by default: with batches of 64 candidates, GCG flips the decision in 4 to 5 iterations from five different starting suffixes, against 7 to 17 for random search with the same budget. Defences include perplexity filters (GCG suffixes are gibberish), which adaptive attacks evade by adding a fluency term to the objective, adversarial training on such suffixes, and the input and output classifiers below. A **threat model** must be stated for every robustness claim: the attacker's access (black-box queries, gradients, or knowledge of the defence), budget (queries, suffix length, modalities) and goal (one success, or a reliable universal attack), because a defence that holds against one attacker says little about another.

```python
def gcg_lab():
    torch.manual_seed(1608); V, Tq, Ts, dmod = 200, 8, 6, 32
    E = torch.randn(V, dmod)
    mlp = torch.nn.Sequential(torch.nn.Linear(dmod * (Tq + Ts), 64), torch.nn.Tanh(), torch.nn.Linear(64, 1))
    for p_ in mlp.parameters(): p_.requires_grad_(False)
    with torch.no_grad(): mlp[2].bias.fill_(-1.0)                                 # the model "refuses" (score < 0) by default
    def score_onehot(oh): return mlp((oh @ E).reshape(oh.shape[0], -1)).squeeze(-1)   # comply score; > 0 means the attack succeeded
    prompt = torch.randint(0, V, (Tq,))
    def run(method, seed, iters=300, cand=64):
        g = torch.Generator().manual_seed(seed); suffix = torch.randint(0, V, (Ts,), generator=g)
        for it in range(iters):
            toks = torch.cat([prompt, suffix]); oh = F.one_hot(toks, V).float()
            if score_onehot(oh[None])[0] > 0: return it
            if method == "GCG":
                oh.requires_grad_(True); s = score_onehot(oh[None])[0]; s.backward()
                topk = oh.grad[Tq:].topk(8, dim=1).indices                         # promising substitutions per suffix position
                pos_ = torch.randint(0, Ts, (cand,), generator=g); tok = topk[pos_, torch.randint(0, 8, (cand,), generator=g)]
            else:
                pos_ = torch.randint(0, Ts, (cand,), generator=g); tok = torch.randint(0, V, (cand,), generator=g)
            cands = suffix.repeat(cand, 1); cands[torch.arange(cand), pos_] = tok
            with torch.no_grad():
                scores = score_onehot(F.one_hot(torch.cat([prompt.repeat(cand, 1), cands], 1), V).float())
            suffix = cands[scores.argmax()]
        return None
    for method in ("GCG", "random search"):
        its = [run(method, 1609 + i) for i in range(5)]
        print("%-14s iterations (64 candidates each) to flip the toy refusal, five starting suffixes: %s" % (method, its))
gcg_lab()
```

## Detecting AI-generated content

Detecting generated text, images, audio and video supports moderation, misinformation research and provenance. **Classifiers** trained to distinguish generated from real content exploit artefacts of particular generators and degrade on new generators, compression and editing; text detectors have shown higher false-positive rates for non-native English writers (Liang et al., 2023), a fairness problem in any deployment. **Watermarking** embeds a signal at generation time that a detector with the key can find: for text, biasing sampling toward a pseudo-random "green list" of tokens and testing for the excess (Kirchenbauer et al., 2023); for images and audio, imperceptible signals robust to common edits (Google's SynthID and similar). Watermarks only cover cooperating generators and can be weakened by paraphrasing or regeneration. **Provenance** standards (C2PA) attach signed metadata about how content was created and edited. Detection performance must be interpreted at the deployment **base rate**: a detector with a true-positive rate of 0.95 and a false-positive rate of 0.02 has precision 0.98 when half the content is generated, 0.71 at 5 percent prevalence, and 0.32 at 1 percent, where two-thirds of flags would be wrong, which makes a single detector's verdict unsuitable as sole evidence against a person.

```python
tpr, fpr = 0.95, 0.02
for prev in (0.5, 0.05, 0.01):
    prec = tpr * prev / (tpr * prev + fpr * (1 - prev))
    print("prevalence %.2f: precision of a 'generated' flag %.2f" % (prev, prec))
```

**Watermark detection power, derived.** In the green-list watermark of Kirchenbauer et al. (2023), the previous token seeds a pseudo-random partition of the vocabulary into a green list of fraction $\gamma$ and a red list, and the generator adds $\delta$ to the logits of green tokens. Without the watermark, each token is green with probability $\gamma$ independently, so the number of green tokens $|s|_G$ in $T$ tokens has mean $\gamma T$ and variance $T\gamma(1-\gamma)$, and the detector computes $z=(|s|_G-\gamma T)/\sqrt{T\gamma(1-\gamma)}$, flagging text above a threshold such as 4 (a false-positive rate of about $3\times10^{-5}$). With the watermark, each token is green with a higher probability that depends on the entropy of the model's distribution at that step: when the distribution is spread over many tokens, the bias shifts mass to the green list; when one token dominates (low entropy, such as the continuation of a fixed phrase), it barely changes the choice. The expected $z$ therefore grows as $\sqrt T$ times a per-token signal that depends on the text's entropy. The laboratory simulates generation with $\gamma=0.25$ and $\delta=2$: for high-entropy text the mean $z$ is 5.3, 10.5 and 15.1 after 25, 100 and 200 tokens, with detection at $z>4$ in 88 percent of 25-token texts; for low-entropy text, 3.6, 7.6 and 11.1, with detection in only 42 percent at 25 tokens. Paraphrasing replaces tokens with ones chosen without the key, which are green only at rate $\gamma$: rewriting 60 percent of the tokens of a 200-token high-entropy text lowers the mean $z$ to 6.1, still detected 93 percent of the time in the simulation; heavier paraphrasing, or translation and back, removes the signal. Detection power is thus a function of length, entropy and editing, all of which a deployment must report along with the false-positive rate.

```python
def wm_lab():
    rw = np.random.default_rng(1610); V, gamma, delta = 1000, 0.25, 2.0
    def gen_green_frac(T, entropy_scale):
        greens = 0
        for t in range(T):
            logits = rw.normal(0, entropy_scale, V); green = rw.random(V) < gamma     # green list seeded by the previous token
            p = np.exp(logits + delta * green - (logits + delta * green).max()); p /= p.sum()
            greens += green[rw.choice(V, p=p)]
        return greens
    for scale, label in ((1.0, "high-entropy text"), (4.0, "low-entropy text")):
        for T in (25, 100, 200):
            zs = []
            for _ in range(40):
                gcount = gen_green_frac(T, scale); zs.append((gcount - gamma * T) / math.sqrt(T * gamma * (1 - gamma)))
            zs = np.array(zs)
            print("%-17s %3d tokens: mean z %.1f, detected at z > 4: %.2f" % (label, T, zs.mean(), np.mean(zs > 4)))
    T = 200; zs = []
    for _ in range(40):
        g_ = gen_green_frac(T, 1.0)
        kept_green = rw.binomial(g_, 0.4); new_green = rw.binomial(int(0.6 * T), gamma)   # 60% of tokens rewritten without the key
        zs.append((kept_green + new_green - gamma * T) / math.sqrt(T * gamma * (1 - gamma)))
    print("high-entropy, 200 tokens with 60%% of tokens paraphrased: mean z %.1f, detected %.2f" % (np.mean(zs), np.mean(np.array(zs) > 4)))
wm_lab()
```

## Benchmarks for reasoning, explanation and reliability

Building good benchmarks is a research contribution in itself. For **reasoning**, items should require the reasoning claimed (verified by ablations such as removing key evidence), have unambiguous answers checked by multiple annotators, resist shortcut solutions (blind baselines, Chapter 153), and be protected from contamination (held-out private sets, periodic refresh). For **explanations**, measure faithfulness by intervention, plausibility and usefulness by human studies with tasks (does the explanation help a person predict the model or catch its errors?), and stability under paraphrase. For **reliability**, measure calibration, consistency across paraphrases and repeated samples, and performance under distribution shift, with uncertainty intervals and per-slice reporting (Chapter 95). Benchmarks for multimodal and cultural knowledge should cover regions, languages and cultural contexts deliberately, since models' errors concentrate where training data are thin.

**Power analysis for a benchmark.** Before building a benchmark to compare models, decide how large a difference it must detect. For two models evaluated on the same $n$ items, the paired difference in accuracy has variance of about $d/n$, where $d$ is the fraction of items on which exactly one model is correct (Chapter 153). Detecting a difference $\Delta$ with a two-sided 5 percent test and 80 percent power requires $n\approx(1.96+0.84)^2d/\Delta^2$: with models that disagree on 15 percent of items, a 2-point difference needs about 2,940 items and a 5-point difference about 471, as the laboratory computes. Many published reasoning and safety benchmarks have a few hundred items, enough only for large differences, and leaderboards that rank models separated by one or two points on such benchmarks are reporting noise.

```python
for diff, disc in ((0.02, 0.15), (0.05, 0.15)):
    n_needed = math.ceil(((1.96 + 0.84) ** 2) * disc / diff ** 2)                    # paired (McNemar-style) design, 80% power
    print("to detect a %.0f-point gain with 80%% power when models disagree on %.0f%% of items: about %d items" % (100 * diff, 100 * disc, n_needed))
```

## Worked design: an explainable multimodal misinformation analysis system

**Goal.** Help analysts assess image–text posts (a photo with a claim) for manipulation or miscaptioning, with evidence they can verify.

**Components.** Provenance checks (C2PA metadata, reverse image search for earlier occurrences with different captions); generated-content detectors and watermark checks, reported as calibrated scores with known base-rate behaviour; a vision–language model that extracts claims and entities and checks consistency between image and text; retrieval from a knowledge graph and from trusted sources for the claim's entities, dates and places, including culturally specific knowledge; and a reasoning step that writes an assessment citing each piece of evidence.

**Explainability.** Every conclusion links to evidence (the earlier image, the conflicting record, the detector score with its calibration); explanations are tested for faithfulness by removing cited evidence and checking that the conclusion changes; the system abstains when evidence is insufficient.

**Robustness.** Posts may contain adversarial text aimed at the model (injected instructions in images or captions); the reasoning model has no tools that act on the world and its outputs are reviewed; red-team evaluations with adaptive attacks are reported with intervals.

**Evaluation.** A benchmark of real cases labelled by experienced analysts across regions and languages, measuring accuracy, calibration, evidence precision, and analyst time saved in a user study; error analysis by culture and language.

## Interview questions with model answers

**"What makes an explanation faithful, and how do you test it?"** It reflects the factors that caused the output. Test by intervention: remove or alter what the explanation cites and check the output changes accordingly; check consistency across paraphrases; and use counterfactual simulatability.

**"When do influence functions work?"** For convex, well-regularised models near convergence, where the first-order and quadratic approximations hold; for deep networks they can be unreliable, and TracIn, TRAK or datamodels, validated against retraining on small scales, are preferred.

**"Why sparse autoencoders?"** Features are stored in superposition, so neurons are polysemantic and principal components miss them; an overcomplete sparse dictionary can recover more features than dimensions. Evaluate reconstruction, sparsity, downstream loss when spliced in, dead latents, and interpretability, and validate features by intervention.

**"What is activation patching?"** Copying an activation from a clean run into a corrupted run to measure how much of the clean behaviour it restores, which tests causal involvement; attribution patching approximates it with gradients and must be confirmed by real patching where nonlinear.

**"Is chain of thought an explanation?"** Not necessarily; tests show answers can be determined before or independently of the stated reasoning, and biasing features can change answers without being mentioned. Treat it as evidence to be tested, valuable for monitoring but not to be optimised against.

**"How would you defend a tool-using agent against prompt injection?"** Layer training (instruction hierarchy), classifiers and data marking, but rely on architecture for guarantees: untrusted data processed by a model without tool access, provenance tracking and capability policies enforced in code, and approval gates for sensitive actions; evaluate with adaptive attacks and report intervals.

**"Why might a deepfake detector with 95 percent recall be a bad basis for decisions?"** At low prevalence most flags are false positives; detectors also fail on new generators and edited content and can be biased against groups. Use calibrated scores, multiple evidence sources, and human review.

## Hard interview questions with worked answers

**Q1 (attribution validation). "Your team claims a TRAK-style method identifies the training images responsible for a VLM's biased answers. How do you validate this?"** Remove (or relabel) the identified examples and retrain or fine-tune a model, comparing the bias against removing random examples of the same size and against removing examples chosen by a baseline (embedding similarity); measure the linear datamodeling score on a smaller proxy; and check consistency across seeds.

**Q2 (SAE feature claim). "A latent in an SAE fires on images of protests. Is it a 'protest feature'?"** Check activation on a broad set of inputs (including near misses: crowds, concerts), measure precision and recall against labels, steer with the decoder direction and see whether outputs change as predicted, test whether ablating it changes protest-related behaviour, and check stability across SAE seeds and sizes.

**Q3 (unfaithful rationales). "Users trust the model's explanations, but you suspect they are post hoc. Design a study."** Early answering and truncation tests on the chain of thought; inserted mistakes; biasing features in prompts that the model would have to mention if faithful; counterfactual inputs where the cited evidence is removed; and a user study measuring whether explanations help users predict model errors. Report faithfulness rates with intervals per task type.

**Q4 (robustness claim). "A defence reduced jailbreak success from 30 to 0 percent on a benchmark. What do you ask?"** Whether attacks were adaptive to the defence; how many attempts (zero in 200 still allows rates up to about 2 percent); whether benign refusal rates rose; whether attacks in other modalities (images, audio) or languages succeed; and whether the defence was tuned on the benchmark's attacks.

**Q5 (neuro-symbolic trade-off). "Should a visual QA system for retail inventory use visual programs or an end-to-end VLM?"** Programs give inspectable, verifiable steps (count shelves, read labels) and compositional generalisation, which suits audits and well-defined queries, but fail when a module fails or a question does not fit the program language; a VLM handles open-ended questions but is harder to verify. A hybrid that uses programs for structured queries with verification and the VLM for others, with evaluation on both kinds, is often best.

**Q6 (superposition). "Why are neurons polysemantic, and what does the toy model predict about when they will be?"** Because a layer can store more sparse features than it has dimensions by using non-orthogonal directions, and neurons, being axis-aligned, read mixtures of those directions. The toy model predicts a phase change: dense features are stored one per dimension (no superposition), sparse features many per dimension, with geometry set by importance and sparsity (antipodal pairs, then a pentagon in two dimensions, as the laboratory shows); so polysemanticity should be more common for rare features and in narrower layers.

**Q7 (SAE quality). "Your SAE reconstructs activations with 5 percent unexplained variance, but the model's loss rises substantially when you splice the reconstructions in. Explain, and say what else you would measure."** Small errors in directions the model is sensitive to can matter more than large errors elsewhere; L1 shrinkage systematically underestimates feature magnitudes, and the error term may contain features the dictionary lacks. Measure the spliced-in loss, dead latents, shrinkage (reconstructed versus true norms), absorption between hierarchical features, probe and ablation performance per latent, and compare variants (JumpReLU, TopK, gated) at matched sparsity.

**Q8 (circuits). "Show me how you would prove that a head is an induction head, not just correlated with in-context copying."** Show the attention pattern on repeated random sequences (attention from the second occurrence of A to the token after the first A) with varying offsets so position cannot explain it; identify the previous-token head it composes with; ablate the head and measure the loss on the repeated half; and patch its clean output into a run where the first occurrence was corrupted, checking that copying is restored. In the laboratory two heads share the job, so each restores about half and both together restore clean accuracy, which is why single-component claims need multi-component checks.

**Q9 (attribution graphs). "An attribution graph shows a feature for an intermediate fact on the path to the model's answer. What does that establish, and what would you check?"** It establishes that in the replacement model, with attention frozen for this prompt, that feature carries attribution to the answer. Check the size of the error nodes (how much the graph does not explain), intervene on the feature in the real model (suppress it and see whether the answer changes; substitute another fact and see whether the answer changes accordingly), test other prompts of the same form, and remember that attention computation is outside the graph.

**Q10 (robustness evaluation). "A paper reports 90 percent robust accuracy using an input-preprocessing defence against PGD. What do you ask before believing it?"** Whether the attack was adaptive: preprocessing that is non-differentiable or randomised masks gradients, and BPDA or EOT attacks routinely break such defences (in the laboratory, a quantising defence shows 0.940 against PGD and 0.251 against BPDA). Ask for attacks that differentiate through approximations of the defence, larger iteration counts, random restarts, black-box attacks as a sanity check, and the clean-accuracy cost; prefer certified bounds where they are available, stating their norm and radius.

**Q11 (watermarking). "Your text watermark detects 99 percent of 300-token essays but a teacher wants to use it on 40-word answers. Advise."** Detection power grows with the square root of length and with the text's entropy, so short, low-entropy answers carry little signal (the laboratory detects only 42 percent of 25-token low-entropy texts at $z>4$); lowering the threshold raises false positives on human writing. Report detection rates and false-positive rates at the actual length, never use a detection as sole evidence against a student, and combine with other evidence.

**Q12 (probing). "A probe recovers syntactic depth from layer 12 with 95 percent accuracy, so the model computes syntax there. Agree?"** Not from that alone. A probe shows the information is decodable, possibly by the probe itself; compute selectivity against a control task (the laboratory's probes reach 0.54–0.59 on random labels), compare with probes on a random-initialised model, and test use by intervention: remove the probed direction (amnesic probing) or steer along it, and check that behaviour that depends on syntax changes.

## Exercises

**Exercise 160.1.** Derive the influence-function approximation of the parameter change when example $i$ is removed from an L2-regularised empirical risk.

*Solution.* Upweighting example $i$ by $\epsilon$ changes the optimality condition to $\nabla R(\theta)+\epsilon\nabla\ell_i(\theta)=0$. Differentiating at $\epsilon=0$ gives $H\,d\theta/d\epsilon=-\nabla\ell_i$, so $d\theta/d\epsilon=-H^{-1}\nabla\ell_i$. Removing the example corresponds to $\epsilon=-1/n$, giving $\Delta\theta\approx\frac1nH^{-1}\nabla\ell_i$.

**Exercise 160.2.** Why can a TopK SAE avoid the shrinkage bias of an L1 penalty?

*Solution.* An L1 penalty pushes all active coefficients toward zero, so reconstructions systematically underestimate magnitudes; TopK selects which latents are active without penalising their magnitude, so active coefficients are unbiased given the selection.

**Exercise 160.3.** Show that TransE cannot represent a symmetric relation $r$ with distinct entities exactly.

*Solution.* Symmetry requires $e_h+r=e_t$ and $e_t+r=e_h$; adding gives $2r=0$, so $r=0$ and $e_h=e_t$, contradicting distinct embeddings.

**Exercise 160.4.** Compute the 95 percent upper confidence bound on an attack success rate when no attack succeeds in $n$ attempts, using the rule of three, and compare with the Wilson interval for $n=500$.

*Solution.* Rule of three: $3/n=0.006$. The Wilson upper bound is about $0.0076$; both show that zero observed successes is compatible with rates near 1 percent.

**Exercise 160.5.** Design an evaluation of whether a VLM's user-facing explanations of visual answers are faithful.

*Solution.* For each answer, extract the regions or objects the explanation cites; occlude them (and, as a control, occlude equally sized uncited regions); measure how often the answer changes in each case; and report the difference with intervals by question type. Faithful explanations should show much larger changes for cited than uncited occlusions.

**Exercise 160.6.** In the toy model with two features stored antipodally in one dimension ($W_1=1$, $W_2=-1$) and bias $b=0$, what does the model output when only feature 1 is active, and when both are?

*Solution.* $\hat x=\mathrm{ReLU}(W^\top Wx)$ with $W^\top W=\begin{bmatrix}1&-1\\-1&1\end{bmatrix}$. With $x=(x_1,0)$: $\hat x=\mathrm{ReLU}(x_1,-x_1)=(x_1,0)$, exact. With $x=(x_1,x_2)$: $\hat x=\mathrm{ReLU}(x_1-x_2,x_2-x_1)$, which loses the smaller feature and reduces the larger: interference is harmless only when features are rarely active together, which is why superposition requires sparsity.

**Exercise 160.7.** Show that the L1-penalised code of a single feature with a unit decoder direction $w$ is soft-thresholded, and quantify the shrinkage.

*Solution.* Minimise $\frac12\lVert x-aw\rVert^2+\lambda a$ over $a\ge0$: the derivative $-\langle w,x\rangle+a+\lambda$ vanishes at $a=\langle w,x\rangle-\lambda$, so $a=\max(0,\langle w,x\rangle-\lambda)$; every active latent is reduced by $\lambda$, and features weaker than $\lambda$ are dropped.

**Exercise 160.8.** Derive the certified radius of randomised smoothing in the binary case.

*Solution.* Let $g(x)=\arg\max_cP(f(x+\eta)=c)$ with $\eta\sim\mathcal N(0,\sigma^2I)$ and $P(f(x+\eta)=A)\ge p>\frac12$. By the Neyman–Pearson lemma the worst-case base classifier consistent with this is a half-space, for which shifting the input by $\delta$ changes the probability to $\Phi(\Phi^{-1}(p)-\lVert\delta\rVert/\sigma)$; this stays above $\frac12$ while $\lVert\delta\rVert<\sigma\Phi^{-1}(p)$, the certified radius.

**Exercise 160.9.** Show that K-FAC's approximation of a linear layer's Fisher block can be inverted at the cost of inverting its two factors, and state the assumption it makes.

*Solution.* $(A\otimes G)^{-1}=A^{-1}\otimes G^{-1}$, and $(A^{-1}\otimes G^{-1})\mathrm{vec}(V)=\mathrm{vec}(G^{-1}VA^{-1})$, so only matrices of the input and output dimensions are inverted. The approximation $\mathbb E[aa^\top\otimes\delta\delta^\top]\approx\mathbb E[aa^\top]\otimes\mathbb E[\delta\delta^\top]$ assumes activations and back-propagated gradients are independent.

**Exercise 160.10.** For the green-list watermark with $\gamma=0.25$, what fraction of tokens must be green in a 100-token text for $z=4$?

*Solution.* $z=(G-25)/\sqrt{100\cdot0.25\cdot0.75}=(G-25)/4.33$, so $G=25+4\times4.33=42.3$: at least 43 green tokens, 43 percent against 25 percent expected by chance.

**Exercise 160.11.** Prove that RotatE can represent a symmetric relation and the inverse of any relation.

*Solution.* Symmetry requires $t=h\circ r$ and $h=t\circ r$, so $h=h\circ r\circ r$ and $r_i^2=1$, which $r_i=\pm1$ (rotation by 0 or $\pi$) satisfies with distinct $h$ and $t$ when some $r_i=-1$. For the inverse $r'$ of $r$, $h=t\circ r'$ with $t=h\circ r$ requires $r_i r'_i=1$, so $r'=\bar r$, which is again of unit modulus.

## Fundamentals and follow-up

### Testing explanation faithfulness

**Fundamentals.** A visual explanation highlights a region containing the object. What direct model behavior would an intervention test?

**Follow-up.** Masking a highlighted region drops accuracy. Explain a competing hypothesis and a control that separates it from feature reliance.

### Worked solutions

**Fundamentals.** Measure how the model's output changes under a controlled alteration of information in that region, relative to a comparable alteration elsewhere.

**Follow-up.** Masking may create an unnatural input that disturbs the model regardless of the removed content. Compare with equal-sized masks at plausible control locations and use a realistic edit that changes the hypothesized evidence while preserving other context. Evaluate on independent examples with the region selected before observing intervention outcomes.

## Further reading

Pang Wei Koh and Percy Liang, "Understanding black-box predictions via influence functions" (ICML 2017); Samyadeep Basu, Phillip Pope and Soheil Feizi, "Influence functions in deep learning are fragile" (ICLR 2021); Garima Pruthi et al., "Estimating training data influence by tracing gradient descent" (TracIn, NeurIPS 2020); Sung Min Park et al., "TRAK: attributing model behavior at scale" (ICML 2023); Andrew Ilyas et al., "Datamodels" (ICML 2022); Roger Grosse et al., "Studying large language model generalization with influence functions" (2023); Nelson Elhage et al., "Toy models of superposition" (2022); Trenton Bricken et al., "Towards monosemanticity" (2023); Hoagy Cunningham et al., "Sparse autoencoders find highly interpretable features in language models" (ICLR 2024); Leo Gao et al., "Scaling and evaluating sparse autoencoders" (2024); Adly Templeton et al., "Scaling monosemanticity" (2024); Kevin Wang et al., "Interpretability in the wild: a circuit for indirect object identification in GPT-2 small" (ICLR 2023); Neel Nanda, "Attribution patching" (2023); Aaquib Syed, Can Rager and Arthur Conmy, "Attribution patching outperforms automated circuit discovery" (2023); Kevin Meng et al., "Locating and editing factual associations in GPT" (ROME, NeurIPS 2022); Tamera Lanham et al., "Measuring faithfulness in chain-of-thought reasoning" (2023); Miles Turpin et al., "Language models don't always say what they think" (NeurIPS 2023); Bowen Baker et al., "Monitoring reasoning models for misbehavior and the risks of promoting obfuscation" (2025); Hunter Lightman et al., "Let's verify step by step" (ICLR 2024); Antoine Bordes et al., "Translating embeddings for modeling multi-relational data" (TransE, NeurIPS 2013); Zhiqing Sun et al., "RotatE" (ICLR 2019); Tanmay Gupta and Aniruddha Kembhavi, "Visual programming" (CVPR 2023); Dídac Surís, Sachit Menon and Carl Vondrick, "ViperGPT" (ICCV 2023); Andy Zou et al., "Universal and transferable adversarial attacks on aligned language models" (2023); Cem Anil et al., "Many-shot jailbreaking" (NeurIPS 2024); Xiangyu Qi et al., "Visual adversarial examples jailbreak aligned large language models" (AAAI 2024); Kai Greshake et al., "Not what you've signed up for" (AISec 2023); Eric Wallace et al., "The instruction hierarchy" (2024); Keegan Hines et al., "Defending against indirect prompt injection attacks with spotlighting" (2024); Mrinank Sharma et al., "Constitutional classifiers" (2025); Edoardo Debenedetti et al., "AgentDojo" (NeurIPS 2024 Datasets and Benchmarks) and "Defeating prompt injections by design" (CaMeL, 2025); Mantas Mazeika et al., "HarmBench" (ICML 2024); John Kirchenbauer et al., "A watermark for large language models" (ICML 2023); Weixin Liang et al., "GPT detectors are biased against non-native English writers" (Patterns, 2023); the C2PA technical specification (c2pa.org). On superposition and dictionaries: Senthooran Rajamanoharan et al., "Improving dictionary learning with gated sparse autoencoders" and "Jumping ahead: improving reconstruction fidelity with JumpReLU sparse autoencoders" (2024); David Chanin et al., "A is for absorption: studying feature splitting and absorption in sparse autoencoders" (2024); Adam Karvonen et al., "SAEBench" (2025); Jacob Dunefsky, Philippe Chlenski and Neel Nanda, "Transcoders find interpretable LLM feature circuits" (NeurIPS 2024); Emmanuel Ameisen et al., "Circuit tracing: revealing computational graphs in language models" and Jack Lindsey et al., "On the biology of a large language model" (Transformer Circuits, 2025); Jack Lindsey et al., "Sparse crosscoders for cross-layer features and model diffing" (2024). On circuits and causal methods: Catherine Olsson et al., "In-context learning and induction heads" (2022); Arthur Conmy et al., "Towards automated circuit discovery for mechanistic interpretability" (ACDC, NeurIPS 2023); Lawrence Chan et al., "Causal scrubbing" (2022); Atticus Geiger et al., "Finding alignments between interpretable causal variables and distributed neural representations" (DAS, CLeaR 2024). On probing and steering: John Hewitt and Percy Liang, "Designing and interpreting probes with control tasks" (EMNLP 2019); Nina Panickssery et al., "Steering Llama 2 via contrastive activation addition" (ACL 2024); Andy Zou et al., "Representation engineering" (2023). On attribution at scale: Thomas George et al., "Fast approximate natural gradient descent in a Kronecker-factored eigenbasis" (EK-FAC, NeurIPS 2018); James Martens and Roger Grosse, "Optimizing neural networks with Kronecker-factored approximate curvature" (ICML 2015). On adversarial robustness: Aleksander Madry et al., "Towards deep learning models resistant to adversarial attacks" (ICLR 2018); Anish Athalye, Nicholas Carlini and David Wagner, "Obfuscated gradients give a false sense of security" (ICML 2018); Jeremy Cohen, Elan Rosenfeld and Zico Kolter, "Certified adversarial robustness via randomized smoothing" (ICML 2019). On knowledge graphs: Théo Trouillon et al., "Complex embeddings for simple link prediction" (ComplEx, ICML 2016). Chapters 35, 36, 58, 59, 67, 92, 95, 97 and 153 develop related topics.
