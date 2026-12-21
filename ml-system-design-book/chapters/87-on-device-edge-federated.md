# On-device, edge, and federated systems

A phone can answer a keyboard prediction without a network round trip. It also has less memory, power and cooling than a server, and users may go weeks without installing an update. A device model has to fit the phones people own and remain available as software and network conditions change.

Start with what needs to work offline, what can be stored or sent, and how to recover from a failed update. If some training takes place on devices, then ask which devices participate and what information their updates reveal.

## Why and when to run on the device

The case for the edge rests on five properties. **Latency**: no network round trip, which matters for interactive features (keyboards, camera effects, voice) and is mandatory for control loops (vehicles, robots). **Availability**: works offline and in poor connectivity. **Privacy**: raw data (keystrokes, photos, audio, health signals, location) never leaves the device, which reduces risk and regulatory burden. **Cost**: the user's hardware does the computation. **Bandwidth**: sending video or sensor streams to a server is expensive. The constraints are equally concrete: **memory** (a phone may afford tens to a few hundred megabytes for a model, more for flagship features), **compute** (mobile neural accelerators deliver trillions of low-precision operations per second, far below a data-centre accelerator), **power and heat** (sustained computation drains batteries and triggers thermal throttling, which reduces performance mid-session), **heterogeneity** (thousands of device models with different chips, operating system versions and runtime capabilities), and **update logistics** (models ship through app updates or downloads and run on hardware the developer does not control).

The decision is per feature. Running on device is natural when inputs are already there and private, latency matters, and a small model suffices. Running in the cloud is natural when the model is large, needs fresh global data (search, recommendations over a catalogue), or must be updated frequently. Many features are **hybrid**.

## Making models fit

Compression techniques from Chapter 45 are the main tools. **Quantization** to 8-bit integers (or 4-bit for weights) shrinks models four to eight times relative to 32-bit floats and runs efficiently on mobile accelerators that are designed for low-precision arithmetic; post-training quantization with calibration on representative inputs is usually enough at 8 bits, while 4-bit and lower benefit from quantization-aware training. **Pruning** removes weights or structures; structured pruning (channels, heads, layers) gives real speed-ups on mobile hardware, while unstructured sparsity rarely does. **Distillation** trains a small student from a large teacher and is often the most effective way to obtain a strong small model. **Efficient architectures** designed for mobile (depthwise separable convolutions in MobileNets, compound scaling in EfficientNets, neural architecture search with latency measured on the target device) set the starting point.

**Runtimes** execute models on device: Core ML on Apple platforms, LiteRT (formerly TensorFlow Lite) and ExecuTorch on Android and embedded targets, ONNX Runtime Mobile, and vendor-specific delegates that dispatch supported operations to neural processing units. Two practical problems recur. **Operator support**: an operation the accelerator does not support falls back to the CPU, often making the whole model slow, so models are designed and validated against the target runtime's operator set. **Device variability**: the same model runs at very different speeds and sometimes with slightly different numerics across devices, so performance and accuracy are tested on a device lab covering the fleet's main chips, and features may be gated by device capability.

## On-device language models

Small language models (roughly one to a few billion parameters) now run on phones and laptops for summarization, writing assistance and private queries. Their performance follows the memory-bandwidth argument of Chapter 69: decoding one token reads all weights once, so tokens per second are bounded by memory bandwidth divided by model size in bytes. A 3-billion-parameter model quantized to 4 bits occupies about 1.5 GB; with about 50 GB/s of memory bandwidth on a recent phone, decoding is bounded near 30 tokens per second, before accounting for compute and thermal limits. Prompt processing (prefill) is compute-bound and benefits from the neural accelerator. Memory is shared with the operating system and other apps, so a model of several gigabytes may be evicted, and loading it again takes seconds; systems keep models memory-mapped and small. Adapters (low-rank fine-tunings) specialize one base model for several tasks without storing several models. Quality on device is lower than a frontier server model, so hybrid designs route hard requests to the cloud.

## Distributing, updating, and rolling back models

A model on a fleet of devices is deployed software. Models ship inside app updates (slow, tied to release cycles) or are **downloaded dynamically** from a model-distribution service, which allows updates between app releases, staged rollouts, and per-device variants (different quantizations for different chips). Each model version declares its **compatibility**: required runtime version, operators, minimum hardware. Rollout proceeds in stages by device cohort (a small fraction, then broader), with on-device metrics compared against the previous version, and every device keeps the previous model for **rollback**; a **kill switch** can disable a feature remotely. Downloads respect user constraints (Wi-Fi only, charging, storage). Because not every device updates, the fleet runs several model versions at once, and any server components they interact with (feature schemas, embedding spaces, response formats) must support all of them, which makes backward compatibility a first-class requirement.

## Hybrid edge–cloud designs

Hybrid designs split work between device and cloud. In a **cascade**, the device handles common or easy cases and escalates to the cloud for hard ones (a keyboard predicts locally; a voice assistant recognizes simple commands locally and sends complex queries to the cloud). In a **split** design, the device computes an intermediate representation (an embedding of an image or of recent activity) and sends that instead of raw data, reducing bandwidth and exposure, though embeddings can leak information and are not automatically private. In a **cloud-assisted** design, the cloud trains models and distributes them, while inference and personal state stay on the device. When requests do go to the cloud, privacy can still be strengthened by processing them in stateless, attested environments that do not retain data and whose software can be inspected (the design Apple calls Private Cloud Compute), so that the cloud extension inherits some of the device's guarantees. The design must handle arbitration between paths, consistent behaviour across them, and graceful degradation when offline.

### Budget an update while the old model is still running

A phone stores a working 48 MB model. The replacement arrives as a 30 MB compressed package and expands to 55 MB. The installer needs 6 MB of temporary workspace. Assume the three new allocations coexist while the existing model stays available. A device with 85 MB of **free** space must fit $30+55+6=91$ MB of additional data, so it is 6 MB short. The old 48 MB is already excluded from the free-space figure. Counting only the final 55 MB would allow an installation the phone cannot finish.

One alternative is to stream decompression into a staged file without retaining the whole package. If the incoming buffer can be bounded at 4 MB and all other costs are unchanged, the additional peak becomes $4+55+6=65$ MB. Keep the existing model as the active version until the complete staged file has been verified and loaded. If the process stops halfway, resume or discard the staged file while the old model is still available. Keep the old file until the rollback policy permits reclaiming it.

```python
free_mb = 85
installed_mb, work_mb = 55, 6
assert 30 + installed_mb + work_mb - free_mb == 6
assert free_mb - (4 + installed_mb + work_mb) == 20
```

Disk space is separate from runtime memory. If the app briefly loads both models during the health check, measure that memory peak on the lowest supported device. A passing install check cannot certify a passing runtime check.

## Federated learning

**Federated learning** trains a shared model across many devices without collecting their data. In **federated averaging** (FedAvg; McMahan et al., 2017), each round proceeds as follows. The server selects a subset of eligible clients (typically devices that are idle, charging and on unmetered networks), sends them the current model $w_t$; each selected client $k$ runs a few epochs of local stochastic gradient descent on its own data, producing $w_t^{(k)}$; clients send back their updates $\Delta_k=w_t^{(k)}-w_t$; and the server averages them, weighted by the number of local examples $n_k$:

```math
w_{t+1}=w_t+\sum_{k\in S_t}\frac{n_k}{\sum_{j\in S_t}n_j}\thinspace\Delta_k.
```

With one local step per round and all clients participating, this is ordinary large-batch gradient descent; multiple local steps reduce communication rounds, which is the point, since communication with phones is slow and expensive.

**Heterogeneity** is the central difficulty. Clients' data are **not identically distributed** (each user types differently, photographs different things), so local training on several epochs pulls each client's model toward its own optimum (**client drift**), and averaging drifted models can converge slowly or to a worse solution. Remedies include fewer local steps, proximal terms that keep local models near the global one (FedProx), control variates that correct drift (SCAFFOLD), and server-side optimizers (applying adaptive optimizers such as Adam to the averaged update). **Systems heterogeneity**, devices with different speeds and availability, causes **stragglers** and **dropouts**: rounds proceed with the clients that report within a deadline, over-selecting clients to compensate, which biases participation toward fast devices with good connectivity, a fairness and representativeness concern. **Communication** is reduced by compressing updates (quantization, sparsification, low-rank updates) and by fewer rounds.

**Personalization** addresses non-identical data by giving each user a model adapted to them: fine-tuning the global model locally, keeping some layers personal and others shared, or mixing a global and a local model. Personalized models never leave the device.

### What federated averaging converges to, and how control variates fix it

Client drift has an exact form on quadratic losses, and the form explains the general results. Let client $k$ minimize $f_k(w)=\tfrac12(w-c_k)^\top A_k(w-c_k)$, with its own optimum $c_k$ and curvature $A_k$, so that heterogeneity means different $c_k$ and $A_k$. The minimizer of the average loss is $w^\star=\big(\sum_kA_k\big)^{-1}\sum_kA_kc_k$. Starting from the global model $w$, $K$ local gradient steps of size $\eta$ return $c_k+(I-\eta A_k)^K(w-c_k)$, and averaging these is a linear map whose fixed point is

```math
w_{\mathrm{FA}}=\Big(\sum_kM_k\Big)^{-1}\sum_kM_kc_k,\qquad M_k=I-(I-\eta A_k)^K .
```

For $K=1$, $M_k=\eta A_k$ and $w_{\mathrm{FA}}=w^\star$: one local step is ordinary distributed gradient descent. For $K>1$ the weights $M_k$ are no longer proportional to the curvatures, since $(I-\eta A_k)^K$ shrinks faster for clients with large curvature, which pull the average toward their own optima. FedAvg with a fixed step therefore converges, quickly, to the **wrong point**, and the error grows with the number of local steps and with the heterogeneity of the $c_k$ and $A_k$; it vanishes if all clients are alike. This is the client drift that the general analyses bound: Li et al. (2019) prove an $O(1/T)$ rate for strongly convex, smooth losses on non-IID data with decaying step sizes, which drive $\eta K$ to zero and with it the bias, and show that heterogeneity slows convergence; Karimireddy et al. (2019) obtain tight rates exhibiting the drift term and propose **SCAFFOLD**, which estimates each client's gradient bias with a control variate $c_i$ (the client's average gradient in its last round) and a server variate $c$, and corrects each local step to $g_i(y)-c_i+c$. At a fixed point the correction cancels the difference between the client's and the global gradient, so local steps follow the global objective and the bias disappears.

The laboratory uses 20 clients in five dimensions with random curvatures (eigenvalues between 0.2 and 5) and optima, and $\eta=0.05$. FedAvg with 1, 5, 20 and 50 local steps ends at distances 0.0000, 0.0749, 0.2827 and 0.4443 from the optimum, equal to the closed-form fixed point in every case, with excess loss rising from 0 to 0.2324; SCAFFOLD ends within $10^{-15}$ of the optimum for every $K$. Two cautions keep the result in proportion. SCAFFOLD doubles the communication per round (the control variates) and needs clients to keep state between rounds, which cross-device federated learning, where a device rarely participates twice, cannot assume; and in neural-network training the bias of FedAvg is often tolerable compared with the communication saved, so the practical levers are fewer local steps or decaying local learning rates, server-side optimizers on the averaged update, and personalization.

```python
import numpy as np
# What FedAvg converges to. Client k minimizes f_k(w) = 1/2 (w - c_k)^T A_k (w - c_k) with its own curvature
# A_k and optimum c_k (heterogeneous data). The global optimum of the average is w* = (sum A_k)^-1 sum A_k c_k.
# FedAvg with K local gradient steps of size eta returns c_k + (I - eta A_k)^K (w - c_k) from each client, so its
# fixed point is w_FA = (sum M_k)^-1 sum M_k c_k with M_k = I - (I - eta A_k)^K, which differs from w* for K > 1.
fa_rng = np.random.default_rng(8701)
fa_n, fa_d, eta = 20, 5, 0.05
A = []
for _ in range(fa_n):
    Q_, _ = np.linalg.qr(fa_rng.standard_normal((fa_d, fa_d)))
    A.append(Q_ @ np.diag(fa_rng.uniform(0.2, 5.0, fa_d)) @ Q_.T)
c = 2 * fa_rng.standard_normal((fa_n, fa_d))
w_star = np.linalg.solve(sum(A), sum(Ak @ ck for Ak, ck in zip(A, c)))
F = lambda w: np.mean([0.5 * (w - ck) @ Ak @ (w - ck) for Ak, ck in zip(A, c)])
def fa_fedavg(K, rounds=400):
    w = np.zeros(fa_d)
    for _ in range(rounds):
        new = []
        for Ak, ck in zip(A, c):
            y = w.copy()
            for _ in range(K): y -= eta * Ak @ (y - ck)
            new.append(y)
        w = np.mean(new, axis=0)
    return w
def fa_scaffold(K, rounds=400):
    w = np.zeros(fa_d); cg = np.zeros(fa_d); ck_ = np.zeros((fa_n, fa_d))
    for _ in range(rounds):
        dy, dc = [], []
        for i, (Ak, ck) in enumerate(zip(A, c)):
            y = w.copy()
            for _ in range(K): y -= eta * (Ak @ (y - ck) - ck_[i] + cg)       # corrected local gradient
            new_ci = ck_[i] - cg + (w - y) / (K * eta)
            dy.append(y - w); dc.append(new_ci - ck_[i]); ck_[i] = new_ci
        w = w + np.mean(dy, axis=0); cg = cg + np.mean(dc, axis=0)
    return w
for K in [1, 5, 20, 50]:
    M = [np.eye(fa_d) - np.linalg.matrix_power(np.eye(fa_d) - eta * Ak, K) for Ak in A]
    w_fp = np.linalg.solve(sum(M), sum(Mk @ ck for Mk, ck in zip(M, c)))
    w_fa, w_sc = fa_fedavg(K), fa_scaffold(K)
    print(f"K={K:2d} local steps: FedAvg distance to optimum {np.linalg.norm(w_fa - w_star):.4f} "
          f"(closed-form fixed point {np.linalg.norm(w_fp - w_star):.4f}), excess loss {F(w_fa) - F(w_star):.4f}; "
          f"SCAFFOLD distance {np.linalg.norm(w_sc - w_star):.2e}")
```

**Participation is a sample, and it is biased.** Devices join rounds when they are idle, charging and on an unmetered network, which selects heavy users and particular times and regions. A federated model, metric or analytics query then represents the **participating** population, not the population of users. If the participation probability $\pi_i$ of each device can be estimated from metadata that the server is allowed to see (device class, region, typical charging time), weighting participants by $1/\pi_i$ recovers population quantities, at the cost of higher variance; if participation depends on things the server cannot see, the bias can be bounded but not removed. In the laboratory, heavy users are 30% of devices but 68% of participants because they join five times as often; the naive federated mean of a usage statistic is 0.4728 against a population value of 0.3202, and the inverse-propensity-weighted mean is 0.3200.

```python
import numpy as np
# Participation bias. One million devices; a device's statistic of interest (say, its rate of using a
# feature) is higher for heavy users, who are also more often idle, charging and on Wi-Fi at night, so they
# participate more. Federated estimates average over participants; weighting each participant by the inverse
# of its participation probability (estimated from device metadata) recovers the population mean.
pb_rng = np.random.default_rng(8702)
heavy = pb_rng.random(1_000_000) < 0.3
value = np.where(heavy, 0.6, 0.2) + 0.05 * pb_rng.standard_normal(len(heavy))
p_join = np.where(heavy, 0.02, 0.004)                                   # chance of joining a given round
joined = pb_rng.random(len(heavy)) < p_join
naive = value[joined].mean()
ipw = np.sum(value[joined] / p_join[joined]) / np.sum(1 / p_join[joined])
print(f"population mean {value.mean():.4f}; heavy users are {heavy.mean():.0%} of devices but "
      f"{heavy[joined].mean():.0%} of participants; naive federated mean {naive:.4f}; inverse-propensity weighted {ipw:.4f}")
```

## Secure aggregation and differential privacy

Federated learning keeps raw data on devices, but **updates leak information**: gradients can reveal training examples, especially with few local examples. Two mechanisms strengthen privacy.

**Secure aggregation** lets the server learn only the sum of client updates, not any individual update. In the classic protocol (Bonawitz et al., 2017), each pair of clients $i< j$ agrees on a random mask $m_{ij}$; client $i$ adds $m_{ij}$ and client $j$ subtracts it, so each submitted update is $\Delta_i+\sum_{j>i}m_{ij}-\sum_{j< i}m_{ji}$, which looks random, while the masks cancel in the sum. Secret sharing of the mask seeds handles clients that drop out mid-round. Secure aggregation protects against a curious server, though the server can still learn from the aggregate, and it prevents the server from inspecting individual updates for malicious content.

**Differential privacy** bounds what the trained model reveals about any single user. In DP-FedAvg, each client's update is **clipped** to a maximum norm $C$, bounding any user's influence, and Gaussian noise with standard deviation $\sigma C$ is added to the sum (by the server, or in a distributed way under secure aggregation). The noise multiplier $\sigma$, the fraction of clients sampled per round, and the number of rounds determine the privacy guarantee $(\varepsilon,\delta)$ through a privacy accountant (Chapter 57). User-level privacy, protecting all of a user's data rather than individual examples, is the meaningful unit for on-device data. The cost is accuracy: noise and clipping slow convergence, which large numbers of clients per round mitigate, since the noise is added once to a sum over many clients. Production deployments (Google's Gboard models trained with DP-FedAvg) report formal user-level guarantees.

### Dropouts in secure aggregation: secret sharing

Pairwise masks cancel only if every client that masked also submits. Phones drop out mid-round, and a single missing client leaves its partners' masks in the sum. The protocol of Bonawitz et al. (2017) handles this with **Shamir secret sharing**: a secret $s$ is hidden as the constant term of a random polynomial of degree $t-1$ over a prime field, and each client receives one evaluation of the polynomial; any $t$ evaluations determine the polynomial and hence $s$ by Lagrange interpolation, while any $t-1$ reveal nothing about it, since every value of $s$ is consistent with them. Each client shares its pairwise mask seeds with the other clients before masking. If client $j$ drops after the others have masked their inputs, at least $t$ survivors send their shares of $j$'s pairwise seeds, the server reconstructs them and subtracts the masks that will not cancel. This creates a new risk: a server that falsely claims $j$ dropped could reconstruct $j$'s pairwise seeds and unmask $j$'s late-arriving input. The protocol therefore adds a **self mask** $b_i$ to each input, also secret-shared, and each survivor reveals, for each other client, either a share of its self-mask seed (if that client survived) or shares of its pairwise seeds (if it dropped), never both, so no individual input can be unmasked as long as the server cannot corrupt $t$ clients. The costs are the reason for later work: every client shares a seed with every other, so communication and computation grow quadratically with the cohort, which is why cohorts are split into groups or sparse communication graphs are used (Bell et al., 2020, reduce the overhead to polylogarithmic per client), and information-theoretic schemes study the minimum communication for given dropout and collusion thresholds (for example Zhu et al., 2026, abstract).

The laboratory implements the double-masking scheme modulo the prime $2^{31}-1$ for ten clients with threshold six. Clients 3, 7 and 9 drop after masking; using six survivors' shares, the server recovers exactly the sum of the seven surviving inputs (4,026, 4,632, 2,666, 3,707 and 3,854 in the five coordinates), and interpolation from only five shares gives a wrong value of client 1's self-mask seed, as the threshold property requires. Key agreement, authentication and the consistency checks that protect against a malicious server are omitted.

```python
import numpy as np
# Secure aggregation with dropouts (after Bonawitz et al., 2017, simplified: no key agreement or
# signatures). Each client i masks its vector x_i with pairwise masks (+PRG(s_ij) for j > i, -PRG(s_ij) for
# j < i) and a self mask PRG(b_i), all modulo a prime. It Shamir-shares b_i and its pairwise seeds with
# threshold t. After some clients drop, survivors reveal shares of b_i for survivors and of s_ij for dropped
# clients (never both for one client), so the server removes exactly the masks that do not cancel.
sa_rng = np.random.default_rng(8703)
P = 2_147_483_647                                                    # prime modulus (2^31 - 1)
def sa_prg(seed, n): return np.random.default_rng(int(seed)).integers(0, P, n)
def sa_share(secret, t, ids):                                        # Shamir: random polynomial of degree t-1
    coef = [int(secret)] + [int(v) for v in sa_rng.integers(0, P, t - 1)]
    return {x: sum(cf * pow(x, e, P) for e, cf in enumerate(coef)) % P for x in ids}
def sa_reconstruct(shares):                                          # Lagrange interpolation at 0
    s = 0
    for xi, yi in shares.items():
        num = den = 1
        for xj in shares:
            if xj != xi: num = num * (-xj) % P; den = den * (xi - xj) % P
        s = (s + yi * num * pow(den, P - 2, P)) % P
    return s
n, t, dim = 10, 6, 5
ids = list(range(1, n + 1))
x = {i: sa_rng.integers(0, 1_000, dim) for i in ids}
seed = {(i, j): int(sa_rng.integers(1, P)) for i in ids for j in ids if i < j}
b = {i: int(sa_rng.integers(1, P)) for i in ids}
b_sh = {i: sa_share(b[i], t, ids) for i in ids}
s_sh = {k: sa_share(v, t, ids) for k, v in seed.items()}
def sa_masked(i):
    y = (x[i] + sa_prg(b[i], dim)) % P
    for j in ids:
        if j == i: continue
        k = (min(i, j), max(i, j))
        y = (y + (sa_prg(seed[k], dim) if i < j else P - sa_prg(seed[k], dim))) % P
    return y
dropped = {3, 7, 9}                                                  # drop after masking, before sending
alive = [i for i in ids if i not in dropped]
total = sum(sa_masked(i) for i in alive) % P
for i in alive:                                                      # remove survivors' self masks
    bi = sa_reconstruct({j: b_sh[i][j] for j in alive[:t]}); total = (total - sa_prg(bi, dim)) % P
for d_ in dropped:                                                   # remove survivors' masks shared with dropped
    for i in alive:
        k = (min(i, d_), max(i, d_)); s = sa_reconstruct({j: s_sh[k][j] for j in alive[:t]})
        total = (total - (sa_prg(s, dim) if i < d_ else P - sa_prg(s, dim))) % P
print("recovered sum of survivors:", total, "| true:", sum(x[i] for i in alive))
wrong = sa_reconstruct({j: b_sh[1][j] for j in alive[:t - 1]})
print(f"with t-1 = {t - 1} shares the reconstructed self-mask seed of client 1 is wrong: {wrong != b[1]}")
```

### The cost of differential privacy is set by the cohort size

DP-FedAvg's noise is added once per round to the sum of clipped updates, so its effect on the averaged update shrinks with the number of clients in the round. With clip norm $C$, noise multiplier $z$ and $m$ clients per round, the averaged update is

```math
\frac1m\sum_{i=1}^m\mathrm{clip}_C(\Delta_i)+\mathcal N\Big(0,\big(zC/m\big)^2I\Big),
```

while its signal, the mean clipped update, does not shrink with $m$. The privacy guarantee per round depends on $z$ and on the sampling rate $m/N$, and the accountant (Rényi or exact privacy-loss distributions, Chapter 57 of the ML book) composes it over rounds; for a fixed target $\epsilon$ and population $N$, larger cohorts mean fewer, more accurate rounds. This is why production DP federated learning uses cohorts of thousands of devices per round (McMahan et al., 2017, trained user-level DP language models this way) and why it is hard for small populations: with few users the noise needed for a meaningful $\epsilon$ swamps the signal. Clipping also biases the update (Chapter 57 of the ML book derives the bias), so $C$ is set near a quantile of the update norms. In the laboratory, linear regression with ten examples per client, clip 0.5 and $z=1$ reaches a distance to the true weights of 0.2521 with DP noise against 0.1232 without at cohorts of 10 clients, 0.0563 against 0.0453 at 100, and 0.0114 against 0.0135 at 1,000, where the noise standard deviation on the mean update, $5\times10^{-4}$, is below the sampling noise of the clients' data and the difference is within run-to-run variation.

```python
import numpy as np
# DP-FedAvg: how cohort size buys accuracy at a fixed noise multiplier. Linear regression in 20 dimensions;
# each client holds 10 examples; per round m clients take one local gradient step, clip their update to
# norm C = 0.5, and the server adds Gaussian noise with sd z*C to the sum (z = 1) before averaging.
# The noise on the averaged update has sd z*C/m per coordinate; the privacy loss per round depends on z and
# on the sampling rate m/N (accounting in Chapter 57 of the ML book).
dp_rng = np.random.default_rng(8704)
dp_d, dp_C, dp_z, dp_lr = 20, 0.5, 1.0, 0.5
w_true = dp_rng.standard_normal(dp_d)
def dp_round_data(m):
    X = dp_rng.standard_normal((m, 10, dp_d)); y = X @ w_true + 0.5 * dp_rng.standard_normal((m, 10))
    return X, y
for m in [10, 100, 1_000]:
    for private in [False, True]:
        w = np.zeros(dp_d)
        for _ in range(200):
            X, y = dp_round_data(m)
            g = np.einsum('mnd,mn->md', X, X @ w - y) / 10                  # per-client gradient
            u = -dp_lr * g
            u *= np.minimum(1.0, dp_C / np.linalg.norm(u, axis=1, keepdims=True))
            s = u.sum(0) + (dp_z * dp_C * dp_rng.standard_normal(dp_d) if private else 0)
            w = w + s / m
        print(f"cohort {m:6d}, {'DP noise z=1' if private else 'no noise    '}: distance to true weights "
              f"{np.linalg.norm(w - w_true):.4f}; noise sd on the mean update {dp_z * dp_C / m:.1e}")
```

## Robustness to malicious clients

Clients are untrusted. A malicious client can send a poisoned update that degrades the model or implants a **backdoor** (a trigger phrase that produces chosen predictions). Defences include **norm clipping** (already part of differential privacy), which limits each client's influence; **robust aggregation** (coordinate-wise median, trimmed mean, or Krum-style selection) instead of the mean, which tolerates a fraction of arbitrary updates at some cost in efficiency; limiting how many clients any single entity can control (device attestation, account age); and evaluating the global model on held-out data and backdoor probes after each round. Secure aggregation and robust aggregation conflict, because robust aggregation needs to see individual updates; research protocols combine them partially. In practice, clipping, differential privacy noise, large numbers of clients per round, and attestation make targeted attacks expensive.

### What robust aggregation can and cannot do

Robust aggregators replace the mean by a statistic that a minority of malicious clients cannot move arbitrarily. The **coordinate-wise median** has a breakdown point of one half: fewer than half of the values in a coordinate cannot drag the median outside the range of honest values. The **trimmed mean** discards the largest and smallest fraction $\beta$ in each coordinate and averages the rest; Yin et al. (2018) prove that gradient descent with either achieves order-optimal statistical error rates for strongly convex losses when fewer than a known fraction of machines are Byzantine (abstract). Krum (Blanchard et al., 2017) selects the update closest to its neighbours. **Norm clipping** bounds each client's influence without discarding anyone. Three limitations matter in federated settings. Robust statistics assume honest updates are similar; with non-IID clients, the median of honest updates differs from their mean, so a robust aggregator is biased even with no attacker. An attacker who stays **inside** the honest spread (a small shift in every coordinate) moves every aggregator about as much as the mean, because such updates are not outliers. And secure aggregation hides individual updates from the server, so median-type aggregators cannot be applied without additional cryptography; in practice norm clipping inside secure aggregation, together with large cohorts and anomaly detection on aggregate behaviour, is what deployed systems rely on.

The laboratory has 100 clients send 50-dimensional updates with client-specific deviations. With no attacker, the error relative to the honest mean is 0.00 for the mean, 0.49 for the coordinate median, 0.04 for a trimmed mean that drops one value at each end, and 1.10 for clipping to the median norm (which also rescales honest updates). With the trimming fraction set to the share of attackers, when 10% of clients send $-10g$, the mean's error is 7.78, the median's 1.05, the trimmed mean's 1.36 and clipping's 2.46; at 20% the errors are 15.55, 2.17, 2.74 and 3.98. When 10% send a shift of 1.5 standard deviations in every coordinate, the errors are 0.99, 1.06, 1.20 and 1.25, and at 20% they are 1.98, 2.19, 2.55 and 1.82: no aggregator helps against an attack that looks like data.

```python
import numpy as np
# Robust aggregation. 100 clients send 50-dimensional updates; honest updates are the true mean g plus
# client-specific (non-IID) deviation and noise. A fraction of malicious clients sends either a large
# scaled update (-10 g) or a small coordinated shift of 1.5 standard deviations in every coordinate (hard to
# see per client). Error of each aggregator relative to the honest mean, averaged over 200 rounds.
ra_rng = np.random.default_rng(8705)
ra_n, ra_d = 100, 50
def ra_aggs(U, f):
    s = np.sort(U, axis=0); k = int(np.ceil(f * len(U))) if f > 0 else 1
    norms = np.linalg.norm(U, axis=1, keepdims=True); med_norm = np.median(norms)
    return {"mean": U.mean(0), "coordinate median": np.median(U, 0),
            "trimmed mean": s[k:len(U) - k].mean(0),
            "norm clipping": (U * np.minimum(1, med_norm / norms)).mean(0)}
for attack in ["none", "scaled -10 g", "small shift"]:
    for f in ([0.0] if attack == "none" else [0.1, 0.2]):
        err = {}
        for _ in range(200):
            g = ra_rng.standard_normal(ra_d)
            honest = g + 0.8 * ra_rng.standard_normal((ra_n, ra_d)) + 0.5 * ra_rng.standard_normal((ra_n, 1)) * g
            U = honest.copy(); nb = int(f * ra_n); target = honest.mean(0)
            if attack == "scaled -10 g": U[:nb] = -10 * g
            if attack == "small shift": U[:nb] = honest[nb:].mean(0) - 1.5 * honest[nb:].std(0)
            for name, a in ra_aggs(U, f).items():
                err[name] = err.get(name, 0) + np.linalg.norm(a - honest[nb:].mean(0)) / 200
        print(f"attack {attack:13s}, {f:.0%} malicious: " + ", ".join(f"{k} {v:.2f}" for k, v in err.items()))
```

## Privacy-preserving analytics and telemetry

Model development needs measurements from devices: accuracy of on-device predictions, usage of features, distributions of inputs. **Federated analytics** computes aggregate statistics over devices with the same tools as federated learning (secure aggregation of counts and histograms, differential privacy). **Local differential privacy** randomizes each report on the device so that no single report is trustworthy, while aggregates remain estimable. The simplest scheme is **randomized response**: to report a binary attribute, a device reports the truth with probability $p$ and the opposite with probability $1-p$; if the observed fraction of "yes" reports is $\hat\lambda$, the true fraction is estimated by

```math
\hat\pi=\frac{\hat\lambda-(1-p)}{2p-1},
```

which is unbiased, with variance inflated by a factor $1/(2p-1)^2$ relative to direct reporting; the guarantee is $\varepsilon=\ln\big(p/(1-p)\big)$. Systems such as RAPPOR extend this to strings and categories. Local privacy needs many more users than central privacy for the same accuracy, which the laboratory illustrates. Telemetry is minimized to what decisions need and retained briefly.

## Evaluation and observability

On-device models are hard to observe: raw inputs and outputs usually cannot be collected. Evaluation therefore combines **offline evaluation** on representative public or consented data, **device-lab testing** of latency, memory, power and numerical parity across the main chips and operating system versions, **on-device evaluation** (devices evaluate the model on their local data and report aggregate metrics through federated analytics), and **product metrics** from experiments (acceptance rate of keyboard suggestions, use of a camera feature). Operational telemetry tracks crashes, out-of-memory kills, thermal throttling, latency percentiles by device model, model-download success, and the distribution of model versions in the fleet.

### Research state, 2019–2026

The theory of federated optimization is now fairly settled for convex problems: FedAvg's convergence on non-IID data with decaying steps (Li et al., 2019), the tight drift analysis and its control-variate correction (Karimireddy et al., 2019), and order-optimal robust rates for median and trimmed-mean aggregation (Yin et al., 2018) are the results an interviewer expects, and the closed-form fixed point above shows their content on a case one can compute by hand. The open problems catalogued by Kairouz et al. (2019) remain largely open in cross-device practice: participation bias, personalization with formal guarantees, robustness compatible with secure aggregation, and privacy accounting under realistic, non-uniform device sampling. The secure-aggregation literature has moved toward information-theoretic schemes that adapt their communication to the dropouts that actually occur and quantify the cost of key distribution (for example Zhu et al., 2026, from the abstract), which matters because the quadratic cost of pairwise seeds is what limits cohort size, and cohort size, as shown above, is what makes differential privacy affordable.

### Practice with offline fallback and an interrupted update

A device can classify a request locally, but the cloud model handles harder cases. The policy permits sending content off-device only for users who explicitly enabled that path. While offline, the device must produce a local result or say the feature is unavailable. It must not queue content for a later upload solely because it could not connect. Test opted-in and opted-out devices with the network disconnected and then restored. Inspect which requests, if any, are sent after the connection returns.

The device downloads model version 12 in the background. Suppose power fails after half the bytes arrive. On startup the active version should still be 11. Store the new artifact separately, validate its signature, checksum and runtime compatibility, then switch the active version atomically. Keep a working version on the device until the new version has passed local startup checks. Measure adoption, crash and rollback rates by hardware, OS and model version. An average across devices can miss a regression on one older model.

## Worked design: a keyboard with federated learning

*Framing.* A mobile keyboard predicts the next word and corrects typing, personalized to each user, without uploading what users type. Metrics: suggestion acceptance rate, keystrokes saved, latency under 20 ms per keystroke, memory under a strict budget, formal privacy guarantee.

*On device.* A small language model (a compact transformer or recurrent model with a vocabulary of tens of thousands of words, 8-bit quantized) runs per keystroke; a personal dictionary and a small personalization layer adapt to the user locally; models update by download with staged rollout and rollback.

*Federated training.* Each night, eligible devices (idle, charging, unmetered) join rounds; each trains a few local steps on recent typing cached on device; updates are clipped and aggregated with secure aggregation and differential privacy noise across thousands of clients per round; the server applies an adaptive optimizer to the aggregate. New candidate models are evaluated with federated evaluation on held-out device data and then deployed to a small cohort, comparing acceptance rates with the previous model.

*Privacy and robustness.* User-level differential privacy accounting over all rounds; no raw text leaves devices; telemetry is aggregated with privacy protections; clipping and large cohorts bound the influence of malicious clients.

## Worked design: personalization with minimal centralized sensitive data

*Framing.* A product wants personalized recommendations from user behaviour while minimizing centralized storage of sensitive data, supporting deletion and regional constraints, with low latency.

*Principle.* Decide what information genuinely needs to leave the device, at what granularity, for what purpose and for how long; keep fast, user-specific state as local as practical, and centralize only what shared learning and serving need.

*Design.* Detailed interaction history stays on the device, where a small model computes a user embedding and ranks candidates. The server provides candidate sets and item embeddings (not personal) and global model weights trained by federated learning with differential privacy; the device sends only coarse, privacy-protected signals needed for the shared model (aggregate engagement statistics through federated analytics). Where server-side personalization is required, the server receives a short-lived embedding rather than raw history, and processes it statelessly. Deletion is simple for on-device data and must be propagated for any server-side aggregates and models trained on them (Chapter 97). Regional constraints are met because personal data does not leave the device or the region.

*Trade-offs.* Personalization quality may be lower than with full central data; the gap is measured in experiments, and the design is justified when the privacy, compliance and trust benefits outweigh it.

## Implementation laboratory

The laboratory runs federated averaging on non-identically distributed clients, demonstrates secure aggregation masks, estimates a frequency under randomized response, and computes on-device decoding bounds.

```python
import numpy as np
rng = np.random.default_rng(19)

# 1. FedAvg on heterogeneous clients: logistic regression where each client has its own feature
# distribution and its own variation of the labelling function (both kinds of non-IID data).
d, n_clients = 10, 100
w_true = rng.normal(size=d)
def client_data(n=200, skew=2.0, concept=1.5):
    shift = rng.normal(0, skew, d); w_k = w_true + rng.normal(0, concept, d)
    X = rng.normal(size=(n, d)) + shift
    y = (rng.random(n) < 1 / (1 + np.exp(-X @ w_k))).astype(float)
    return X, y
clients = [client_data() for _ in range(n_clients)]
Xall = np.vstack([c[0] for c in clients]); yall = np.concatenate([c[1] for c in clients])
def loss(w, X, y):
    z = X @ w; return np.mean(np.logaddexp(0, z) - y * z)
def local_sgd(w, X, y, epochs, lr=0.05, batch=20):
    w = w.copy()
    for _ in range(epochs):
        for i in range(0, len(X), batch):
            xb, yb = X[i:i + batch], y[i:i + batch]
            w -= lr * xb.T @ (1 / (1 + np.exp(-xb @ w)) - yb) / len(xb)
    return w
for epochs in [1, 5, 20, 50]:
    w = np.zeros(d)
    for rnd in range(30):
        chosen = rng.choice(n_clients, 20, replace=False)
        w = w + np.mean([local_sgd(w, *clients[k], epochs) - w for k in chosen], axis=0)
    print(f"FedAvg, {epochs:2d} local epochs per round, 30 rounds: loss on all clients' data {loss(w, Xall, yall):.4f}")
w_c = np.zeros(d)
for _ in range(60):
    perm = rng.permutation(len(Xall)); w_c = local_sgd(w_c, Xall[perm], yall[perm], 1)
print(f"centralized SGD on pooled data (60 epochs): {loss(w_c, Xall, yall):.4f}")
```

```python
# 2. Secure aggregation with pairwise masks: the server sees only masked updates, yet their sum is exact.
k, dim = 5, 4
updates = rng.normal(size=(k, dim))
masks = {(i, j): rng.normal(0, 100, dim) for i in range(k) for j in range(i + 1, k)}
masked = []
for i in range(k):
    m = updates[i].copy()
    for j in range(k):
        if i < j: m += masks[(i, j)]
        elif j < i: m -= masks[(j, i)]
    masked.append(m)
masked = np.array(masked)
print("client 0 update", np.round(updates[0], 2), "-> what the server sees", np.round(masked[0], 1))
print("sum of masked updates equals sum of updates:", np.allclose(masked.sum(0), updates.sum(0)))
```

```python
# 3. Local differential privacy by randomized response: estimate the fraction of users with a
# sensitive attribute (true value 0.10) from noisy reports.
pi = 0.10
for p in [0.9, 0.75, 0.6]:
    eps = np.log(p / (1 - p))
    for n in [10_000, 1_000_000]:
        truth = rng.random(n) < pi
        report = np.where(rng.random(n) < p, truth, ~truth)
        est = (report.mean() - (1 - p)) / (2 * p - 1)
        sd = np.sqrt(report.mean() * (1 - report.mean()) / n) / (2 * p - 1)
        print(f"p={p:.2f} (epsilon {eps:.2f}), n={n:>9,}: estimate {est:.4f} +/- {sd:.4f}")

# 4. On-device decoding bound: tokens/s <= memory bandwidth / bytes of weights read per token.
for params, bits, bw in [(1e9, 4, 50e9), (3e9, 4, 50e9), (3e9, 8, 50e9), (7e9, 4, 100e9)]:
    size = params * bits / 8
    print(f"{params/1e9:.0f}B params at {bits}-bit ({size/1e9:.1f} GB), {bw/1e9:.0f} GB/s: <= {bw/size:5.1f} tokens/s")
```

The federated experiment shows client drift. Each client's data has its own feature distribution and its own variation of the labelling rule, so each client's local optimum differs from the global one; with more local epochs per round, each local model moves further toward its own optimum and the average of these models is a worse global model: the loss on all clients' pooled data rises from about 0.67 with one local epoch to about 0.96 with fifty. One local epoch per round does best among the federated runs and comes closest to centralized training on the pooled data (0.647). This is why the amount of local work is tuned and why drift corrections such as FedProx and SCAFFOLD exist; when clients differ only in their feature distribution and share one labelling rule (an earlier version of this experiment), extra local epochs did no harm. The masking block shows the server receiving updates that are dominated by masks, while their sum is exact. Randomized response yields unbiased estimates whose uncertainty grows sharply as the privacy parameter tightens, so strong local privacy needs very large populations. The decoding bound reproduces the estimate in the text: a 3-billion-parameter model at 4 bits on 50 GB/s decodes at most about 33 tokens per second.

## Interview questions with model answers

**"When would you run a model on device instead of in the cloud?"** When inputs are local and private, latency or offline operation matters, and a small model suffices; otherwise in the cloud, or hybrid with the device handling common cases.

**"How does federated averaging work, and what makes it hard?"** Selected clients train locally from the current model and send updates, which the server averages weighted by data size. Non-identical data causes client drift; devices are slow and drop out; communication is expensive; updates can leak data or be malicious.

**"How do secure aggregation and differential privacy differ?"** Secure aggregation hides individual updates from the server, revealing only their sum; differential privacy limits what the final model reveals about any user by clipping updates and adding noise. They are complementary.

**"How do you update a model on a hundred million phones safely?"** Dynamic download with compatibility metadata, staged rollout by cohort with on-device metrics compared against the previous version, local retention of the previous model for rollback, and a remote kill switch; server components must support all model versions in the fleet.

**"How fast can a phone run a 3B language model?"** Decoding is bounded by memory bandwidth over model size: about 1.5 GB at 4 bits and 50 GB/s gives at most about 33 tokens per second, less under thermal limits.

## Hard interview questions with worked answers

**Q1 (non-IID). "A federated model performs well for frequent users and poorly for users with unusual typing. Why, and what do you do?"** Clients with more data and more availability contribute more updates (weighting by examples, participation bias toward active devices), and non-identical data means the global model fits the majority. Options: cap per-client weight, sample clients to balance participation, add personalization layers trained locally, and evaluate per user segment with federated evaluation to track the gap.

**Q2 (privacy budget). "Product wants to run federated training every night indefinitely with DP. What happens to the privacy guarantee?"** Each round consumes privacy budget; composition over many rounds grows $\varepsilon$, so indefinite training must be planned with an accountant: sample a small fraction of clients per round (privacy amplification by subsampling), use enough clients per round that noise has little effect on accuracy, limit how often each user can participate, and set a budget per model version or per period. The guarantee is reported per user over the model's lifetime.

**Q3 (poisoning). "An attacker controls 1,000 phones and wants to make the keyboard suggest a brand name after a common phrase. How do your defences hold?"** With thousands of honest clients per round, clipping bounds each malicious update's norm and differential privacy noise masks small coordinated signals, but a persistent campaign across many rounds can still shift the model. Attestation and account-age requirements raise the cost of controlling devices; robust aggregation is limited under secure aggregation; post-round evaluation with backdoor probes (suggestions after sensitive phrases) and canary checks before deployment detect the effect; and suggestions of brand names can be filtered by policy.

**Q4 (local steps). "To save bandwidth we raised local steps from 5 to 50 per round. Training loss on each device fell, but the global model got worse. Why?"** With heterogeneous clients and a fixed local learning rate, FedAvg converges to a fixed point that is not the minimizer of the average loss: many local steps pull each client toward its own optimum, and clients whose losses are sharper pull hardest. On quadratic losses the fixed point has a closed form, and in this chapter's laboratory its distance from the optimum grew from 0.07 to 0.44 as local steps rose from 5 to 50, while each client's own loss improved. Remedies, in order of cost: fewer local steps or a local learning rate that decays with $K$, a server optimizer applied to the averaged update, control variates (SCAFFOLD), which remove the bias but need per-client state that cross-device settings rarely have, and personalization for the part of the heterogeneity that is genuine. Measure the global model on a held-out population sample, not on participants' own training data.

**Q5 (privacy budget). "With user-level DP our federated model loses 6 points of accuracy. The privacy team will not raise $\epsilon$. What can engineering change?"** The noise on the averaged update has standard deviation $zC/m$, so at fixed $z$ (which, with the sampling rate, fixes the privacy cost per round) the damage falls in proportion to the cohort size $m$: increase clients per round, and if the population allows, run fewer rounds of larger cohorts. Set the clip norm $C$ near a quantile of honest update norms so that clipping neither wastes signal nor adds bias, and shrink the update itself (fewer trainable parameters, such as adapters or the last layers, since noise is added to every coordinate). In this chapter's laboratory the same noise multiplier doubled the error at cohorts of 10 clients and was invisible at 1,000. Also check participation: if eligible devices are few, the population, not the algorithm, is the limit.

## Exercises

**Exercise 87.1.** Three clients with 100, 300 and 600 examples return updates 0.3, 0.1 and −0.2 for a parameter. What is the FedAvg update?

*Solution.* $(100\times0.3+300\times0.1+600\times(-0.2))/1000=(30+30-120)/1000=-0.06$.

**Exercise 87.2.** In randomized response with $p=0.75$, 32% of reports are "yes". Estimate the true fraction and state $\varepsilon$.

*Solution.* $(0.32-0.25)/0.5=0.14$; $\varepsilon=\ln3\approx1.10$.

**Exercise 87.3.** A 1-billion-parameter model must fit in 600 MB on device. What precision is needed, and what else might you change?

*Solution.* 600 MB for $10^9$ parameters is 4.8 bits each, so 4-bit weights with some overhead; alternatively distil to a smaller model or prune structurally.

**Exercise 87.4.** Why does secure aggregation make robust aggregation harder?

*Solution.* Robust aggregators (median, trimmed mean) need to see individual updates to discard outliers, while secure aggregation reveals only the sum.

**Exercise 87.5.** Two clients have scalar losses $\tfrac12a_k(w-c_k)^2$ with $a_1=1$, $c_1=0$, $a_2=4$, $c_2=1$. Find the global optimum and the FedAvg fixed point for $\eta=0.1$ and $K=10$.

*Solution.* $w^\star=(1\times0+4\times1)/5=0.8$. $M_1=1-0.9^{10}\approx0.651$, $M_2=1-0.6^{10}\approx0.994$, so $w_{\mathrm{FA}}=0.994/(0.651+0.994)\approx0.604$: the sharper client's pull is diluted, and FedAvg settles well below the optimum.

**Exercise 87.6.** A DP-FedAvg round uses $C=1$ and $z=1.2$. How many clients per round keep the noise standard deviation on the averaged update below 0.002 per coordinate?

*Solution.* $zC/m<0.002$ requires $m>600$.

## Fundamentals and follow-up

### Edge updates and rollback

**Fundamentals.** A device has 12 MiB free, and a model update needs a 10 MiB download plus a 5 MiB temporary buffer concurrently. Can it stage both in the given space?

**Follow-up.** Design an update that remains usable if power is lost midway.

### Worked solutions

**Fundamentals.** It needs at least 15 MiB under those assumptions, exceeding the available space by 3 MiB.

**Follow-up.** Keep an active verified model and stage a replacement in a separate location. Verify the complete replacement before switching a durable pointer atomically. After restart, load the last valid image and retry staging as needed. Check disk requirements for both versions and include a rollback trigger for compatibility failures.

## Further reading

H. Brendan McMahan et al., "Communication-efficient learning of deep networks from decentralized data" (AISTATS 2017). Peter Kairouz et al., "Advances and open problems in federated learning" (2021). Keith Bonawitz et al., "Practical secure aggregation for privacy-preserving machine learning" (CCS 2017), and "Towards federated learning at scale: system design" (MLSys 2019). H. Brendan McMahan et al., "Learning differentially private recurrent language models" (ICLR 2018). Tian Li et al., "Federated optimization in heterogeneous networks" (FedProx, MLSys 2020); Sai Praneeth Karimireddy et al., "SCAFFOLD" (ICML 2020). Úlfar Erlingsson, Vasyl Pihur and Aleksandra Korolova, "RAPPOR" (CCS 2014). Andrew Hard et al., "Federated learning for mobile keyboard prediction" (2018). Apple, "Private Cloud Compute: a new frontier for AI privacy in the cloud" (security research blog, 2024). Chapter 45 covers compression and Chapter 57 differential privacy. Xiang Li et al., "On the convergence of FedAvg on non-IID data" (ICLR 2020); Sai Praneeth Karimireddy et al., "SCAFFOLD" (ICML 2020); Dong Yin et al., "Byzantine-robust distributed learning: towards optimal statistical rates" (ICML 2018); Peva Blanchard et al., "Machine learning with adversaries: Byzantine tolerant gradient descent" (NeurIPS 2017); Adi Shamir, "How to share a secret" (CACM 1979); James Bell et al., "Secure single-server aggregation with (poly)logarithmic overhead" (CCS 2020); H. Brendan McMahan et al., "Learning differentially private recurrent language models" (ICLR 2018).

**Primary course material (Appendix E).** [D01: Machine Learning Systems, Volume I: Introduction to Machine Learning Systems](source:D01); [D05: MIT 6.5940 TinyML and Efficient Deep Learning Computing, Fall 2024 slides](source:D05).
