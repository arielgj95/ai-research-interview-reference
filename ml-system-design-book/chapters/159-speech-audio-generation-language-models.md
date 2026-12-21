# Speech and audio generation with language models: codecs, tokenizers, synthesis and full-duplex dialogue

A speech generator has two jobs. It must decide how an utterance should sound, including the words, pace and intonation, then produce a waveform a speaker can play. A voice assistant has a third job. It must hear the person while it is speaking, notice an interruption and stop in time. A model can sound natural in a recorded sentence and still be awkward to talk to if it buffers too long.

The chapter starts with how a waveform becomes a shorter sequence of frames or codes. It then traces how text is matched to speech, how synthesis can start before the full reply is ready, and how to measure quality without confusing an intelligible sentence with a natural conversation. The examples distinguish the number of bits on the wire from the number of milliseconds until the listener hears sound.

```python
import math
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score
rng = np.random.default_rng(159)
```

## Representing audio for generation

A **sample** is a measurement of the waveform at one instant. At 24 kHz there are 24,000 measurements per second for one audio channel. A **frame** groups information from several adjacent samples. If the encoder advances by 320 samples per frame, then it emits $24{,}000/320=75$ frames each second. Working at that frame rate makes the sequence far shorter than the waveform.

One representation is a **mel spectrogram**. For each short window of samples, it measures energy in frequency bands whose spacing follows the mel scale, which allocates relatively more bands at lower frequencies. Taking the logarithm compresses the range of energy values. A synthesis model can predict these features and pass them to a **vocoder**, a model that generates a waveform compatible with the features. Magnitudes alone do not specify a unique waveform, so the quality of that reconstruction matters.

A **neural audio codec** instead learns an encoder and decoder together. The encoder maps each frame to a vector, and a codebook stores vectors the encoder and decoder agree on. **Residual vector quantisation** uses several such books. First choose a code vector close to the frame vector. Subtract it to obtain the residual. Choose another code vector for that residual, and repeat. The decoder adds the chosen vectors and maps the sum back to audio. The code at each stage is an index, so a book with 1,024 entries needs 10 fixed-width bits per frame because $2^{10}=1024$. Eight such books at 75 frames per second give $75\cdot8\cdot10=6{,}000$ payload bits per second. Eight books with 2,048 entries at 12.5 frames per second give $12.5\cdot8\cdot11=1{,}100$ bits per second. Both calculations assume fixed-width coding and exclude transport headers. [SoundStream](https://arxiv.org/abs/2107.03312)

The decoder is trained to reconstruct both the signal over time and its spectral features. Some codecs also use a discriminator to penalise outputs that sound unlike real audio. The laboratory uses synthetic latent vectors to show the simpler point that later books can improve reconstruction. Adding books reduces the held-out relative error from roughly 0.44 for one book to 0.02 for eight. The quality of natural audio still requires listening tests or other suitable measurements.

```python
frames = rng.normal(size=(6000, 16)) @ rng.normal(size=(16, 16)) * 0.5      # stand-in for encoder latents
def train_rvq(x, n_q, k=64):
    books, resid = [], x.copy()
    for _ in range(n_q):
        km = KMeans(n_clusters=k, n_init=1, max_iter=50, random_state=0).fit(resid)
        books.append(km.cluster_centers_); resid = resid - km.cluster_centers_[km.labels_]
    return books
def rvq_error(x, books, n):
    resid = x.copy()
    for cb in books[:n]:
        idx = ((resid[:, None, :] - cb[None]) ** 2).sum(-1).argmin(1); resid = resid - cb[idx]
    return (resid ** 2).sum(1).mean() / (x ** 2).sum(1).mean()
books = train_rvq(frames[:5000], 8)
for n in (1, 2, 4, 8):
    print("%d codebooks of 64: relative error %.3f on held-out frames" % (n, rvq_error(frames[5000:], books, n)))
for name, hz, nq, size in (("EnCodec-like 24 kHz", 75, 8, 1024), ("low-rate codec", 12.5, 8, 2048)):
    print("%-20s %5.1f Hz x %d codebooks x %2d bits = %.2f kbps" % (name, hz, nq, int(math.log2(size)), hz * nq * math.log2(size) / 1000))
```

### Inside a neural codec

**Architecture.** SoundStream, EnCodec and DAC share a convolutional encoder–decoder (the SEANet design): the encoder is a stack of residual blocks with strided convolutions that downsample the waveform by a product of strides (for example $2\times4\times5\times8=320$, which turns 24 kHz audio into 75 frames per second), the quantiser acts on the bottleneck, and the decoder mirrors the encoder with transposed convolutions. For streaming, every convolution is causal (padded only on the past side), so each output sample depends only on past input and the codec's latency is one frame plus any lookahead; Mimi adds transformer layers in the bottleneck and reaches 12.5 frames per second with a single 80 ms frame of latency.

**Losses.** Reconstruction alone produces muffled audio, because an L1 or L2 loss on waveforms or spectrograms is minimised by averaging over plausible fine details, so codecs and vocoders add adversarial training. A *multi-period discriminator* reshapes the waveform into 2D arrays with periods such as 2, 3, 5, 7 and 11 samples and applies 2D convolutions, which exposes periodic structure (pitch harmonics) that a 1D discriminator smears; a *multi-scale* discriminator looks at the waveform at several downsampled rates; a *multi-scale STFT* discriminator operates on complex spectrograms at several resolutions. The generator's total loss combines a multi-resolution spectral reconstruction loss (L1 on log-mel or STFT magnitudes at several window sizes, which balances time and frequency resolution), the adversarial loss (least-squares or hinge), a **feature-matching** loss (L1 between the discriminators' internal activations on real and generated audio, which gives stable, informative gradients), and the quantiser's commitment and codebook terms.

**Quantiser training and its failures.** Chapter 22 derives vector quantisation with the straight-through estimator, the codebook and commitment losses, and their exponential-moving-average variant. Codecs add **quantiser dropout**: at each training step the number of active RVQ stages is sampled, so one model serves several bitrates by truncating the codebook stack at inference. The characteristic failure is **codebook collapse**: codes that are never selected receive no updates and stay dead, so the effective codebook shrinks and reconstruction suffers. The standard remedies are initialising codes from data (k-means on the first batch), re-seeding codes whose usage has fallen below a threshold with random current encoder outputs, factorised low-dimensional code lookup with normalised vectors (as in DAC), and monitoring usage perplexity, $\exp(-\sum_kp_k\log p_k)$, the effective number of codes. The laboratory trains a 256-code VQ with EMA updates from a deliberately poor initialisation (all codes in a tight clump outside the data): without restarts 147 codes end up used, with a usage perplexity of 84.1 and relative error 0.255; with dead-code restarts every 50 steps, 212 codes, perplexity 119.1 and error 0.180. **Finite scalar quantisation** (FSQ; Mentzer et al., ICLR 2024) removes the codebook: each of a few projected dimensions is bounded and rounded to a small number of levels, so the implicit codebook is the product grid (for example $4^4=256$ codes) and there is nothing to collapse. Its usage depends on how the encoder spreads its outputs over the grid: with the laboratory's random, untrained projection only 140 of the 256 grid points are used (perplexity 44.2), which training of the encoder improves; its advantages are simplicity and stability, its cost that the grid cannot adapt to the data's shape as a learned codebook can.

```python
def vq_lab():
    rv = np.random.default_rng(1591); D, K = 8, 256
    def data(n): return np.tanh(rv.normal(size=(n, D)) @ rv.normal(size=(D, D)) * 0.6)     # latents in a bounded range
    for restart in (False, True):
        codes = rv.normal(size=(K, D)) * 0.02 + 2.0                                        # poor initialisation: a tight clump outside the data
        ema_n = np.ones(K); ema_s = codes.copy(); decay = 0.99
        for step in range(1500):
            x = data(256); d = ((x[:, None] - codes[None]) ** 2).sum(-1); idx = d.argmin(1)
            cnt = np.bincount(idx, minlength=K); s = np.zeros((K, D)); np.add.at(s, idx, x)
            ema_n = decay * ema_n + (1 - decay) * cnt; ema_s = decay * ema_s + (1 - decay) * s
            codes = ema_s / np.maximum(ema_n, 1e-5)[:, None]
            if restart and step % 50 == 49:                                                # re-seed codes unused recently
                dead = np.flatnonzero(ema_n < 0.1)
                if len(dead): codes[dead] = x[rv.integers(0, len(x), len(dead))]; ema_n[dead] = 1.0; ema_s[dead] = codes[dead]
        x = data(20000); idx = ((x[:, None] - codes[None]) ** 2).sum(-1).argmin(1)
        p = np.bincount(idx, minlength=K) / len(idx); used = (p > 0).sum(); perp = np.exp(-(p[p > 0] * np.log(p[p > 0])).sum())
        err = ((x - codes[idx]) ** 2).sum(1).mean() / (x ** 2).sum(1).mean()
        print("VQ, 256 codes, EMA updates, %-17s codes used %3d, usage perplexity %5.1f, relative error %.3f"
              % ("dead-code restarts:" if restart else "no restarts:", used, perp, err))
    levels = np.array([4, 4, 4, 4])                                                        # FSQ: 4^4 = 256 implicit codes on 4 of 8 dims
    proj = np.linalg.qr(rv.normal(size=(D, D)))[0][:, :4]
    x = data(20000); zc = x @ proj; zc = np.tanh(zc / np.abs(zc).max(0) * 1.5)              # bound each projected dim
    q = np.round((zc + 1) / 2 * (levels - 1)) / (levels - 1) * 2 - 1
    codes_id = (np.round((q + 1) / 2 * (levels - 1)) * (levels ** np.arange(4))).sum(1)
    p = np.bincount(codes_id.astype(int), minlength=256) / len(codes_id); perp = np.exp(-(p[p > 0] * np.log(p[p > 0])).sum())
    print("FSQ, 4 levels on 4 projected dims (256 implicit codes): codes used %d, usage perplexity %.1f (no codebook to collapse)" % ((p > 0).sum(), perp))
vq_lab()
```

**Semantic tokens.** Clustering the features of a self-supervised speech model (HuBERT, Hsu et al., 2021; w2v-BERT) with k-means gives discrete units that capture mostly phonetic content and little speaker identity or acoustic detail. In the laboratory, synthetic features composed of a phone component, a smaller speaker component and noise are clustered into 100 units: the units' normalised mutual information with phones is 0.90 and with speakers 0.18, and after subtracting each speaker's mean feature the speaker information falls to 0.01, which is the mechanism voice conversion exploits. Semantic tokens are good targets for modelling *what is said* (and for long-range coherence), acoustic codec tokens for *how it sounds*. Codecs that **distil semantic information into the first codebook** (SpeechTokenizer; Mimi distils from a self-supervised model) combine both in one tokenizer, which simplifies speech language models.

```python
phones, speakers = 40, 20
P = rng.normal(size=(phones, 32)); S = rng.normal(size=(speakers, 32)) * 0.6
ph = rng.integers(0, phones, 20000); sp = rng.integers(0, speakers, 20000)
feats = P[ph] + S[sp] + 0.5 * rng.normal(size=(20000, 32))
tok = KMeans(n_clusters=100, n_init=1, random_state=0).fit_predict(feats)
print("NMI of 100 k-means units with phones %.2f, with speakers %.2f" % (normalized_mutual_info_score(ph, tok), normalized_mutual_info_score(sp, tok)))
# Per-speaker mean normalisation removes most speaker information before clustering.
feats_n = feats - np.array([feats[sp == s].mean(0) for s in range(speakers)])[sp]
tok_n = KMeans(n_clusters=100, n_init=1, random_state=0).fit_predict(feats_n)
print("after speaker mean normalisation: NMI with phones %.2f, with speakers %.2f"
      % (normalized_mutual_info_score(ph, tok_n), normalized_mutual_info_score(sp, tok_n)))
```

**How HuBERT's targets are made.** HuBERT (Hsu et al., 2021) is trained by masked prediction: spans of the convolutional features of the waveform are masked, a transformer encodes the sequence, and the model predicts, at the masked frames only, the discrete cluster label of each frame, with a cross-entropy loss whose logits are cosine similarities between projected outputs and learned code embeddings. The labels are bootstrapped. In the first iteration they come from k-means (100 clusters) on MFCC features, which capture mostly phonetic and some speaker information; the trained model's intermediate-layer features are then clustered (500 clusters) to give better labels, and a new model is trained on them. Predicting only at masked frames forces the model to infer content from context, a language-model-like objective on acoustic units, and the iteration refines labels from acoustic towards phonetic. Practical choices for speech language models follow: the layer clustered (middle layers carry the most phonetic and least speaker information), the number of units (50 to 2,000; more units encode more acoustic detail), and the frame rate (50 Hz for HuBERT, often reduced by merging consecutive repeated units, "deduplication", which shortens sequences but discards duration, which must then be modelled separately).

### Vocoders

A vocoder maps a mel spectrogram (or codec latents) to a waveform. **HiFi-GAN** (Kong et al., 2020) upsamples the mel frames with transposed convolutions interleaved with multi-receptive-field residual blocks, and is trained with the multi-period and multi-scale discriminators above, a mel-spectrogram L1 loss (weight 45) and feature matching (weight 2); it is fast and high quality for the speakers and conditions it was trained on. **BigVGAN** (Lee et al., 2023) generalises to unseen speakers, languages and recording conditions by scaling up and by a periodic activation, $x+\frac1\alpha\sin^2(\alpha x)$ ("Snake"), that gives the network an inductive bias towards periodic signals, applied with anti-aliasing filters (upsample, activate, downsample) because nonlinearities create harmonics above the Nyquist frequency that fold back as aliasing. **Vocos** (Siuzdak, 2024) predicts short-time Fourier coefficients (magnitude and phase) at the frame rate and synthesises the waveform with an inverse STFT, which avoids learned upsampling altogether and is much faster; its difficulty is phase, which is periodic and unstructured, handled by predicting it through unit-circle parameterisations. Vocoder failures are recognisable: metallic artefacts from phase errors, buzz from aliasing, and smeared transients from too-long analysis windows.

## Generation paradigms

### Language models over audio tokens

AudioLM (Borsos et al., 2023) generates speech or music in a hierarchy: a language model over semantic tokens for structure, then coarse codec tokens conditioned on them, then fine codec tokens. **VALL-E** (Wang et al., 2023) treats text-to-speech as conditional language modelling over codec tokens: an autoregressive transformer predicts the first codebook from phonemes and a three-second acoustic prompt of the target speaker, and a non-autoregressive transformer predicts the remaining codebooks; the prompt gives zero-shot voice cloning. Autoregressive models are expressive and naturally streaming but can skip or repeat words (alignment errors) and are slow if every codebook is a separate step.

How the codebooks are arranged decides the cost. For a 10-second clip at 12.5 frames per second with eight codebooks, flattening all codebooks into one sequence needs 1,000 sequential steps of the large model; the **delay pattern** of MusicGen (Copet et al., 2023) predicts all codebooks in parallel at each step, offsetting codebook $k$ by $k$ steps so each can condition on the coarser codes of the same frame, needing 132 steps; and a **temporal transformer with a small depth transformer** (the RQ-Transformer design used by Moshi) runs the large model once per frame (125 steps) and a small model over the eight codebooks within each frame (1,000 cheap steps). The laboratory tabulates these counts.

```python
hz, nq, seconds = 12.5, 8, 10
T = int(hz * seconds)
for name, big, small in (("flatten all codebooks into one sequence", T * nq, 0),
                         ("delay pattern: codebooks in parallel, offset by one step", T + nq - 1, 0),
                         ("temporal transformer + depth transformer over codebooks", T, T * nq)):
    print("%-56s %5d steps of the large model, %5d of a small one" % (name, big, small))
```

**Sampling robustness.** Codec language models inherit the degeneracies of text language models in acute form. Audio tokens of silence or of a sustained sound are highly predictable, so a model can enter a state in which repeating the last token is the most probable continuation, and truncated sampling (top-$`k`$ or nucleus) makes this deterministic: if the repeated token's probability exceeds the nucleus mass, nucleus sampling selects it every time and the model loops. VALL-E 2 introduced **repetition-aware sampling**: decode with nucleus sampling, but when the sampled token has occurred too often in a recent window, sample that step from the full distribution, which lets the model escape while keeping nucleus sampling's quality elsewhere. The laboratory models a decoder biased towards repeating its previous token: with nucleus sampling at $p=0.6$, 33.0 percent of 200-step generations get stuck repeating one token for 20 steps; with repetition-aware sampling, 0.3 percent; with plain sampling from the full distribution, none, at the cost of more random output overall. Other robustness tools are **grouped code modelling** (predicting several frames' codes per step, which shortens sequences and reduces the opportunities for drift), classifier-free guidance on the text condition, explicit duration or alignment conditioning, and **verification**: transcribe each generated sentence with a speech recogniser and regenerate it if the word error rate is high, which converts a rare failure into extra latency.

```python
def loop_lab(trials=2000, steps=200):
    rc = np.random.default_rng(1593); V = 64
    out = {}
    for name in ("top-p 0.6", "top-p 0.6 + repetition-aware", "full sampling"):
        loops = 0
        for _ in range(trials):
            tok = rc.integers(V); hist = [tok]; looped = False
            for t in range(steps):
                logits = rc.normal(0, 1, V); logits[tok] += 4.8                   # the model is biased towards repeating its last token
                p = np.exp(logits - logits.max()); p /= p.sum()
                if name != "full sampling":
                    order = np.argsort(-p); keep = order[:np.searchsorted(np.cumsum(p[order]), 0.6) + 1]
                    q = np.zeros(V); q[keep] = p[keep]; q /= q.sum()
                    if name.endswith("aware") and hist[-10:].count(tok) >= 4: q = p   # repetitive window: sample from the full distribution
                else: q = p
                tok = rc.choice(V, p=q); hist.append(tok)
                if len(hist) >= 20 and len(set(hist[-20:])) == 1: looped = True; break
            loops += looped
        out[name] = loops / trials
    for k, v in out.items(): print("%-30s share of 200-step generations stuck repeating one token for 20 steps: %.3f" % (k, v))
loop_lab(trials=400)
```

### Non-autoregressive flow matching and diffusion

**Voicebox** (Le et al., 2023) trained a flow-matching model (Chapter 24) to fill in masked portions of mel spectrograms given text and the surrounding audio, which performs synthesis, editing, denoising and style transfer as infilling. Later systems (E2 TTS and F5-TTS) removed explicit phoneme durations by padding the text to the length of the audio and letting the model learn the alignment, and NaturalSpeech 3 factorised codec latents into content, prosody, timbre and acoustic details generated by diffusion. Hybrid systems such as CosyVoice use a language model over semantic speech tokens for content and prosody and a flow-matching model to produce mel spectrograms, followed by a vocoder, combining the strengths of both. Non-autoregressive models are fast, robust to repeated or skipped words, and good for offline synthesis; they need the total duration in advance (predicted, or set by the user) and are harder to stream, which chunked generation addresses.

**Alignment** between text and audio is the classical difficulty of synthesis: older models used attention that could fail on long or unusual inputs; duration-based models predicted the length of each phoneme with alignments from monotonic alignment search (Glow-TTS, VITS) or forced aligners; modern systems either learn alignment implicitly or constrain attention to be monotonic. Text normalisation (numbers, dates, abbreviations, code-switching) and pronunciation of rare names remain practical sources of error.

**Flow-matching TTS in detail.** E2 TTS and F5-TTS show how far alignment can be left to the model. The text is converted to characters (or phonemes) and padded with filler tokens to the length of the target mel spectrogram; the model, a transformer over the noisy mel frames concatenated with the padded text and a masked audio prompt, is trained with the conditional flow-matching loss (Chapter 24) only on the masked span, so at inference it fills in the span given the prompt's voice and the text. The **total duration** must be given: systems estimate it from the ratio of characters to prompt duration, or with a small duration predictor, and a poor estimate produces rushed or drawn-out speech. Sampling uses an ODE solver in 16 to 32 steps with classifier-free guidance on the text and prompt; F5-TTS's **sway sampling** concentrates the solver's steps at the beginning of the trajectory (high noise), where its authors found that the coarse structure of the utterance is decided, and reports better quality at a given number of steps. Flow-matching TTS thus trades the autoregressive model's repetition and skipping failures for a dependence on the duration estimate and for non-causal generation of whole utterances, which streaming systems address by generating in chunks with overlapping context.

### Classical neural TTS and monotonic alignment search

The earlier generation of neural synthesis is still interview material because its ideas recur. **Tacotron 2** generated mel frames autoregressively with location-sensitive attention over the input characters, followed by a WaveNet vocoder; its failure was attention, which on long or unusual inputs could skip, repeat or stall, the same failure codec language models have. **FastSpeech 2** made synthesis non-autoregressive and robust by predicting each phoneme's duration explicitly and expanding the phoneme encodings to frame rate with a *length regulator*; its *variance adaptor* also predicts pitch and energy per frame from the phonemes, trained against values extracted from the training audio, and adds their quantised embeddings to the hidden states, which gives explicit prosody control. Durations for training came from an external aligner.

**VITS** (Kim et al., 2021) combines a text-conditioned prior, a latent representation extracted from real audio during training, and a waveform decoder. A normalising flow maps those latent vectors to the distribution predicted from text. The system also learns a duration predictor. To train that predictor, it first needs an alignment that says how many audio frames each text token occupies.

**Monotonic alignment search** picks that alignment from frame–token scores. Let $U$ be the number of text tokens, $T$ the number of audio frames and $\ell_{ij}$ the log score for giving frame $j$ to token $i$. The alignment must assign every frame to one token, move through tokens in order and give each token at least one frame. A path may stay on its current token or advance to the next one after each frame. It cannot skip a token, move backwards, or use frames twice.

Let $Q_{i,j}$ be the best total score for aligning the first $j$ frames while ending on token $i$. At the first frame $Q_{1,1}=\ell_{11}$. Other tokens are initially unreachable, with score $-\infty$. The last step into $(i,j)$ either stays at token $i$ or advances from $i-1$, giving

```math
Q_{i,j}=\ell_{ij}+\max(Q_{i,j-1},Q_{i-1,j-1}),
```

where the second term is impossible for token 1. Fill this table in increasing frame order. A valid alignment must end at token $U$ on frame $T$, so backtrack from that cell by repeatedly taking a maximizing predecessor. There are $UT$ cells and each takes constant time to fill. Training uses the best current path to estimate durations and improve the model under that alignment, a form of hard expectation maximisation. The laboratory compares the table's result with exhaustive cuts on small inputs. [Glow-TTS](https://arxiv.org/abs/2005.11129)

```python
def mas(logp):
    # logp[i, j]: log-likelihood of frame j under text token i; find the monotonic, surjective alignment of maximum total
    logp = np.asarray(logp, dtype=float)
    if logp.ndim != 2 or np.isnan(logp).any() or np.isposinf(logp).any():
        raise ValueError("use a 2D array of finite log scores or -inf")
    U, T = logp.shape
    if not 0 < U <= T:
        raise ValueError("each token needs at least one frame")
    Q = np.full((U, T), -np.inf)
    Q[0, 0] = logp[0, 0]
    for j in range(1, T):
        for i in range(0, min(U, j + 1)):
            stay = Q[i, j - 1]; move = Q[i - 1, j - 1] if i > 0 else -np.inf
            Q[i, j] = max(stay, move) + logp[i, j]
    if not np.isfinite(Q[-1, -1]):
        raise ValueError("no monotonic alignment with finite score")
    path = np.zeros(T, int)
    i = U - 1
    for j in range(T - 1, -1, -1):
        path[j] = i
        if j > 0 and i > 0 and Q[i - 1, j - 1] >= Q[i, j - 1]: i -= 1
    return path, Q[U - 1, T - 1]
assert np.array_equal(mas(np.zeros((2, 2)))[0], [0, 1])
for invalid_scores in (np.empty((0, 2)), np.zeros((3, 2)), np.full((2, 3), -np.inf)):
    try:
        mas(invalid_scores)
    except ValueError:
        pass
    else:
        raise AssertionError("impossible monotonic alignment")
forced = np.array([[0, -np.inf, -np.inf], [-np.inf, -2, 0]])
assert np.array_equal(mas(forced)[0], [0, 1, 1]) and mas(forced)[1] == -2
rb = np.random.default_rng(1592)
from itertools import combinations
worst = 0.0
for _ in range(100):                                                    # brute force over all monotonic alignments of 4 tokens to 9 frames
    lp = rb.normal(size=(4, 9)); best = -np.inf
    for cuts in combinations(range(1, 9), 3):
        b = (0,) + cuts + (9,); best = max(best, sum(lp[i, b[i]:b[i + 1]].sum() for i in range(4)))
    worst = max(worst, abs(best - mas(lp)[1]))
print("MAS vs brute force over all alignments (4 tokens, 9 frames, 100 cases): max difference %.1e" % worst)
U, dur = 12, rb.integers(2, 9, 12); T = dur.sum(); true_path = np.repeat(np.arange(U), dur)
means = rb.normal(size=(U, 16)); frames = means[true_path] + 0.9 * rb.normal(size=(T, 16))
logp = -0.5 * ((frames[None] - means[:, None]) ** 2).sum(-1)
path, _ = mas(logp)
print("recovered durations from noisy frames: %s vs true %s; frames assigned correctly %.3f"
      % (np.bincount(path, minlength=U), dur, np.mean(path == true_path)))
```

For example, align two tokens to three frames. The first frame must belong to token 1 and the last to token 2. The middle frame can belong to either. If the two rows of log scores are $(0,-1,-5)$ and $(-5,0,0)$, the path $(1,1,2)$ scores $-1$ and the path $(1,2,2)$ scores zero. The latter is optimal. A score of $-\infty$ can mark that a particular token and frame cannot be paired. If there are fewer frames than tokens, or the final DP state is unreachable, the algorithm reports an infeasible alignment. Backtracking from that state would otherwise fabricate a path.

### Music and sound

Music and general audio generation use the same families: language models over codec tokens with text or melody conditioning (MusicGen), latent diffusion over spectrogram or codec latents (AudioLDM, Stable Audio), with longer contexts for musical structure and stereo or higher sample rates. Evaluation relies on Fréchet audio distance, text–audio alignment scores and listening studies, and training data rights are a central concern.

### Prosody and expressiveness

Prosody, the pitch, timing, loudness and voice quality of speech, carries emphasis, questions, emotion and turn-taking cues, and is where synthetic speech most often sounds wrong. **Pitch** (the fundamental frequency, F0) is estimated from the waveform, classically by autocorrelation: a periodic signal correlates with itself at a lag of one period. The estimator has characteristic **octave errors**, and the laboratory shows both kinds on 40 ms frames of a signal with a fundamental and a second harmonic. With the usual biased autocorrelation (a sum over the overlapping samples, which shrinks with lag), short lags are favoured, so when the second harmonic dominates (fundamental 0.3, harmonic 1.0) 9 percent of frames are estimated an octave too high; normalising by the overlap length removes that bias but makes peaks at two and three periods as tall as the first, and 25 to 33 percent of frames are estimated an octave too low, even with a strong fundamental. Practical trackers (YIN, pYIN, CREPE, RMVPE) use normalised difference functions with thresholds, probabilistic candidate tracking with Viterbi smoothing across frames, or learned estimators, and synthesis systems that condition on pitch inherit their errors.

**Modelling prosody** in synthesis follows three approaches. *Explicit* variance prediction (FastSpeech 2) predicts pitch, energy and duration and allows direct control (raise the pitch of a word to emphasise it). *Implicit* prosody in generative models (codec language models and flow-matching models conditioned on a prompt) copies the prompt's speaking style and samples plausible variation, which sounds natural but is hard to control precisely. *Style and emotion conditioning* uses labels, reference audio encoded by a style encoder, or natural-language descriptions ("speak slowly and warmly") with models trained on audio annotated with such descriptions. Evaluation of expressiveness needs listeners, because pitch statistics capture range and variability but not appropriateness; a sentence read with lively but wrong emphasis scores well on statistics and badly with people.

```python
fs = 16000
def pitch_acf(x, normalise, fmin=60, fmax=500):
    x = x - x.mean(); n = len(x); ac = np.correlate(x, x, 'full')[n - 1:]
    if normalise: ac = ac / (n - np.arange(n))                                          # unbiased: divide by the overlap length
    lo, hi = fs // fmax, fs // fmin; lag = lo + np.argmax(ac[lo:hi]); return fs / lag
rd = np.random.default_rng(1594); t = np.arange(int(0.04 * fs)) / fs                   # 40 ms analysis frames
for a1, a2 in ((1.0, 0.3), (0.5, 1.0), (0.3, 1.0)):
    for normalise in (False, True):
        est = []
        for _ in range(200):
            f0 = rd.uniform(100, 140)
            x = a1 * np.sin(2 * np.pi * f0 * t) + a2 * np.sin(2 * np.pi * 2 * f0 * t + rd.uniform(0, 6.28)) + 0.3 * rd.normal(size=t.size)
            est.append(pitch_acf(x, normalise) / f0)
        est = np.array(est)
        print("fundamental %.1f, second harmonic %.1f, %-12s ACF: octave-up errors %.2f, octave-down %.2f"
              % (a1, a2, "normalised" if normalise else "biased", np.mean(est > 1.5), np.mean(est < 0.67)))
```

## Extending language models to speech

There are three ways to connect speech to a text language model. **Encoder plus adapter**: a speech encoder (often Whisper's) produces continuous features, a projector or Q-Former downsamples and maps them into the language model's embedding space, and the model is trained on speech instruction data; SALMONN and Qwen-Audio follow this pattern for understanding. **Discrete units in the vocabulary**: speech tokens are added to the language model's vocabulary so that it reads and writes speech as token sequences (SpeechGPT), which allows speech output but makes sequences long. **Joint speech–text training**: interleaving speech and text tokens at the word level within the same sequences (SpiritLM, Nguyen et al., 2025) transfers knowledge between the modalities, because the model learns that a sentence continued in speech means the same as in text. For output, a common design separates a "thinker" that produces text and hidden states from a "talker" that generates speech tokens conditioned on them in a streaming fashion, as in Qwen2.5-Omni.

Training data are speech–text pairs (transcribed audiobooks, podcasts and video at tens to hundreds of thousands of hours), speech instruction data (often synthesised by converting text instructions to speech with TTS and checking quality), and conversational speech with natural turn-taking, which is scarce and valuable. Preserving the text ability of the base model while adding speech is a recurring concern, handled by mixing text-only data and by freezing or slowly updating the language model.

**Training recipes and failure modes of speech language models.** A typical recipe for an encoder-plus-adapter model first trains only the adapter on speech recognition and captioning data with the encoder and language model frozen, then fine-tunes the adapter and the language model (often with low-rank adapters) on speech instruction data, and finally aligns behaviour with preference data. Three failure modes recur. **Task overfitting**: trained mostly on recognition, the model transcribes when asked a question about the audio, because the instruction is ignored in favour of the dominant task; diverse instruction data and instruction-following evaluation counter it. **Loss of text ability**: the language model's reasoning and knowledge degrade when its weights are tuned on narrow speech data, so text-only data is mixed in and the language model is updated slowly or through adapters. **Modality gap in reasoning**: the same question answered from speech is answered worse than from text, partly because speech representations are less aligned with the model's text representations; interleaved speech–text training and inner-monologue designs, which generate text alongside speech, narrow the gap. For speech output, the thinker–talker split lets the talker be small and streaming while the thinker keeps the language model's capability, at the cost of an interface (hidden states or text) through which prosody and emotion must pass.

**Recognition inside speech models.** Speech understanding still rests on recognition, and interviews for these roles expect the derivations of CTC and the RNN transducer: Chapter 52 derives the CTC forward recursion over the blank-augmented label sequence, its conditional-independence assumption and decoding limitations, and the transducer's lattice recursion with its internal language model. Streaming dialogue systems use transducer or chunked-attention recognisers because their partial outputs are stable and their latency is bounded, while offline speech language models use attention encoder–decoders such as Whisper, whose hallucinations on silence and long inputs (repeating or inventing text) are the same failure modes as in codec language models and are controlled the same way, by voice activity gating, chunking and verification.

## Voice conversion

Voice conversion changes who appears to be speaking while keeping what is said. The core idea is **disentanglement**: extract content features that carry little speaker information (self-supervised features, phonetic posteriorgrams, or semantic tokens, possibly normalised per speaker as in the laboratory), then synthesise with the target speaker's characteristics. kNN-VC (Baas et al., 2023) replaces each frame of source self-supervised features with the average of its nearest neighbours among the target speaker's frames and vocodes the result, a simple method that works with a few minutes of target speech. Zero-shot conversion conditions a generator on a short reference of the target voice. Evaluation measures speaker similarity to the target, preservation of content (word error rate) and of prosody, and naturalness. Singing voice conversion additionally preserves pitch contours and timing.

How much target speech kNN-VC needs is a matter of coverage. The output is assembled from the target's own frames, so every sound in the source must have close neighbours among them. The laboratory builds synthetic features from 40 phones and 8 speakers and converts 500 frames of speaker 0 to speaker 5 with $k=4$: the output is identified as speaker 5 in every case, but with 40 target frames, in which only 25 of the 40 phones occur, only 32.4 percent of the source phones are preserved (the rest map to the nearest available sound); with 200 frames, 92.6 percent; with 2,000, 99.4 percent. Its authors' observation that quality improves steadily with minutes of reference audio is the same effect. Methods that generate rather than retrieve (zero-shot VC with a generative model conditioned on a speaker embedding or prompt) need far less target audio, and pay for it with less exact timbre.

```python
def knn_vc_lab():
    rk = np.random.default_rng(1596); n_ph, n_sp, Dm = 40, 8, 32
    Pm = rk.normal(size=(n_ph, Dm)); Sm = rk.normal(size=(n_sp, Dm)) * 0.8
    def utter(sp, n): ph = rk.integers(0, n_ph, n); return Pm[ph] + Sm[sp] + 0.6 * rk.normal(size=(n, Dm)), ph
    spk_cent = np.array([utter(s, 2000)[0].mean(0) for s in range(n_sp)])
    src, src_ph = utter(0, 500)
    for n_ref in (40, 200, 2000):                                                     # 40 frames is under a second at 50 Hz
        tgt_frames, tgt_ph = utter(5, n_ref)
        d = ((src[:, None] - tgt_frames[None]) ** 2).sum(-1); nn = np.argsort(d, 1)[:, :4]
        conv = tgt_frames[nn].mean(1)                                                   # each source frame -> mean of 4 nearest target frames
        spk = ((conv.mean(0) - spk_cent) ** 2).sum(1).argmin()
        ph_pred = ((conv[:, None] - (Pm + Sm[5])[None]) ** 2).sum(-1).argmin(1)
        print("kNN-VC with %4d target frames (%d of %d phones present): output identified as speaker %d (target 5); phones preserved %.3f"
              % (n_ref, len(set(tgt_ph)), n_ph, spk, np.mean(ph_pred == src_ph)))
knn_vc_lab()
```

## Streaming and full-duplex dialogue

### Streaming synthesis

An interactive system should start speaking before the whole response is generated. First-audio latency is the time until enough text is available to start, plus the time to generate the first chunk of audio frames, plus decoding to a waveform; the **real-time factor** (generation time divided by audio duration) must stay below 1 for audio to keep flowing. In the laboratory, with a 120 ms wait for the first words, 12 ms per 80 ms audio frame and a 10 ms decoder, first audio arrives after 142 ms with one-frame chunks, 178 ms with four-frame chunks, and 430 ms with 25-frame (two-second) chunks, at a real-time factor of 0.15 throughout. Small chunks lower latency but raise per-chunk overhead and can create discontinuities at boundaries; codecs and vocoders used for streaming must be causal or use limited lookahead.

```python
def first_audio_ms(text_wait_ms, frames_per_chunk, frame_ms, step_ms, decoder_ms):
    return text_wait_ms + frames_per_chunk * step_ms + decoder_ms
for chunk in (1, 4, 25):
    lat = first_audio_ms(text_wait_ms=120, frames_per_chunk=chunk, frame_ms=80, step_ms=12, decoder_ms=10)
    print("chunk of %2d frames (%4d ms of audio): first audio after %4d ms; RTF %.2f" % (chunk, chunk * 80, lat, 12 / 80))
```

### Interview follow-up on packet size and first audio

An eight-codebook stream emits 75 frames per second. Each codebook has 1,024 entries. The sender groups four complete frames per packet and adds 20 bytes of transport overhead per packet. Assume full packets, no entropy coding and no retransmission. What rate should the network budget cover? If the sender doubles the number of frames per packet, what changes for someone waiting for the first packet of live audio?

One frame contains $8\cdot10=80$ payload bits. Four frames contain 320 bits of audio. The header contributes another $20\cdot8=160$ bits, so each packet is 480 bits. There are $75/4=18.75$ packets per second, giving $480\cdot18.75=9{,}000$ bits per second. In a continuous stream of eight-frame packets, payload is still 6,000 bits per second, while headers fall to $160\cdot75/8=1{,}500$ bits per second, for a total of 7,500.

Assume frame 1 is ready at time zero and each additional frame becomes available at intervals of $1/75$ second. The first four-frame packet can leave after $3/75=40$ ms. The eight-frame packet waits $7/75\approx93$ ms, or about 53 ms longer. That additional wait is packet formation alone. The codec's initial window, device buffers, network transit and playback buffering contribute their own delay. Measure first-packet and first-playable-audio latency separately so that changing the packet size is checked against the actual user experience.

```python
from fractions import Fraction

def stream_cost(frames_per_packet):
    payload_per_frame = 8 * 10
    packet_bits = frames_per_packet * payload_per_frame + 20 * 8
    packets_per_second = Fraction(75, frames_per_packet)
    first_packet_wait_ms = Fraction(1000 * (frames_per_packet - 1), 75)
    return packet_bits * packets_per_second, first_packet_wait_ms

assert stream_cost(4) == (9000, 40)
assert stream_cost(8) == (7500, Fraction(280, 3))
assert stream_cost(8)[1] - stream_cost(4)[1] == Fraction(160, 3)
```

### Turn-taking

People take turns with gaps of about 200 milliseconds on average across languages (Stivers et al., 2009), and pause within their own turns for hundreds of milliseconds. Cascaded voice assistants decide that the user has finished with **endpointing**: voice activity detection plus a silence timeout, sometimes with a model that predicts turn ends from words and prosody. The timeout trades response delay against interruptions. In the laboratory, with within-turn pauses log-normally distributed around 250 ms, a 300 ms timeout responds quickly but cuts in on 37.6 percent of pauses, 500 ms on 12.1 percent, and 800 ms on 2.6 percent at the cost of feeling slow.

```python
pauses_within = rng.lognormal(math.log(250), 0.6, 20000)      # pauses inside a turn, ms
for timeout in (300, 500, 800):
    cut = np.mean(pauses_within > timeout)
    print("silence timeout %3d ms: responds %3d ms after the user stops; interrupts %.1f%% of within-turn pauses" % (timeout, timeout, 100 * cut))
```

**Full-duplex** models remove the turn structure: they listen continuously while speaking, so they can produce backchannels ("mm-hm"), handle barge-in (stopping when the user interrupts), and respond without a fixed timeout. **Moshi** (Défossez et al., 2024) models two audio streams, the user's and its own, as parallel token streams at 12.5 Hz, with a temporal transformer and a depth transformer over codebooks, and predicts time-aligned text tokens of its own speech before the audio tokens ("inner monologue"), which improves linguistic quality; it reports theoretical latency of 160 ms and practical latency around 200 ms. Full-duplex systems must also handle **echo**: the model's own voice played through a loudspeaker returns through the microphone and must be cancelled or modelled, or the system will respond to itself. Evaluation includes turn-taking statistics (gaps, overlaps, interruption rates), latency distributions, and conversational quality in human studies.

**Inside Moshi.** Moshi's design is worth knowing component by component. Its codec, Mimi, compresses 24 kHz audio to 12.5 frames per second with eight RVQ codebooks, and distils a self-supervised model (WavLM) into the first codebook during codec training, so that codebook carries semantic content and the others acoustic detail; the codec is causal, with an 80 ms frame. A 7-billion-parameter text language model (Helium) is the *temporal transformer*: at each 80 ms step it consumes the tokens of both streams (the user's audio and Moshi's own audio and text) and produces a context vector, from which a small *depth transformer* generates Moshi's text token and its eight audio tokens for that step in sequence. Moshi's acoustic tokens are delayed by one step relative to its semantic tokens (an *acoustic delay*), so that acoustic detail is predicted with knowledge of the semantic content, and the text "inner monologue" is time-aligned with the audio it transcribes. The theoretical latency is the 80 ms frame plus the 80 ms acoustic delay, 160 ms. Because the model always processes both streams, silence is just a predicted sequence of silent tokens, and speaking while the user speaks, backchannelling or stopping when interrupted are all predictions of the same model rather than separate modules. Its training data must therefore contain natural overlaps on separate channels, which is the scarce resource: Moshi's authors pretrained on large amounts of unsupervised audio, used multi-channel conversational data, and generated synthetic dialogues with their own TTS to obtain enough two-stream data.

**Predicting turn ends.** Between fixed timeouts and full duplex lies turn-end prediction: a model estimates from the audio and transcript so far whether the user has finished. Voice activity projection (Ekstedt and Skantze, 2022) predicts the near-future voice activity of both speakers from the dialogue audio, a self-supervised target available in any two-channel conversation, and uses it for turn-taking decisions. The cues are prosodic (falling final pitch, lengthening of the last syllable, falling intensity) and lexical (the utterance is syntactically and semantically complete). The laboratory adds two such cues to the timeout simulation, with true turn ends among the pauses: a fixed 500 ms timeout responds at 93 percent of true turn ends and interrupts 12.5 percent of within-turn pauses; a cue-based wait (200, 500 or 900 ms depending on whether both, one or neither cue is present) responds at 96 percent of turn ends with a mean wait of 310 ms, while interrupting 12.2 percent, so cues buy faster responses at the same interruption rate.

**Echo cancellation.** On a loudspeaker device, the microphone hears the assistant's own voice through the room's impulse response $h$, and a full-duplex model that hears itself as the user will respond to itself. An **acoustic echo canceller** estimates $h$ with an adaptive filter driven by the known loudspeaker signal $x$ and subtracts the predicted echo. The normalised least-mean-squares update, $w\leftarrow w+\mu e\thinspace x/(\lVert x\rVert^2+\delta)$ with error $e=\text{mic}-w^\top x$, is stochastic gradient descent on the squared error with a step normalised by the input power. Its weakness is **double talk**: when the user speaks, their voice is part of the error, and adapting on it drives the filter away from $h$. In the laboratory, with a 128-tap room response, the canceller reaches an echo reduction (ERLE) of 38.8 dB; if it keeps adapting while the user talks, the reduction collapses to 5.4 dB during double talk and is still only 18.1 dB afterwards; freezing adaptation during double talk (with an ideal detector) keeps 39.2 dB and 38.8 dB. Real systems detect double talk imperfectly, run adaptive filters in the frequency domain for long room responses, add a nonlinear residual-echo suppressor, and give the dialogue model the loudspeaker signal as an input so that it can learn to ignore residual echo.

```python
def turn_lab():
    rt = np.random.default_rng(1599); n = 20000
    is_end = rt.random(n) < 0.3                                                         # 30% of pauses are true turn ends
    falling = np.where(is_end, rt.random(n) < 0.8, rt.random(n) < 0.25)                 # final pitch fall
    complete = np.where(is_end, rt.random(n) < 0.85, rt.random(n) < 0.35)              # syntactically complete so far
    pause = np.where(is_end, rt.lognormal(math.log(900), 0.4, n), rt.lognormal(math.log(250), 0.6, n))
    for timeout in (300, 500, 800):
        respond = pause > timeout
        print("timeout %3d ms: responds after %3d ms at true ends %.2f of the time; interrupts %.3f of within-turn pauses"
              % (timeout, timeout, np.mean(respond[is_end]), np.mean(respond[~is_end])))
    # a predictor that uses the cues to choose a short or a long wait
    score = 1.6 * falling + 1.4 * complete
    wait = np.where(score >= 3.0, 200, np.where(score >= 1.4, 500, 900))
    respond = pause > wait
    print("cue-based wait (200/500/900 ms): mean wait at true ends %.0f ms, responds at true ends %.2f; interrupts %.3f of within-turn pauses"
          % (wait[is_end].mean(), np.mean(respond[is_end]), np.mean(respond[~is_end])))
turn_lab()
```

```python
def aec_lab():
    re_ = np.random.default_rng(1595); n = 32000; L = 128
    h = re_.normal(size=L) * np.exp(-np.arange(L) / 25); h /= np.linalg.norm(h)        # loudspeaker-to-microphone impulse response
    far = re_.normal(size=n)                                                            # what the assistant is saying
    echo = np.convolve(far, h)[:n]
    near = np.zeros(n); near[16000:20000] = 1.0 * re_.normal(size=4000)                # the user talks over it (double talk)
    mic = echo + near + 0.01 * re_.normal(size=n)
    for freeze in (False, True):
        w = np.zeros(L); err = np.zeros(n); mu = 0.5
        for i in range(L, n):
            xv = far[i - L + 1:i + 1][::-1]; e = mic[i] - w @ xv; err[i] = e
            talking = abs(near[i]) > 0 if freeze else False                            # an ideal double-talk detector
            if not talking: w += mu * e * xv / (xv @ xv + 1e-6)
        seg = lambda a, b: 10 * np.log10(np.mean(echo[a:b] ** 2) / np.mean((err[a:b] - near[a:b]) ** 2))
        print("NLMS, %-26s echo reduction (ERLE) 4000-8000: %.1f dB, during double talk: %.1f dB, after it: %.1f dB"
              % ("adapting always:" if not freeze else "frozen during double talk:", seg(4000, 8000), seg(16000, 20000), seg(20000, 24000)))
aec_lab()
```

## Efficient online systems

Serving speech generation at scale combines the techniques of Chapters 44, 86 and 89 with streaming constraints. Each user has a stateful stream (key–value caches for the language model, codec decoder state), so servers batch steps across streams at each frame tick, keep caches resident, and admit new streams only when per-frame deadlines can still be met. Small depth transformers and vocoders run in the same batch as the large model or on separate hardware. Quantisation and distillation of the large model, few-step distillation of flow-matching decoders, and caching of speaker prompts reduce cost. Latency is measured at the 99th percentile per frame, because a late frame is an audible glitch.

## Evaluation

Synthesis is evaluated on several axes. **Intelligibility** is the word error rate of a strong speech recogniser on the synthesised audio, computed by edit distance; in the laboratory, a hypothesis with two substituted words out of ten ("the" for "a", "for" for "four") gives a WER of 0.20 and a character error rate of 0.077. **Speaker similarity** is the cosine similarity between speaker-verification embeddings of the generated and reference audio. **Naturalness** is measured by mean opinion score (MOS) or comparative MOS from listeners, with enough raters and confidence intervals, and approximated during development by learned predictors such as UTMOS (Saeki et al., 2022), which must be validated against listening tests for the domain. **Prosody** and expressiveness are assessed by listeners and pitch statistics; **robustness** by stress tests (long texts, numbers, rare names, code-switching, unusual punctuation); and **latency and real-time factor** on target hardware. Automated metrics can disagree with listeners, especially for expressive speech, so major decisions use listening tests.

```python
def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return d[-1]
ref = "please book a table for four at seven thirty tonight".split()
hyp = "please book the table for for at seven thirty tonight".split()
print("WER %.3f (%d edits / %d words); CER %.3f"
      % (edit_distance(ref, hyp) / len(ref), edit_distance(ref, hyp), len(ref),
         edit_distance(" ".join(ref), " ".join(hyp)) / len(" ".join(ref))))
```

**The statistics of listening tests.** A mean opinion score is an average over raters and utterances, and both are random samples: raters differ in how harshly they score (a rater effect) and utterances differ in difficulty (an item effect). Treating every rating as independent ignores these correlated components and produces intervals that are far too narrow. In the laboratory, 20 raters each score 40 utterances, with rater and item effects of standard deviation 0.5 and 0.4 and rating noise 0.6: the naive interval, computed as if the 800 ratings were independent, covers the true mean only 30 percent of the time, while a two-way bootstrap that resamples raters and utterances covers it 95 percent of the time. The same structure makes **paired** designs powerful: when two systems are rated by the same raters on the same utterances, rater and item effects cancel in the difference, and a 0.10 difference in MOS has a standard error of 0.029, 3.4 standard errors. Comparative MOS (CMOS), in which listeners hear both systems side by side and rate their preference on a scale, exploits the same cancellation directly. Well-designed tests also randomise presentation order, include hidden references and anchors to detect inattentive raters, fix playback conditions, report the number of raters and items with intervals, and analyse with mixed-effects models that include rater and item random effects. **WER pitfalls** are the analogue for intelligibility: text normalisation of numbers, punctuation and casing changes WER by several points, the recogniser's own errors are counted against the synthesiser, and a recogniser with a strong language model hides mispronunciations it can guess, so WER must be computed with a fixed recogniser and normaliser and complemented by listening.

```python
def mos_lab():
    rm = np.random.default_rng(1597); n_r, n_i = 20, 40
    covered, covered_boot = 0, 0; reps = 200
    for _ in range(reps):
        rater = rm.normal(0, 0.5, n_r); item = rm.normal(0, 0.4, n_i)
        scores = 3.8 + rater[:, None] + item[None] + rm.normal(0, 0.6, (n_r, n_i))
        true = 3.8; m = scores.mean()
        se_naive = scores.std(ddof=1) / math.sqrt(scores.size)
        covered += abs(m - true) < 1.96 * se_naive
        boots = [scores[rm.integers(0, n_r, n_r)][:, rm.integers(0, n_i, n_i)].mean() for _ in range(300)]
        lo, hi = np.percentile(boots, [2.5, 97.5]); covered_boot += lo < true < hi
    print("95%% intervals for MOS with 20 raters x 40 utterances: naive per-rating interval covers the truth %.2f of the time, two-way bootstrap %.2f"
          % (covered / reps, covered_boot / reps))
    diffs = []
    for _ in range(2000):
        rater = rm.normal(0, 0.5, n_r); item = rm.normal(0, 0.4, n_i)
        sa = 3.8 + rater[:, None] + item[None] + rm.normal(0, 0.6, (n_r, n_i))
        sb = 3.9 + rater[:, None] + item[None] + rm.normal(0, 0.6, (n_r, n_i))
        diffs.append((sb - sa).mean())
    print("two systems 0.10 apart rated by the same raters on the same items: sd of the paired difference %.3f, so a 0.10 gap is %.1f standard errors"
          % (np.std(diffs), 0.10 / np.std(diffs)))
mos_lab()
```

## Safety and responsibility

Zero-shot voice cloning enables impersonation and fraud. Responsible systems require consent for cloned voices, restrict cloning of public figures, **watermark** generated audio (for example AudioSeal, San Roman et al., 2024, which embeds a localised, detectable signal robust to common edits), provide detectors for synthetic speech (evaluated in challenges such as ASVspoof), and log generation for abuse investigation. Training data must respect licences and the rights of speakers.

**How audio watermark detection works.** The simplest scheme, spread spectrum, adds a pseudo-random $\pm1$ sequence $k$ (the key) scaled by a small amplitude $a$ to the signal. The detector computes the normalised correlation $z=\langle x,k\rangle/(\sigma_x\sqrt n)$ over $n$ samples; without a watermark $z$ is approximately standard normal, and with one its mean is $a\sqrt n/\sigma_x$, so detection power grows with the square root of duration and with the watermark-to-signal ratio, and a threshold of $z>4$ gives a false-alarm rate of about $3\times10^{-5}$ per test. The laboratory embeds a watermark at amplitude 0.02 under speech of standard deviation 0.3 with added noise of 0.1: the mean $z$ is 5.6 after 0.5 s, 11.4 after 2 s and 17.8 after 5 s, matching the prediction (5.6, 11.3, 17.9), detection at $z>4$ succeeds 95 percent of the time at 0.5 s and always at 2 s, and unmarked audio never triggers it. Real watermarks must survive what this one does not: compression, resampling, speed and pitch changes, cropping and desynchronisation, and re-recording through a speaker and microphone. Learned watermarks such as AudioSeal train a generator that embeds an imperceptible signal and a detector that localises it sample by sample, jointly with an augmentation pipeline of such attacks; evaluate it on your expected recording and delivery conditions. A missing mark is inconclusive, since coverage is limited to the generators that emit that mark.

```python
def wm_lab():
    rw = np.random.default_rng(1598); fs_ = 16000; a = 0.02
    key = np.sign(rw.normal(size=fs_ * 10))                                               # pseudo-random +-1 sequence, the key
    for sec in (0.5, 2.0, 5.0):
        n = int(sec * fs_); zs_w, zs_0 = [], []
        for _ in range(100):
            speech = rw.normal(size=n) * 0.3
            for marked, store in ((True, zs_w), (False, zs_0)):
                x = speech + (a * key[:n] if marked else 0) + 0.1 * rw.normal(size=n)   # attack: added noise
                store.append(x @ key[:n] / (np.std(x) * math.sqrt(n)))                  # normalised correlation ~ N(0,1) without mark
        zs_w = np.array(zs_w)
        print("%.1f s: z-score with watermark mean %.1f (predicted %.1f), detected at z>4: %.2f; false alarms without: %.2f"
              % (sec, zs_w.mean(), a * math.sqrt(n) / math.sqrt(0.3 ** 2 + 0.1 ** 2 + a ** 2), np.mean(zs_w > 4), np.mean(np.array(zs_0) > 4)))
wm_lab()
```

## Worked design: a full-duplex voice assistant

**Goal.** A voice assistant on phones that responds within 300 ms of the user finishing, handles interruptions, and speaks naturally in five languages.

**Architecture.** Audio streams from the device over a low-latency connection with echo cancellation on the device; a streaming speech encoder and a speech–text language model that consumes the user's audio continuously and decides when to speak (a full-duplex design), or, as a lower-risk first version, a streaming recogniser with a learned turn-end predictor feeding a text model whose output is spoken by a streaming LM-plus-flow-matching synthesiser with 4-frame chunks. Barge-in stops playback immediately on detected user speech and passes the partial context to the model.

**Serving.** Per-frame batching across streams, cache residency, admission control by deadline, and regional deployment to cut network latency.

**Evaluation.** Turn-taking metrics (gap distribution, interruption and missed-turn rates), WER and speaker-similarity regressions, MOS studies per language, latency at the 99th percentile on real networks, and safety tests for prompt injection by voice and for cloning misuse.

## Interview questions with model answers

**"What is residual vector quantisation and why use it in codecs?"** Successive codebooks quantise the remaining error, so bitrate scales with the number of codebooks and the first codebooks carry the coarse structure; this enables variable bitrate and coarse-to-fine generation.

**"Semantic or acoustic tokens?"** Semantic tokens from self-supervised features capture content and long-range structure with little speaker or acoustic detail; acoustic codec tokens reconstruct the waveform. Hierarchical models use semantic tokens for structure and acoustic tokens for detail, or codecs that distil semantics into their first codebook.

**"How do you reduce sequential steps when generating multi-codebook tokens?"** Predict codebooks in parallel with a delay pattern, use a small depth transformer per frame, use non-autoregressive prediction for the finer codebooks, or lower the frame rate.

**"Autoregressive or flow-matching TTS?"** Autoregressive codec models stream naturally and clone voices from prompts but can skip or repeat words; flow-matching models are fast and robust but need durations and are harder to stream. Hybrids use a language model for content and prosody and flow matching for acoustics.

**"How do you evaluate a TTS model?"** WER from an ASR model for intelligibility, speaker-embedding similarity, MOS listening tests with confidence intervals (and predicted MOS during development), stress tests, and latency and real-time factor.

**"What makes full-duplex dialogue hard?"** Modelling two simultaneous streams, deciding when to speak and when to yield, backchannels and barge-in, echo of the system's own voice, latency budgets around 200 ms, and scarce natural conversational training data.

## Hard interview questions with worked answers

**Q1 (repetition). "Your codec language model TTS occasionally repeats or skips words on long sentences. Fix it."** Alignment drift in autoregressive generation. Options: add monotonic alignment constraints or text-position conditioning; train with more long utterances; use repetition-aware sampling; chunk long text at sentence boundaries; verify output with ASR and regenerate failing chunks; or move to a hybrid where a non-autoregressive model handles acoustics.

**Q2 (speaker leakage in VC). "Converted speech still sounds partly like the source speaker. Why?"** Content features retain speaker information (pitch, timbre in self-supervised layers), or the generator relies on them. Use layers with less speaker information, per-speaker normalisation or adversarial speaker removal, quantise content to semantic units, and condition the generator strongly on target speaker embeddings; measure speaker similarity to both source and target.

**Q3 (latency). "First-audio latency is 600 ms; the target is 250 ms. Where do you cut?"** Measure each component: text availability (stream from the language model and start speaking after the first phrase), synthesis chunk size (smaller chunks), model steps (depth transformer or distilled decoders), vocoder lookahead (causal vocoder), network (regional serving, smaller packets), and audio buffering on the device. Each must be measured on the real path.

**Q4 (evaluation conflict). "UTMOS improved but listeners prefer the old model. Explain."** The predictor was trained on different data and does not capture the dimension listeners care about (expressiveness, prosody for this domain); improvements may exploit its biases (for example over-smoothed, clean audio). Validate predictors against listening tests for the domain and use them only for screening.

**Q5 (data). "You need conversational speech with natural overlaps to train a full-duplex model, but most data are single-speaker. What do you do?"** Use multi-channel conversational datasets where available; create synthetic dialogues with TTS and realistic turn-taking statistics, including overlaps and backchannels; separate and diarise multi-speaker recordings into per-speaker streams; and fine-tune on a smaller set of real dialogues, evaluating turn-taking metrics against human conversations.

**Q6 (codec training). "Your new codec's reconstruction plateaus, and usage statistics show 30 percent of each codebook is never selected. What do you do?"** This is codebook collapse: unused codes get no updates. Initialise codebooks by k-means on encoder outputs, re-seed dead codes from current encoder outputs when their usage falls below a threshold (the laboratory raises the codes used from 147 to 212 of 256 and lowers error from 0.255 to 0.180), use EMA codebook updates, low-dimensional normalised code lookups, or switch to FSQ, which has no codebook to collapse; monitor usage perplexity per RVQ stage, and check that quantiser dropout is not starving the later stages.

**Q7 (alignment). "Explain how VITS learns which frames belong to which phoneme without an aligner, and what can go wrong."** Monotonic alignment search finds, by dynamic programming, the monotonic alignment of frames to phonemes that maximises the likelihood under the current model; training alternates between that hard alignment and maximising likelihood given it, and the durations train a duration predictor. Early in training the likelihoods are uninformative, so alignments can lock into poor solutions (a phoneme absorbing too many frames); remedies include warm-up, priors on duration, and noise added to the likelihood matrix. At inference the duration predictor's errors become timing errors.

**Q8 (looping). "Your codec-LM TTS sometimes produces a long hum or silence that never ends. Fix it without hurting quality."** The decoder has entered a self-reinforcing state, and nucleus sampling makes the repetition deterministic once its probability exceeds the nucleus mass (33 percent of generations in the laboratory). Use repetition-aware sampling (fall back to the full distribution when a token repeats too often in a window), cap durations relative to the text length, add stop criteria, condition on alignment or duration, and verify each sentence with ASR, regenerating failures; measure the rate of such failures on long and unusual inputs, where they concentrate.

**Q9 (pitch). "Your expressive TTS conditioned on extracted pitch sometimes jumps an octave on low male voices. Where does that come from?"** From the pitch extractor's octave errors in the training targets: autocorrelation-based trackers choose a period that is half or twice the true one when a harmonic dominates or when normalisation equalises the peaks (the laboratory shows 9 percent octave-up and up to 33 percent octave-down errors). Use a robust tracker with candidate tracking and temporal smoothing, filter or correct outliers in the training targets, model pitch in log scale with voiced/unvoiced flags, and evaluate pitch accuracy on low and creaky voices specifically.

**Q10 (echo). "Your full-duplex assistant sometimes answers itself on speakerphone. Diagnose."** Its own voice returns through the microphone with insufficient echo cancellation. Check the echo canceller's echo reduction during and after double talk (adapting during double talk can collapse it from about 39 to 5 dB, as the laboratory shows), the alignment of the reference signal with the microphone (clock drift between playback and capture), the room-response length relative to the filter, and nonlinear distortion from small loudspeakers that linear filters cannot cancel. Then make the model robust: provide the playback stream as an input, train with simulated echo, and add residual echo suppression.

**Q11 (MOS). "Your new TTS has MOS 4.21 against 4.15, with 95 percent intervals of plus or minus 0.03 from 800 ratings. Is it better?"** Probably not established. Intervals computed as if the 800 ratings were independent ignore rater and utterance effects and can be several times too narrow (the laboratory's naive intervals cover the truth 30 percent of the time). Recompute with a two-way bootstrap or a mixed-effects model, use a paired design (same raters and utterances for both systems) or CMOS, and report the number of raters and utterances; a 0.06 difference may or may not survive.

**Q12 (watermarking). "Product wants every generated voice watermarked and detectable from 1-second clips after phone-call compression. What do you tell them?"** Detection power grows with the square root of duration and with the watermark-to-signal ratio, so 1-second clips leave little margin for an imperceptible mark (the laboratory's simple mark gives $z\approx8$ at 1 s before any attack); narrowband codecs, resampling and re-recording reduce it further. Use a learned watermark trained against these attacks, measure detection and false-alarm rates on 1-second clips after the actual telephony chain, set thresholds for a stated false-alarm rate, and combine it with synthetic-speech detection and provenance metadata, since watermarks can be removed by regeneration and only cover cooperating providers.

## Exercises

**Exercise 159.1.** A codec runs at 50 Hz with RVQ codebooks of 1,024 entries. How many codebooks fit in a 3 kbps budget?

*Solution.* Each codebook costs $50\cdot10=500$ bits per second, so six codebooks give 3 kbps.

**Exercise 159.2.** With the delay pattern, how many sequential steps are needed for $T$ frames and $K$ codebooks, and why can codebook $k$ still condition on coarser codes of the same frame?

*Solution.* $T+K-1$ steps. Codebook $k$ of frame $t$ is predicted at step $t+k$, after codebooks $0,\dots,k-1$ of frame $t$ were predicted at earlier steps, so they are in the context.

**Exercise 159.3.** Show that the expected first-audio latency of a chunked synthesiser grows linearly with chunk size and give the slope in the laboratory's setting.

*Solution.* First audio requires generating a full chunk of $c$ frames at $s$ ms per frame: latency $=$ text wait $+cs+$ decoder time, slope $s=12$ ms per frame.

**Exercise 159.4.** Design an evaluation of zero-shot voice cloning that guards against overestimating quality.

*Solution.* Use held-out speakers not in training; references of fixed length and recording conditions; target texts unrelated to the reference; measure speaker similarity of generated audio to a different utterance of the target than the reference (so copying acoustics of the prompt is not rewarded); WER for content; MOS and similarity listening tests with confidence intervals; and report by gender, age, accent and recording quality.

**Exercise 159.5.** Why must a full-duplex model see its own speech stream as input?

*Solution.* To know what it has said (and when) so it can continue coherently and handle interruptions, and to distinguish its own echoed voice from the user's; without it, overlap and barge-in cannot be modelled.

**Exercise 159.6.** A codec encoder has strides 2, 4, 5 and 8 at 24 kHz. What is its frame rate, and how many RVQ codebooks of 1,024 entries give 6 kbps?

*Solution.* The total stride is 320, so $24{,}000/320=75$ frames per second. Each codebook costs $75\times10=750$ bits per second, so eight codebooks give 6 kbps.

**Exercise 159.7.** Write the monotonic alignment search recursion and its complexity, and explain why the alignment must be surjective.

*Solution.* $Q_{i,j}=\max(Q_{i,j-1},Q_{i-1,j-1})+\ell_{ij}$ with $Q_{1,1}=\ell_{11}$, solved over $i\le U$, $j\le T$ in $O(UT)$ time and backtracked from $Q_{U,T}$. Surjectivity (every token gets at least one frame) prevents the model from skipping text, which would make the synthesised speech omit words; monotonicity enforces reading order.

**Exercise 159.8.** For a spread-spectrum watermark with amplitude $a$ in a signal of standard deviation $\sigma$, how many samples are needed for a mean detection score of $z=6$? Evaluate for $a=0.02$, $\sigma=0.32$ at 16 kHz.

*Solution.* $z\approx a\sqrt n/\sigma$, so $n=(z\sigma/a)^2=(6\times0.32/0.02)^2=9{,}216$ samples, 0.58 s at 16 kHz.

**Exercise 159.9.** Why does a biased autocorrelation estimate favour short lags, and how does that produce octave-up pitch errors?

*Solution.* The biased estimate sums over the $n-\tau$ overlapping samples and divides by $n$, so its value at lag $\tau$ is scaled by $(1-\tau/n)$ for a stationary signal. When the second harmonic dominates, the autocorrelation at half the period is nearly as large as at the full period; the extra factor favouring the shorter lag can make it the maximum, giving twice the true F0.

**Exercise 159.10.** Show that in a paired listening test with additive rater and item effects, these effects cancel in the per-rating difference between systems.

*Solution.* If system $s$ receives $\mu_s+r_i+u_j+\epsilon_{sij}$ from rater $i$ on utterance $j$, the paired difference is $\mu_B-\mu_A+\epsilon_{Bij}-\epsilon_{Aij}$: $r_i$ and $u_j$ cancel, leaving only rating noise, whose average over $n$ pairs has standard error $\sqrt2\sigma_\epsilon/\sqrt n$, 0.030 for $\sigma_\epsilon=0.6$ and $n=800$.

**Exercise 159.11.** Derive the NLMS update as a normalised gradient step and explain what goes wrong during double talk.

*Solution.* For error $e=d-w^\top x$, the gradient of $\frac12e^2$ with respect to $w$ is $-ex$; normalising the step by $\lVert x\rVert^2$ gives $w\leftarrow w+\mu ex/\lVert x\rVert^2$, which makes convergence independent of the input level. During double talk $d$ contains the user's speech, which is uncorrelated with $x$ but large, so $e$ is dominated by it and the updates push $w$ in random directions away from the room response.

## Fundamentals and follow-up

### Codec rates and streaming delays

**Fundamentals.** A speech codec produces 50 frames per second with one eight-bit code per frame. What is its raw code rate?

**Follow-up.** Four eight-bit codebooks are emitted at each of those 50 frames per second. Find rate and distinguish it from algorithmic delay.

### Worked solutions

**Fundamentals.** It produces $50\cdot8=400$ bits per second before headers, error protection or additional streams.

**Follow-up.** The frame carries 32 bits, giving $50\cdot32=1600$ bits per second. Algorithmic delay is how much signal context must arrive before encoding, generation or decoding can emit usable output. The same code rate can be implemented with different lookahead, and buffering adds to the observed latency.

## Further reading

Neil Zeghidour et al., "SoundStream" (IEEE/ACM TASLP 2021); Alexandre Défossez et al., "High fidelity neural audio compression" (EnCodec, TMLR 2023); Rithesh Kumar et al., "High-fidelity audio compression with improved RVQGAN" (DAC, NeurIPS 2023); Wei-Ning Hsu et al., "HuBERT" (IEEE/ACM TASLP 2021); Xin Zhang et al., "SpeechTokenizer" (ICLR 2024); Zalán Borsos et al., "AudioLM" (IEEE/ACM TASLP 2023); Chengyi Wang et al., "Neural codec language models are zero-shot text to speech synthesizers" (VALL-E, 2023); Jade Copet et al., "Simple and controllable music generation" (MusicGen, NeurIPS 2023); Alexandre Défossez et al., "Moshi: a speech-text foundation model for real-time dialogue" (2024); Matthew Le et al., "Voicebox" (NeurIPS 2023); Yushen Chen et al., "F5-TTS" (2024); Zeqian Ju et al., "NaturalSpeech 3" (ICML 2024); Zhihao Du et al., "CosyVoice" (2024); Jungil Kong et al., "HiFi-GAN" (NeurIPS 2020); Hubert Siuzdak, "Vocos" (ICLR 2024); Jaehyeon Kim et al., "Glow-TTS" (NeurIPS 2020) and "VITS" (ICML 2021); Alec Radford et al., "Robust speech recognition via large-scale weak supervision" (Whisper, ICML 2023); Changli Tang et al., "SALMONN" (ICLR 2024); Yunfei Chu et al., "Qwen-Audio" (2023); Dong Zhang et al., "SpeechGPT" (Findings of EMNLP 2023); Tu Anh Nguyen et al., "SpiRit-LM" (TACL 2025); Jin Xu et al., "Qwen2.5-Omni technical report" (2025); Matthew Baas et al., "Voice conversion with just nearest neighbors" (Interspeech 2023); Tanya Stivers et al., "Universals and cultural variation in turn-taking in conversation" (PNAS 2009); Takaaki Saeki et al., "UTMOS" (Interspeech 2022); Robin San Roman et al., "Proactive detection of voice cloning with localized watermarking" (AudioSeal, ICML 2024). On codecs and quantisation: Fabian Mentzer et al., "Finite scalar quantization: VQ-VAE made simple" (ICLR 2024); Jungil Kong et al. (HiFi-GAN, above) for the multi-period discriminator and loss weights; Sang-gil Lee et al., "BigVGAN" (ICLR 2023). On synthesis: Jonathan Shen et al., "Natural TTS synthesis by conditioning WaveNet on mel spectrogram predictions" (Tacotron 2, ICASSP 2018); Yi Ren et al., "FastSpeech 2" (ICLR 2021); Sanyuan Chen et al., "VALL-E 2" (2024), for repetition-aware sampling and grouped code modelling; Sefik Emre Eskimez et al., "E2 TTS" (2024). On prosody: Alain de Cheveigné and Hideki Kawahara, "YIN, a fundamental frequency estimator for speech and music" (JASA 2002). On dialogue: Erik Ekstedt and Gabriel Skantze, "Voice activity projection" (Interspeech 2022); Simon Haykin, *Adaptive Filter Theory* (5th edition, 2014), for NLMS and echo cancellation. On listening tests: ITU-T Recommendation P.800 (MOS methodology) and P.808 (crowdsourced listening tests). Chapters 22–24, 33, 52, 86, 153 and 158 develop related topics.
