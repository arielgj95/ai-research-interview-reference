# Speech and audio

A recording contains thousands of samples for each spoken word. To transcribe it, a model has to turn those samples into a much shorter sequence without being told exactly when each character was spoken. We will first explain what information sampling preserves, then work through a recognition loss that considers all valid ways to align a transcript with the recording.

## Signal processing foundations

### Sampling and aliasing

Let $x(t)$ be the signal value at time $t$ seconds. At sampling rate $f_s$ samples per second, we record $x[n]=x(n/f_s)$ at integer indices $n$. Frequencies that are distinguishable in continuous time can give the same discrete sequence. For example, take a cosine of frequency $f$ hertz. At the $n$-th sample its value is $\cos(2\pi f n/f_s)$. If we instead use frequency $f+k f_s$ for any integer $k$, the argument changes by $2\pi k n$, an integer number of turns. The samples are identical. For a cosine, changing $f$ to $-f$ also gives the same values. This accounts for both the repetition and the folding of real sinusoid frequencies after sampling.

**Worked example.** Sample a 5 kHz cosine at 8 kHz. Subtract the sampling rate to get $-3$ kHz. Cosine is even, so the resulting samples also match a 3 kHz cosine. A later algorithm that sees only those samples cannot determine which of the two continuous signals was present. A low-pass filter applied before sampling can attenuate the 5 kHz tone before it folds into the signal range. The same issue arises when downsampling a digital recording. Apply an appropriate low-pass filter before taking every second or fourth sample.

The Nyquist–Shannon sampling theorem gives the complementary result in its ideal setting. If a signal is band-limited strictly below $f_s/2$, its spectral copies do not overlap and it can be reconstructed by ideal low-pass interpolation from the samples. The value $f_s/2$ is the Nyquist frequency. Practical filters have a transition band and finite stopband attenuation, so leave a margin where accurate reconstruction matters.

### The short-time Fourier transform

Speech is non-stationary over seconds but approximately stationary over 20 to 30 ms. The STFT multiplies the signal by a window $w$ of length $N$ (for example a Hann window of 25 ms, 400 samples at 16 kHz) shifted by a hop $H$ (10 ms, 160 samples) and takes the discrete Fourier transform of each frame:

```math
X[m,k]=\sum_{n=0}^{N-1}x[n+mH]\thinspace w[n]\thinspace e^{-2\pi ikn/N_{\text{FFT}}}.
```

Here $m$ indexes frames, $k$ indexes frequency bins, and $N_{\mathrm{FFT}}\ge N$ is the transform length. One frame contains $N$ measured samples. If the transform is longer, the remaining entries are zeros. The frequency grid is spaced by $f_s/N_{\mathrm{FFT}}$. The window's duration and shape determine how nearby tones blur together. At 16 kHz, a 400-sample window spans 25 ms and gives a characteristic frequency scale of $1/0.025=40$ Hz. A 512-point transform samples that same windowed spectrum every $16000/512=31.25$ Hz. Padding to 1024 points samples it every 15.625 Hz without collecting any more audio.

The hop sets the time between frames. With 160 samples per hop at 16 kHz, starts are 10 ms apart. For a finite clip, count the starts whose required samples fit inside it. If you extract 400 samples and then pad each frame to 512 for the FFT, a one-second clip with no boundary padding yields $1+\lfloor(16000-400)/160\rfloor=98$ frames. With `torch.stft` and `center=False`, the frame extraction length is `n_fft`, and a shorter window is padded within that frame. The same inputs yield $1+\lfloor(16000-512)/160\rfloor=97$ frames. With `center=True` and this even transform length, padding 256 samples on each side gives $1+\lfloor16000/160\rfloor=101$. State the framing convention when converting model steps to timestamps. [PyTorch STFT documentation](https://docs.pytorch.org/docs/stable/generated/torch.stft.html).

A spectrogram can refer to the magnitude $|X[m,k]|$ or to power $|X[m,k]|^2$. Multiplying by the window spreads a tone across frequency bins. A tapered window reduces leakage far from the tone, while making the main lobe wider. The complex transform retains phase. Magnitude features alone leave phase ambiguous. To reconstruct a waveform, a synthesis method must supply phase information or directly predict waveform samples.

### Count frames before interpreting latency

For a 10-second clip at 16 kHz, there are 160,000 samples numbered 0 through 159,999. A 400-sample frame starting at index $160m$ ends at $160m+399$. The requirement $160m+399\le159999$ gives $m\le997.5$. The legal indices are 0 through 997, so there are 998 frames. A continuous stream still starts one frame every 10 ms after the first. If you extract left-aligned frames, the first needs 25 ms of samples. A frame time stamped at its center needs roughly half a window of future audio relative to that timestamp. Encoder lookahead, inference time and the policy that decides when the speaker has finished all affect time to the final transcript. Measure first partial text and final text separately. An early endpoint can lower latency while cutting off the last word.

### Mel features

The mel scale is a convention that devotes more of the frequency axis to low frequencies, where changes in pitch are easier to distinguish. One common version maps frequency $f$ in hertz to $m=2595\log_{10}(1+f/700)$. To make $M$ triangular filters, place $M+2$ points evenly on the mel axis between the chosen frequency limits. Convert the points back to hertz with $f=700(10^{m/2595}-1)$. Each triple of consecutive points sets the left edge, peak and right edge of one filter. Evaluate the triangles at the actual FFT frequencies. Let $F_{mk}$ be the weight that filter $m$ gives to bin $k$, and let $X_{kt}$ be the complex STFT at bin $k$ and frame $t$. A log-mel feature is

```math
L_{mt}=\log\!\left(\epsilon+\sum_kF_{mk}|X_{kt}|^2\right).
```

Use a positive floor or offset so a silent frame has finite features. For example, take one triangle with weights $(0,1/2,1,1/2,0)$ and bin powers $(0,4,9,16,0)$. Its power is $0+2+9+8+0=19$. Taking $\log(19+\epsilon)$ gives the band feature. Taking logs of individual bins before the sum yields a different feature. Keep the sample rate, framing and padding, power convention, triangle normalization, floor and log base the same in training and serving. If the hop is 160 samples at 16 kHz, consecutive frame starts are one centisecond apart, giving 100 hops per second. Center padding and the length of the clip determine the exact number of returned frames. MFCCs then apply a discrete cosine transform across mel bands. Keeping its low-order coefficients summarizes broad spectral shape. A model trained directly on log-mel features can choose how to mix the bands.

## Speech recognition as sequence transduction

Automatic speech recognition maps $T$ acoustic frames (after a convolutional subsampling by 4 or 8, perhaps 25 frames per second) to $U$ output tokens (characters, subwords, or phonemes), with $U\ll T$ and an alignment that is unknown and monotonic. Three model families handle this.

### Connectionist temporal classification

CTC (Graves et al., 2006) has the encoder output, at each frame $t$, a distribution $y_t(k)$ over the vocabulary augmented with a **blank** symbol $\varnothing$. An **alignment** $\pi\in(\mathcal{V}\cup\lbrace \varnothing\rbrace )^T$ assigns one symbol per frame. The collapse map $\mathcal{B}$ first merges consecutive repeated symbols and then removes blanks, so that $\mathcal{B}(\texttt{aa}\varnothing\texttt{ab}\varnothing)=\texttt{aab}$ and $\mathcal{B}(\texttt{aaab})=\texttt{ab}$. A blank between two identical characters is needed to output a doubled letter. CTC assumes the frame outputs are conditionally independent given the input, so

```math
p(y\mid x)=\sum_{\pi\in\mathcal{B}^{-1}(y)}\prod_{t=1}^Ty_t(\pi_t).
```

**The forward recursion.** Insert a blank before, between, and after the $U$ target tokens. Call the resulting sequence $z$, with positions $s=0,\ldots,2U$. For example, target “aa” gives $(\mathrm{blank},a,\mathrm{blank},a,\mathrm{blank})$. The two copies of $a$ are distinct states even though they emit the same symbol.

Let $\alpha_t(s)$ be the sum of probabilities of partial alignments at state $s$ after consuming $t$ frames. Before consuming any frames, set $\alpha_0(0)=1$ and all other entries to zero. At frame $t\ge1$, a path can stay in state $s$ or advance one state from $s-1$. It can also arrive from $s-2$ when the destination is a nonblank label that differs from the earlier label there. In that case the two labels differ, so no blank frame is needed between them. A repeated label needs a blank to prevent the collapse rule from merging the two. Add the probabilities of the valid predecessor paths and multiply by the probability of emitting $z_s$ at frame $t$:

```math
\alpha_t(s)=y_t(z_s)\left[
\alpha_{t-1}(s)+\alpha_{t-1}(s-1)
+\mathbf1\!\left[s\ge2,\ z_s\ne\mathrm{blank},\ z_s\ne z_{s-2}\right]\alpha_{t-1}(s-2)
\right].
```

Out-of-range predecessors contribute zero. Test the skip condition only when $s\ge2$. Every complete path ends on the last label or the trailing blank, so sum $\alpha_T(2U-1)$ and $\alpha_T(2U)$ for a nonempty target. For $U=0$, only the blank state exists and the likelihood is the product of the blank probabilities. The calculation uses $O(T(U+1))$ operations, and only the previous row of the dynamic program is needed to evaluate the likelihood. Long sequences call for log probabilities and log-sum-exp to avoid underflow.

**Quick exercise.** The target is “aa” and there are exactly three frames. The probability of $a$ at frames one and three is 0.6 and 0.8, and the probability of a blank at frame two is 0.5. What is the transcript probability?

**Solution.** The only path is $a,\mathrm{blank},a$. The other three-frame paths cannot emit two copies of $a$ with a blank between them. Its probability is $0.6\cdot0.5\cdot0.8=0.24$. With only two frames the transcript probability would be zero.

**Properties and decoding.** CTC requires $T\ge U+(\text{number of repeated adjacent labels})$. Its conditional independence means it does not model the output language internally, so it benefits greatly from an external language model. Its posteriors are peaky: most frames are blank, with sharp spikes at token positions. **Greedy decoding** takes the most probable symbol per frame and collapses the result. **Prefix beam search** keeps the most probable output prefixes, merging the probabilities of different alignments that collapse to the same prefix, and adds a weighted language-model score and a length bonus (shallow fusion). WFST-based decoders compose CTC with lexicons and n-gram models.

### The RNN transducer

The RNN-T (Graves, 2012) removes CTC's independence assumption. An encoder produces $h_t$ for each frame. A prediction network, an autoregressive model over previously emitted labels, produces $g_u$ after $u$ labels. A joint network computes a distribution over $`\mathcal{V}\cup\lbrace \varnothing\rbrace`$ for every pair: $`p(k\mid t,u)=\mathrm{softmax}\big(J(h_t,g_u)\big)_k`$. An alignment starts at $(1,0)$ and must consume all $T$ input frames and emit all $U$ target labels. The last active encoder frame is $T$ and the accepting state is $(T+1,U)$. Emitting a blank at $(t,u)$ moves to $(t+1,u)$, consuming a frame. Emitting the label $y_{u+1}$ moves to $(t,u+1)$, without consuming a frame, so several labels can be emitted per frame. The forward variable

```math
\alpha(t,u)=\alpha(t-1,u)\thinspace p(\varnothing\mid t-1,u)+\alpha(t,u-1)\thinspace p(y_u\mid t,u-1)
```

sums the ways to reach active state $(t,u)$. Set $\alpha(1,0)=1$. Omit the term from $(t-1,u)$ when $t=1$ and the term from $(t,u-1)$ when $u=0$. Reaching the final active state still leaves frame $T$ to consume. A last blank accepts with probability $p(y\mid x)=\alpha(T,U)p(\varnothing\mid T,U)$. [Graves, Sequence Transduction with Recurrent Neural Networks](https://arxiv.org/abs/1211.3711). Because the prediction network conditions on previous labels, the transducer contains an internal language model. Because the encoder can be causal or limited-lookahead, it supports **streaming**: it emits text as audio arrives, which is why transducers dominate on-device and real-time recognition. The joint network's output tensor of shape $B\times T\times(U+1)\times(|\mathcal V|+1)$ is large, counting the blank separately. Function merging, pruned RNN-T (computing the full joint only in a band around a cheap alignment), and fused loss kernels manage the memory. Token-and-duration transducers and stateless prediction networks are recent simplifications.

### Attention encoder–decoders

An attention-based encoder–decoder ("Listen, Attend and Spell") encodes the audio and decodes tokens autoregressively with cross-attention, exactly like machine translation (Chapter 16). It makes no monotonicity or independence assumptions, which gives it high accuracy on full utterances. However, it is not naturally streaming, and it can fail on long or noisy inputs by repeating, skipping, or hallucinating text, because nothing forces a monotonic alignment. Hybrid CTC/attention training adds a CTC loss on the encoder to regularize alignment and to rescore during decoding. **Whisper** (Radford et al., 2023) is a Transformer encoder–decoder trained on 680,000 hours of weakly supervised multilingual audio–transcript pairs from the web, with task tokens for transcription, translation, language identification, and timestamps. Its strength is robustness across domains without fine-tuning. Its weaknesses include hallucinated text in silence or noise and 30-second windows that need chunking for long audio. **Conformer** encoders, which interleave self-attention with convolution modules, combine global context with local pattern modelling and are the standard acoustic encoder for CTC, transducer, and attention models.

## Self-supervised speech representations

Labelled speech is expensive, but unlabelled audio is abundant. **wav2vec 2.0** (Baevski et al., 2020) encodes raw waveforms with a convolutional feature encoder, masks spans of the latent frames, and trains a Transformer to identify the true quantized latent for each masked frame among distractors with a contrastive loss. A product quantizer with Gumbel-softmax produces the discrete targets, and a diversity penalty encourages use of the codebook. **HuBERT** instead clusters features offline (MFCCs at first, then its own representations) and predicts the cluster identities of masked frames with cross-entropy, a BERT-like masked prediction. Fine-tuning these models with CTC on as little as 10 minutes to 1 hour of labelled speech gives usable recognizers, and 10 hours gives strong ones. The representations also support speaker identification, emotion recognition, and spoken language understanding (the SUPERB benchmark). Their discrete units serve as tokens for spoken language models.

## Speech synthesis and audio generation

Text-to-speech converts text to normalized words (expanding numbers, abbreviations, and dates), then to phonemes (with a grapheme-to-phoneme model), then to acoustic features, then to waveforms. **Acoustic models** such as Tacotron 2 (attention-based autoregressive mel generation) and FastSpeech (non-autoregressive, with explicit durations from an aligner, reducing some alignment errors) predict mel spectrograms with prosody controlled by pitch, energy, and duration predictors. **Vocoders** convert mel spectrograms to waveforms. WaveNet used autoregressive dilated causal convolutions, which were slow. GAN vocoders such as HiFi-GAN use multi-period and multi-scale discriminators and run faster than real time, and diffusion vocoders are also used. End-to-end models (VITS) combine the stages. **Neural audio codecs** (SoundStream, EnCodec) compress audio into discrete tokens with residual vector quantization: each quantizer stage encodes the residual of the previous one, giving a coarse-to-fine token stack per frame. **Codec language models** (VALL-E and AudioLM) then generate audio as token sequences with Transformers, enabling zero-shot voice cloning from a few seconds of a speaker prompt. That raises consent, impersonation, and fraud concerns, which motivate watermarking and synthetic-speech detection. Flow-matching and diffusion models (Voicebox, and Chapter 24) generate speech non-autoregressively with in-context infilling. Speech-to-speech dialogue models operate on audio tokens directly.

## Audio classification and evaluation

**Audio event classification** treats log-mel spectrograms as images and applies CNNs or spectrogram Transformers (AST), pretrained on AudioSet (about 2 million 10-second clips with 527 weakly labelled classes), with clip-level labels pooled from frame-level predictions (attention or max pooling over time). Speaker verification embeds utterances (x-vectors and ECAPA-TDNN) with margin-based classification losses and scores trials by cosine similarity, evaluated by equal error rate. Keyword spotting uses small streaming models on device.

**Word error rate** is the minimum edit distance between hypothesis and reference word sequences, normalized by the reference length:

```math
\mathrm{WER}=\frac{S+D+I}{N},
```

with substitutions $S$, deletions $D$, and insertions $I$, computed by dynamic programming (Levenshtein distance; Chapter 119). It can exceed 100% because of insertions. WER depends on text normalization (case, punctuation, numbers, and spelling variants), so comparisons require identical normalizers. Whisper's normalizer is a common choice. Character error rate is used for languages without word segmentation. WER should be reported with confidence intervals by bootstrapping over utterances or speakers, because errors are correlated within speakers (Chapter 4), and broken down by accent, noise condition, and domain, where averages hide large disparities. Synthesis is evaluated by mean opinion scores from listeners (with confidence intervals and anchors), by WER of a recognizer on the synthesized speech for intelligibility, and by speaker-similarity embeddings.

## Derive CTC's alignment sum and its decoding limitations

The primary derivation is [Graves et al., Connectionist Temporal Classification](https://www.cs.toronto.edu/~graves/icml_2006.pdf) (ICML 2006). The calculations below reconstruct its alignment model and show its decoding implications.

### The collapse map is order-sensitive

CTC defines a distribution over frame-level paths containing labels and a blank. To obtain a transcript, first merge consecutive repeated labels in the path, then remove blanks. The path $a,a,\mathrm{blank}$ maps to $a$, while $a,\mathrm{blank},a$ maps to $aa$. Removing blanks before merging would incorrectly erase that distinction. A target of length $U$ requires at least $U$ frames plus one extra frame for every adjacent repeated target label. Thus an $aa$ target needs at least three frames even though it contains two output symbols.

Given encoder outputs, the CTC path probability factorizes over frames. This is conditional independence of alignment labels under the model, not independence of the raw acoustic frames or of the final transcript symbols. The transcript probability sums over all paths that collapse to it. Its training loss is negative log of that sum; maximizing only one alignment gives a different objective.

### Dynamic programming over an expanded target

Insert blanks before, between, and after the target labels, forming the expanded target

```math
z=(\mathrm{blank},y_1,\mathrm{blank},\dots,y_U,\mathrm{blank}).
```

Let $\alpha_t(s)$ be the probability of partial paths that end at expanded state $s$ after frame $t$. Each path may stay at $s$, advance from $s-1$, or skip from $s-2$ when the destination is nonblank and differs from $z_{s-2}$:

```math
\alpha_t(s)=p_t(z_s)\left[
\alpha_{t-1}(s)+\alpha_{t-1}(s-1)
+\mathbb{1}[z_s\ne\mathrm{blank},\ z_s\ne z_{s-2}]\alpha_{t-1}(s-2)
\right].
```

Out-of-range terms are zero. Start before the first frame with probability one in the leading blank state. For a nonempty target, sum the last label and final blank states after the last frame. An empty target accepts only a path consisting of blanks. The skip condition enforces the blank separation needed for repeated labels. Complexity is $O(T(U+1))$ and memory can be $O(U+1)$ for the likelihood alone; training may store additional states or recompute them. In practical long sequences, use log probabilities and log-sum-exp. Impossible alignments have zero likelihood; masking their infinite losses without measuring their frequency can hide a stride or labeling bug.

Forward and backward recurrences produce posterior occupancies of each expanded state. Summing occupancies for the same output symbol gives the soft frame target in the logit gradient: predicted frame probability minus posterior symbol occupancy. Each symbol can receive credit at more than one frame, according to its occupancy across compatible alignments.

### Greedy path decoding need not give the most likely transcript

At each of two frames, let blank, $a$, and $b$ have probabilities $0.4,0.35,0.25$. Greedy path decoding chooses two blanks and returns the empty transcript with probability $0.16$. But transcript $a$ has probability

```math
P(a,a)+P(a,\mathrm{blank})+P(\mathrm{blank},a)
=0.35^2+2(0.35)(0.4)=0.4025.
```

It is more likely after summing alignments. Greedy decoding maximizes a path and then collapses; transcript decoding maximizes a sum over paths. Prefix beam search must retain separate blank-ending and nonblank-ending probabilities so that repeated-symbol extensions are counted correctly. An external language model can improve transcript selection, but its weight and insertion terms change the decision objective and need validation. A strong language model can also hallucinate plausible text over weak or absent acoustic evidence.

### Streaming latency and evaluation units

End-to-end latency includes acoustic windowing, encoder right context, chunk buffering, decoding, and the policy for committing partial output. A causal encoder does not guarantee instant stable transcripts if the decoder waits for future evidence. More right context may improve WER while delaying commits. Evaluate first-token delay, finalization delay, and revisions as well as real-time factor; processing audio faster than its duration does not by itself establish low interactive latency.

For WER, aggregate edit counts and reference-word counts according to the stated protocol. One edit on a two-word clip and nine edits on a 98-word clip give corpus WER $`(1+9)/(2+98)=10\%`$. Averaging the two per-clip rates gives about 29.6\%. For an empty reference, count insertions in the corpus numerator if that matches the scoring protocol. A stand-alone rate with zero reference words is undefined. Averaging per-utterance WER gives each utterance equal weight and differs from corpus WER, which weights by reference length. Split speakers and recording sessions according to the desired generalization setting, and report slices for noise, accent, language, and utterance length. A short-utterance improvement can coexist with worse corpus WER on long recordings.

### Laboratory: enumerate the alignment distribution

```python
def speech_depth_checks():
    import itertools
    import numpy as np
    import torch
    blank = 0
    def collapse(path):
        merged = [symbol for i, symbol in enumerate(path)
                  if i == 0 or symbol != path[i-1]]
        return tuple(symbol for symbol in merged if symbol != blank)
    def brute(probs, target):
        return sum(np.prod([probs[t, s] for t, s in enumerate(path)])
                   for path in itertools.product(range(3), repeat=len(probs))
                   if collapse(path) == target)
    def forward(probs, target):
        if len(probs) == 0:
            return float(not target)
        states = [blank]
        for label in target:
            states.extend([label, blank])
        alpha = np.zeros(len(states))
        alpha[0] = probs[0, blank]
        if target:
            alpha[1] = probs[0, target[0]]
        for frame in probs[1:]:
            new = np.zeros_like(alpha)
            for s, label in enumerate(states):
                total = alpha[s]
                if s > 0:
                    total += alpha[s-1]
                if s > 1 and label != blank and label != states[s-2]:
                    total += alpha[s-2]
                new[s] = frame[label]*total
            alpha = new
        return alpha[-1]+(alpha[-2] if len(alpha) > 1 else 0)
    probs = np.tile([0.4, 0.35, 0.25], (3, 1))
    for target in ((), (1,), (1, 1), (1, 2)):
        assert np.isclose(brute(probs, target), forward(probs, target))
    assert collapse((1, 0, 1)) == (1, 1)
    assert collapse((1, 1, 0)) == (1,)
    assert np.isclose(brute(probs[:2], (1,)), 0.4025)
    assert np.isclose(brute(probs[:2], ()), 0.16)
    assert brute(probs[:2], (1, 1)) == 0
    assert forward(probs[:0], ()) == 1
    assert forward(probs[:0], (1,)) == 0

    # Compare the soft alignment target against autograd through the CTC loss.
    logits = torch.tensor(np.log(probs[:2]), dtype=torch.float64, requires_grad=True)
    loss = torch.nn.functional.ctc_loss(
        logits.log_softmax(-1)[:, None, :],
        torch.tensor([1]), (2,), (1,), reduction="sum",
    )
    posterior = logits.new_tensor([8/23, 15/23, 0.])
    expected = logits.new_tensor(probs[0]) - posterior
    torch.testing.assert_close(loss, -logits.new_tensor(0.4025).log())
    torch.testing.assert_close(torch.autograd.grad(loss, logits)[0], expected.expand_as(logits))

    # Check the FFT-frame convention separately from explicit sample framing.
    waveform = torch.zeros(16_000, dtype=torch.float64)
    window = torch.hann_window(400, dtype=waveform.dtype)
    assert waveform.unfold(0, 400, 160).shape[0] == 98
    for centered, count in [(False, 97), (True, 101)]:
        spectrum = torch.stft(waveform, 512, hop_length=160, win_length=400,
                              window=window, center=centered, return_complex=True)
        assert spectrum.shape == (257, count)
    print("CTC recurrence, posterior gradients and STFT framing passed.")
speech_depth_checks()
```

## Signal processing in depth: windows, reconstruction and phase

**Windows and leakage.** Multiplying a frame by a window multiplies the signal's spectrum by the window's transform in convolution, so every sinusoid appears as a copy of the window's spectrum centred at its frequency. Two numbers summarise a window: the half-width of its main lobe (how close two equal sinusoids can be and still be resolved) and its peak sidelobe level (how far a weak component can be below a strong one before it is buried in leakage). A rectangular window has the narrowest main lobe, one bin, and sidelobes only 13.3 dB down; Hann doubles the main lobe and lowers the first sidelobe to 31.5 dB; Hamming, tuned to cancel the first sidelobe, reaches 42.4 dB with the same main lobe but sidelobes that decay slowly; Blackman trades a three-bin main lobe for 58.1 dB (measured in the laboratory). The underlying limit is the time–frequency uncertainty relation: a window of duration $\Delta t$ cannot resolve frequencies closer than about $1/\Delta t$, and the product of the rms widths of a signal in time and frequency is at least $1/(4\pi)$, with equality for a Gaussian. Speech front ends use 20–30 ms windows because pitch harmonics at 100–300 Hz must be resolved (a 25 ms window resolves about 40 Hz) while the vocal tract changes on that same time scale.

### Why overlap-add divides by the window weights

With the original phases, inverse-transform an individual frame. Its inverse FFT gives the windowed samples $x[mH+j]w[j]$, for $0\le j< N$. Apply the same window a second time and place the samples back at indices $mH+j$. At a global sample index $n$, every overlapping frame contributes $x[n]w[n-mH]^2$. The numerator of reconstruction is therefore

```math
x[n]\sum_m w[n-mH]^2.
```

Divide by the same sum of squared window weights. Exact reconstruction requires a nonzero denominator at every sample you retain. A constant denominator is convenient but is unnecessary when you divide explicitly. For a periodic Hann window and 50% overlap, the two squared weights vary across the hop. The square-root Hann gives a constant sum at that hop because the squared window is then the Hann itself. At 75% overlap the periodic Hann's squared weights also sum to a constant in the fully covered interior.

The clip boundaries deserve a separate check. An unpadded first frame with a Hann window starts with a zero coefficient, so it can lose the very first sample even when all interior samples have coverage. Boundary padding or a different window can fix that. In streaming, retain the overlapping samples between chunks and specify the context and delay needed to finish a frame.

**Phase.** A magnitude spectrogram discards phase, and not every array of complex numbers is the STFT of a signal: overlapping frames must agree. **Griffin–Lim** (1984) alternates two projections: keep the target magnitude with the current phase, then replace the array by the STFT of its inverse STFT (the nearest consistent spectrogram in the least-squares sense). The inconsistency decreases monotonically but converges to a local optimum, typically with phasey, reverberant artefacts; neural vocoders (Chapter 159) replaced it because they model phase from data.

### Laboratory: windows, overlap-add and Griffin–Lim

The window measurements above come from this laboratory. With a 400-sample Hann window, the sum of squared windows was constant to $7\times10^{-16}$ at hop 100 (75% overlap) but varied by 67% at hop 200 (50% overlap); the square-root Hann window at hop 200 was constant to $7\times10^{-16}$, and an arbitrary hop of 133 varied by 0.1%, which division by the sum corrects. Griffin–Lim on a one-second chirp plus a tone, from random phase, reduced the spectral convergence $\Vert\vert S\vert-\vert\hat S\vert\Vert/\Vert\vert S\vert\Vert$ from 0.663 to 0.230 after 10 iterations and 0.065 after 100.

```python
def chapter52_signal_lab():
    import numpy as np
    from scipy.signal import stft, istft, get_window
    rng = np.random.default_rng(5201)
    # Window spectra: peak sidelobe level and main-lobe width (null to null, in bins).
    N, pad = 64, 64 * 64
    for name in ("boxcar", "hann", "hamming", "blackman"):
        w = get_window(name, N, fftbins=True)
        W = np.abs(np.fft.rfft(w, pad)); W_db = 20 * np.log10(W / W.max() + 1e-300)
        first_null = np.argmax(np.diff(W) > 0)                       # first local minimum after the peak
        print(f"{name:8s}: main-lobe half-width {first_null * N / pad:.2f} bins, peak sidelobe {W_db[first_null:].max():6.1f} dB")
    # Weighted overlap-add: with analysis and synthesis window w at hop H, reconstruction needs sum_m w^2(n - mH) constant.
    for name, H in (("hann", 100), ("hann", 200), ("sqrt-hann", 200), ("hann", 133)):
        w = np.sqrt(get_window("hann", 400)) if name == "sqrt-hann" else get_window(name, 400); s = np.zeros(4000)
        for m in range(0, 4000 - 400, H): s[m:m + 400] += w ** 2
        mid = s[800:3000]
        print(f"{name} window 400, hop {H}: sum of squared windows varies by {np.ptp(mid) / mid.mean():.2e} (relative)")
    # Griffin-Lim: recover a signal from STFT magnitude alone, starting from random phase.
    sr = 8000; t = np.arange(sr) / sr
    x = np.sin(2 * np.pi * (200 + 300 * t) * t) + 0.5 * np.sin(2 * np.pi * 900 * t) * (t > 0.4)
    kw = dict(fs=sr, window="hann", nperseg=256, noverlap=192)
    mag = np.abs(stft(x, **kw)[2])
    X = mag * np.exp(2j * np.pi * rng.random(mag.shape))
    for it in range(101):
        y = istft(X, **kw)[1][:len(x)]
        S = stft(y, **kw)[2]
        if it in (0, 10, 100):
            sc = np.linalg.norm(np.abs(S) - mag) / np.linalg.norm(mag)
            print(f"Griffin-Lim iteration {it:3d}: spectral convergence {sc:.3f}")
        X = mag * np.exp(1j * np.angle(S))
chapter52_signal_lab()
```

## Speech production and linear prediction

The **source–filter model** describes a speech frame as an excitation passed through a slowly varying linear filter. For voiced sounds the source is a train of glottal pulses at the fundamental frequency $f_0$ (about 85–180 Hz for adult male voices and 165–255 Hz for female voices); for unvoiced sounds it is turbulent noise. The vocal tract acts as an acoustic tube whose resonances, the **formants**, shape the spectral envelope and identify vowels; for an adult male /a/ they lie near 700, 1,200 and 2,600 Hz. In the $z$-domain the tract is well approximated by an all-pole filter $1/A(z)$, each formant a conjugate pole pair at angle $2\pi F/f_s$ and radius $r=e^{-\pi B/f_s}$ for bandwidth $B$.

**Linear prediction.** If $x[n]$ is the output of an all-pole filter driven by white noise or sparse pulses, it is predictable from its past: $x[n]\approx-\sum_{k=1}^pa_kx[n-k]$. Minimising the mean squared prediction error over a windowed frame gives normal equations $\sum_ka_kr(\vert i-k\vert)=-r(i)$, $i=1,\dots,p$, in the autocorrelations $r$: a Toeplitz system identical to the Yule–Walker equations of an AR($p$) process (Chapter 53). The **Levinson–Durbin** recursion solves it in $O(p^2)$ instead of $O(p^3)$ by growing the order one at a time: at order $i$ the reflection coefficient is $`k_i=-\big(r(i)+\sum_{j< i}a^{(i-1)}_jr(i-j)\big)/E_{i-1}`$, the coefficients update as $`a^{(i)}_j=a^{(i-1)}_j+k_ia^{(i-1)}_{i-j}`$, and the prediction error shrinks as $E_i=(1-k_i^2)E_{i-1}$. Because $E_i>0$, every $\vert k_i\vert<1$ for a positive-definite autocorrelation, which is equivalent to all roots of $A(z)$ lying inside the unit circle: the autocorrelation method always yields a stable synthesis filter. The reflection coefficients are the reflection coefficients of a lossless tube model with $p$ sections, and they quantise better than the $a_k$, which is why speech codecs transmit them or the related line spectral frequencies. A rule of thumb sets $p\approx f_s/1000+2$, one pole pair per kilohertz plus two for the glottal and radiation spectrum. Formants are read from the angles of the roots of $A(z)$, with bandwidths $B=-(f_s/\pi)\ln r$ separating true resonances from broad poles that only shape the tilt.

**Pitch.** The autocorrelation of a voiced frame peaks at multiples of the pitch period. YIN (de Cheveigné and Kawahara, 2002) uses the difference function $d(\tau)=\sum_n(x_n-x_{n+\tau})^2$, normalised by its running mean, $d'(\tau)=d(\tau)\big/\big(\frac1\tau\sum_{j\le\tau}d(j)\big)$, and picks the first lag where $d'$ falls below a threshold; the normalisation removes the trivial minimum at $\tau=0$ and reduces the octave errors of raw autocorrelation. **The cepstrum**, the inverse Fourier transform of the log magnitude spectrum, separates source and filter: the log spectrum is the sum of the log envelope (slowly varying in frequency, so it maps to low quefrencies) and the log harmonic comb (periodic in frequency with period $f_0$, so it maps to a peak at quefrency $1/f_0$). MFCCs keep only the first dozen cepstral coefficients on a mel-warped spectrum, which is why they describe the vocal-tract envelope, the phonetic content, and discard pitch. The log also explains cepstral mean normalisation: a fixed channel multiplies the spectrum, adds a constant to the log spectrum and the cepstrum, and subtracting the utterance mean removes it.

### Laboratory: a synthetic vowel

A vowel was synthesised at 8 kHz from an impulse train with a 66-sample period (121.2 Hz) through three formant resonators at 700, 1,220 and 2,600 Hz. Order-10 LPC by Levinson–Durbin matched a direct solve of the normal equations to $6\times10^{-14}$, with every reflection coefficient inside $(-1,1)$. The roots of the LPC polynomial with bandwidths below 400 Hz gave formants of 714, 1,217 and 2,600 Hz. Autocorrelation and YIN both estimated 121.2 Hz, and the cepstrum peaked at quefrency 66 samples.

```python
def chapter52_source_filter_lab():
    import numpy as np
    from scipy.signal import lfilter
    sr, f0 = 8000, 120.0
    formants, bws = (700.0, 1220.0, 2600.0), (80.0, 90.0, 120.0)
    a = np.array([1.0])
    for F, B in zip(formants, bws):                          # each formant is a conjugate pole pair of the vocal tract
        r = np.exp(-np.pi * B / sr); a = np.convolve(a, [1, -2 * r * np.cos(2 * np.pi * F / sr), r * r])
    n = int(0.4 * sr); source = np.zeros(n); source[::int(sr / f0)] = 1.0          # glottal impulse train
    x = lfilter([1.0], a, source) * np.hamming(n)
    p = 10
    r_ = np.array([x[:n - k] @ x[k:] for k in range(p + 1)])
    def levinson(r, p):
        a = np.zeros(p + 1); a[0] = 1.0; err = r[0]; ks = []
        for i in range(1, p + 1):
            k = -(r[i] + a[1:i] @ r[i - 1:0:-1]) / err; ks.append(k)
            a[1:i + 1] = a[1:i + 1] + k * np.r_[a[i - 1:0:-1], 1.0]; err *= 1 - k * k
        return a, err, np.array(ks)
    a_lev, err, ks = levinson(r_, p)
    Rm = np.array([[r_[abs(i - j)] for j in range(p)] for i in range(p)])
    a_dir = np.r_[1.0, -np.linalg.solve(Rm, r_[1:p + 1])]
    print(f"Levinson-Durbin vs direct solve of the normal equations: max difference {np.abs(a_lev - a_dir).max():.1e}; "
          f"all |reflection coefficients| < 1: {np.all(np.abs(ks) < 1)} (stable synthesis filter)")
    roots = np.roots(a_lev); roots = roots[np.imag(roots) > 0]
    freqs = np.sort(np.angle(roots) * sr / (2 * np.pi))
    bw = -np.log(np.abs(roots[np.argsort(np.angle(roots))])) * sr / np.pi
    est = [round(float(f)) for f, b in zip(freqs, bw) if b < 400]
    print("formants from LPC roots (Hz):", est, "| true", [int(f) for f in formants])
    # Pitch: autocorrelation peak and the YIN cumulative-mean-normalised difference function.
    seg = lfilter([1.0], a, source)[:1024]
    lags = np.arange(20, 200)
    ac = np.array([seg[:-L] @ seg[L:] for L in lags])
    d = np.array([np.sum((seg[:-L] - seg[L:]) ** 2) for L in range(1, 200)])
    cmnd = d * np.arange(1, 200) / np.cumsum(d)
    yin_lag = np.argmax(cmnd < 0.1) + 1
    print(f"pitch: autocorrelation {sr / lags[ac.argmax()]:.1f} Hz, YIN {sr / yin_lag:.1f} Hz (true {sr / int(sr / f0):.1f} Hz: the impulse train has an integer period of {int(sr / f0)} samples)")
    # Cepstrum: the source's periodicity appears as a peak at quefrency 1/f0, separated from the envelope at low quefrency.
    spec = np.log(np.abs(np.fft.rfft(seg * np.hamming(1024))) + 1e-9)
    ceps = np.fft.irfft(spec)
    q = np.arange(30, 200)
    print(f"cepstral peak at quefrency {q[ceps[q].argmax()]} samples = {sr / q[ceps[q].argmax()]:.1f} Hz")
chapter52_source_filter_lab()
```

## Classical recognition and language-model integration

**The noisy-channel decision rule.** Before end-to-end models, recognisers implemented $\hat W=\arg\max_Wp(X\mid W)P(W)$ with separately trained parts. The acoustic model $p(X\mid W)$ is an HMM per context-dependent phone (a **triphone**, a phone in the context of its neighbours), with three left-to-right states each; the tens of thousands of possible triphone states are tied into a few thousand **senones** by phonetic decision trees so that each has enough data. Emission densities were Gaussian mixtures on MFCCs with deltas. A pronunciation **lexicon** maps words to phone strings and an n-gram **language model** gives $P(W)$. Decoding searches the composition of weighted finite-state transducers $H\circ C\circ L\circ G$ (HMM topology, context dependency, lexicon, grammar), determinised and minimised offline into one graph (Mohri, Pereira and Riley, 2002), with Viterbi beam search producing a best path or a lattice of alternatives. A language-model weight scales $\log P(W)$, compensating for the acoustic model's frame-wise independence assumptions, which make its log-likelihoods far too confident.

**Hybrid DNN–HMM.** A neural network trained on frame-level senone labels (from a forced alignment) estimates the posterior $p(s\mid x_t)$, while the HMM needs the likelihood $p(x_t\mid s)$. Bayes' rule gives $p(x_t\mid s)=p(s\mid x_t)p(x_t)/p(s)$, and $p(x_t)$ is the same for every state at a frame, so decoding uses the **scaled likelihood** $p(s\mid x_t)/p(s)$ with priors $p(s)$ counted from the alignments (Bourlard and Morgan; Hinton et al., 2012). Omitting the division biases decoding toward frequent states such as silence.

**Sequence-discriminative training.** Frame-level cross-entropy does not optimise the sequence decision. **MMI** maximises $\log\big[p(X\mid W_{\mathrm{ref}})^\kappa P(W_{\mathrm{ref}})\big/\sum_Wp(X\mid W)^\kappa P(W)\big]$, the conditional log-likelihood of the reference transcript against all competitors. Its gradient with respect to each state's frame score is the posterior occupancy of that state in the **numerator** (alignments of the reference) minus its occupancy in the **denominator** (all hypotheses), the same observed-minus-expected form as the CRF gradient of Chapter 48, computed by forward–backward over two graphs. Lattice-free MMI (Povey et al., 2016) made the denominator a phone-level n-gram graph small enough for exact forward–backward on GPUs, and with frame subsampling it trained acoustic models from scratch; MBR variants (sMBR) minimise expected state or word errors instead.

**Language models with end-to-end recognisers.** An end-to-end model trained on paired data estimates $p_s(y\mid x)\propto p(x\mid y)p_s(y)$, where $p_s$ is the distribution of transcripts in its training data: it contains an **internal language model**. Deployed in a domain whose text prior is $p_t$, Bayes' rule gives

```math
p_t(y\mid x)\propto p(x\mid y)\thinspace p_t(y)=p_s(y\mid x)\frac{p_t(y)}{p_s(y)} .
```

**Shallow fusion** adds $\lambda\log p_{\mathrm{LM}}(y)$ to the end-to-end score, which applies the target prior but leaves the source prior in place, counting a prior twice. The **density-ratio** method and **internal-LM estimation** subtract an estimate of $\log p_s(y)$ as well (Meng et al., 2020, estimate it by removing the acoustic encoder's contribution); the hybrid autoregressive transducer (Variani et al., 2020) factorises blank and label probabilities so that the internal LM can be computed exactly. In practice both weights are tuned on development data, with a length bonus. **Minimum Bayes-risk decoding** chooses, from an n-best list or lattice, the hypothesis with the lowest expected word errors against the others, which targets WER rather than sentence probability.

### Laboratory: prior correction and the MMI gradient

Four "words" with Gaussian acoustic likelihoods were recognised by a model whose posterior includes the training prior $(0.4,0.3,0.2,0.1)$, on test data drawn with prior $(0.05,0.15,0.3,0.5)$. Accuracy was 0.4781 for the model alone, 0.5900 with shallow fusion of the target prior, and 0.6248 with the density ratio, equal to the Bayes-optimal accuracy computed from the true likelihoods. For a three-state HMM over five frames, the finite-difference gradient of the MMI objective matched numerator minus denominator occupancies to $7\times10^{-10}$, with 6 numerator alignments among 243 paths.

```python
def chapter52_fusion_lab():
    import itertools
    import numpy as np
    from scipy.special import logsumexp
    rng = np.random.default_rng(5202)
    # A "recogniser" for 4 words trained where the word prior is p_s; deployed where it is p_t.
    # Its posterior is p_s(y|x) ∝ p(x|y) p_s(y). Bayes under the target prior: p_s(y|x) p_t(y) / p_s(y).
    means = np.array([0.0, 1.0, 2.0, 3.0]); p_s = np.array([0.4, 0.3, 0.2, 0.1]); p_t = np.array([0.05, 0.15, 0.3, 0.5])
    y = rng.choice(4, 200000, p=p_t); x = means[y] + rng.normal(0, 0.9, len(y))
    log_lik = -0.5 * ((x[:, None] - means[None]) / 0.9) ** 2
    log_post_s = log_lik + np.log(p_s); log_post_s -= logsumexp(log_post_s, 1, keepdims=True)    # the trained model
    rules = {"model alone": log_post_s,
             "shallow fusion (+ log p_t)": log_post_s + np.log(p_t),
             "density ratio (+ log p_t - log p_s)": log_post_s + np.log(p_t) - np.log(p_s)}
    for name, score in rules.items():
        print(f"{name:36s}: accuracy on the target domain {np.mean(score.argmax(1) == y):.4f}")
    print(f"Bayes-optimal (true likelihood x target prior): {np.mean((log_lik + np.log(p_t)).argmax(1) == y):.4f}")
    # MMI for a small HMM: d log p(y|x) / d emission score = numerator occupancy - denominator occupancy.
    T, S = 5, 3
    E = rng.normal(size=(T, S)); A = np.log(rng.dirichlet(np.ones(S), S)); ref = (0, 0, 1, 2, 2)
    paths = list(itertools.product(range(S), repeat=T))
    score = lambda E, p: sum(E[t, p[t]] for t in range(T)) + sum(A[p[t - 1], p[t]] for t in range(1, T))
    # numerator graph: alignments consistent with the transcript "0 1 2" in a left-to-right topology
    def collapse(p): return tuple(k for i, k in enumerate(p) if i == 0 or k != p[i - 1])
    num = [p for p in paths if collapse(p) == (0, 1, 2)]
    def mmi(E): return logsumexp([score(E, p) for p in num]) - logsumexp([score(E, p) for p in paths])
    occ = lambda ps, E: sum(np.exp(score(E, p) - logsumexp([score(E, q) for q in ps])) * np.eye(S)[list(p)] for p in ps)
    grad = occ(num, E) - occ(paths, E)
    h = 1e-6; fd = np.zeros_like(E)
    for t in range(T):
        for k in range(S):
            D = np.zeros_like(E); D[t, k] = h; fd[t, k] = (mmi(E + D) - mmi(E - D)) / (2 * h)
    print(f"MMI gradient = numerator - denominator occupancy: max difference {np.abs(grad - fd).max():.1e}; "
          f"{len(num)} numerator alignments of {len(paths)}")
chapter52_fusion_lab()
```

## CTC in depth: gradient, peaky behaviour and prefix beam search

### Differentiate the sum over paths

Write $a_t(k)$ for the input logit for symbol $k$ at frame $t$, and $p_t(k)$ for its softmax probability. Let $Z$ be the sum of probabilities of the paths whose collapse is the target transcript. Assume $Z>0$. The forward state $\alpha_t(s)$ includes the emission at frame $t$. Use a backward state $\beta_t(s)$ that sums the probability of finishing the transcript from expanded state $s$ using frames $t+1$ onward. A terminal state at the last frame has backward probability one, and other states have zero. The two pieces describe disjoint sets of emissions, so $\alpha_t(s)\beta_t(s)/Z$ is the probability of occupying state $s$ given the full transcript. Sum over states emitting $k$ to get the frame's posterior symbol probability $\gamma_t(k)$.

For an individual path $\pi$, differentiating its log probability with respect to $a_t(k)$ gives $\mathbf 1[\pi_t=k]-p_t(k)$, from differentiating log softmax. When differentiating $\log Z$, each path's derivative is weighted by its own probability divided by $Z$. Averaging the indicator gives $\gamma_t(k)$, while the same $p_t(k)$ appears in every path. The negative log-likelihood has derivative

```math
\frac{\partial(-\log Z)}{\partial a_t(k)}=p_t(k)-\gamma_t(k).
```

A backward variable defined to include frame $t$ would count its emission twice in the product and would need to divide it out. [Graves et al., 2006](https://www.cs.toronto.edu/~graves/icml_2006.pdf).

**Worked example.** For the two-frame example above, a transcript of $a$ has probability 0.4025. At frame one, paths starting with $a$ contribute $0.35^2+0.35\cdot0.4=0.2625$. The remaining mass, 0.14, starts with blank. Thus with symbols ordered as $(\mathrm{blank},a,b)$ the posterior at frame one is $(8/23,15/23,0)$. Subtract that from $(0.4,0.35,0.25)$ to get the gradient. Even though a valid alignment can start with blank, training on this transcript pushes the first frame's $a$ logit up relative to the others. If $Z=0$, the conditional posterior is undefined. Check minimum frame counts and the input length after subsampling before choosing to mask the loss.

**Peaky behaviour.** Trained CTC models emit each label on one or two frames and blank everywhere else. Zeyer, Schlüter and Ney (2021) analysed why: on a simple example they prove that a feed-forward network trained with CTC from uniform initialisation converges toward peaky behaviour, even where that yields a 100% error rate, explain why CTC works well only together with the blank label, and show that related losses with a label prior do not become peaky (from the abstract). The intuition is visible in the gradient: many valid alignments contain blanks, so the blank occupancy can be large early in training, the model raises blank, which makes alignments that use as few label frames as possible more probable, and the self-defined targets concentrate further. Consequences matter in practice: CTC frame timings are unreliable for word timestamps without additional constraints, emissions can be delayed relative to the acoustics, and "prior normalisation" (dividing by the blank-dominated label prior, as in hybrid systems) is sometimes used in decoding.

**Prefix beam search.** Different alignments that collapse to the same prefix must have their probabilities added, and whether a prefix currently ends in blank matters for the next symbol: appending a label equal to the last one either repeats into the same prefix (if the path ended in that label) or extends the prefix (if a blank intervened). The algorithm therefore stores, for every prefix $\ell$, two probabilities, $p_b(\ell)$ for paths ending in blank and $p_{nb}(\ell)$ for paths ending in a label. At each frame, a blank sends $p_b+p_{nb}$ to $p_b(\ell)$; a label $c$ different from the last label sends $p_b+p_{nb}$ to $p_{nb}(\ell c)$; the same label as the last sends $p_{nb}$ back to $p_{nb}(\ell)$ and $p_b$ to $p_{nb}(\ell c)$. The beam keeps the prefixes with the largest $p_b+p_{nb}$; a language model multiplies in $p_{\mathrm{LM}}(c\mid\ell)^\lambda$ when a prefix is extended. With an unlimited beam and no language-model weighting, the result is the exact CTC transcript distribution.

### Laboratory: peakiness and exact prefix search

A shared linear model over fixed random features of 40 frames, trained by CTC on a three-label target from zero weights, started with every frame's argmax at blank (loss 13.28); after 100 steps the loss was 0.086, 90% of frames had blank as their argmax, and only 4 frames had any label probability above 0.5, the peaky pattern, which persisted at step 1,500 (loss 0.0019). For random distributions over 6 frames and 3 symbols, prefix beam search with an unlimited beam reproduced the exact transcript probabilities of all prefixes to $1.4\times10^{-16}$; with beams of 1 and 3 it returned the same best transcript, $(1,2,1)$, but with probabilities 0.1520 and 0.1771 instead of the exact 0.2120, because pruned alignments no longer contribute their mass.

```python
def chapter52_ctc_lab():
    import itertools
    import numpy as np
    import torch
    import torch.nn.functional as F
    from scipy.special import logsumexp
    # Peaky behaviour: a shared linear model over fixed per-frame features, trained by CTC from zero weights.
    rng = np.random.default_rng(5203)
    T, V, D = 40, 4, 16
    feats = torch.tensor(rng.normal(size=(T, D)))                          # fixed random frame features
    target = torch.tensor([[1, 2, 3]])
    W = torch.zeros(D, V, dtype=torch.float64, requires_grad=True); b = torch.zeros(V, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=0.05)
    for step in range(1501):
        lp = (feats @ W + b).log_softmax(-1)[:, None]
        loss = F.ctc_loss(lp, target, torch.tensor([T]), torch.tensor([3]), blank=0)
        if step in (0, 100, 1500):
            p = lp.exp()[:, 0].detach().numpy()
            print(f"step {step:4d}: loss {loss.item():.4f}; frames whose argmax is blank {np.mean(p.argmax(1) == 0):.3f}; "
                  f"frames with a label probability above 0.5: {int((p[:, 1:] > 0.5).sum())}")
        opt.zero_grad(); loss.backward(); opt.step()
    # Prefix beam search with separate blank / non-blank prefix probabilities, against exact transcript probabilities.
    T2, V2 = 6, 3
    P = rng.dirichlet(np.ones(V2) * 0.7, T2)                          # per-frame distributions, blank = 0
    def collapse(path):
        out, prev = [], None
        for c in path:
            if c != prev and c != 0: out.append(c)
            prev = c
        return tuple(out)
    exact = {}
    for path in itertools.product(range(V2), repeat=T2):
        k = collapse(path); exact[k] = exact.get(k, 0.0) + np.prod(P[np.arange(T2), path])
    def prefix_beam(P, beam):
        beams = {(): (1.0, 0.0)}                                      # prefix -> (p ending in blank, p ending in label)
        for t in range(len(P)):
            nxt = {}
            def add(pfx, pb, pnb):
                ob, onb = nxt.get(pfx, (0.0, 0.0)); nxt[pfx] = (ob + pb, onb + pnb)
            for pfx, (pb, pnb) in beams.items():
                add(pfx, (pb + pnb) * P[t, 0], 0.0)                  # emit blank
                for c in range(1, P.shape[1]):
                    if pfx and pfx[-1] == c:
                        add(pfx, 0.0, pnb * P[t, c])                 # repeat collapses into the same prefix
                        add(pfx + (c,), 0.0, pb * P[t, c])           # a blank separated the repeat: new label
                    else:
                        add(pfx + (c,), 0.0, (pb + pnb) * P[t, c])
            beams = dict(sorted(nxt.items(), key=lambda kv: -sum(kv[1]))[:beam])
        return {k: sum(v) for k, v in beams.items()}
    full_beam = prefix_beam(P, 1000)
    assert {k for k, v in full_beam.items() if v > 0} == set(exact)
    for transcript, probability in exact.items():
        np.testing.assert_allclose(full_beam[transcript], probability, rtol=1e-12)

    repeated = np.array([[0.25, 0.75], [0.60, 0.40], [0.30, 0.70]])
    np.testing.assert_allclose(prefix_beam(repeated, 16)[(1, 1)], 0.315)
    assert prefix_beam(repeated[:2], 16).get((1, 1), 0.0) == 0
    best = max(exact, key=exact.get)
    greedy = collapse(P.argmax(1))
    for beam in (1, 3, 1000):
        res = prefix_beam(P, beam); top = max(res, key=res.get)
        print(f"beam {beam:4d}: top transcript {top} prob {res[top]:.4f}; exact max {best} prob {exact[best]:.4f}; "
              f"max |beam - exact| over kept prefixes {max(abs(v - exact.get(k, 0.0)) for k, v in res.items()):.1e}")
    print(f"greedy path decoding gives {greedy} with transcript probability {exact.get(greedy, 0):.4f}")
chapter52_ctc_lab()
```

## Transducers in practice: memory, pruning, durations and latency

**Memory.** The joint network produces a distribution over the vocabulary at every node of the $T\times(U+1)$ lattice, so its logits form a tensor of size $B\times T\times(U+1)\times V$. For a batch of 32 utterances of 20 seconds at 25 frames per second ($T=500$), 100 output tokens and a 1,024-token vocabulary, that is 6.6 GB in single precision before gradients. Implementations compute the loss with fused kernels that never materialise the full softmax, sort utterances by length, and **prune** the lattice: pruned RNN-T (Kuang et al., 2022) first evaluates a cheap joint (a sum of encoder and predictor logits) to find, per frame, a narrow band of label positions that carries almost all the probability, and evaluates the full joint only inside it; a band of 5 positions reduces the example above to 0.33 GB.

**Durations.** A conventional transducer advances one frame per blank, so decoding costs at least $T$ joint evaluations. The **token-and-duration transducer** (Xu et al., 2023) adds a second head that predicts how many frames the emitted symbol covers, normalised independently of the token distribution. A label with duration $d$ moves from $(t,u)$ to $(t+d,u+1)$, a blank with duration $d\ge1$ moves to $(t+d,u)$, and the forward recursion sums over durations as well as symbols; at inference the decoder skips frames. The authors report better accuracy than conventional transducers with up to 2.82 times faster inference for recognition (from the abstract), and the 2025 Open ASR Leaderboard found CTC and TDT decoders to give the best throughput among the systems compared (below).

**Emission latency.** Transducers trained only on likelihood learn to delay emissions until more right context has arrived, because a delayed alignment is as likely as a prompt one and sometimes more accurate. FastEmit (Yu et al., 2020) adds a sequence-level regulariser that favours emitting labels earlier in the lattice, reducing emission delay at a small cost in accuracy (from the title and knowledge of the method); alignment-restricted training constrains label emissions to a window around a reference alignment instead.

### Laboratory: the duration lattice

For a token-and-duration transducer with durations $\lbrace0,1,2\rbrace$ over 5 frames and a two-token target, the forward recursion and explicit enumeration of all 232 valid paths gave the same log-likelihood, $-3.7472540683$. The memory figures quoted above are computed in the same block.

```python
def chapter52_tdt_lab():
    import numpy as np
    from scipy.special import logsumexp
    rng = np.random.default_rng(5204)
    # Token-and-duration transducer: at lattice node (t, u) the joint network gives a token distribution (blank = 0)
    # and an independent duration distribution over {0, 1, 2}. A label with duration d moves to (t + d, u + 1);
    # a blank must have d >= 1 and moves to (t + d, u). Paths start at (0, 0) and end exactly at (T, U).
    T, U, V, durs = 5, 2, 3, (0, 1, 2); y = [1, 2]
    lp_tok = np.log(rng.dirichlet(np.ones(V), (T, U + 1)))
    lp_dur = np.log(rng.dirichlet(np.ones(len(durs)), (T, U + 1)))
    alpha = np.full((T + 1, U + 1), -np.inf); alpha[0, 0] = 0.0
    for t in range(T + 1):
        for u in range(U + 1):
            terms = []
            for j, d in enumerate(durs):
                if u > 0 and t - d >= 0 and t - d < T:
                    terms.append(alpha[t - d, u - 1] + lp_tok[t - d, u - 1, y[u - 1]] + lp_dur[t - d, u - 1, j])
                if d >= 1 and t - d >= 0 and t - d < T:
                    terms.append(alpha[t - d, u] + lp_tok[t - d, u, 0] + lp_dur[t - d, u, j])
            if terms and not (t == 0 and u == 0): alpha[t, u] = logsumexp(terms)
    paths = []
    def walk(t, u, s):
        if t == T and u == U: paths.append(s); return
        if t >= T: return
        for j, d in enumerate(durs):
            if u < U: walk(t + d, u + 1, s + lp_tok[t, u, y[u]] + lp_dur[t, u, j])
            if d >= 1: walk(t + d, u, s + lp_tok[t, u, 0] + lp_dur[t, u, j])
    walk(0, 0, 0.0)
    print(f"TDT log-likelihood: lattice {alpha[T, U]:.10f}, enumeration over {len(paths)} paths {logsumexp(paths):.10f}")
    # Memory of the full transducer joint tensor B x T x (U+1) x V, and of a pruned band of width 5.
    B, T_, U_, V_ = 32, 500, 100, 1024
    full = B * T_ * (U_ + 1) * V_ * 4 / 1e9
    print(f"joint logits for B={B}, T={T_}, U={U_}, V={V_} in fp32: {full:.1f} GB (plus as much again for gradients); "
          f"pruned to 5 label positions per frame: {full * 5 / (U_ + 1):.2f} GB")
chapter52_tdt_lab()
```

## Encoder–decoders, long-form decoding and self-supervised objectives

**Hallucination and long-form decoding.** An attention encoder–decoder is a conditional language model, and when cross-attention finds little evidence (silence, music, noise) the decoder can continue with fluent text that the audio does not contain. Koenecke et al. (2024) measured this for Whisper: roughly 1% of transcriptions contained entire hallucinated phrases or sentences, 38% of the hallucinations included explicit harms, and hallucinations occurred disproportionately for speakers with longer non-vocal durations, such as people with aphasia (from the abstract). Whisper processes 30-second windows; long audio is transcribed sequentially, conditioning each window on the previous text and using predicted timestamps to place the next window, and failures (repetition loops, skipped segments) are detected by heuristics such as the compression ratio of the output and its average log-probability, with fallback to sampling at higher temperature. Practical mitigations are voice-activity detection before decoding, joint CTC–attention decoding whose CTC score penalises text without acoustic support, and confidence-based rejection. A **Conformer** block sandwiches self-attention and a depthwise convolution module between two half-step feed-forward modules, combining global context with local patterns; encoders first subsample by 4 (or 8 in FastConformer-style designs) with strided convolutions, and Zipformer (Yao et al., 2023) runs stacks at several frame rates to cut cost.

**Self-supervised objectives.** wav2vec 2.0 (Baevski et al., 2020) masks spans of the latent frames and, for each masked step $t$, scores the context vector $c_t$ against the true quantised latent $q_t$ and $K$ distractors sampled from other masked steps, $\mathcal L_m=-\log\big(e^{\mathrm{sim}(c_t,q_t)/\kappa}\big/\sum_{\tilde q}e^{\mathrm{sim}(c_t,\tilde q)/\kappa}\big)$, plus a **diversity loss** that maximises the entropy of the average codebook usage so that the quantiser does not collapse onto a few entries. HuBERT (Hsu et al., 2021) replaces the contrastive task by masked prediction of discrete targets obtained offline by k-means, first on MFCCs and then on its own intermediate features, computing the loss on masked frames. WavLM (Chen et al., 2021) adds denoising by mixing in overlapping speech and noise, which helps speaker and separation tasks. BEST-RQ (Chiu et al., 2022) uses a frozen random projection and a random codebook as the quantiser, which removes the learned quantiser and its collapse modes entirely. Layer-wise probing studies find acoustic and speaker information in lower layers and phonetic and word information in middle layers, which is why downstream tasks use a learned weighted sum of layers.

## Speakers, separation and diarisation

**Speaker verification** embeds an utterance (x-vectors: a time-delay network with statistics pooling; ECAPA-TDNN adds channel attention and multi-layer aggregation) and compares embeddings by cosine similarity. Training uses angular-margin softmax losses: with normalised embeddings and class weights, the target logit $s\cos\theta_y$ is replaced by $s\cos(\theta_y+m)$ (additive angular margin, as in ArcFace; Deng et al., 2018), which forces each class into a cone narrower by $m$ than the decision boundary, so that verification on unseen speakers by thresholding cosine similarity works. The operating metrics come from the score distributions. If target and non-target scores are Gaussian with equal variance and their means differ by $d'$ standard deviations, symmetry puts the equal-error threshold halfway, and

```math
\mathrm{EER}=\Phi(-d'/2).
```

The detection cost $C=C_{\mathrm{miss}}P_{\mathrm{tar}}P_{\mathrm{miss}}+C_{\mathrm{fa}}(1-P_{\mathrm{tar}})P_{\mathrm{fa}}$ (normalised by the cost of the better trivial system) is minimised at a threshold that moves upward as the target prior $P_{\mathrm{tar}}$ falls, so a system tuned at its EER is badly calibrated for rare-target applications.

**Separation and enhancement.** In the time–frequency domain a separator predicts a mask for each source; the ideal binary and ideal ratio masks computed from the true sources bound what masking can achieve. Conv-TasNet (Luo and Mesgarani, 2018) replaced the STFT with a learned encoder and decoder and estimated masks in the learned space, surpassing ideal time–frequency magnitude masks (from the title). When the sources are interchangeable (two talkers), the assignment of outputs to references is arbitrary, and **permutation-invariant training** (Yu et al., 2016; Kolbæk et al., 2017) takes the loss as the minimum over permutations, computed per utterance. The standard metric is the **scale-invariant SDR**: project the estimate $\hat s$ onto the reference, $s_{\mathrm{target}}=\frac{\langle\hat s,s\rangle}{\Vert s\Vert^2}s$, and report $10\log_{10}\Vert s_{\mathrm{target}}\Vert^2/\Vert\hat s-s_{\mathrm{target}}\Vert^2$, which is unaffected by the estimate's gain; Le Roux et al. (2018) argued for it over the older SDR, whose allowed distortion filter made it sensitive to choices unrelated to quality.

**Beamforming.** With $M$ microphones, a narrowband source from direction $\theta$ arrives with steering vector $d(\theta)$ (phase delays across the array). The **MVDR** beamformer minimises output power $w^HRw$, with $R$ the interference-plus-noise covariance, subject to an undistorted target response $w^Hd=1$; a Lagrange multiplier gives

```math
w_{\mathrm{MVDR}}=\frac{R^{-1}d}{d^HR^{-1}d}.
```

Delay-and-sum, $w=d/M$, is the special case for spatially white noise; MVDR places nulls on directional interferers. Neural front ends for far-field recognition estimate $R$ and the target's spatial covariance from time–frequency masks predicted by a network, then apply MVDR per frequency.

**Diarisation** answers "who spoke when". Pipelines run voice-activity detection, extract speaker embeddings on short segments, cluster them (agglomerative or spectral clustering), and re-segment; overlapping speech is their weakness. End-to-end neural diarisation (Fujita et al., 2019) predicts per-frame activity for a fixed number of speakers as a multi-label output, trained with a permutation-invariant loss, so overlaps are handled naturally. The **diarisation error rate** is (missed speech + false-alarm speech + speaker confusion) divided by total speech time, under a stated forgiveness collar around boundaries and a stated treatment of overlap; results without those conventions are not comparable.

### Laboratory: verification metrics, SI-SDR, permutations and MVDR

For Gaussian scores with $d'=2$ and 4, the empirical EERs were 0.1585 and 0.0223 against $\Phi(-d'/2)=0.1587$ and 0.0228; at a target prior of 0.01, the normalised minimum detection cost was 0.950 and 0.281, at thresholds 3.25 and 3.17 against EER thresholds of 1.00 and 2.02. An estimate with SI-SDR 10.43 dB kept that value when its gain was halved, while its plain SNR fell from 10.43 to 5.64 dB. Two separated outputs produced in swapped order had a fixed-order loss of 2.0101 and a permutation-invariant loss of 0.0100. For a six-microphone array with the target at 0° and an interferer 9.5 dB stronger at 25°, delay-and-sum passed the interferer with power gain 0.0407 and reached an output SINR of 4.1 dB; MVDR nulled it (gain below $10^{-4}$) and reached 18.1 dB, both with unit gain on the target.

```python
def chapter52_speaker_separation_lab():
    import itertools
    import numpy as np
    from scipy.stats import norm
    rng = np.random.default_rng(5205)
    # Verification scores: target ~ N(d', 1), non-target ~ N(0, 1). EER = Phi(-d'/2); minDCF at P_target = 0.01.
    for dprime in (2.0, 4.0):
        tgt, non = rng.normal(dprime, 1, 200000), rng.normal(0, 1, 200000)
        thr = np.sort(np.r_[tgt, non])[::997]
        miss = np.array([np.mean(tgt < s) for s in thr]); fa = np.array([np.mean(non >= s) for s in thr])
        i = np.argmin(np.abs(miss - fa))
        p_t = 0.01; dcf = (p_t * miss + (1 - p_t) * fa) / min(p_t, 1 - p_t)
        print(f"d'={dprime}: empirical EER {(miss[i] + fa[i]) / 2:.4f}, formula Phi(-d'/2) = {norm.cdf(-dprime / 2):.4f}; "
              f"normalised minDCF (P_target=0.01) {dcf.min():.3f} at threshold {thr[dcf.argmin()]:.2f} (EER threshold {thr[i]:.2f})")
    # SI-SDR: invariant to rescaling the estimate; plain SNR is not.
    s = rng.normal(size=16000); est = s + 0.3 * rng.normal(size=16000)
    def si_sdr(est, s):
        a = est @ s / (s @ s); e_t = a * s; return 10 * np.log10((e_t @ e_t) / ((est - e_t) @ (est - e_t)))
    snr = lambda est, s: 10 * np.log10((s @ s) / ((est - s) @ (est - s)))
    print(f"SI-SDR {si_sdr(est, s):.2f} dB, unchanged at 0.5x gain {si_sdr(0.5 * est, s):.2f} dB; SNR {snr(est, s):.2f} -> {snr(0.5 * est, s):.2f} dB")
    # Permutation-invariant training: the loss is the minimum over output-to-source assignments.
    src = rng.normal(size=(2, 8000)); out = src[::-1] + 0.1 * rng.normal(size=(2, 8000))       # outputs in swapped order
    mse = lambda perm: np.mean([(out[i] - src[j]) ** 2 for i, j in enumerate(perm)])
    print(f"fixed-order loss {mse((0, 1)):.4f}; permutation-invariant loss {min(mse(p) for p in itertools.permutations(range(2))):.4f}")
    # MVDR beamforming: 6-microphone line array, half-wavelength spacing; target at 0 degrees, interferer at 25 degrees.
    M = 6
    steer = lambda deg: np.exp(-1j * np.pi * np.arange(M) * np.sin(np.radians(deg)))
    d, v = steer(0.0), steer(25.0)
    n_snap = 4000
    s_t = (rng.normal(size=n_snap) + 1j * rng.normal(size=n_snap)) / np.sqrt(2)
    s_i = 3 * (rng.normal(size=n_snap) + 1j * rng.normal(size=n_snap)) / np.sqrt(2)          # interferer 9.5 dB stronger
    noise = 0.3 * (rng.normal(size=(M, n_snap)) + 1j * rng.normal(size=(M, n_snap))) / np.sqrt(2)
    X_int = np.outer(v, s_i) + noise
    R = X_int @ X_int.conj().T / n_snap                                                    # interference-plus-noise covariance
    w_mvdr = np.linalg.solve(R, d) / (d.conj() @ np.linalg.solve(R, d)); w_das = d / M
    for name, w in (("delay-and-sum", w_das), ("MVDR", w_mvdr)):
        gain_t = abs(w.conj() @ d) ** 2; out_in = w.conj() @ X_int
        print(f"{name:13s}: target gain {gain_t:.3f}, response to the interferer {abs(w.conj() @ v) ** 2:.4f}, "
              f"output SINR {10 * np.log10(gain_t / np.mean(np.abs(out_in) ** 2)):.1f} dB")
chapter52_speaker_separation_lab()
```

## Research state, 2024–2026

Recognition accuracy is now limited less by model class than by data, normalisation and evaluation. The Open ASR Leaderboard (Srivastav et al., 2025) compared 86 open and proprietary systems on 12 datasets with standardised WER and inverse real-time factor, and reported that Conformer encoders with Transformer decoders achieve the best average WER while CTC and token-and-duration decoders give the best throughput, better suited to long-form and batched processing (from the abstract). Canary (Puvvada et al., 2024) showed that a FastConformer encoder–decoder trained on an order of magnitude less data than Whisper, with machine-translated synthetic data and careful data balancing, can outperform Whisper, OWSM and SeamlessM4T on English, French, Spanish and German (from the abstract). Small streaming models for live transcription (Moonshine) and large-language-model decoders on speech encoders (Qwen2-Audio, Kimi-Audio, FireRedASR's LLM variant) extend the range in both directions, the latter bringing the hallucination risks of attention decoders with them. The documented harms of hallucinated transcripts (Koenecke et al., 2024) have made hallucination rates on silence and non-speech a standard evaluation alongside WER. Speech generation, codecs and full-duplex dialogue are covered in Chapter 159, and streaming system design in Chapter 86.

## Implementation laboratory

```python
import numpy as np, torch, torch.nn.functional as F, itertools, librosa, math
torch.manual_seed(0); rng = np.random.default_rng(0)

# 1. Aliasing: a 7 kHz tone sampled at 10 kHz is indistinguishable from a 3 kHz tone.
fs = 10_000; n = np.arange(50)
print("7 kHz and 3 kHz cosines sampled at 10 kHz give identical samples:",
      np.allclose(np.cos(2 * np.pi * 7000 * n / fs), np.cos(2 * np.pi * 3000 * n / fs)))

# 2. STFT with a periodic Hann window at 75% overlap reconstructs perfectly (COLA).
x = torch.randn(16000, dtype=torch.float64)
win = torch.hann_window(400, periodic=True, dtype=torch.float64)
X = torch.stft(x, n_fft=512, hop_length=100, win_length=400, window=win, return_complex=True, center=True)
xr = torch.istft(X, n_fft=512, hop_length=100, win_length=400, window=win, length=len(x))
print("STFT -> ISTFT reconstruction error:", (xr - x).abs().max().item(), "| spectrogram frames:", X.shape[1])

# 3. Mel filterbank (HTK mel formula, triangular filters on the FFT grid) vs librosa.
def mel_filterbank(sr, n_fft, n_mels, fmin=0.0, fmax=None):
    if fmax is None:
        fmax = sr / 2
    hz2mel = lambda f: 2595 * np.log10(1 + f / 700); mel2hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)); freqs = np.fft.rfftfreq(n_fft, d=1 / sr)
    fb = np.zeros((n_mels, len(freqs)))
    for m in range(n_mels):
        lo, c, hi = pts[m], pts[m + 1], pts[m + 2]
        fb[m] = np.maximum(0, np.minimum((freqs - lo) / (c - lo), (hi - freqs) / (hi - c)))
    return fb
fb = mel_filterbank(16000, 512, 80)
ref = librosa.filters.mel(sr=16000, n_fft=512, n_mels=80, htk=True, norm=None)
print("mel filterbank vs librosa (htk=True, norm=None): max difference", np.abs(fb - ref).max())

# Compose the STFT, power, mel and log operations and test the input gradient.
mel_matrix = torch.from_numpy(fb)
waveform = torch.randn(800, dtype=torch.float64, requires_grad=True)
spectrum = torch.stft(waveform, n_fft=512, hop_length=100, win_length=400,
                      window=win, return_complex=True, center=False)
log_mel = (mel_matrix @ spectrum.abs().square() + 1e-8).log()
assert log_mel.shape == (80, 1 + (800 - 512) // 100)
waveform_grad, = torch.autograd.grad(log_mel.square().mean(), waveform)
assert torch.isfinite(waveform_grad).all() and torch.count_nonzero(waveform_grad) > 0

# CTC reference for finite frame log-probabilities. None marks unreachable states.
def ctc_forward(logp, y, blank=0):
    steps = logp.shape[0]
    required = len(y) + sum(left == right for left, right in zip(y, y[1:]))
    if steps < required:
        return logp.new_tensor(float("inf"))
    if not y:
        return -logp[:, blank].sum()

    extended = [blank]
    for label in y:
        extended.extend([label, blank])
    previous = [None] * len(extended)
    previous[0] = logp[0, blank]
    previous[1] = logp[0, y[0]]
    for t in range(1, steps):
        current = [None] * len(extended)
        for state, label in enumerate(extended):
            sources = [state]
            if state >= 1:
                sources.append(state - 1)
            if state >= 2 and label != blank and label != extended[state - 2]:
                sources.append(state - 2)
            terms = [previous[index] for index in sources if previous[index] is not None]
            if terms:
                current[state] = torch.logsumexp(torch.stack(terms), dim=0) + logp[t, label]
        previous = current
    ends = [value for value in previous[-2:] if value is not None]
    return -torch.logsumexp(torch.stack(ends), dim=0)


toy_ctc = torch.zeros(2, 3, dtype=torch.float64).log_softmax(-1)
torch.testing.assert_close(ctc_forward(toy_ctc, []), -toy_ctc[:, 0].sum())
assert torch.isposinf(ctc_forward(toy_ctc, [1, 1]))
T, V = 7, 4; y = [1, 2, 2]                                 # doubled label needs a blank between
logits = torch.randn(T, V, dtype=torch.float64, requires_grad=True); logp = logits.log_softmax(-1)
ours = ctc_forward(logp, y)
torch_loss = F.ctc_loss(logp[:, None], torch.tensor([y]), torch.tensor([T]), torch.tensor([len(y)]), reduction="sum")
def collapse(p, blank=0):
    out, prev = [], None
    for c in p:
        if c != prev and c != blank: out.append(c)
        prev = c
    return out
brute = -torch.logsumexp(torch.stack([sum(logp[t, p[t]] for t in range(T)) for p in itertools.product(range(V), repeat=T) if collapse(p) == y]), 0)
print(f"CTC NLL: ours {ours.item():.10f}, torch {torch_loss.item():.10f}, enumeration {brute.item():.10f}")
g_ours, = torch.autograd.grad(ours, logits, retain_graph=True); g_t, = torch.autograd.grad(torch_loss, logits)
print("CTC gradient agreement with torch:", (g_ours - g_t).abs().max().item())
print("greedy decode of 'a a _ a b b _' ->", collapse([1, 1, 0, 1, 2, 2, 0]))

# 5. RNN-T loss by lattice DP vs enumeration over all monotone paths.
T, U, V = 4, 2, 3; y = [1, 2]
lp = torch.randn(T, U + 1, V, dtype=torch.float64).log_softmax(-1)      # joint log-probs p(k | t, u), blank = 0
def rnnt_nll(lp, y):
    T, U1, _ = lp.shape; a = torch.full((T, U1), -math.inf, dtype=lp.dtype); a[0, 0] = 0.
    for t in range(T):
        for u in range(U1):
            if t == 0 and u == 0: continue
            terms = []
            if t > 0: terms.append(a[t - 1, u] + lp[t - 1, u, 0])
            if u > 0: terms.append(a[t, u - 1] + lp[t, u - 1, y[u - 1]])
            a[t, u] = torch.logsumexp(torch.stack(terms), 0)
    return -(a[T - 1, U1 - 1] + lp[T - 1, U1 - 1, 0])
paths = []
for moves in set(itertools.permutations(["b"] * (T - 1) + ["y"] * U)):           # T-1 blanks between frames, U labels, final blank
    t = u = 0; s = 0.
    for m in moves:
        if m == "b": s += lp[t, u, 0]; t += 1
        else: s += lp[t, u, y[u]]; u += 1
    paths.append(s + lp[T - 1, U, 0])
print(f"RNN-T NLL: lattice {rnnt_nll(lp, y).item():.10f}, enumeration over {len(paths)} paths {-torch.logsumexp(torch.stack(paths), 0).item():.10f}")

# 6. Sum edit counts before dividing, including segments with no reference words.
def word_error_counts(reference, hypothesis):
    reference_words = reference.split()
    hypothesis_words = hypothesis.split()
    distances = np.zeros((len(reference_words) + 1, len(hypothesis_words) + 1), dtype=int)
    distances[:, 0] = np.arange(len(reference_words) + 1)
    distances[0, :] = np.arange(len(hypothesis_words) + 1)
    for i, expected in enumerate(reference_words, start=1):
        for j, predicted in enumerate(hypothesis_words, start=1):
            distances[i, j] = min(
                distances[i - 1, j] + 1,
                distances[i, j - 1] + 1,
                distances[i - 1, j - 1] + (expected != predicted),
            )
    return int(distances[-1, -1]), len(reference_words)

def corpus_wer(segments):
    edits = reference_words = 0
    for reference, hypothesis in segments:
        count, length = word_error_counts(reference, hypothesis)
        edits += count
        reference_words += length
    if reference_words == 0:
        raise ValueError("WER requires at least one reference word in the corpus")
    return edits / reference_words

assert word_error_counts("", "unintended two") == (2, 0)
assert corpus_wer([("", "unintended two"), ("yes", "yes")]) == 2.0
assert corpus_wer([("yes", "no no no")]) == 3.0
try:
    corpus_wer([("", "unintended")])
except ValueError:
    pass
else:
    raise AssertionError("a zero-word corpus has no WER")
print("WER, one deletion:", corpus_wer([("the cat sat on the mat", "the cat sat on mat")]))
print("WER, one substitution and two insertions:",
      corpus_wer([("the cat sat on the mat", "a cat sat on the the mat today")]))
```

**Measured results.** Cosines at 7 kHz and 3 kHz sampled at 10 kHz gave identical samples. STFT followed by inverse STFT with a periodic Hann window at 75% overlap reconstructed white noise to $1.3\times10^{-15}$. The mel filterbank matched librosa's HTK-formula filterbank to $3\times10^{-8}$. For $T=7$ frames and the label $(1,2,2)$, the log-space CTC forward algorithm, PyTorch's `ctc_loss`, and enumeration of all $4^7$ alignments gave the same negative log-likelihood, 5.2589810517. The gradients agreed with PyTorch's to $9\times10^{-16}$. A first version that initialized the log-space table with $-\infty$ produced NaN gradients, because `logsumexp` over all-$`-\infty`$ entries has an undefined derivative. The reference marks unreachable states explicitly and only calls log-sum-exp on reachable predecessors. Its stated input contract uses finite frame log probabilities. The transducer lattice recursion matched enumeration over all 10 monotone paths for $T=4$ and $U=2$. Word error rates were 1/6 for one deletion, 0.5 for one substitution plus two insertions, and 3.0 (300%) for a one-word reference with three hypothesis words.

## Interview questions with model answers

**"Why do we need a blank symbol in CTC?"** The blank lets frames emit nothing, so the output can be much shorter than the input. It also separates repeated labels, because without a blank between them repeats would merge.

**"Derive the CTC forward recursion."** Interleave blanks with the labels. At each frame, a path can stay, advance one position, or skip a blank when the neighbouring labels differ. Multiply by the frame's probability of the current symbol, and end on the last label or the final blank. Work in log space.

**"CTC, transducer, or attention for on-device streaming ASR?"** A transducer: it streams with a causal encoder, models label dependencies internally, and gives monotonic alignments. CTC can also stream with a causal encoder. Test whether an external language model improves it under the latency budget. An attention encoder–decoder that uses the full utterance needs adaptation for streaming.

**"Why log-mel spectrograms?"** The STFT captures the quasi-stationary spectrum. The mel scale matches perceptual frequency resolution with fewer channels. The log compresses dynamic range and makes channel effects additive.

**"Your ASR WER doubled in production. What do you check?"** Check the sampling rate and resampling, audio gain and clipping, codecs, microphone and noise conditions, the domain vocabulary, the accents represented, and text normalization differences in scoring. Compare feature statistics with training, and slice errors by condition.

**"How does wav2vec 2.0 learn without labels?"** It masks latent frames and identifies the true quantized latent of each masked frame among distractors with a contrastive loss, so the Transformer must infer the content from context.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Speech interviews ask for signal-processing arithmetic, for the alignment-free losses used in recognition, and for how audio is turned into tokens for language models.

**Q1 (math). "At 16 kHz with a 25 ms window, a 10 ms hop, and an FFT of size 512, how many frames per second and frequency bins do you get, and what resolution is that?"** The window is $0.025\times16{,}000=400$ samples and the hop $160$ samples, so there are $16{,}000/160=100$ frames per second. A real FFT of size 512 (the window zero-padded from 400) gives $512/2+1=257$ frequency bins, spaced $16{,}000/512=31.25$ Hz apart, up to the Nyquist frequency of 8 kHz; the true frequency resolution is set by the 25 ms window, about 40 Hz, not by the zero-padding. A mel filterbank then pools the bins into, typically, 80 bands spaced linearly at low frequencies and logarithmically above about 1 kHz, matching human pitch perception, and the logarithm compresses the dynamic range. With no padding at the clip edges and 400 measured samples per window, a 10-second utterance yields 998 frames. The frame count follows from the window and hop, then 80 mel bands give a $998\times80$ matrix. Encoder subsampling reduces that time axis further according to its own stride and padding.

**Q2 (math). "How is word error rate computed, and can it exceed 100%?"** WER is the minimum number of substitutions $S$, deletions $D$, and insertions $I$ needed to turn the reference into the hypothesis, divided by the number of reference words $N$: $(S+D+I)/N$, computed by the Levenshtein dynamic program in $O(NM)$ time. Because insertions are counted and $N$ is the reference length, WER can exceed 100%: a two-word reference with a five-word hypothesis that shares no words has $S=2$, $I=3$, and WER $`250\%`$. Text normalization before scoring (case, punctuation, numerals, contractions) can change WER by several points and must be identical between systems being compared; Whisper's evaluation, for example, uses an explicit normalizer. WER weights all words equally, so it can underrate errors on names or numbers that matter most; entity-level error rates complement it.

**Q3 (depth). "Explain greedy CTC decoding and why CTC models benefit from an external language model."** CTC outputs, at each frame, a distribution over labels plus a blank symbol. Greedy decoding takes the most likely symbol per frame, merges consecutive repeats, and removes blanks: the frame sequence "h h - e - l l - l o" becomes "hello," where the blank between the two l-runs is what allows the double letter. CTC assumes that outputs at different frames are conditionally independent given the input, so the model itself contains no language model beyond what the encoder learns; spelling and word-sequence knowledge are therefore weak, especially for rare words. Shallow fusion adds a weighted external language-model score during beam search, $\log p_{\text{CTC}}(y\mid x)+\lambda\log p_{\text{LM}}(y)+\beta\vert y\vert$, with a length bonus $\beta$ to offset the LM's preference for short outputs; it typically reduces WER noticeably for CTC models. Transducer and attention-based models condition on previous outputs and need external LMs less.

**Q4 (depth). "What is SpecAugment and why is it so effective?"** SpecAugment (Park et al., 2019) augments the log-mel spectrogram directly: it masks random blocks of consecutive frequency channels and random blocks of consecutive time frames (replacing them with the mean or zero), and optionally warps the time axis. It requires no audio processing, costs almost nothing, and gave large WER reductions on LibriSpeech and Switchboard, turning recognizers that overfitted into ones limited by capacity, so that larger models and longer training then helped. The masks force the model to use context across time and frequency rather than relying on any narrow band or short segment, which improves robustness to noise and channel effects. Masking too much damages short utterances, so mask sizes are scaled to the utterance length in later variants. The same idea, masking spans of the input, is the basis of masked self-supervised speech models such as wav2vec 2.0 and HuBERT.

**Q5 (math). "What is the bitrate of a neural audio codec with residual vector quantization, and why residual?"** A codec such as EnCodec encodes 24 kHz audio into latent frames at 75 Hz and quantizes each frame with residual vector quantization: the first codebook quantizes the latent, the second quantizes the remaining error, and so on, each codebook having 1,024 entries, 10 bits. With 8 codebooks the bitrate is $75\times8\times10=6{,}000$ bits per second, 6 kbps; using fewer codebooks at inference gives lower bitrates with gracefully lower quality, since each stage refines the previous. A single codebook with the same total bits would need $2^{80}$ entries, impossible to store or search, so the residual structure is what makes fine quantization practical. For audio language models, the multiple codebooks per frame complicate generation: models predict them in a delayed or hierarchical pattern (as in MusicGen), or use one model for the coarse codebook and another for the rest. The laboratory shows quantization error falling with each residual stage.

**Q6 (depth). "What limits the latency of streaming speech recognition?"** A streaming recognizer must emit words before the utterance ends, so its encoder cannot use unlimited future context. Latency comes from the algorithmic lookahead (the number of future frames each output depends on, through chunked or limited-context attention or convolutions with right context), from the model's tendency to delay emissions until it is confident (transducers trained without constraints learn to wait, which is countered by FastEmit-style regularization or alignment constraints), from endpointing (deciding that the user has finished speaking), and from computation time per chunk. There is a trade-off between lookahead and accuracy: a few hundred milliseconds of right context recovers much of the gap to full-context models. Evaluating streaming systems requires reporting latency percentiles (for example time from the end of each word in the audio to its emission) together with WER.

**Q7 (math). "Derive linear prediction and explain why the autocorrelation method always gives a stable filter."** Predict $x[n]$ from $p$ past samples and minimise the expected squared error; setting derivatives to zero gives the Toeplitz normal equations $\sum_ka_kr(\vert i-k\vert)=-r(i)$, the Yule–Walker equations. Levinson–Durbin solves them order by order in $O(p^2)$, and its error recursion $E_i=(1-k_i^2)E_{i-1}$ with $E_i>0$ for a positive-definite autocorrelation forces $\vert k_i\vert<1$, which is equivalent to all zeros of $A(z)$ lying inside the unit circle, so $1/A(z)$ is stable. The covariance method, which does not window the signal, solves a non-Toeplitz system and has no such guarantee. Formants are the angles of the complex roots; in the laboratory, order-10 LPC on a synthetic vowel recovered 714, 1,217 and 2,600 Hz for true formants of 700, 1,220 and 2,600 Hz.

**Q8 (depth). "A hybrid recogniser's network outputs senone posteriors. What goes into the HMM, and what happens if you forget?"** The HMM needs $p(x_t\mid s)$; by Bayes' rule $p(s\mid x_t)/p(s)$ is proportional to it at each frame, so decoding divides posteriors by state priors counted from the training alignments. Without the division, frequent states (silence, common phones) receive inflated scores and decoding prefers them, producing deletions. The same logic reappears in end-to-end systems as internal-language-model subtraction: the model's posterior contains its training prior, and replacing it with a target-domain prior requires dividing by the old one. In the laboratory, shallow fusion alone gave accuracy 0.5900 and the density ratio 0.6248, the Bayes-optimal value.

**Q9 (depth). "Why are CTC outputs spiky, and what are the consequences?"** CTC's gradient regresses each frame toward its posterior occupancy under the model's own alignment distribution; blank is admissible at every frame of every alignment, so it dominates early targets, and alignments that use as few label frames as possible become more probable, a self-reinforcing process. Zeyer et al. proved convergence to such peaky behaviour from uniform initialisation in a simple case and showed that adding a label prior removes it. In the laboratory, 90% of frames ended with blank as their argmax and only four frames carried a label. Consequences: CTC timestamps are unreliable without constraints, emissions may lag the acoustics, and the model is well suited to frame skipping at inference because most frames are blank.

**Q10 (math). "Your transducer training runs out of memory. Where does the memory go, and what are the options?"** The joint network's logits are $B\times T\times(U+1)\times V$: 6.6 GB in fp32 for 32 utterances with $T=500$, $U=100$ and $V=1{,}024$, doubled for gradients. Options in order of preference: a fused loss kernel that computes log-softmax and gradients without storing full probabilities; pruned RNN-T, which uses a cheap additive joint to find a narrow band of label positions per frame and evaluates the full joint only there (0.33 GB for a band of 5); smaller vocabularies; sorting batches by length; and a token-and-duration transducer, which also cuts decoding cost by skipping frames.

**Q11 (depth). "Two mics, a talker and a loud TV. Delay-and-sum or MVDR?"** Delay-and-sum aligns the target's phases and averages, which is optimal for spatially white noise but suppresses a directional interferer only by the array's sidelobe at that angle. MVDR minimises total output power subject to unit gain toward the target, $w=R^{-1}d/(d^HR^{-1}d)$, which places a null on the interferer. In the laboratory, with six microphones and an interferer 9.5 dB louder at 25°, delay-and-sum reached 4.1 dB output SINR and MVDR 18.1 dB. MVDR's weaknesses are steering-vector error and a covariance estimate contaminated by the target, which can cancel the target itself; mask-based estimation of $R$ from noise-dominated time–frequency bins, and diagonal loading, address them. With two microphones there is only one null to place.

```python
# Checks for the interview answers of this section.
import numpy as np
rng = np.random.default_rng(0)

# Q1: framing arithmetic.
sr, win, hop, nfft = 16000, 0.025, 0.010, 512
print(f"Q1 window {int(sr * win)} samples, hop {int(sr * hop)}, frames/s {sr / (sr * hop):.0f}, bins {nfft // 2 + 1}, bin spacing {sr / nfft:.2f} Hz")

# Q2: corpus WER uses the edit counts from the implementation laboratory.
assert word_error_counts("a b c d", "a b d e") == (2, 4)
assert corpus_wer([("hello world", "a b c d e")]) == 2.5
print("Q2 WER:", corpus_wer([("a b c d", "a b d e")]))

# Q3: greedy CTC collapse.
frames = ["h", "h", "-", "e", "-", "l", "l", "-", "l", "o", "o"]
out = [c for i, c in enumerate(frames) if c != "-" and (i == 0 or c != frames[i - 1])]
print("Q3 collapsed:", "".join(out))

# Q5: residual VQ bitrate and error per stage (random codebooks fitted greedily by k-means on residuals).
from sklearn.cluster import KMeans
print("Q5 bitrate:", 75 * 8 * 10, "bits/s")
X = rng.standard_normal((4000, 8)); resid = X.copy(); recon = np.zeros_like(X)
for stage in range(4):
    km = KMeans(64, n_init=1, random_state=stage).fit(resid); q = km.cluster_centers_[km.labels_]; recon += q; resid = X - recon
    print(f"Q5 after stage {stage + 1}: relative error {np.linalg.norm(resid) / np.linalg.norm(X):.3f}")
```

## Exercises

**Exercise 52.1.** What is the minimum number of frames for CTC to output "hello"?

*Solution.* Six frames: five letters plus one blank between the two l's, for example `h e l _ l o`.

**Exercise 52.2.** At 16 kHz, a 25 ms window and 10 ms hop give how many frames per second, and what frequency-bin spacing with a 512-point FFT?

*Solution.* There are 100 hops per second. The FFT bin spacing is $16000/512=31.25$ Hz, but the effective resolution is set by the 400-sample window, about 40 Hz, widened further by the Hann main lobe.

**Exercise 52.3.** Compute the WER of hypothesis "a b d e" against reference "a b c d".

*Solution.* One way is to delete c and insert e, which costs 2. Substituting c→d, d→e also costs 2. The minimum edit distance is 2, so WER is $`2/4=50\%`$.

**Exercise 52.4.** Why can an attention-based ASR model hallucinate text during silence, while CTC tends not to?

*Solution.* The decoder is a conditional language model that can keep generating plausible text when cross-attention finds nothing informative, since no constraint ties outputs to specific frames. CTC's per-frame outputs default to blank when the acoustics give no evidence for a label.

**Exercise 52.5.** For an all-pole model at $f_s=8$ kHz, a pole pair has radius 0.97 and angle $0.6$ radians. Find the formant frequency and bandwidth.

*Solution.* $F=0.6\times8000/(2\pi)\approx764$ Hz; $B=-(8000/\pi)\ln0.97\approx77.6$ Hz.

**Exercise 52.6.** Target and non-target verification scores are unit-variance Gaussians whose means differ by 3. What is the EER?

*Solution.* $\Phi(-1.5)\approx0.067$, or 6.7%.

**Exercise 52.7.** Show that SI-SDR is unchanged when the estimate is multiplied by a nonzero constant $c$.

*Solution.* The projection scales by $c$, $s_{\mathrm{target}}(c\hat s)=c\thinspace s_{\mathrm{target}}(\hat s)$, and so does the residual $c\hat s-c\thinspace s_{\mathrm{target}}$; the ratio of their squared norms is unchanged.

**Exercise 52.8.** Show that MVDR reduces to delay-and-sum when $R=\sigma^2I$.

*Solution.* $R^{-1}d/(d^HR^{-1}d)=\sigma^{-2}d/(\sigma^{-2}d^Hd)=d/M$, since every element of $d$ has unit modulus.

**Exercise 52.9.** An ASR service processes 640 ms of audio in 80 ms, but its first committed word arrives much later than 80 ms after the speaker starts. Its front end uses centred 25 ms windows, its encoder reads two extra 40 ms frames, and the service waits for a complete 640 ms chunk before executing. Explain what you would measure.

*Solution.* The ratio $80/640=0.125$ describes processing time per second of audio. The centred window needs roughly 12.5 ms of future audio around its timestamp, and the two future encoder frames contribute 80 ms of acoustic right context. The first call cannot start until the chunk buffer has filled. The future context may already be inside that chunk, so adding every latency number can double count it. Timestamp actual audio arrival, first compute, first partial text, first committed word and finalization. Compare the first committed word and revision rates when you shorten chunks or right context, using the same utterances for the WER comparison.

## Fundamentals and follow-up

### Sampling and frame timing

**Fundamentals.** An audio stream has 16,000 samples per second. How many samples are in a 25 ms window?

**Follow-up.** A frame length is 400 samples and the hop is 160. How many valid, unpadded frames fit in a one-second signal?

### Worked solutions

**Fundamentals.** The window lasts 0.025 seconds, so it contains $16000\cdot0.025=400$ samples.

**Follow-up.** The last possible window start is $16000-400=15600$. Starts are integer multiples of 160 beginning at zero. The largest multiplier is $\lfloor15600/160\rfloor=97$, giving 98 frames including the initial window.

## Further reading

Oppenheim and Schafer, *Discrete-Time Signal Processing* (2009). Jurafsky and Martin, *Speech and Language Processing* (3rd ed. draft), chapters on ASR and TTS. Graves et al., "Connectionist temporal classification" (ICML 2006). Graves, "Sequence transduction with recurrent neural networks" (2012). Chan et al., "Listen, attend and spell" (ICASSP 2016). Gulati et al., "Conformer" (Interspeech 2020). Park et al., "SpecAugment" (2019). Baevski et al., "wav2vec 2.0" (NeurIPS 2020). Hsu et al., "HuBERT" (2021). Radford et al., "Robust speech recognition via large-scale weak supervision" (Whisper, ICML 2023). Shen et al., "Tacotron 2" (2018). Ren et al., "FastSpeech 2" (2021). Kong et al., "HiFi-GAN" (2020). Zeghidour et al., "SoundStream" (2021). Défossez et al., "EnCodec" (2022). Wang et al., "VALL-E" (2023). Gong et al., "AST: Audio Spectrogram Transformer" (2021). Hannun, "Sequence modeling with CTC" (Distill, 2017). Rabiner and Schafer, *Theory and Applications of Digital Speech Processing* (2011). Makhoul, "Linear prediction: a tutorial review" (1975). de Cheveigné and Kawahara, "YIN" (2002). Griffin and Lim (1984). Mohri, Pereira and Riley, "Weighted finite-state transducers in speech recognition" (2002). Povey et al., lattice-free MMI (2016). Zeyer, Schlüter and Ney, "Why does CTC result in peaky behavior?" ([arXiv:2105.14849](https://arxiv.org/abs/2105.14849)). Kuang et al., pruned RNN-T ([arXiv:2206.13236](https://arxiv.org/abs/2206.13236)). Xu et al., token-and-duration transducer ([arXiv:2304.06795](https://arxiv.org/abs/2304.06795)). Yu et al., FastEmit ([arXiv:2010.11148](https://arxiv.org/abs/2010.11148)). Meng et al., internal LM estimation ([arXiv:2011.01991](https://arxiv.org/abs/2011.01991)). Variani et al., HAT ([arXiv:2003.07705](https://arxiv.org/abs/2003.07705)). Yao et al., Zipformer ([arXiv:2310.11230](https://arxiv.org/abs/2310.11230)). Chen et al., WavLM ([arXiv:2110.13900](https://arxiv.org/abs/2110.13900)). Chiu et al., BEST-RQ ([arXiv:2202.01855](https://arxiv.org/abs/2202.01855)). Koenecke et al., "Careless Whisper" ([arXiv:2402.08021](https://arxiv.org/abs/2402.08021)). Desplanques et al., ECAPA-TDNN ([arXiv:2005.07143](https://arxiv.org/abs/2005.07143)). Deng et al., ArcFace ([arXiv:1801.07698](https://arxiv.org/abs/1801.07698)). Luo and Mesgarani, Conv-TasNet ([arXiv:1809.07454](https://arxiv.org/abs/1809.07454)). Yu et al., permutation invariant training ([arXiv:1607.00325](https://arxiv.org/abs/1607.00325)); Kolbæk et al. ([arXiv:1703.06284](https://arxiv.org/abs/1703.06284)). Le Roux et al., "SDR – half-baked or well done?" ([arXiv:1811.02508](https://arxiv.org/abs/1811.02508)). Fujita et al., end-to-end neural diarization ([arXiv:1909.06247](https://arxiv.org/abs/1909.06247)). Srivastav et al., Open ASR Leaderboard ([arXiv:2510.06961](https://arxiv.org/abs/2510.06961)). Puvvada et al., Canary ([arXiv:2406.19674](https://arxiv.org/abs/2406.19674)). Jeffries et al., Moonshine ([arXiv:2410.15608](https://arxiv.org/abs/2410.15608)). Chu et al., Qwen2-Audio ([arXiv:2407.10759](https://arxiv.org/abs/2407.10759)); Kimi-Audio ([arXiv:2504.18425](https://arxiv.org/abs/2504.18425)); Xu et al., FireRedASR ([arXiv:2501.14350](https://arxiv.org/abs/2501.14350)).
