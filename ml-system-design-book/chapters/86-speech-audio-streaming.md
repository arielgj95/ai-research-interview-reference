# Real-time speech, audio, and streaming perception

A person stops speaking. The assistant still has to decide whether that was the end of the question or simply a pause. Respond too soon and the answer cuts the person off. Wait too long and the exchange feels slow even if recognition itself runs quickly.

A useful design follows a single utterance from the microphone to the words or audio the person hears back. Measure when the system has enough audio to act, when computation starts, and when its output is ready to use.

## Anatomy of a voice pipeline

A classic voice assistant is a cascade. On the device, a **wake-word detector** listens continuously for a trigger phrase. When triggered, audio streams to the server (or to an on-device recognizer), where **voice activity detection** tracks speech, **streaming automatic speech recognition** (ASR) produces partial and final transcripts, an **endpointer** decides when the user has finished, **natural-language understanding** or a language model interprets the request and produces a response (possibly calling tools), and **text-to-speech** (TTS) synthesizes the reply, which streams back and plays. Each stage adds latency, and the user perceives the **end-to-end** delay from the end of their speech to the start of the reply.

A latency budget makes the trade-offs explicit. If the target is about 800 ms from the end of speech to the first audio of the response, a plausible allocation is 200–300 ms for endpointing (the silence the system must observe before deciding the user is done), 50–100 ms for the final ASR result after the endpoint, 200–300 ms for understanding and generating the first part of the response (with streaming generation, the time to the first sentence), 100 ms for the first TTS audio chunk, and the remainder for network transfer and buffering. Endpointing is often the largest single term and the most delicate: wait too little and the system interrupts users who pause mid-sentence; wait too long and every turn feels slow.

Streaming at every stage is what makes the budget feasible: the recognizer transcribes while the user speaks, the language model starts generating as soon as the transcript is final (or speculatively from a stable partial), and synthesis starts on the first sentence while the rest is still being generated.

## Wake words, voice activity, and endpointing

**Wake-word detection** runs continuously on the device with a tiny model (a small convolutional or recurrent network over log-mel features, kilobytes to a few megabytes) at very low power, often on a dedicated low-power processor. Its metrics are the **false-reject rate** (missed wake words, frustrating users) and the **false-accept rate** per hour of audio (unintended activations, which are a privacy problem because they send audio to the cloud). The two trade off through the detection threshold; a second, larger verification model on the device or server reduces false accepts. Speaker verification can restrict activation to enrolled voices.

**Voice activity detection** (VAD) classifies each short frame (10–30 ms) as speech or non-speech. Energy-based detectors are cheap and fragile in noise; neural VAD models are robust. VAD gates downstream computation (no recognition on silence) and supports endpointing.

**Endpointing** decides when an utterance is complete. A simple endpointer declares the end after a fixed duration of non-speech (a **hangover** period); its trade-off is between **cut-offs** (ending while the user pauses mid-sentence) and **latency** (the hangover is added to every turn). Better endpointers use the recognizer's state and language: "set a timer for" is clearly incomplete, "what's the weather" is plausibly complete, so a model that predicts the end of the query from acoustic and linguistic features can end quickly after complete phrases and wait after incomplete ones. The laboratory measures the hangover trade-off.

### False accepts per hour, and why detectors are cascaded

A wake-word detector makes many decisions per hour of background audio, and its error budget is set per hour, not per decision. If it scores a sliding window $W$ times per hour and a background window exceeds the threshold $\theta$ with probability $q(\theta)$, false accepts arrive at a rate of about $Wq(\theta)$ per hour, a Poisson rate if the decisions are close to independent (overlapping windows are correlated, so in practice a refractory period merges triggers and $W$ is the number of effectively independent decisions). A target of one false accept in ten hours at ten decisions per second ($W=36{,}000$) needs $q(\theta)\approx2.8\times10^{-6}$, far in the tail of the negative score distribution; the threshold is therefore set from the tail measured on many hours of realistic background audio (television, conversation, music), and the false-reject rate is whatever the positive score distribution leaves above it. A **cascade** relaxes the trade-off: a cheap always-on first stage runs at a looser threshold with $a_1$ false accepts per hour, and a larger verifier, run only on its triggers, passes a fraction $b$ of false triggers, so the false-accept rate is $a_1b$ while the false-reject rate is $1-(1-r_1)(1-r_2)$, which is small when each stage is lenient.

The laboratory uses standard normal background scores, wake-word scores centred at 5.5 for the first stage and 4 for an independent verifier, and the target of 0.1 false accepts per hour. A single stage needs a threshold of 4.54 and rejects 16.9% of wake words. Cascades with the first stage at 10, 3 and 1 false accepts per hour, and the verifier's threshold chosen to bring the total to 0.1, reject 6.6%, 5.6% and 7.4%: the cascade cuts false rejects by about two-thirds at the same false-accept rate, with an optimum in the first stage's operating point. Simulating 1,000 hours of background decisions at the single-stage threshold gives 0.105 false accepts per hour with a variance of 0.100, as a Poisson count should. The gain depends on the verifier's errors being independent of the first stage's; a verifier that fails on the same confusable phrases (a word that sounds like the wake word) gives much less, so verifiers are trained on the first stage's false triggers and evaluated on them.

```python
import numpy as np
from scipy.stats import norm
# Wake-word false accepts per hour. A detector scores a sliding window 10 times per second (36,000 decisions
# per hour); for background audio the scores of decisions are treated as independent N(0, 1),
# and wake words score N(5.5, 1). False accepts per hour = 36,000 * P(score > theta) (a Poisson rate).
# Two-stage cascade: a cheap stage-1 detector, then an independent verifier (negatives N(0,1), positives N(4,1))
# on the stage-1 triggers only. (Real scores of overlapping windows are correlated; see the text.)
ww_rng = np.random.default_rng(8601)
W = 36_000
target = 0.1                                                     # one false accept per ten hours
th1 = norm.isf(target / W)
print(f"single stage: threshold {th1:.2f}, false accepts/hour {W * norm.sf(th1):.3f}, false rejects {norm.cdf(th1 - 5.5):.3f}")
for fa1 in [10.0, 3.0, 1.0]:                                     # stage-1 false accepts per hour
    t1 = norm.isf(fa1 / W); t2 = norm.isf(target / fa1)         # verifier passes target/fa1 of stage-1 negatives
    frr = 1 - norm.sf(t1 - 5.5) * norm.sf(t2 - 4)
    print(f"cascade, stage 1 at {fa1:4.1f} FA/hour (threshold {t1:.2f}), verifier threshold {t2:.2f}: "
          f"false accepts/hour {fa1 * norm.sf(t2):.3f}, false rejects {frr:.3f}")
# Check the Poisson rate by simulating 1,000 hours of background decisions at the single-stage threshold.
fa = [np.sum(ww_rng.standard_normal(W) > th1) for _ in range(1_000)]
print(f"simulated: {np.mean(fa):.3f} false accepts per hour, variance {np.var(fa):.3f} (Poisson: equal to the mean)")
```

### Choosing the endpoint hangover

The endpointing trade-off has an optimum that follows from the distribution of pauses. Suppose an utterance contains $k$ internal pauses with durations drawn from a distribution $F$ with density $f$, and the endpointer ends the turn after a silence of $h$ seconds. Every turn pays $h$ of latency, and the user is cut off if any internal pause exceeds $h$, which happens with probability $1-F(h)^k$ and costs the equivalent of $C$ seconds (the user repeats themselves). The expected cost

```math
J(h)=h+C\big(1-F(h)^k\big)
```

is minimized where $1=C\thinspace k\thinspace F(h)^{k-1}f(h)$: the hangover should grow until one more second of waiting saves less than one second's worth of cut-offs. With three pauses per utterance, log-normal pause durations of median 0.35 s and log-scale standard deviation 0.6, the laboratory finds an optimal hangover of 1.05 s when a cut-off costs 3 seconds (cut-off rate 0.098, simulated 0.098) and 1.39 s when it costs 10 seconds (cut-off rate 0.032); the expected costs are 1.34 and 1.71 s against 2.36 and 6.71 s with a fixed 0.5 s hangover. A fixed acoustic hangover is therefore either slow or rude, and this is the quantitative case for **learned endpointers** that also read the partial transcript and prosody: a pause after "set a timer for" is very likely internal, one after "for ten minutes" very likely final, so conditioning the pause distribution on whether the utterance seems complete lets the system use a short hangover when it is confident and a long one when it is not.

```python
import numpy as np
from scipy.stats import lognorm
from scipy.optimize import minimize_scalar
# Choosing the endpoint hangover h. Each utterance has k = 3 internal pauses with log-normal durations
# (median 0.35 s, log-sd 0.6). A silence longer than h ends the turn: every turn pays h of latency, and a
# pause longer than h cuts the user off, which costs C seconds-equivalent (a repeat). Expected cost
# J(h) = h + C (1 - F(h)^k), minimized where 1 = C k F(h)^(k-1) f(h).
ep_rng = np.random.default_rng(8602)
pause = lognorm(s=0.6, scale=0.35); k = 3
for C in [3.0, 10.0]:
    J = lambda h: h + C * (1 - pause.cdf(h)**k)
    h_star = minimize_scalar(J, bounds=(0.05, 5.0), method="bounded").x
    sims = pause.rvs(size=(200_000, k), random_state=ep_rng)
    cut = np.mean(sims.max(axis=1) > h_star)
    print(f"cutoff cost {C:4.1f} s: optimal hangover {h_star:.2f} s; cut-off rate {1 - pause.cdf(h_star)**k:.3f} "
          f"(simulated {cut:.3f}); expected cost {J(h_star):.2f} s vs {J(0.5):.2f} s at a fixed 0.5 s")
```

## Streaming speech recognition

Offline recognition sees the whole utterance and can use full bidirectional context; streaming recognition must emit text with bounded delay. The main model families for streaming are **CTC** (connectionist temporal classification), which predicts a label or blank per frame with conditional independence and is simple and fast; **RNN-Transducer** (RNN-T), which adds a prediction network over previous outputs and is the dominant streaming architecture in production; and **attention-based encoder–decoders** made streamable with chunked or monotonic attention (Chapter 52). Encoders are conformers or transformers with **limited right context**: each frame may attend to a bounded number of future frames (the **lookahead**), which improves accuracy at a latency cost equal to the lookahead. **Chunked processing** feeds audio in chunks (for example 160–640 ms) with cached state from previous chunks; larger chunks improve accuracy and throughput and increase latency.

**Partial results** are shown as the user speaks and revised as more audio arrives. Their **stability** matters for user experience (words that keep changing are distracting) and for downstream use (speculative processing of a partial transcript is wasted if it changes). Systems emit partials with stability scores and treat only stable prefixes as committed.

**Two-pass** designs run a fast streaming first pass for partials and a slower, more accurate second pass (rescoring with a larger model or bidirectional attention over the final utterance) at the endpoint, trading a little final latency for accuracy.

**Contextual biasing** improves recognition of words the general model rarely sees but the user likely says: their contacts' names, app names, song titles, product names, domain jargon. A biasing list (a trie of phrases) boosts matching hypotheses during decoding (shallow fusion with a contextual language model) or is encoded and attended to by the model; biasing must be bounded, since over-biasing produces false insertions of listed names.

**Speaker diarization** answers "who spoke when" in meetings and calls, by segmenting audio and clustering speaker embeddings, with online variants for live transcription. **Language identification** and **code-switching** (switching languages within an utterance) matter for multilingual users. **Punctuation and capitalization** restoration and **inverse text normalization** (turning "twenty five dollars" into `$25`) produce readable transcripts.

### Where streaming latency comes from

The latency of a word in a streaming recognizer, from the moment it is spoken to the moment it appears, decomposes into parts with different remedies. With a chunked encoder of chunk size $c$ and lookahead $l$, a word ending at a uniformly random time waits on average $c/2$ for its chunk to fill and then $l$ for the lookahead to arrive: this **algorithmic latency**, $c/2+l$ on average and up to $c+l$, is fixed by the architecture. The chunk must then be computed, adding the **compute latency**; if computing a chunk takes longer than the chunk lasts (a real-time factor above one), work accumulates and latency grows without bound, so capacity planning keeps the real-time factor well below one at peak load. Finally the model may **delay emission**: transducer models trained only for likelihood learn to wait for more context before emitting a word, which a regularizer such as FastEmit (Yu et al., 2020; Chapter 52 of the ML book) penalizes. The laboratory simulates a recognizer with 160 ms lookahead and 40 ms compute per chunk. With 320 ms chunks the mean word latency is 512 ms without emission regularization (mean extra delay 150 ms) and 401 ms with it (40 ms), against the decomposition's 510 and 400 ms; the 90th percentiles are 735 and 530 ms. Halving the chunk to 160 ms saves 80 ms on average, and doubling it to 640 ms costs 160 ms. The decomposition tells which knob to turn: emission delay is a training problem, the chunk and lookahead are an accuracy–latency trade-off fixed by the architecture, and compute latency is a capacity problem.

```python
import numpy as np
# Word emission latency of a chunked streaming recognizer. A word ends at a uniformly random time; audio
# is processed in chunks of c ms with l ms of lookahead, so the chunk containing the word's end can be
# encoded only when its end plus the lookahead has arrived; computing a chunk takes 40 ms; the model then
# emits the word after an extra delay (exponential, mean 150 ms without emission regularization, 40 ms with).
sl_rng = np.random.default_rng(8603)
n = 200_000
for c in [160, 320, 640]:
    for name, emit in [("no regularization", 150.0), ("with emission regularization", 40.0)]:
        end = sl_rng.uniform(0, 10_000, n)
        ready = (np.floor(end / c) + 1) * c + 160.0                 # chunk end + 160 ms lookahead
        lat = ready + 40.0 + sl_rng.exponential(emit, n) - end
        print(f"chunk {c:3d} ms, {name:29s}: mean latency {lat.mean():5.0f} ms "
              f"(c/2 + l + compute + emission = {c / 2 + 160 + 40 + emit:4.0f}), p90 {np.quantile(lat, 0.9):5.0f} ms")
```

### Size a stream by how often chunks arrive

A live captioner receives a new 40 ms block of audio every 40 ms. The recognizer uses 20 ms of future audio to decide the end of each block, and inference takes 18 ms per block on one worker. For the first block, audio from 0 to 40 ms must arrive, then the future context arrives at 60 ms. If the worker is free, that block can finish at 78 ms. Later blocks still become ready 40 ms apart, since each has the same look-ahead.

One stream offers $18/40=0.45$ of a worker's time in this simple model. Two such streams offer 0.90. If their blocks become ready together, the first finishes 18 ms after readiness and the second 36 ms after readiness, leaving 4 ms before the next pair. Three streams would require 54 ms of work every 40 ms. By the second round, 14 ms of work from the first round remains and the queue grows. Streaming quality can fall even when each individual call completes quickly in an isolated benchmark.

Adding look-ahead delays each result. Recomputing a wider window at every step may also increase compute, whereas reusing model state can keep the per-block cost lower. Measure both. For deployment, include audio decoding, network jitter and variable-duration inference before setting the admission limit. Check word stability and finalization delay as well as when the first partial words appear.

```python
ready = [60, 100, 140]
def completion_times(streams, per_block=18):
    worker_free = 0
    completions = []
    for block_ready in ready:
        for _ in range(streams):
            worker_free = max(worker_free, block_ready) + per_block
            completions.append(worker_free)
    return completions

assert completion_times(2) == [78, 96, 118, 136, 158, 176]
assert completion_times(3)[3] - ready[1] == 32
```

## Understanding and responding in a voice context

Understanding spoken requests differs from text. Transcripts contain recognition errors, disfluencies and no punctuation, so understanding models are trained on ASR outputs (or with ASR-error augmentation) and may consume the recognizer's N-best hypotheses or lattices rather than only the top transcript. Classic assistants used **intent classification and slot filling** (intent "set_timer", slot "duration = 5 minutes") feeding deterministic handlers; current assistants use language models that read the transcript and conversation, call tools, and produce responses, with the same safety and authorization principles as text agents (Chapter 92). Voice responses must be short and speakable: long lists, tables and links do not work in audio, so response generation is constrained for voice. **Confirmation** before consequential actions (sending money, messages, purchases) is essential, because recognition errors can turn a request into a different one.

## Speech synthesis

Text-to-speech converts text to audio, typically with an acoustic model producing a spectrogram or discrete audio tokens and a vocoder producing waveforms (Chapter 52). For streaming, synthesis proceeds sentence by sentence or in smaller chunks, and the time to the first audio chunk is the key latency metric. Quality is measured by naturalness ratings (mean opinion scores), intelligibility (word error rate when the synthesized speech is transcribed), and prosody appropriateness. Synthesis must handle text normalization (numbers, abbreviations, names in multiple languages) and pronunciation of rare names, often with lexicons. Voice cloning from a few seconds of audio enables personalization and impersonation, so cloning is restricted to consented voices and synthesized audio may carry watermarks.

## Full-duplex speech-to-speech systems

Recent systems replace the cascade with **speech-to-speech** models that take audio in and produce audio out, often with discrete audio tokens processed by a large language model (Chapter 52). They preserve paralinguistic information (tone, emotion, emphasis) that a transcript discards, reduce latency by removing stage boundaries, and support **full-duplex** interaction: listening while speaking, handling **barge-in** (the user interrupts, and the system stops talking and listens) and back-channels ("mm-hm"). They raise their own system issues: serving long-lived stateful sessions on accelerators, controlling and evaluating behaviour without a text transcript in the middle (transcripts are often still produced in parallel for logging, safety checks and tools), and applying safety filters to audio output before it plays. Cascades remain common where modularity, auditability and tool integration matter.

## Serving stateful streams

Streaming recognition holds per-stream state (encoder caches, decoder states, partial hypotheses) for the duration of an utterance or session, so serving differs from stateless request–response (Chapter 76). Streams must be **routed with affinity** to the server holding their state; a server failure loses the in-progress utterance, which is recovered by re-sending buffered audio to another server. **Batching across streams**: an accelerator processes chunks from many concurrent streams in one batch, which requires aligning their timing (each stream's next chunk arrives every chunk duration) and padding or packing variable-length work. The capacity unit is **concurrent streams** per accelerator at the latency target, and capacity planning uses Little's law (Chapter 69): concurrent streams equal session arrival rate times average session duration. **Backpressure** applies when servers are saturated: rather than letting queues grow (which adds latency to everyone), the system rejects or degrades new sessions (falling back to a smaller model or to on-device recognition).

Network conditions matter for real-time audio: packet loss, jitter and variable bandwidth. Clients send compressed audio (Opus) in small packets with sequence numbers; servers use **jitter buffers** to reorder packets and smooth timing, trading added delay for fewer gaps; lost packets are concealed or retransmitted. For speech-to-speech systems, the same applies in both directions.

### Sizing a jitter buffer

A jitter buffer turns variable network delay into a fixed playout delay $d$: a packet sent at time $s$ is played at $s+d$, and a packet whose network delay exceeds $d$ arrives too late and is lost to playback. The late-loss rate is therefore $P(\text{delay}>d)$, and choosing $d$ is choosing a quantile of the delay distribution: the 99th percentile for 1% late loss, which packet-loss concealment in the codec can hide. Because network delay is heavy-tailed and changes over time (congestion, a switch from Wi-Fi to cellular), a fixed $d$ is either too large most of the time or too small in bad periods. **Adaptive** buffers estimate the quantile from recent packets and change $d$ during silences, where the change is inaudible (Ramjee et al., 1994; Moon et al., 1998). The laboratory sends a packet every 20 ms over a path with 40 ms of base delay and log-normal jitter, degraded fourfold for 20 seconds of every minute. Static playout delays of 80, 120 and 200 ms lose 14.6%, 4.4% and 0.81% of packets, almost all of them in the degraded periods (39.5%, 12.9% and 2.4% there). An adaptive buffer set to the 99th percentile of the last 100 delays plus 5 ms loses 1.56% with a mean playout delay of 141 ms, 95 ms in good periods and 232 ms in degraded ones: it spends delay only when the network requires it. For a voice assistant the same delay adds directly to the latency budget of the "Anatomy" section, which is why speech-to-speech systems run over transports that let the client measure and report jitter.

```python
import numpy as np
# Jitter buffer. Packets every 20 ms; one-way delay = 40 ms + log-normal jitter (median 8 ms, log-sd 0.8);
# for 20 seconds in the middle of each minute the network degrades (jitter x4). A packet arriving after
# its playout time (send time + playout delay d) is lost to playback. Static buffers with fixed d versus
# an adaptive buffer that sets d to the 99th percentile of the last 100 packets' delays plus 5 ms.
jb_rng = np.random.default_rng(8604)
n = 30_000                                                        # 10 minutes of 20 ms packets
t = np.arange(n) * 20.0
bad = (t % 60_000 > 20_000) & (t % 60_000 < 40_000)
delay = 40.0 + np.exp(np.log(8.0) + 0.8 * jb_rng.standard_normal(n)) * np.where(bad, 4.0, 1.0)
for d in [60, 80, 120, 200]:
    print(f"static playout delay {d:3d} ms: late loss {np.mean(delay > d):.4f} (good periods {np.mean(delay[~bad] > d):.4f}, "
          f"degraded {np.mean(delay[bad] > d):.4f})")
d_ad = np.array([np.quantile(delay[max(0, i - 100):i], 0.99) + 5.0 if i >= 20 else 120.0 for i in range(n)])
print(f"adaptive (99th percentile of last 100 + 5 ms): mean playout delay {d_ad.mean():.0f} ms "
      f"(good {d_ad[~bad].mean():.0f}, degraded {d_ad[bad].mean():.0f}); late loss {np.mean(delay > d_ad):.4f}")
```

## On-device and cloud partitioning

Running recognition **on the device** eliminates network latency, works offline, keeps audio private, and saves server cost; it is limited by model size, power, and the difficulty of updating models. Modern phones run streaming recognizers of tens to hundreds of megabytes after quantization and pruning (Chapter 87). **Hybrid** designs recognize on device and fall back to the server for long or hard utterances, or run the server for accuracy when connected and the device when not; they must keep behaviour consistent across paths and handle arbitration (which result to trust). Personalization (contacts, frequently used phrases) is easier on device, where personal data already lives.

## Audio fingerprinting

Music recognition matches a short, noisy recording against a large catalogue. The classic approach (Wang, 2003) computes a spectrogram, finds **local peaks** (time–frequency points with more energy than their neighbourhood, which survive noise and compression), and forms **hashes** from pairs of peaks: the two frequencies and their time difference, anchored at the first peak's time. The catalogue is indexed by hash; a query's hashes are looked up, and a true match is recognized by many hash hits whose time offsets (catalogue time minus query time) agree, which a histogram of offsets detects. The method is robust to noise because only the strongest peaks are used and a match needs only a fraction of hashes to survive, and fast because lookups are exact hash matches. Learned audio embeddings extend matching to cover versions and humming. The laboratory implements the peak-pair method on synthetic audio.

### Practice reading a streaming latency trace

A recognizer reads 40 ms chunks and needs 20 ms of future audio before it can process the first chunk. On a stream starting at time zero, that chunk is ready at 60 ms if packets arrive on time. It spends 12 ms in the queue, then 18 ms in the recognizer. The first partial transcript can be ready at 90 ms, excluding transport. If the speaker finishes at 900 ms and endpoint detection waits for 250 ms of silence, the earliest endpoint decision is 1,150 ms. Suppose the observed trace then shows 30 ms to finalize, 120 ms for the response and 60 ms to emit the first synthesized audio packet. That packet is ready at 1,360 ms, or 460 ms after speech ends. This path is an example of serial stages. If some stages overlap, use their actual start and finish timestamps to find the critical path.

Add packet loss and a delayed final chunk to the trace. Check separately whether partial transcripts arrive on time and whether recognition loses words. On a cancellation, stop new work for that stream and release its decoder state once in-flight processing has relinquished it. Compare latency and recognition errors for each language and network condition. An acceptable average can conceal a slow or inaccurate slice.

## Evaluation

ASR is evaluated by **word error rate**, the minimum number of substitutions, deletions and insertions to turn the hypothesis into the reference, divided by the reference length, computed by edit distance. WER must be sliced by accent, language variety, age, noise conditions, device, and domain, since aggregate WER hides large disparities (Koenecke et al., 2020, found substantially higher error rates for Black speakers across commercial systems). Entity-level accuracy (contact names, numbers, product names) often matters more than overall WER. Latency metrics include **first-partial latency**, **final-result latency** after the end of speech, **endpointing latency** and **cut-off rate**, and end-to-end **response latency**. Wake-word systems report false rejects and false accepts per hour. TTS is evaluated by mean opinion score and intelligibility. Voice assistants are evaluated end to end by task completion and user satisfaction, since errors compound across stages.

### How certain is a WER, and is a difference real?

WER is a ratio of sums, total errors over total reference words, and its uncertainty is often understated by treating words as independent trials. Errors cluster within utterances (a noisy recording, an unfamiliar accent or a misheard name produces several errors at once), so the effective sample size is closer to the number of utterances than to the number of words. The defensible interval resamples **utterances** (Bisani and Ney, 2004): draw utterances with replacement, recompute total errors over total words, and take percentiles. Comparing two systems should use the same resampled utterances for both (a paired bootstrap), or a matched-pairs test on per-segment error counts (Gillick and Cox, 1989), since both systems find the same utterances hard. The laboratory draws test sets of 1,000 utterances of 3 to 30 words, each with its own error rate (mean 0.08). On one test set the WER is 0.0808; the naive word-level 95% interval is $\pm0.0042$, while the utterance bootstrap gives $[0.0725,0.0895]$, about twice as wide. Over 500 independent test sets the naive interval covers the true WER only 66.2% of the time, and the bootstrap interval 94% of the time over 100 test sets. A claimed improvement of "0.3 points of WER" on such a test set is therefore inside the noise unless a paired analysis shows otherwise, and test sets for slices (an accent, a noise condition) need enough utterances, not words, for the slice's interval to support a decision.

```python
import numpy as np
# Confidence intervals for WER. 1,000 test utterances with 3-30 words; each utterance has its own error
# rate (Beta-distributed, mean 0.08: noisy or accented utterances err much more), so errors cluster within
# utterances. WER = total errors / total reference words. Compare a naive interval that treats words as
# independent with an utterance-level bootstrap, and check both by repeating the test set 500 times.
wb_rng = np.random.default_rng(8605)
def wb_testset(n=1_000):
    L = wb_rng.integers(3, 31, n); r = wb_rng.beta(0.4, 4.6, n)
    return L, wb_rng.binomial(L, r), r
true_wer = 0.4 / 5.0
cover_naive = cover_boot = 0
for rep in range(500):
    L, E, _ = wb_testset()
    w = E.sum() / L.sum()
    h_naive = 1.96 * np.sqrt(w * (1 - w) / L.sum())
    if rep < 100:                                              # bootstrap is costlier; check on 100 test sets
        idx = wb_rng.integers(0, len(L), (1_000, len(L)))
        boots = E[idx].sum(1) / L[idx].sum(1); lo, hi = np.quantile(boots, [0.025, 0.975])
        cover_boot += lo <= true_wer <= hi
        if rep == 0: print(f"one test set: WER {w:.4f}; naive word-level 95% interval +/-{h_naive:.4f}; "
                           f"utterance bootstrap [{lo:.4f}, {hi:.4f}] (half-width {(hi - lo) / 2:.4f})")
    cover_naive += abs(w - true_wer) <= h_naive
print(f"coverage of the true WER {true_wer:.3f}: naive {cover_naive / 500:.3f} (500 test sets), bootstrap {cover_boot / 100:.2f} (100 test sets)")
```

## Privacy and safety

Audio is personal data: voices identify people, and recordings capture bystanders and private conversations. Designs minimize retention (process and discard, or keep only with explicit consent for improvement), prefer on-device processing, restrict human review of recordings to consenting users with strong access controls, and give users access to and deletion of their recordings (Chapter 97). False wake-word activations must be measured and minimized because they send unintended audio. Safety concerns include voice cloning and spoofing (anti-spoofing models detect synthetic speech in voice authentication), harmful content in generated speech (moderated as text before synthesis or by audio classifiers), and accessibility (systems should serve users with speech impairments, accents and atypical speech, which requires targeted data and evaluation).

### Research state, 2024–2026

Full-duplex speech models are the main change; the claims are taken from the papers' abstracts (checked 17 November 2026). Défossez et al. (2024, Moshi) cast spoken dialogue as speech-to-speech generation: a text language model backbone generates audio tokens from a neural codec's residual quantizer, models the system's own speech and the user's as parallel streams so that there are no explicit turns, and predicts time-aligned text tokens before the audio tokens ("inner monologue"); they report a theoretical latency of 160 ms and 200 ms in practice, against the several seconds of cascaded pipelines. Peng et al. (2025, FD-Bench) evaluate three open full-duplex systems (Moshi, Freeze-Omni and VITA-1.5) on 293 simulated conversations with 1,200 interruptions and find that all of them still fail to respond to interruptions under frequent disruptions and noise. The system implications are those of the "Full-duplex" section above: the endpointing and turn-taking decisions analysed in this chapter move inside the model, where they are harder to measure and tune, and evaluation must include interruption handling, backchannels and overlap, which WER and response latency do not capture.

## Worked design: a voice assistant

*Framing.* A voice assistant on phones and smart speakers answers questions and performs actions (timers, messages, music, smart-home control). Targets: wake-word false accepts under one per several hours; median response latency under one second from end of speech; WER under target on each major accent and noise condition; consequential actions confirmed.

*Architecture.* On device: wake-word detector on a low-power core, a verification model, on-device VAD, and an on-device streaming recognizer for common commands and offline use. In the cloud: a streaming RNN-T recognizer with contextual biasing from the user's contacts and media, returning stable partials; a learned endpointer combining acoustic and linguistic cues; a language model with tool access (calendar, messaging, music, smart home) behind an authorization layer requiring confirmation for sensitive actions; streaming TTS. Sessions are routed with affinity to recognition servers that batch many streams per accelerator.

*Latency.* The language model begins on stable partials speculatively, discarding work if the final transcript differs; TTS streams the first sentence while generation continues; common commands short-circuit to fast deterministic handlers.

*Evaluation and monitoring.* WER and entity accuracy by accent, device and noise; cut-off and latency distributions; false accepts per hour from opt-in audits; task completion; safety and privacy audits.

## Worked design: live captioning for video calls

*Framing.* Captions for multi-party calls with a few hundred milliseconds of delay, speaker attribution, and correct punctuation, in many languages.

*Architecture.* Each participant's audio is processed separately where possible (avoiding diarization of mixed audio), by streaming recognizers with chunked conformer encoders and short lookahead; partials are shown in a distinct style and finalized with punctuation; language identification selects the model; speaker labels come from the call's participant streams. Capacity is planned in concurrent streams; when overloaded, the system degrades to smaller models rather than delaying captions. Privacy: audio is processed in memory and not retained unless the meeting is recorded with consent.

## Implementation laboratory

The laboratory computes word error rate, measures the endpointing trade-off, and implements peak-pair audio fingerprinting.

```python
import numpy as np
rng = np.random.default_rng(18)

# 1. Word error rate by edit distance, with the breakdown into substitutions, deletions, insertions.
def wer(ref, hyp):
    r, h = ref.split(), hyp.split()
    D = np.zeros((len(r) + 1, len(h) + 1), int); D[:, 0] = range(len(r) + 1); D[0, :] = range(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    i, j, s, d, ins = len(r), len(h), 0, 0, 0
    while i > 0 or j > 0:                       # backtrace to count error types
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + (r[i - 1] != h[j - 1]):
            s += r[i - 1] != h[j - 1]; i, j = i - 1, j - 1
        elif i > 0 and D[i, j] == D[i - 1, j] + 1: d += 1; i -= 1
        else: ins += 1; j -= 1
    return D[-1, -1] / len(r), s, d, ins
for ref, hyp in [("set a timer for twenty minutes", "set a timer for twenty minutes"),
                 ("call anna on her mobile", "call ana on a mobile phone"),
                 ("play the next song", "play next song please")]:
    w, s, d, i = wer(ref, hyp)
    print(f"WER {w:.2f} (sub {s}, del {d}, ins {i}): {hyp!r}")
```

```python
# 2. Endpointing: users pause mid-utterance; a fixed silence hangover trades cut-offs against latency.
n = 20_000
n_pauses = rng.poisson(1.2, n)                                   # internal pauses per utterance
max_pause = np.array([rng.lognormal(np.log(0.35), 0.5, k).max() if k else 0.0 for k in n_pauses])
for hangover in [0.3, 0.5, 0.7, 1.0]:
    cut_off = np.mean(max_pause > hangover)                       # an internal pause longer than the hangover ends the turn early
    print(f"hangover {hangover:.1f} s: cut-off rate {cut_off:.3f}, added latency per turn {hangover:.1f} s")
# A semantic endpointer that knows whether the phrase is complete can use a short hangover after
# complete phrases and a long one after incomplete ones.
complete_prob_at_pause = 0.1                                      # most internal pauses happen in incomplete phrases
semantic_cutoff = np.mean(max_pause > np.where(rng.random(n) < complete_prob_at_pause, 0.3, 1.0))
print(f"semantic endpointer: cut-off rate {semantic_cutoff:.3f} with 0.3 s added latency after complete phrases")
```

```python
# 3. Audio fingerprinting with spectrogram peak pairs (Wang, 2003) on synthetic "songs".
sr = 8000
def song(seed, seconds=20):
    r = np.random.default_rng(seed); t = np.arange(seconds * sr) / sr; x = np.zeros_like(t)
    for start in np.arange(0, seconds, 0.25):                     # a sequence of tones
        f = r.choice([220, 247, 262, 294, 330, 349, 392, 440, 494, 523, 587, 659])
        seg = (t >= start) & (t < start + 0.25)
        x[seg] += np.sin(2 * np.pi * f * t[seg]) + 0.5 * np.sin(2 * np.pi * 2 * f * t[seg])
    return x
def spectrogram(x, n=512, hop=256):
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::hop] * np.hanning(n)
    return np.abs(np.fft.rfft(frames, axis=1))
def peaks(S, per_frame=3):
    out = []
    for t in range(S.shape[0]):
        for f in np.argsort(-S[t])[:per_frame]:
            if S[t, f] >= S[max(0, t - 2):t + 3, max(0, f - 3):f + 4].max(): out.append((t, f))
    return out
def hashes(pk, fan=5, max_dt=30):
    pk = sorted(pk); out = []
    for i, (t1, f1) in enumerate(pk):
        for t2, f2 in pk[i + 1:i + 1 + fan]:
            if 0 < t2 - t1 <= max_dt: out.append(((f1, f2, t2 - t1), t1))
    return out
catalogue = {}
for song_id in range(30):
    for h, t in hashes(peaks(spectrogram(song(song_id)))):
        catalogue.setdefault(h, []).append((song_id, t))
def identify(clip):
    votes = {}
    for h, t in hashes(peaks(spectrogram(clip))):
        for song_id, t_cat in catalogue.get(h, []):
            votes[(song_id, t_cat - t)] = votes.get((song_id, t_cat - t), 0) + 1
    (best, offset), count = max(votes.items(), key=lambda kv: kv[1])
    return best, count
correct = 0
for trial in range(20):
    sid = int(rng.integers(30)); start = int(rng.integers(0, 12 * sr))
    clip = song(sid)[start:start + 5 * sr]
    clip = clip + rng.normal(0, 1.0, len(clip))                    # heavy noise (SNR around 0 dB)
    found, votes = identify(clip)
    correct += found == sid
print(f"identified {correct} of 20 noisy 5-second clips among 30 songs")
```

The WER examples show how substitutions, deletions and insertions combine; the second hypothesis has a WER of 0.6 although its meaning is mostly preserved, which is why entity accuracy and task success complement WER. The endpointing experiment quantifies the trade-off: a 0.3 s hangover cuts off 52% of utterances in this simulation (where users pause about once per utterance), 0.7 s still cuts off 9.5%, and 1.0 s brings cut-offs to 2.4% at the cost of a full second per turn; an endpointer that knows whether the phrase is complete, modelled here crudely as using 0.3 s after complete phrases and 1.0 s otherwise, cuts off 7.6% while answering complete phrases quickly. The fingerprinting experiment identifies 17 of 20 five-second clips with noise as loud as the music (about 0 dB signal-to-noise ratio) among 30 songs by voting over hash matches with consistent time offsets; the misses are clips where noise displaced most of the true peaks, which longer clips or more peaks per frame reduce.

## Interview questions with model answers

**"Where does the latency of a voice assistant come from?"** Endpointing (the silence waited before deciding the user is done), final recognition, understanding and generation to the first sentence, the first TTS chunk, and network and buffering; endpointing is often the largest and is reduced with semantic endpointers, while streaming at every stage overlaps the rest.

**"How do you serve streaming ASR for millions of concurrent users?"** Stateful streams with affinity routing, batching of chunks across many streams per accelerator, capacity planned in concurrent streams via Little's law, backpressure that degrades or rejects new sessions under overload, and recovery by re-sending buffered audio on server failure.

**"How do you improve recognition of contact names?"** Contextual biasing with the user's contact list during decoding, bounded to avoid false insertions; personalization on device; evaluation on entity accuracy.

**"How do you evaluate an ASR system fairly?"** WER and entity accuracy sliced by accent, dialect, age, noise and device, with targeted data collection for underperforming groups.

**"How does music recognition work at scale?"** Spectrogram peak pairs hashed with their time difference, an inverted index from hashes to songs and times, and voting for consistent time offsets.

## Hard interview questions with worked answers

**Q1 (endpointing). "Users complain the assistant cuts them off, and the team proposes increasing the silence threshold from 500 to 900 ms. What is the cost, and what do you propose instead?"** Every turn gets 400 ms slower, a large fraction of the latency budget, for all users to help those who pause. Instead, train an endpointer that predicts utterance completion from acoustic cues (falling intonation, filled pauses) and the partial transcript (syntactically incomplete phrases), with a short hangover after likely-complete phrases and a longer one otherwise; personalize for users who pause often; and allow "keep listening" recovery when a cut-off is detected (the user continues speaking immediately). Evaluate on cut-off rate and latency distributions.

**Q2 (capacity). "A captioning service expects 2 million concurrent streams at peak. One accelerator handles 400 streams at the latency target. Plan capacity and failure handling."** At 400 per accelerator, 5,000 accelerators are needed at peak, plus headroom (say 30%) and redundancy across zones (survive one of three, so 1.5 times), roughly 9,750. Streams have affinity, so a failed accelerator loses 400 in-progress utterances; clients buffer the last few seconds of audio and re-send to a new server, which resumes with a short gap. Under overload, new sessions get a smaller model or on-device captions rather than queueing. Batching across streams must be tuned so the per-chunk latency stays within budget at full load.

**Q3 (cascade versus end-to-end). "Should the assistant move to a single speech-to-speech model?"** It lowers latency, preserves tone and supports interruptions naturally, but makes tool use, auditing, safety filtering and debugging harder, because there is no explicit transcript between stages; it also needs long-lived accelerator sessions. A practical path keeps a parallel transcript for logging, safety and tools, uses the end-to-end model for conversational responses, and keeps deterministic handlers for actions, measured on latency, task success and safety.

**Q4 (wake word). "Product wants the false-reject rate of the wake word halved without more false accepts. The model team says the detector is already at its limit."** At a fixed false-accept rate per hour, a single detector's false-reject rate is set by how far into the background score tail the threshold must sit, so a better single model is one route but not the only one. A cascade lets a cheap always-on first stage run at a looser threshold (several false accepts per hour) and a larger verifier, run only on those triggers, remove most of them; the combined false-accept rate is the product, and the false-reject rate is that of two lenient stages. In this chapter's laboratory the same 0.1 false accepts per hour went with 16.9% false rejects for one stage and 5.6% for a cascade. The gain requires the verifier's errors to be independent of the first stage's, so train it on the first stage's false triggers, measure false accepts on many hours of realistic background audio, and count triggers with a refractory period so that one event is not counted many times.

**Q5 (WER claim). "A new recognizer lowers WER from 8.1% to 7.8% on our 1,000-utterance test set. Ship it?"** Not on that number alone. Errors cluster within utterances, so the uncertainty of a WER is governed by the number of utterances; on a test set like this chapter's laboratory, the utterance-bootstrap 95% interval of a single WER is about $\pm0.85$ points, twice the naive word-level width, and a 0.3-point difference may be noise. Compute a paired bootstrap of the difference over utterances (both systems on the same resampled sets) or a matched-pairs test, look at the slices that matter (accents, noise, names), and check entity accuracy and task success, since a WER change concentrated in filler words does not change outcomes.

## Exercises

**Exercise 86.1.** A reference has 12 words; the hypothesis has 2 substitutions, 1 deletion and 2 insertions. What is the WER?

*Solution.* $(2+1+2)/12\approx0.42$.

**Exercise 86.2.** Average voice sessions last 40 seconds and 50,000 sessions start per second at peak. How many concurrent streams must be served?

*Solution.* By Little's law, $50{,}000\times40=2{,}000{,}000$.

**Exercise 86.3.** A streaming encoder uses 320 ms chunks and 160 ms of lookahead. What is the minimum algorithmic latency before a word at the start of a chunk can be emitted?

*Solution.* The chunk must be complete and its lookahead available: up to 320 + 160 = 480 ms for audio at the start of the chunk, plus computation.

**Exercise 86.4.** Why does a wake-word system report false accepts per hour rather than a false-positive rate per frame?

*Solution.* Users experience activations over time; a per-frame rate is uninterpretable because there are hundreds of thousands of frames per hour, and the operating point is chosen by acceptable activations per day.

**Exercise 86.5.** A detector makes 20 decisions per second; the target is one false accept per 24 hours. What per-decision false-positive probability is allowed, and what if a verifier passes 2% of first-stage false triggers?

*Solution.* $20\times86{,}400=1{,}728{,}000$ decisions per day, so $q\approx5.8\times10^{-7}$. With the verifier, the first stage may produce 50 false triggers a day, $q\approx2.9\times10^{-5}$, fifty times looser.

**Exercise 86.6.** A streaming recognizer uses 480 ms chunks, 240 ms lookahead, 60 ms compute per chunk and has a mean emission delay of 100 ms. Estimate the mean word latency and the effect of halving the chunk.

*Solution.* $240+240+60+100=640$ ms. Halving the chunk saves $120$ ms on average (to 520 ms), provided the compute per chunk does not exceed the new chunk length.

## Fundamentals and follow-up

### Chunked audio latency

**Fundamentals.** An audio model waits for a complete 40 ms chunk. A sound begins at the start of the chunk. How much acquisition delay passes before that chunk is ready?

**Follow-up.** A decoder also needs 20 ms of future audio after the chunk. Compare the earliest possible output with a causal decoder, and propose what to measure.

### Worked solutions

**Fundamentals.** The model waits 40 ms for the full input chunk. Computation, transport and buffering can add latency later.

**Follow-up.** From the start of the chunk, the earliest input-ready times are 60 ms with lookahead and 40 ms for the causal decoder. Measure end-to-end latency and quality on the same streaming traces. Include partial-output stability and boundary errors, since earlier output is useful only if it remains intelligible and correct.

## Further reading

Alex Graves, "Sequence transduction with recurrent neural networks" (2012), introduces RNN-T; Yanzhang He et al., "Streaming end-to-end speech recognition for mobile devices" (ICASSP 2019); Anmol Gulati et al., "Conformer" (Interspeech 2020); Tara Sainath et al., "Two-pass end-to-end speech recognition" (2019). Shuo-Yiin Chang et al., "Joint endpointing and decoding with end-to-end models" (ICASSP 2019). Golan Pundak et al., "Deep context: end-to-end contextual speech recognition" (2018). Avery Wang, "An industrial-strength audio search algorithm" (ISMIR 2003). Allison Koenecke et al., "Racial disparities in automated speech recognition" (PNAS 2020). Alexandre Défossez et al., "Moshi: a speech-text foundation model for real-time dialogue" (2024). Chapter 52 develops the speech models. Jiahui Yu et al., "FastEmit: low-latency streaming ASR with sequence-level emission regularization" (ICASSP 2021). Maximilian Bisani and Hermann Ney, "Bootstrap estimates for confidence intervals in ASR performance evaluation" (ICASSP 2004); Laurence Gillick and Stephen Cox, "Some statistical issues in the comparison of speech recognition algorithms" (ICASSP 1989). Ramachandran Ramjee et al., "Adaptive playout mechanisms for packetized audio applications in wide-area networks" (INFOCOM 1994). Alexandre Défossez et al., "Moshi: a speech-text foundation model for real-time dialogue" (2024); Yizhou Peng et al., "FD-Bench" (2025).

**Primary course material (Appendix E).** [D01: Machine Learning Systems, Volume I: Introduction to Machine Learning Systems](source:D01).
