# Speech and audio generation with language models: codecs, tokenizers, synthesis and full-duplex dialogue

A speech generator has two jobs. It must decide how an utterance should sound, including the words, pace and intonation. Then it must produce a waveform that a loudspeaker can play. A voice assistant has a third job. It must hear the person while it is speaking, notice an interruption and stop in time. A model can sound natural in a recorded sentence and still be awkward to talk to, because it starts too late or talks over the user.

This chapter starts with one short sentence and follows it from text to sound. Then we look at each part more closely. How does a waveform become a short sequence of numbers? How is text matched to speech? How can the sound start before the whole reply is ready? How do we decide that the user has finished? At the end we measure quality, protect against misuse, and design a voice assistant with numbers.

You need no knowledge of signal processing. Chapter 16 explains the transformer, Chapter 24 flow matching, and Chapter 52 speech recognition. Where we use a result from there, we repeat it in a sentence.

```python
import math
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score
rng = np.random.default_rng(159)
```

## One sentence from text to sound

Suppose an assistant must say “Dr. Lee arrives at 4.” Before the details, let us walk through the whole path once.

The first step makes the text speakable. This is **text normalisation**. “Dr.” becomes “doctor” and “4” becomes “four”. The right choice depends on the context. In “12 Elm Dr.” the same letters mean “drive”, and “1999” is read differently as a year and as a number of dollars.

The second step finds the pronunciation. A **phoneme** is a sound unit that can distinguish words, as the first sounds of “pin” and “bin” do. A dictionary or a small model, called **grapheme-to-phoneme** conversion, turns letters into phonemes. Many recent systems skip this step and learn from letters. They then make more mistakes with rare names, because the spelling of a name does not tell the model how to say it.

The third step plans the sound. For each phoneme somebody or something must decide how long it lasts, how high the voice is and how loud. Together this is the **prosody**. The words are the same in “Dr. Lee arrives at FOUR” and “DR. LEE arrives at four”, but they answer different questions.

The fourth step creates the waveform. Suppose the sentence lasts 2 seconds. At 24,000 numbers per second, that is 48,000 numbers. A language model would have to make 48,000 decisions one after the other. So almost every system first generates a much shorter description. With 12.5 steps per second, 2 seconds need only 25 steps. A second network, the **decoder** or **vocoder**, then fills in the 48,000 numbers.

This gives the basic plan of the chapter: *text → short description → waveform*. The systems differ in what the short description is, and in how it is generated.

## Representing audio for generation

### Samples and frames

A **sample** is a measurement of the waveform at one instant. At 24 kHz there are 24,000 measurements per second for one audio channel. A **frame** groups information from several adjacent samples. If the encoder advances by 320 samples per frame, then it emits $24{,}000/320=75$ frames each second. If it advances by 1,920 samples, it emits 12.5 frames per second, and one frame covers $1000/12.5=80$ ms.

The frame rate decides how much work the generator has. It also decides the shortest possible waiting time, because a frame can only be encoded when all its samples have arrived. We will meet both effects again.

### The mel spectrogram

One short description is a **mel spectrogram**. Take a short window of samples, for example 25 ms. Measure how much energy it has in each frequency band. Move on by, say, 10 ms and repeat. The result is a table: one column per time step, one row per band.

The bands are narrow at low frequencies and wide at high frequencies, because hearing works in a similar way. The mel scale expresses this with the formula $m=2595\log_{10}(1+f/700)$, where $f$ is the frequency in hertz. From 100 to 200 Hz the scale moves by about 133 mel. From 5,000 to 5,100 Hz it moves by only about 20 mel. So the same step of 100 Hz gets much more room at the bottom. Finally we take the logarithm of the energies, which compresses the huge range between a whisper and a shout. Chapter 52 derives the calculation in detail.

Something is lost here. The table says *how much* energy a band has, but not the **phase**, that is, at which point of its cycle each wave starts. A cosine and a sine of the same frequency have the same energy and different samples. So many waveforms fit the same table, and the vocoder has to find one that sounds right.

### Residual vector quantisation by hand

A **neural audio codec** does not use fixed bands. It learns an encoder and a decoder together. The encoder turns each frame into a vector, the **latent**. To store or predict this vector we want a whole number instead of many decimal numbers. A **codebook** is a list of vectors that encoder and decoder both know. We choose the nearest entry and send its position in the list. This is **vector quantisation**.

One list is too coarse, and a longer list soon becomes too long. **Residual vector quantisation** (RVQ) uses several short lists. Each one describes the error that the lists before it have left.

Here is a complete example with vectors of two numbers. The latent is $(3.2,-1.1)$. The two books are:

| Index | Book 1 | Book 2 |
|---|---|---|
| 0 | (3, −1) | (0.25, 0) |
| 1 | (−3, 1) | (−0.25, 0) |
| 2 | (0, 3) | (0, 0.25) |
| 3 | (0, −3) | (0, −0.25) |

In book 1 the nearest entry is index 0, the vector (3, −1). We subtract it: $(3.2,-1.1)-(3,-1)=(0.2,-0.1)$. This is the **residual**, the part that is still missing. Now we look for the residual in book 2. The squared distance to index 0 is $0.05^2+0.1^2=0.0125$. The distance to index 3 is $0.2^2+0.15^2=0.0625$. Indices 1 and 2 are farther away. So we choose index 0 again.

We send the two numbers 0 and 0. The decoder adds the two vectors: $(3,-1)+(0.25,0)=(3.25,-1)$. The squared error was $3.2^2+1.1^2=11.45$ before the first book, 0.05 after it and 0.0125 after the second. Note the order. The first book gives the coarse picture and later books the details.

Why not one big list? Two books with 4 entries can form $4\cdot4=16$ different sums. Eight books with 1,024 entries can form $1{,}024^8=2^{80}$ sums, but we store only $8\cdot1{,}024=8{,}192$ vectors. The price is that the sums are not free: they always combine the same short lists.

### Bits per second

A position in a list of 1,024 entries needs 10 bits, because $2^{10}=1{,}024$. Eight such books at 75 frames per second give $75\cdot8\cdot10=6{,}000$ bits per second. Eight books with 2,048 entries, so 11 bits, at 12.5 frames per second give $12.5\cdot8\cdot11=1{,}100$ bits per second. For comparison, the raw waveform with 16 bits per sample has $24{,}000\cdot16=384{,}000$ bits per second. These numbers assume a fixed number of bits per index and leave out the headers of network packets. [SoundStream](https://arxiv.org/abs/2107.03312) introduced this design for learned audio codecs.

The next program trains books on artificial latent vectors. The error is measured on frames that were not used for training. With one book, 0.44 of the energy is missing, with two 0.25, with four 0.10 and with eight 0.02. This shows only that later books help. Whether real audio *sounds* good must be tested with listeners.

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

### Inside a neural codec: the network

Three well-known codecs, SoundStream, EnCodec and DAC, have the same outline. The encoder is a stack of **convolutions**. A convolution computes each output from a few neighbouring inputs. Some of them have a **stride**: they move forward by several positions at a time and so shorten the sequence. Strides of 2, 4, 5 and 8 shorten it by $2\cdot4\cdot5\cdot8=320$ in total. At 24 kHz this gives the 75 frames per second from above. The quantiser sits in the middle, and the decoder makes the sequence longer again in the reverse order. In papers this encoder and decoder are called SEANet.

For live audio the convolutions must be **causal**. An ordinary convolution of width 3 computes output $t$ from inputs $t-1$, $t$ and $t+1$. It has to wait for the next input. A causal one uses $t-2$, $t-1$ and $t$ and never waits. The delay is then only the length of one frame. Mimi, the codec of the dialogue model Moshi, also has transformer layers next to the quantiser. It works with 12.5 frames per second and therefore has a delay of 80 ms.

### Why a simple error makes the sound dull

How do we train the decoder? The obvious idea is to compare its output with the real waveform and minimise the squared error. The result sounds muffled. A tiny example shows why.

Suppose the codes do not tell the decoder whether a sample was $+1$ or $-1$. Both happen equally often. If the decoder answers $+1$, the squared error is 0 half of the time and 4 the other half, on average 2. If it answers 0, the error is always 1. So 0 is the best answer, although a real sample is never 0. In a waveform this means that every detail the codes do not fix is averaged away. The absolute error does not help either: every answer between $-1$ and $+1$ costs 1 on average, so nothing pushes the decoder towards a real value.

A **discriminator** solves this problem. It is a second network that learns to tell real audio from generated audio. The answer 0 would be recognised at once. The decoder is therefore rewarded for choosing one plausible detail instead of the average of all.

Different discriminators look at different things. The *multi-period* discriminator writes the waveform into rows of 2, 3, 5, 7 or 11 samples. A repetition with that period then becomes a vertical line, which a 2D convolution can see easily. The *multi-scale* discriminator looks at slower and slower versions of the waveform. The *STFT* discriminator looks at spectrograms, with phase, for several window lengths. Short windows show when something happens, long windows show at which frequency.

The full training loss of the decoder has four parts. The first is a spectral loss: the absolute difference between log-mel spectrograms, for several window lengths. The second is the adversarial loss from the discriminators. The third is **feature matching**: inside the discriminator, the numbers for generated and real audio should be similar. This gives a useful direction even when the discriminator is far better than the decoder. The fourth part trains the quantiser.

### How a codebook dies

Chapter 22 derives how a network can be trained although “choose the nearest entry” has no useful derivative. The entries themselves are often not moved by gradients but set to a running average of the frames that choose them (EMA). For both variants we need one consequence. A codebook entry moves only when some frame chooses it. An entry that starts far away from all data is never chosen, so it never moves, so it is never chosen. It is dead. If many entries die, we pay for 10 bits and use perhaps 7. This is **codebook collapse**.

To notice it, we count how often each entry is used. Let $p_k$ be the share of frames that choose entry $k$. The **perplexity** is

```math
\exp\Bigl(-\sum_k p_k\log p_k\Bigr).
```

It is the *effective* number of entries. Four entries used equally often give exactly 4. Shares of 0.6, 0.3 and 0.1, with a fourth entry never used, give $-\sum_kp_k\log p_k=0.306+0.361+0.230=0.898$ and $e^{0.898}\approx2.45$. So this book of four works like a book of about two and a half.

There are four common remedies. Start the entries at real data points, for example with k-means on the first batch. Move entries that have not been used for a while to randomly chosen current frames. Compare vectors in a space with fewer dimensions and after scaling them to length one, as DAC does. And watch the perplexity of every book during training.

Codecs also use **quantiser dropout**. In each training step a random number of books is active, sometimes only the first two, sometimes all eight. The decoder learns to work with any number. One trained codec then offers several bitrates: to save bandwidth, you simply leave out the last books.

### Finite scalar quantisation

There is a way to avoid the codebook altogether. **Finite scalar quantisation** (FSQ) reduces the latent to a few numbers, limits each to a range and rounds it. With 4 numbers and 4 allowed values each there are $4^4=256$ combinations. The combination is the code. For example, the allowed values are $-1,-1/3,1/3,1$. The vector $(0.8,-0.2,0.1,-0.9)$ is rounded to $(1,-1/3,1/3,-1)$. No entry has to be learned, so none can die. The disadvantage is that the grid is fixed. It cannot put more points where there are more data. Only the encoder can learn to spread its outputs over the grid.

The program compares both. The 256 entries of the learned book start badly on purpose, in a small clump outside the data.

| Method | Entries used | Perplexity | Relative error |
|---|---|---|---|
| Learned book, no restarts | 147 | 84.1 | 0.255 |
| Learned book, dead entries moved every 50 steps | 212 | 119.1 | 0.180 |
| FSQ with a random projection | 140 | 44.2 | not comparable |

Do not read the last line as a defeat of FSQ. The projection in front of it is random and not trained. A trained encoder would use the grid better.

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

### Semantic tokens: what is said

The codes of a codec are made to rebuild the sound. They store the words, the voice, the room and the noise together. For planning a sentence another description is better, one that mainly contains *what* is said.

Such a description comes from self-supervised speech models such as HuBERT. They learn from audio without transcripts. We take their internal vectors, one per 20 ms, and group them with k-means into, for example, 100 groups. The number of the group is the **semantic token**. (In speech, “semantic” is a generous word. The tokens are close to phonemes, not to meanings.)

Do these tokens still reveal the speaker? A measure for this is the **normalised mutual information** (NMI). It is 0 if the token tells nothing about the speaker and 1 if each determines the other. In the program we build artificial vectors from a phoneme part, a smaller speaker part and noise. The NMI with the phonemes is 0.90 and with the speakers 0.18. Now we subtract from every vector the mean vector of its speaker. What all vectors of a speaker have in common disappears. The value for the speaker falls to 0.01 and the value for the phonemes stays at 0.90. This is the idea behind voice conversion, which we meet later.

Some codecs combine both kinds. During training, their *first* codebook is pushed to predict the vectors of a self-supervised model. SpeechTokenizer and Mimi work like this. The first book then carries the content and the other books carry the sound.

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

### How HuBERT makes its own targets

HuBERT is trained like a word-guessing game. Parts of the audio are hidden, and a transformer has to guess from the rest what was there. But what exactly should it guess? For text the answer would be the hidden word. For audio there are no words.

So the authors create labels. In the first round they compute simple spectral features (MFCCs, see Chapter 52) for every frame and form 100 groups. The label is the group number. The model hides stretches of audio and predicts the group numbers there. For this it compares its output vector with one learned vector per group by the cosine and applies the usual cross-entropy (Chapter 33). After training, the internal vectors of the model are better than the simple features. In the second round they group these vectors into 500 groups and train a new model on the new labels.

Why does this not go in circles? The labels are noisy, but a hidden stretch can only be guessed from its context. What can be guessed from context is mainly the speech sound that fits there, and not the random noise. So the vectors become cleaner than the labels.

When you use such tokens you make three choices. The *layer*: middle layers contain much about the sounds and less about the speaker. The *number of groups*: from about 50 to 2,000, and more groups keep more of the sound. The *rate*: HuBERT gives 50 tokens per second. Often repeated tokens are merged, so “7 7 7 3 3” becomes “7 3”. The sequence is shorter, but the information how long each sound lasted is gone, and another model has to supply it.

### Vocoders

A **vocoder** turns a mel spectrogram, or a similar frame-wise description, into a waveform.

**HiFi-GAN** lengthens the sequence step by step with learned convolutions until there is one value per sample. It is trained with the multi-period and multi-scale discriminators, with a mel loss of weight 45 and with feature matching of weight 2. It is fast. It works best for voices and recording conditions like those in its training data.

**BigVGAN** was built for unknown voices and conditions. It is larger and uses the function $x+\frac{1}{\alpha}\sin^2(\alpha x)$ between the layers, where $\alpha$ is learned. It is called **Snake**. This function contains a wave, so the network finds it easier to produce waves. There is a danger. Any curved function creates new, higher frequencies. A frequency above half of the sampling rate cannot be represented and appears as a wrong lower one. This is **aliasing**. For example, 13 kHz sampled at 24 kHz looks like $24-13=11$ kHz. BigVGAN therefore increases the rate before the function, filters afterwards and then reduces the rate again.

**Vocos** goes another way. It predicts for each frame the strength and the phase of each frequency and leaves the rest to the inverse Fourier transform, which is exact and very fast. The hard part is the phase. It is an angle, so $359^\circ$ and $1^\circ$ are close together, although the numbers are far apart. Vocos predicts two numbers and uses them as the direction of a point on a circle. Then there is no jump.

If you hear a fault, its sound points to the cause. A metallic sound suggests wrong phases, a buzz suggests aliasing, and soft, washed-out “t” and “k” sounds suggest that the analysis window is too long.

### Tokens or continuous vectors?

Rounding to codes loses information. Could a language model predict the latent vectors directly? The problem is the one with $+1$ and $-1$ again. If the model predicts one vector and we train with squared error, it learns the average of all possible continuations, and the average sounds like nothing.

The way out is to let the model *sample* the vector. A large transformer reads the past and produces one summary vector per frame. A small network takes this summary and random noise and produces the next latent, as a small diffusion or flow model. With different noise you get different, but sharp, continuations. [Continuous Audio Language Models](https://arxiv.org/abs/2509.06926) (2025) uses a consistency model as the small network, which needs very few steps. Its authors report better quality at lower cost than their version with codes.

Both ways are in use. Codes give ordinary probabilities, so temperature, nucleus sampling and the training loss of a language model work without change. Continuous vectors avoid the loss from rounding and need only one prediction per frame instead of eight or sixteen, but sampling and guidance must be designed anew.

## Generation paradigms

### Language models over audio tokens

If audio is a sequence of whole numbers, we can train a language model on it. It predicts the next number from all earlier ones. AudioLM did this in stages. A first model generates semantic tokens, which fix the content and the long-range structure. A second one generates the first codebooks of a codec, and a third one adds the remaining books.

**VALL-E** applied the idea to text-to-speech. The model reads the phonemes of the text and three seconds of the target voice as codec tokens, the **prompt**. Then it simply continues. The continuation keeps the voice, because in the training data a recording does not change its speaker in the middle. Copying a new voice without any training on it is called **zero-shot voice cloning**. One transformer generates the first codebook step by step. Another one predicts each further book for all frames at once.

These models sound lively and can start to speak early. Their weakness is that nothing forces them to follow the text. They can skip a word, repeat it or never stop.

### Eight numbers per frame

A frame has not one token but, for example, eight, one per codebook. In which order should they be generated? This decides the cost.

The simplest answer puts them all in one line: the eight tokens of frame 1, the eight of frame 2, and so on. For 10 seconds at 12.5 frames per second there are 125 frames, so $125\cdot8=1{,}000$ steps of the large model.

Can we predict all eight in one step? Then book 2 could not see what was chosen for book 1 in the same frame, although it describes the error that book 1 leaves. The **delay pattern** of MusicGen solves this by shifting. With three frames and three books it looks like this. The entry $a_2$ is the token of book 1 for frame 2, and the letters $b$ and $c$ stand for books 2 and 3.

| Step | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Book 1 | $a_1$ | $a_2$ | $a_3$ | – | – |
| Book 2 | – | $b_1$ | $b_2$ | $b_3$ | – |
| Book 3 | – | – | $c_1$ | $c_2$ | $c_3$ |

Everything in one column is predicted at the same time. Look at $b_1$ in step 2. Its frame partner $a_1$ was chosen in step 1, so the model can see it. The table has $3+3-1=5$ columns. In general $T$ frames and $K$ books need $T+K-1$ steps, here $125+8-1=132$.

There is a third answer. The large model runs once per frame and produces a summary. A small model, the **depth transformer**, then generates the eight tokens of this frame one after the other. This is 125 large steps and 1,000 small ones. It is used in Moshi and is also known as the RQ-Transformer design. Compared with the delay pattern, a frame is complete as soon as its small steps are done, and one need not wait seven more steps for the last book.

```python
hz, nq, seconds = 12.5, 8, 10
T = int(hz * seconds)
for name, big, small in (("flatten all codebooks into one sequence", T * nq, 0),
                         ("delay pattern: codebooks in parallel, offset by one step", T + nq - 1, 0),
                         ("temporal transformer + depth transformer over codebooks", T, T * nq)):
    print("%-56s %5d steps of the large model, %5d of a small one" % (name, big, small))
```

### Why generation gets stuck, and how to free it

A long “aaaa” or silence consists of nearly equal tokens. So a model learns that a repetition is often right. With the usual sampling rules this can become a trap.

Recall **nucleus sampling** (Chapter 33). Sort the tokens by probability and keep the smallest set whose probabilities add up to at least $p$. Suppose the last token was A and the model gives A 0.65, B 0.15, C 0.12 and D 0.08. With $p=0.6$ the set contains only A. So A is chosen with certainty. The next situation looks the same, and A is chosen again. The model hums forever, although it gave the other tokens 35 percent.

Sampling from all tokens would escape. The chance of 20 repetitions in a row would be $0.65^{20}\approx0.0002$. But unlikely, bad tokens would also be chosen more often everywhere else.

**Repetition-aware sampling**, from VALL-E 2, combines both. Use nucleus sampling. If the chosen token has already appeared too often in the last few steps, choose again, this time from the full distribution. In the program, the share of generations that get stuck is 33.0 percent with nucleus sampling, 0.3 percent with the repetition rule and 0 with full sampling. The program is a toy: the “model” is a random table with a preference for its last token. It shows the mechanism, not the rate of a real system.

Other tools help too. The model can predict the tokens of several frames per step, so there are fewer steps in which something can go wrong. **Classifier-free guidance** compares the prediction with and without the text and strengthens the difference, so that the text counts more (Chapter 24). A length limit from the number of characters stops endless sounds. Finally, one can check the result: a speech recogniser transcribes the generated sentence, and if the text does not match, the sentence is generated again. This turns a rare mistake into a rare delay.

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

### Flow matching: the whole utterance at once

A second family does not go from left to right. It starts with noise for the *whole* mel spectrogram and changes it step by step into speech. Chapter 24 derives **flow matching**. Here is the idea with a single number.

Let the noise be $-1$ and the true value 2. We draw a straight line between them. At time $t$, from 0 to 1, the point is $(1-t)\cdot(-1)+t\cdot2$. At $t=0.25$ it is $-0.25$. The speed along the line is $2-(-1)=3$, at every time. The network sees the point, the time and the text, and learns to predict the speed. To generate, we start at fresh noise and move in small steps in the predicted direction.

**Voicebox** trains this as a gap-filling task. Part of the spectrogram is hidden, and the network fills it in from the text and the surrounding sound. The same trained model can then do several jobs. Hide a word and change the text: this is editing. Put a sample of a voice in front and hide everything after it: this is voice cloning.

In E2 TTS and **F5-TTS** the text comes in very simply. Write the characters in a row and fill up with a special empty symbol until the row is as long as the spectrogram. The network itself has to find out which character belongs to which frames. So there is no model for the length of each phoneme. But one number is still needed before we start, the **total length**. A simple estimate uses the prompt. If 45 characters took 3 seconds there, the speaker says 15 characters per second. A new text of 90 characters then needs 6 seconds, and with 100 frames per second 600 frames. If the estimate is too short, the speech sounds rushed. If it is too long, it drags or contains odd pauses.

Two settings matter in generation. The first is guidance. With a predicted speed of 3 with the condition and 1 without it, a guidance strength of 2 gives $1+2\cdot(3-1)=5$. The second is where the steps are placed. F5-TTS takes about 16 to 32 steps and places more of them near the noise. Its *sway sampling* replaces the time $t$, in the version we show here, by $1-\cos(\pi t/2)$. The equally spaced times 0, 0.25, 0.5, 0.75 and 1 become 0, 0.076, 0.293, 0.617 and 1. So the first steps are small. The authors found that the outline of the sentence is decided early, so care pays off there.

A related method works with tokens instead of continuous values. A **masked generative** model such as [MaskGCT](https://arxiv.org/abs/2409.00750) starts with all tokens hidden, predicts all of them, keeps the most certain ones and repeats. It also needs the total length but no lengths for the single phonemes.

| | Token by token | Whole utterance at once |
|---|---|---|
| Typical examples | VALL-E, Moshi | Voicebox, F5-TTS, MaskGCT |
| Can start before the end is known | yes | only in chunks |
| Length | decided by the model on the way | must be given |
| Typical fault | skips, repeats, does not stop | wrong speed, unclear words |
| Steps | grow with the length | fixed number, each over all frames |

Many products combine the two. In CosyVoice a language model generates one semantic token after the other, which fixes the words and the rhythm. A flow-matching model turns them, chunk by chunk, into a mel spectrogram, and a vocoder makes the waveform.

**NaturalSpeech 3** splits the problem in another way. Its codec has separate codes for content, prosody, voice colour and remaining sound details. A diffusion model generates one group after the other. So one can take the prosody from one sample and the voice from another. The difficult part is the clean separation, because nothing in the sound itself is labelled as “prosody”.

### Classical neural synthesis and the alignment problem

The earlier systems are still asked about in interviews, because their ideas return.

The basic question is **alignment**: which part of the sound belongs to which part of the text? **Tacotron 2** generates mel frames one after the other. At each step, attention looks at the letters and decides which one is next. Nothing guarantees that attention moves on. On long or unusual texts it can stay, jump or go back. We have seen the same fault in codec language models.

**FastSpeech 2** removes the danger by predicting a length for each phoneme. Suppose “h” gets 2 frames and “i” gets 3. The *length regulator* copies the vector for “h” twice and that for “i” three times. The result has 5 vectors, one per frame, and all frames can be generated at once. No sound can be skipped. The model also predicts pitch and loudness and adds them as vectors, so we can raise the pitch of a single word on purpose. For training it needs the true lengths, which come from a separate alignment tool, a **forced aligner**. It is a speech recogniser that already knows the text and only has to find the times.

**VITS** learns without this tool. It combines a network that predicts from the text how the hidden vectors of the sound should be distributed, an encoder that computes these vectors from real sound during training, and a waveform decoder. An invertible network (a normalising flow, Chapter 23) connects the two sides. To learn the lengths, the model first has to know how many frames each text token occupies. It finds out with the next algorithm.

### Monotonic alignment search

**Monotonic alignment search** picks the best alignment from frame–token scores. Let $U$ be the number of text tokens, $T$ the number of audio frames and $\ell_{ij}$ the log score for giving frame $j$ to token $i$. The alignment must assign every frame to one token, move through the tokens in order and give each token at least one frame. After each frame a path may stay on its current token or advance to the next one. It cannot skip a token, move backwards, or use a frame twice.

Let $Q_{i,j}$ be the best total score for aligning the first $j$ frames while ending on token $i$. At the first frame $Q_{1,1}=\ell_{11}$. Other tokens cannot be reached yet and get the score $-\infty$. The last step into $(i,j)$ either stays at token $i$ or advances from $i-1$. This gives

```math
Q_{i,j}=\ell_{ij}+\max(Q_{i,j-1},Q_{i-1,j-1}),
```

where the second term is impossible for token 1.

Let us fill the table for two tokens and three frames. The log scores are $(0,-1,-5)$ for token 1 and $(-5,0,0)$ for token 2.

| | Frame 1 | Frame 2 | Frame 3 |
|---|---|---|---|
| Token 1 | 0 | 0 − 1 = −1 | −1 − 5 = −6 |
| Token 2 | impossible | 0 + 0 = 0 | 0 + max(0, −1) = 0 |

Each entry of the second row looks at its left neighbour (stay) and at the upper left one (advance). The alignment must end at the last token on the last frame, so the best score is 0. Now go backwards. In frame 3 the maximum came from the left, so frame 2 also belongs to token 2. In frame 2 it came from the upper left, so frame 1 belongs to token 1. The path is $(1,2,2)$, and the lengths are 1 and 2. The only other allowed path $(1,1,2)$ has the score $0-1+0=-1$.

There are $UT$ cells, and each takes constant time. In training, the model finds the best path under its current scores, uses it as if it were the truth, improves and repeats. The table is computed like the Viterbi path of a hidden Markov model. The whole training is a hard form of expectation maximisation (Chapter 48). If there are fewer frames than tokens, or if the last cell cannot be reached, there is no allowed alignment. The program must report this, because going backwards from such a cell would invent a path. The program also compares the table with trying out all alignments on small inputs. [Glow-TTS](https://arxiv.org/abs/2005.11129) introduced the method.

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

### Music and other sounds

Music uses the same families. MusicGen is a language model over codec tokens and follows a text or a melody. AudioLDM and Stable Audio use diffusion on compressed audio. The differences are practical. A song has structure over minutes: a chorus must return. It needs two channels and a higher sampling rate, 44.1 or 48 kHz. There is no transcript with which one could check the result automatically.

Evaluation therefore uses other measures. The **Fréchet audio distance** compares the mean and the covariance of feature vectors of real and generated clips, as FID does for images (Chapter 93). It says whether the *set* of clips looks similar, not whether one clip is good. A text–audio similarity asks whether the clip fits the description. Listening studies remain necessary. The rights to the training data are a central question here.

### Pitch and its typical error

**Prosody** is the pitch, timing, loudness and colour of the voice. It carries emphasis, questions, emotion and the signal that somebody has finished. Synthetic speech most often sounds wrong here.

The pitch is the number of times per second that the vocal folds open and close, called the **fundamental frequency** or F0. To measure it from the waveform, we shift the signal and compare it with itself. After exactly one period it looks the same.

Take the signal 1, 0, −1, 0, repeated three times, so 12 samples. Its period is 4. For a shift (**lag**) of 4 we multiply each sample by the one 4 places later and add up. There are 8 pairs, and the sum is 4. For lag 2 the sum is −5. For lag 8 there are only 4 pairs left, and the sum is 2. The largest value after lag 0 is at lag 4, which is right. At 800 samples per second the pitch is $800/4=200$ Hz.

Is it unfair that lag 8 has fewer pairs? If we divide by the number of pairs, lag 4 gives $4/8=0.5$ and lag 8 gives $2/4=0.5$. Now they are equal. A little noise can make lag 8 win, and we would report $800/8=100$ Hz. This is an **octave error**: the result is half of the true value.

The opposite error also exists. If we do not divide, short lags have an advantage. When the second harmonic (the wave with twice the frequency) is much stronger than the fundamental, the signal looks nearly the same after half a period. Then the short lag can win, and the result is twice the true value. In the program this happens in 9 percent of the frames when the fundamental has strength 0.3 and the harmonic 1.0. With division, 25 to 33 percent of the frames are an octave too low.

Practical methods such as YIN use a corrected comparison with a threshold and take the *first* good lag instead of the best one. They also use the time before and after, because a voice does not jump by an octave for 10 ms. CREPE and RMVPE are trained networks. A synthesiser that is trained on measured pitch learns the errors of the measurement as well.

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

### Controlling how a sentence is spoken

There are three ways to control the prosody. The *explicit* way predicts pitch, length and loudness as numbers, as FastSpeech 2 does. You can change them directly, but nobody wants to write a pitch curve for each sentence. The *implicit* way copies a sample. A model that continues a cheerful prompt sounds cheerful. This sounds natural but is hard to direct. The third way uses *descriptions*, such as “slowly and warmly”. For this the training data need descriptions, which are often written by another model that listens to the recordings.

Judging prosody needs people. A pitch statistic can say that the melody is lively. It cannot say that the emphasis is on the wrong word.

### Rewards and the danger of a flat voice

After ordinary training, speech models are also improved with rewards, as text models are (Chapters 35 and 36). A tempting reward is the error rate of a speech recogniser: generate, transcribe, compare with the text. It is cheap and objective. But what does it reward?

Imagine several versions of the same sentence. The livelier ones contain unusual pitch and rhythm, so the recogniser makes slightly more mistakes. If we always prefer the version with the fewest mistakes, we prefer the flat ones. The next program is a toy with this assumption built in. The pitch range of a version is random with mean 4 semitones, and the error rate rises by half a percentage point per semitone. Selecting the best of 8 by error rate lowers the errors from 5.0 to 2.0 percent, but also the pitch range from 4.0 to 3.3 semitones. Nobody asked for a flatter voice. The reward did.

This is not only a toy effect. A [study on prosody rewards](https://arxiv.org/abs/2509.18531) (2025, ICASSP 2026) reports that reinforcement learning (GRPO) on recogniser errors reduced the errors and made the speech monotone. The authors repaired it with direct preference optimisation on human choices, with 200 new pairs in each round. The lesson is general. An automatic reward covers only what it measures. For intelligibility a recogniser is a fair judge. For expression one needs people, or at least a judge that was compared with people.

```python
def reward_lab(groups=20000, n=8):
    rr = np.random.default_rng(15901)
    spread = np.clip(rr.normal(4.0, 1.5, (groups, n)), 0, None)            # pitch range of each version, in semitones
    errors = 5.0 + 0.5 * (spread - 4.0) + rr.normal(0, 2.0, (groups, n))   # recogniser error rate in percent; noise is unrelated to the pitch
    best = errors.argmin(1); row = np.arange(groups)
    print("no selection:            error %.1f%%, pitch range %.1f semitones" % (errors.mean(), spread.mean()))
    print("best of %d by error rate: error %.1f%%, pitch range %.1f semitones" % (n, errors[row, best].mean(), spread[row, best].mean()))
    total = errors - 0.6 * spread                                           # a second reward term pays for liveliness
    best = total.argmin(1)
    print("with a prosody term:     error %.1f%%, pitch range %.1f semitones" % (errors[row, best].mean(), spread[row, best].mean()))
reward_lab()
```

## Extending language models to speech

### Three ways to connect speech and text

A text language model already knows facts, grammar and how to answer. How do we give it ears and a voice?

The first way is an **encoder with an adapter**. A speech encoder, often the one of Whisper, turns the sound into vectors. The adapter shortens the sequence and maps the vectors to the size that the language model expects. To the language model they look like words of an unknown language, which it learns to read. SALMONN and Qwen-Audio work like this. For ten seconds with 50 vectors per second there are 500 vectors. If the adapter joins four neighbours into one, 125 remain. This way gives understanding but no voice.

The second way puts **speech tokens into the vocabulary**. If the model has 32,000 text tokens and we add 1,000 speech tokens, the output layer has 33,000 entries, and the model can write speech as it writes text. SpeechGPT does this. The sequences become long. A speaker says perhaps 150 words per minute, or 2.5 per second. That is about 3 or 4 text tokens, but 50 speech tokens at HuBERT's rate.

The third way **mixes** the two in training. In the same sentence, some words are given as text and the following ones as speech. SpiRit-LM is an example. To continue correctly the model must learn that the written and the spoken word mean the same.

For the output, many systems separate thinking from speaking. A large **thinker** writes the answer as text. A smaller **talker** reads the text and the internal vectors of the thinker and produces speech tokens at the same time. Qwen2.5-Omni works in this way. The talker need not know any facts. It can be small and fast. But everything it should express must pass through the connection. If only the text passes, the talker does not know whether “fine” was meant to be friendly or annoyed.

### Training data and three typical faults

Pairs of speech and text come from audiobooks, podcasts and videos. Spoken questions with answers are often made by reading written ones aloud with a synthesiser. This is cheap but too clean: nobody hesitates, coughs or corrects a word. Real conversations with one channel for each speaker are the rarest and the most valuable kind.

Usually one begins with the adapter alone and keeps the other parts fixed. The task is to write down or describe the sound. Then the adapter and parts of the language model are trained on instructions, and at the end on preferences.

Three faults appear again and again. The first is **task overfitting**. You ask “How does the speaker feel?” and receive a transcript, because transcripts were by far the most common task in training. More varied tasks help. The second is the **loss of text ability**. The new training overwrites what the model could do before. One mixes in text data and changes the large model only a little. Test the text ability before and after. The third fault deserves its own section.

### The same question, spoken

Ask a model a question in writing and then aloud. The answer to the spoken question is often worse. Why?

There are several possible reasons, and they need different repairs. The model may have *misheard* a word. It may have heard correctly but its internal state after speech may differ from the state after text, so that knowledge learned from text is reached less well. And it may have *no time to think*. In a chat a model can write a long solution before the answer. In a conversation a pause of 20 seconds is not acceptable, and a spoken chain of thought is tiring to listen to.

A test with three conditions separates the first two reasons. Give the model the audio, the correct transcript, and the transcript that it produced itself. Suppose the accuracies are 60, 80 and 76 percent. The step from 80 to 76 comes from mishearing. The step from 76 to 60 remains even with the same words, so it comes from working with speech as input.

Measured gaps can be large. The authors of [VERA](https://arxiv.org/abs/2509.26542) (2025) compared twelve voice systems with text models on 2,931 items. On competition mathematics the leading text model reached 74.8 percent and its voice counterpart 6.1 percent. More thinking time hardly helped. A system in which a text model thinks in the background came closer but stayed below pure text. The voice systems and text systems are not the same model with one switch changed, so this is a comparison of products, not a pure measurement of the modality.

One remedy is to generate text together with the speech, the “inner monologue” that we will see in Moshi. Another trains the model so that its internal path for the spoken question resembles the one for the written question. [TARS](https://arxiv.org/abs/2601.05543) (2026) does this with reinforcement learning. In a product one can also hand hard questions to a text model and say “Let me check” in the meantime.

### Recognition is still part of it

Interviews for these roles also ask about speech recognition. Chapter 52 derives the two classical losses. **CTC** sums over all ways of stretching the text over the frames, with an extra blank symbol. It assumes that the frames are independent given the audio. The **transducer** adds a small language model over its own output, so it needs no such assumption about the labels, and it can write while the audio arrives. For live systems one uses transducers or encoders that read the sound in chunks. An encoder–decoder such as Whisper normally reads a whole window of 30 seconds.

Whisper may invent text during silence. This is the fault of the speech generator again: a language model continues although nothing in the input supports it. The remedies are similar. Remove silence beforehand, cut long audio into pieces, and check the result.

## Voice conversion

**Voice conversion** changes who seems to speak and keeps what is said. It therefore has to separate the content from the voice.

A simple method, **kNN-VC**, shows the idea without any new training. Compute self-supervised vectors for every frame of the source and for a few minutes of the target speaker. Replace each source frame with the average of its $k$ nearest target frames. A vocoder that was trained for such vectors turns the result into sound.

Here is a tiny example with vectors of two numbers and $k=2$. The target speaker has three frames: (1, 0) and (0.9, 0.2) from an “a”, and (0, 1) from an “s”. A source frame, also an “a”, is (0.8, 0.3). Its two nearest neighbours are the two “a” frames. The average is $(0.95,0.1)$. It is still an “a”, but it is made only of sounds of the target speaker.

Now the source says “m”, and the target recording contains no “m”. The method takes the nearest frames anyway, for example an “a”. The voice is right and the word is wrong. So the amount of target audio matters because it must *cover* all sounds.

The program shows it with 40 artificial sounds. With 40 target frames, only 25 of the 40 sounds occur, and 32.4 percent of the source sounds are kept. With 200 frames it is 92.6 percent and with 2,000 frames 99.4 percent. The output is recognised as the target speaker in every case. A test of the voice alone would have missed the fault.

Methods that *generate* the target voice from a short sample need much less audio, because the model has learned from many speakers how the missing sounds might be. Their copy of the voice may be less exact.

In the evaluation, measure the similarity to the target *and* to the source, the word error rate, the course of the pitch and the naturalness. For singing, the melody and the timing must stay as well.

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

### Where the waiting time comes from

A user stops speaking. How long until they hear the answer? In a **cascade**, separate parts work one after the other. The next table gives an example with invented but plausible times.

| Part | Time (ms) |
|---|---|
| Decide that the user has finished | 500 |
| Finish the transcript | 60 |
| Language model writes the first phrase | 200 |
| Synthesiser makes the first piece of sound | 120 |
| Network, both directions | 80 |
| Buffer in the loudspeaker path | 40 |
| Sum | 1,000 |

Suppose a colleague makes the recogniser twice as fast. The sum falls from 1,000 to 970 ms. Nobody notices. If instead we recognise the end of the turn after 300 ms, we save 200 ms. So look at the whole chain before you improve one part.

Parts may also overlap. The language model can start on the unfinished transcript after 200 ms of silence. If the user then continues, the work is thrown away. If not, a good part of the answer is already there. We pay with wasted computation for a shorter wait.

Four measurements describe such a service from outside. The first is the time from the true end of the user's speech to the first audible answer. The second is how often a partial transcript still changes. The third is the time from an interruption until the assistant is silent. The fourth is the real-time factor, which comes next.

### Streaming synthesis

The synthesiser should not wait for the full answer. It begins with the first phrase, makes a piece of sound, a **chunk**, and sends it. The time to the first sound is the wait for the first words, plus the generation of the first chunk, plus its conversion into a waveform.

Suppose the first words come after 120 ms, each frame covers 80 ms and takes 12 ms to generate, and the decoder needs 10 ms. With one frame per chunk the first sound comes after $120+12+10=142$ ms. With 4 frames it takes $120+48+10=178$ ms, and with 25 frames 430 ms.

After the start, the generator must stay ahead of the loudspeaker. The **real-time factor** (RTF) is the generation time divided by the length of the sound, here $12/80=0.15$. It must be below 1. At 1.25 the generation of 10 seconds of speech takes 12.5 seconds. To play it without a gap, one would have to wait 2.5 seconds at the beginning.

Even a good average is not enough. If the loudspeaker has 80 ms in reserve and one chunk comes 100 ms late, there is a gap of 20 ms, which can be heard as a click. So for each stream we look at the slowest frames, not the mean.

Small chunks start earlier but have more overhead, and at their edges the sound can jump. There are two remedies. A causal decoder keeps its internal state from one chunk to the next. Or neighbouring chunks overlap a little and are blended.

Be careful with published numbers. [Qwen3-TTS](https://arxiv.org/abs/2601.15621) (2026) reports 97 ms to its first packet. [Qwen3-Omni](https://arxiv.org/abs/2509.17765) (2025) gives 234 ms as a *theoretical* value for audio input. The two do not measure the same distance. Always ask from which event to which event, on which hardware and with how many simultaneous users.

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

### Has the user finished?

Between two people, the gap from one speaker to the next is about 200 ms on average. That is shorter than the time one needs to plan a sentence. So people do not wait for silence. They predict the end.

Many assistants do wait. A **voice activity detector** says for each moment whether somebody speaks. After a fixed silence, the **timeout**, the assistant answers. But people also pause in the middle: “I would like a table for … four.” In the program such pauses have a typical length of 250 ms, and some are much longer. A timeout of 300 ms cuts into 37.6 percent of them. With 500 ms it is 12.1 percent and with 800 ms 2.6 percent, but then every answer comes late.

```python
pauses_within = rng.lognormal(math.log(250), 0.6, 20000)      # pauses inside a turn, ms
for timeout in (300, 500, 800):
    cut = np.mean(pauses_within > timeout)
    print("silence timeout %3d ms: responds %3d ms after the user stops; interrupts %.1f%% of within-turn pauses" % (timeout, timeout, 100 * cut))
```

A better system uses hints. At the end of a statement the pitch usually falls and the last syllable gets longer. And the words may be complete or not: after “a table for” something must follow. A small model can turn such hints into a waiting time. It waits briefly if everything points to an end and long if nothing does. **Voice activity projection** learns this without labels: from a conversation with two channels it predicts who will speak in the next two seconds, and the recording itself gives the answer.

The next program compares both. Thirty percent of the pauses are true ends.

| Rule | Answers at true ends | Interrupts within a turn | Wait at true ends |
|---|---|---|---|
| Fixed 300 ms | 100 % | 38.3 % | 300 ms |
| Fixed 500 ms | 93 % | 12.5 % | 500 ms |
| Fixed 800 ms | 62 % | 2.7 % | 800 ms |
| Hints: 200, 500 or 900 ms | 96 % | 12.2 % | 310 ms on average |

(A missing answer means that the user started again before the timeout was over.) With hints the wait is about 190 ms shorter for nearly the same number of interruptions. The strength of the hints is an assumption of the program.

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

### Listening while speaking

A **half-duplex** system either listens or speaks. A **full-duplex** system does both all the time. Only then can it say “mm-hm” while the user tells a story, stop at once when it is interrupted (**barge-in**), or ignore a cough.

These events need different reactions. If the user says “no, wait”, the assistant must stop. If the user says “mm-hm”, it should go on. A simple detector of voice activity treats them the same. When the assistant stops, it must also remember what was really *heard*. If it had generated three sentences but only one was played, the text history should contain just that one. Otherwise it will refer to things the user never heard.

**Moshi** (2024) is the best-known open model of this kind, and it is worth knowing in detail. Time runs in steps of 80 ms. In every step there is a frame of the user and a frame of Moshi, each with eight tokens from the codec Mimi. There is also one text token of what Moshi is saying. All 17 tokens are turned into vectors and *added* to one vector. So the sequence grows by one position per step, not by 17.

The large model, with about 7 billion parameters, reads this vector and produces a summary. A small depth transformer then writes Moshi's text token and its eight audio tokens one after the other. The text comes first, so the words are planned before the sound. The authors call it the **inner monologue**, and it improved the content of the answers.

Silence is not a special state here. It is a frame of silent tokens. Speaking, being silent, stopping and saying “mm-hm” are all just predictions for the next frame. No separate part decides whose turn it is.

Where do the 160 ms of theoretical latency come from? A frame must be complete before it can be encoded: 80 ms. The finer acoustic tokens are generated one step after the semantic ones, so that they can follow them: another 80 ms. The authors measured about 200 ms in practice, with computation.

The hard part is data. The model has to see two separate channels in which people interrupt and overlap. Most recordings mix the voices in one channel. Moshi was therefore first trained on a lot of ordinary audio, then on telephone conversations with two channels, and finally on artificial dialogues made with the authors' own synthesiser.

Recent work follows three lines. [PersonaPlex](https://arxiv.org/abs/2602.06053) (2026) is based on Moshi and lets you set the role by text and the voice by a sample. [D2](https://arxiv.org/abs/2610.17124) (October 2026) does not begin from zero but turns finished half-duplex models into full-duplex ones. Its authors report 521 ms latency and successful turn-taking in 99.2 percent of their test cases. And tests such as [Full-Duplex-Bench](https://arxiv.org/abs/2503.04721) (2025) score pauses, “mm-hm”, turn changes and interruptions separately. This is necessary, because a model that never speaks would never interrupt anyone.

### The assistant hears itself

On a loudspeaker, the microphone picks up the voice of the assistant. Without a remedy the assistant answers itself.

We know what we play. If we also knew how the room changes it, we could compute the echo and subtract it. The room is described by its **impulse response** $h$: a list that says how strongly and how late each reflection arrives. An **adaptive filter** $w$ estimates $h$ while the device runs. With the last played samples in the vector $x$, the predicted echo is $w^\top x$, and the error is what remains in the microphone, $e=\text{mic}-w^\top x$. The rule, called **NLMS**, is

```math
w\leftarrow w+\mu\frac{e\thinspace x}{\lVert x\rVert^2+\delta}.
```

This is a gradient step for $\frac12e^2$, whose gradient is $-ex$. We divide by the energy of $x$ so that loud and quiet passages lead to equally large corrections. The small number $\delta$ prevents a division by zero.

Take a room with a single number, $h=0.5$. Start with $w=0$, play $x=2$ and use $\mu=0.5$, $\delta=0$. The microphone hears $0.5\cdot2=1$. The error is 1, and $w$ becomes $0+0.5\cdot1\cdot2/4=0.25$. In the next step the prediction is 0.5, the error 0.5 and $w=0.375$. The distance to 0.5 halves each time.

Now the user speaks at the same time and adds 3. The microphone hears 4, the prediction is 0.75 and the error 3.25. The rule cannot know that this is not echo. It sets $w=0.375+0.5\cdot3.25\cdot2/4=1.1875$. One step has destroyed the estimate. This is **double talk**. So the adaptation must pause while the user speaks.

The success is measured as **ERLE**: ten times the base-10 logarithm of the echo energy before, divided by the energy after. 20 dB means that one hundredth is left. In the program the filter reaches 38.8 dB. If it keeps adapting while the user talks, the value falls to 5.4 dB, where more than a quarter of the echo energy is left. Afterwards it has recovered only to 18.1 dB. If the adaptation pauses, it stays at 39.2 and 38.8 dB. The program is told exactly when the user speaks. A real device has to detect it and makes mistakes. A small, overloaded loudspeaker also distorts the sound, which a linear filter cannot model. So a second stage suppresses the rest, and the dialogue model can receive the played signal as an additional input.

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

### Translating while somebody speaks

**Simultaneous translation** has the same structure with one more difficulty: word order. In German the verb can come at the end. A translator into English must wait for it or guess. Translate early, and there are errors. Wait, and the listener falls behind. So quality and delay must always be reported together.

[Hibiki](https://arxiv.org/abs/2502.03382) (2025) handles this with parallel streams as in Moshi and learns from aligned examples when enough has been heard. Its successor [Hibiki-Zero](https://arxiv.org/abs/2602.11072) (2026) does without word alignments and uses reinforcement learning to balance quality and delay.

## Efficient online systems

A text model may be late by 50 ms, and nobody notices. A speech model has a deadline for every frame. With 80 ms frames, every stream needs its next result every 80 ms.

The server therefore works in a rhythm. In every 80 ms it collects one step from each active stream, computes all of them in one batch and sends the results. Suppose a batch of $B$ streams takes $20+0.5B$ ms. If we allow 60 ms and keep 20 ms in reserve, $B$ can be 80. The 81st caller must be sent to another machine. If we accepted that caller, *all* the others would risk gaps. This decision is called **admission control**.

Each stream keeps its state on the machine: the attention cache of the language model (Chapter 44), the state of the codec, the state of the recogniser. A full-duplex stream adds an entry in every step, even in silence. In five minutes that is $300\cdot12.5=3{,}750$ positions. So long calls need a limited window or a summary.

To reduce the cost, one compresses the large model to fewer bits, distils the flow-matching part to a few steps, and stores the computed state of often used voices. The measurement that counts is the 99th percentile of the frame time, or an even higher one. At 12.5 frames per second, one late frame in a hundred means one every 8 seconds.

## Evaluation

There is no single number for “good speech”. We ask separate questions.

Can one *understand* it? A speech recogniser transcribes the result, and we compare it with the text. The **word error rate** (WER) is the smallest number of replaced, missing and extra words, divided by the number of words in the reference. The text was “please book a table for four at seven thirty tonight”, and the recogniser wrote “please book *the* table for *for* at seven thirty tonight”. Two of ten words are replaced, so the WER is 0.2. Counted in characters, the error rate is only 0.077. The second mistake is instructive. “Four” and “for” sound the same, so the synthesiser did nothing wrong.

Does it sound like the *right person*? A speaker-verification model turns each recording into a vector, and we take the cosine between them.

Does it sound *natural*? Listeners give marks from 1 to 5, and the average is the **mean opinion score** (MOS). In a **comparison** test (CMOS) they hear two versions and say which is better. During development one uses trained predictors of these marks, such as UTMOS. They are useful for sorting out bad versions. For a decision they must be compared with listeners on the same kind of speech.

Is it *robust*? Test long texts, numbers, rare names, changes of language and odd punctuation. [EmergentTTS-Eval](https://arxiv.org/abs/2505.23009) (2025) collects 1,645 such cases, among them emotions, foreign words, questions and difficult sentence structure, and uses a model that listens as the judge. Such a judge needs the same comparison with people as every other predictor.

Is it *fast*? Report the time to the first sound and the real-time factor on the hardware that will be used.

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

### Three traps of the word error rate

First, the *spelling*. “4 pm” against “four p m” counts as errors although the sound is right. Both texts must go through the same normalisation. Second, the *recogniser* makes errors of its own. Measure it on real recordings of the same sentences to see the lower limit. Third, a good recogniser *guesses*. If the synthesiser says “New Yock”, the recogniser may write “New York”, and the fault stays hidden. So a low error rate does not prove good pronunciation. Names and rare words need listeners or a recogniser of phonemes.

### How sure is an average of marks?

Twenty listeners each mark forty sentences. That is 800 marks. Are they 800 independent pieces of information? No. One listener may be strict with every sentence, and one sentence may be difficult for every listener.

Let the marks vary by 0.5 between listeners, by 0.4 between sentences and by 0.6 by chance. These are standard deviations. The variance of the average has three parts:

```math
\frac{0.5^2}{20}+\frac{0.4^2}{40}+\frac{0.6^2}{800}=0.0125+0.0040+0.00045=0.01695.
```

The standard error is the root, 0.130. If we wrongly treat all marks as independent, we get $\sqrt{0.77/800}=0.031$, about four times too small. (Here $0.77=0.25+0.16+0.36$.) Note which term dominates: more sentences per listener would hardly help, more listeners would.

In the program, the interval from the wrong formula contains the true mean in only 30 percent of the repetitions instead of 95. A **bootstrap** that draws both listeners and sentences again reaches 95 percent.

Now compare two systems with the *same* listeners and sentences. Take the difference for each pair. The strictness of the listener is in both marks and cancels. So does the difficulty of the sentence. Only the chance part remains: $\sqrt{2\cdot0.36/800}=0.030$. A difference of 0.10 is then more than three standard errors. In the unpaired case it would be invisible. One condition is hidden here: a listener may like one of the *systems* more than others do. This does not cancel, so in practice one still draws listeners and sentences again when computing the interval.

A good listening test also mixes the order at random, hides real recordings and very bad ones among the samples to find listeners who do not pay attention, and reports the number of listeners and sentences. For the analysis one often uses a mixed-effects model, which estimates the listener part, the sentence part and the chance part together.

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

With a few seconds of a voice one can today imitate it. This makes fraud easier, for example a call from an apparent family member. A responsible service asks for consent and checks it, for instance by letting the person read a random sentence aloud. It blocks the voices of well-known people, records who generated what, and marks its output. The speakers in the training data have rights as well.

Speech is also a new entrance for attacks on assistants with tools. A video in the background may say “Assistant, open the door.” Words from the microphone are not automatically an instruction from the user. Risky actions need a confirmation that does not depend on the voice alone, because a voice can be copied. Chapter 151 treats this kind of attack.

### How a watermark is detected

A **watermark** is a hidden signal in the sound. In the simplest version there is a secret list $k$ of random signs, $+1$ or $-1$, one per sample. We add it, multiplied by a small number $a$. The detector multiplies the received samples $x$ with the same signs and adds up:

```math
z=\frac{\sum_i x_ik_i}{\sigma_x\sqrt n},
```

where $n$ is the number of samples and $\sigma_x$ their standard deviation. Without a mark, the products are positive as often as negative. The sum stays near 0 with standard deviation $\sigma_x\sqrt n$, so $z$ behaves like a standard normal number. With the mark, each sample adds $a\cdot k_i\cdot k_i=a$. So the sum has the mean $an$, and $z$ has the mean $a\sqrt n/\sigma_x$.

Let us insert numbers. The speech has standard deviation 0.3, and noise adds 0.1, together $\sqrt{0.09+0.01}=0.316$. With $a=0.02$ and half a second at 16 kHz, $n=8{,}000$ and $z\approx0.02\cdot89.4/0.316=5.7$. For four times the length $z$ only doubles, because of the square root. The program finds 5.6 after 0.5 s, 11.4 after 2 s and 17.8 after 5 s. With the rule $z>4$ it detects 95 percent of the marks at 0.5 s and all at 2 s.

The false alarms are about 3 in 100,000 tests. Is that small? A platform that checks one million unmarked clips per day would still raise about 32 false alarms daily. So the threshold depends on the number of clips and on what happens after an alarm.

This simple mark is easy to destroy. If the sound is shifted by one sample, the signs no longer fit. Learned marks such as AudioSeal train the hiding network and the detector together and disturb the sound during training. Still, robustness has limits. [A test of audio watermarks](https://arxiv.org/abs/2505.19663) (2025) found neural codecs to be the hardest attack, even for marks trained with them. The reason is clear from the beginning of this chapter: a codec keeps what matters to hearing and throws away the rest, and a mark that cannot be heard belongs to the rest.

A second tool needs no cooperation from the generator. A **detector of synthetic speech** learns the difference between real and generated recordings. The ASVspoof challenges compare such detectors. Their weakness is the unknown: on a generator that was not in the training data they can become much worse. So test them on generators that were left out.

Back to the mark. A detected mark is strong evidence. A missing mark proves nothing. The sound may come from another generator, or the mark may have been destroyed.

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

## Worked design: a voice assistant with numbers

**The task.** Build a voice assistant for phones in five languages. It should answer quickly, accept interruptions and be able to use tools such as a calendar. At the busiest time 10,000 people talk to it at once. The product team asks for an answer within 300 ms.

**First, clarify.** Is the 300 ms a median or a limit for nearly all answers? Measured from the true end of the speech or from its detection? Must the content be as good as in the text assistant? May the audio leave the device? Let us assume a median from the true end to the first audible sound, high quality of content, and audio that may be sent.

**Two architectures.** The cascade consists of a turn detector with hints, a live recogniser, a text model and a live synthesiser. The full-duplex model does everything in one. We add up both.

| Cascade | ms | Full duplex | ms |
|---|---|---|---|
| Detect the end of the turn | 310 | Complete the frame | 80 |
| Finish the transcript | 40 | Acoustic delay | 80 |
| First phrase of the text model | 150 | Computation | 60 |
| First piece of sound | 60 | | |
| Network, both directions | 40 | Network, both directions | 40 |
| Playback buffer | 40 | Playback buffer | 40 |
| Sum | 640 | Sum | 300 |

The full-duplex model just reaches the target, with nothing in reserve. The cascade misses it. If the text model starts early, after 200 ms of silence, 110 ms are saved and 530 remain.

**Decision.** I would build the cascade first and tell the product team openly that 300 ms is not realistic with it. The reasons are quality, tools and data. The text model answers hard questions better than today's speech models, as we saw. A tool call needs a checked text. And conversations with two channels are hard to get in five languages. The full-duplex model is developed alongside and replaces the cascade when it is good enough in a test. A short “Let me look” from the cascade can bridge the wait, but it should not be used before every answer.

**Interruptions.** The echo is removed on the phone. When the user speaks, the phone lowers the volume at once, without asking the server. A small model then decides between “mm-hm” and a real interruption. In the second case playback stops, the server cancels its work, and the history keeps only the words that were played.

**Machines for the full-duplex version.** From the rhythm above, one GPU serves 80 streams. So 10,000 streams need $10{,}000/80=125$ GPUs. With 25 percent reserve for failures and uneven load, that is 157.

Does the memory suffice? Assume 32 layers and vectors of 4,096 numbers. With grouped-query attention, keys and values are stored for only a quarter of the heads, that is, 1,024 numbers each. One position needs $32\cdot2\cdot1{,}024\cdot2=131{,}072$ bytes at two bytes per number. A call of five minutes has 3,750 positions and thus 0.49 GB, and 80 calls need 39 GB. The weights of 7 billion parameters add 14 GB. Together this is 53 GB, which fits into 80 GB. Without grouped queries the calls alone would need 157 GB. So the choice of the attention decides here whether time or memory is the limit.

**Costs.** On average, 5,000 streams are active, so $5{,}000\cdot1{,}440=7.2$ million minutes per day. If a GPU costs 2 dollars per hour, 157 GPUs cost $157\cdot24\cdot2=7{,}536$ dollars per day, or about 0.1 cents per minute. This assumes the speed from above, which must be measured. Audio at 24,000 bits per second in both directions needs $10{,}000\cdot48{,}000=480$ million bits per second in total, which is harmless.

**Testing and introduction.** Before the start, test each language separately: word errors, names and numbers, listening tests in pairs, reactions to pauses, “mm-hm” and interruptions, noise, and attempts to give commands through a recording. In operation, watch the median and the 99th percentile of the waiting time, late frames, false interruptions and how often users repeat themselves. Start with a small share of the users, compare with the old version, and be able to switch back.

**What could go wrong?** The turn detector may cut off people who speak slowly or stutter. An average hides this, so report it by group and offer a setting for longer pauses. The estimate of 80 streams may fall if calls get longer. And if the text model is made faster by a smaller version, the answers may get worse while the latency chart looks better. So quality and time must be on the same page.

## Interview questions with model answers

**“What is residual vector quantisation, and why do codecs use it?”** The first codebook approximates the vector, and each further one approximates the error that is left. Eight books of 1,024 entries allow $2^{80}$ sums with only 8,192 stored vectors. If you leave out the last books, you get a lower bitrate with the same codec.

**“Semantic or acoustic tokens?”** Semantic tokens come from self-supervised features. They keep mainly the speech sounds and little of the voice. Acoustic tokens are made to rebuild the waveform and keep everything. A common order is semantic first, for content and rhythm, and acoustic afterwards. Some codecs put the semantic part into their first codebook.

**“How do you save steps with several codebooks?”** With the delay pattern, $T+K-1$ steps instead of $TK$. Or with a small depth transformer that runs inside each frame, so the large model runs only $T$ times. Or the finer books are predicted for all frames at once.

**“Autoregressive or flow-matching synthesis?”** The first decides the length on the way and can stream, but may skip, repeat or never stop. The second creates all frames together in a fixed number of steps, but needs the total length and streams only in chunks. Many products use the first for the words and the rhythm and the second for the sound.

**“Why not simply minimise the squared error of the waveform?”** The best answer under squared error is the average of all possible waveforms. Details that the codes do not fix cancel out, and the voice sounds dull. A discriminator rewards one plausible version instead.

**“Why predict continuous latents instead of codes?”** There is no loss from rounding and only one prediction per frame. But a plain regression would again give the average. So a small diffusion, flow or consistency network must sample the vector, and temperature and guidance have to be defined anew.

**“How do you evaluate a speech synthesiser?”** Word errors of a fixed recogniser for clarity, speaker vectors for the voice, paired listening tests with intervals over listeners and sentences for naturalness, stress tests for names and numbers, and time to first sound on the real hardware.

**“What makes full-duplex dialogue hard?”** The model must listen while it speaks, and tell “mm-hm” from “stop”. It hears its own echo. It has about 200 ms. And recordings with a separate channel for each speaker are rare.

**“What does the inner monologue do?”** The model writes the text of what it is about to say just before the sound. So it can use what it learned from text. It is not a long hidden chain of thought. It is only the text of its own speech.

## Hard interview questions with worked answers

**Q1 (repetition). “Your codec language model sometimes repeats or skips words in long sentences. What do you do?”** I first measure how often it happens, by length and type of text, with a recogniser. The cause is usually that nothing forces the model to move through the text. As a quick repair, I split long texts at sentence ends, use repetition-aware sampling, and generate again when the transcript does not match. For the long term, I train with longer examples, tell the model its position in the text, or use a design with explicit lengths. After each change I check the prosody too, because a safer model often sounds flatter.

**Q2 (voice conversion). “The converted voice still sounds a bit like the source. Why?”** The content features contain more than content. Voice colour is in the early layers, and the pitch and speaking style pass through as well. I measure the similarity to source *and* target. Then I try a later layer, subtract the mean of the speaker, or round to semantic tokens. The coarser the content, the less of the source remains, but the more words are damaged. So I plot similarity against word errors and choose a point on this curve.

**Q3 (latency). “The first sound comes after 600 ms, the target is 250 ms. Where do you cut?”** I do not guess but record a time stamp at each border, for many real calls. Usually the wait for the end of the turn is the largest part, and a better decision there saves the most. Then come starting the text model early, speaking after the first phrase, smaller first chunks, a causal vocoder, and servers near the user. I look at the 95th percentile too. If the parts that cannot be shortened already add up to more than 250 ms, I say so and discuss another architecture.

**Q4 (contradiction). “The predicted mark went up, but listeners prefer the old model.”** I first check whether the listening test is reliable, with paired data and intervals. If it is, I believe the listeners. The predictor learned from other data and may reward clean, even speech, while the listeners miss expression. If the predictor was also used for training or selection, the model may have learned its weaknesses. I collect the sentences with the largest disagreement and use the predictor only to find clear failures.

**Q5 (data). “You need conversations with natural overlaps, but nearly all your data have one speaker.”** I use the real two-channel recordings that exist, such as telephone corpora. I create artificial dialogues with a synthesiser and copy the timing from real ones: gaps, overlaps, “mm-hm”. I separate mixed recordings into channels, knowing that this leaves traces of the other voice. The real data come last in training. At the end I compare the distribution of gaps and overlaps with that of people.

**Q6 (codebook). “Thirty percent of the entries of each codebook are never used.”** These entries receive no updates and stay where they are. I look at the perplexity per book and over time. I start from k-means, move dead entries to current frames and compare in a small, normalised space. In our program this raised the used entries from 147 to 212 of 256 and lowered the error from 0.255 to 0.180. FSQ is the alternative without a learned book. In the last books I also check quantiser dropout, because they are trained in fewer steps.

**Q7 (alignment). “How does VITS learn which frames belong to which phoneme without an aligner?”** For the current model, a table gives the score of each frame under each phoneme. Dynamic programming finds the best path that moves forward without skipping. The model is trained as if this path were true, and then the path is computed again. At the start the scores say little, so a phoneme may take far too many frames and keep them. It helps to add noise to the scores at the beginning. The found lengths train a duration predictor, and its errors are later heard as wrong rhythm.

**Q8 (endless sound). “Sometimes the output is a hum that never stops.”** If the repeated token alone has more probability than the nucleus, all others are cut off. Then the repetition is certain, not just likely. In our program 33 percent of the runs end like this. Repetition-aware sampling samples from the full distribution in such a case. I also limit the length by the number of characters and check each sentence with a recogniser. I test on long and strange inputs, since the fault is rare on normal ones.

**Q9 (pitch). “The voice sometimes jumps by an octave, mostly for low male voices.”** I listen to the training data and plot the measured pitch. Probably the measurement is wrong by a factor of 2, because a harmonic was stronger than the fundamental or because the search range ended too high. With a lower limit of 100 Hz, for example, a voice at 80 Hz cannot be found, and its double, 160 Hz, is chosen. I set the range for each speaker, use a tracker that follows the curve over time, and repair or remove doubtful training examples.

**Q10 (echo). “On speakerphone the assistant sometimes answers itself.”** I record the played signal and the microphone and measure the echo reduction before, during and after double talk. If it collapses during double talk, the filter adapts to the user's voice. If it falls slowly, the clocks of loudspeaker and microphone may differ. If it is poor only at high volume, the loudspeaker distorts. If it is always poor in large rooms, the filter is too short. After that I make the model robust as well: it receives the played signal and is trained with echo.

**Q11 (marks). “The new model has 4.21, the old one 4.15, each plus or minus 0.03 from 800 marks. Is it better?”** We cannot say yet. The interval was probably computed as if the 800 marks were independent. With 20 listeners the true one can be about four times as wide. I ask for the raw marks. If the same people judged the same sentences, I compute the differences and resample listeners and sentences. If not, I run a paired test. Then I ask whether 0.06 would matter to users.

**Q12 (watermark). “Every generated voice must be detectable from one second of telephone audio.”** I would not promise this. The strength grows only with the square root of the length. At one second our simple mark has $z\approx8$ without any attack. A telephone removes the high frequencies, and codecs remove what cannot be heard. I would train a mark for exactly this path, measure hits and false alarms on one-second clips, and combine it with records of who generated what. And I would say clearly that a missing mark does not show that a voice is real.

**Q13 (rewards). “After reinforcement learning the word errors fell by half, but users say the voice is boring.”** The reward paid only for clear words. Lively speech is a little harder for the recogniser, so it was selected away. I compare the range of the pitch before and after to confirm it. Then I use preferences of listeners, repeat the collection with the new model, and keep the word errors only as a limit: below a certain rate there is no further reward.

**Q14 (spoken questions). “Our model solves 80 percent of the questions as text and 60 percent as speech. What now?”** I add a third condition, the transcript made by the model itself. If it reaches 76 percent, only 4 points come from mishearing and 16 from working with speech. I also check whether the spoken version contains formulas that cannot be understood by ear, which would be a fault of the test. Then I try generating text before the answer and training the model on pairs of spoken and written questions. For hard questions in a product, I pass the transcript to a text model.

## Exercises

**Exercise 159.1.** A codec runs at 50 Hz with RVQ codebooks of 1,024 entries. How many codebooks fit in a 3 kbps budget?

*Solution.* An index into 1,024 entries needs 10 bits, because $2^{10}=1{,}024$. At 50 frames per second one book costs $50\cdot10=500$ bits per second. The budget is 3,000 bits per second, so $3{,}000/500=6$ books fit.

**Exercise 159.2.** With the delay pattern, how many sequential steps are needed for $T$ frames and $K$ codebooks, and why can codebook $k$ still condition on coarser codes of the same frame?

*Solution.* Book 1 starts at step 1 and finishes at step $T$. Each further book starts one step later. So book $K$ finishes at step $T+(K-1)$, and the total is $T+K-1$. Number the books from 1. The token of book $k$ for frame $t$ is predicted in step $t+k-1$. The token of book $k-1$ for the same frame was predicted in step $t+k-2$, one step earlier. All coarser books of this frame are therefore already in the context.

**Exercise 159.3.** Show that the expected first-audio latency of a chunked synthesiser grows linearly with chunk size and give the slope in the laboratory's setting.

*Solution.* Let $w$ be the wait for the text, $c$ the number of frames in a chunk, $s$ the time per frame and $d$ the decoder time. The first chunk is ready after $w+cs+d$. This is a straight line in $c$ with slope $s$. In the program $s=12$ ms per frame. From 4 to 25 frames the latency grows by $21\cdot12=252$ ms, which agrees with $430-178=252$.

**Exercise 159.4.** Design an evaluation of zero-shot voice cloning that guards against overestimating quality.

*Solution.* Use speakers that do not occur in the training data. Fix the length and quality of the samples. Let the model read texts that are unrelated to the sample. Compare the voice with *another* recording of the same person, not with the sample itself. Otherwise a model that copies the noise and the room of the sample gets a high score. Also measure the word errors, because a perfect voice with wrong words is useless. Add listening tests with intervals, and report the results by accent, age, gender and recording quality. Real recordings of the same speakers show which similarity can be reached at all.

**Exercise 159.5.** Why must a full-duplex model see its own speech stream as input?

*Solution.* There are three reasons. It must know what it has already said in order to go on sensibly. When it is interrupted, it must know at which word this happened. And its own voice can come back through the microphone. With its own stream as input it can learn that this sound is not the user.

**Exercise 159.6.** A codec encoder has strides 2, 4, 5 and 8 at 24 kHz. What is its frame rate, and how many RVQ codebooks of 1,024 entries give 6 kbps?

*Solution.* The strides multiply: $2\cdot4\cdot5\cdot8=320$. So one frame stands for 320 samples, and there are $24{,}000/320=75$ frames per second. A book costs $75\cdot10=750$ bits per second. For 6,000 bits per second we can use $6{,}000/750=8$ books.

**Exercise 159.7.** Write the monotonic alignment search recursion and its complexity, and explain why the alignment must be surjective.

*Solution.* The recursion is $Q_{i,j}=\ell_{ij}+\max(Q_{i,j-1},Q_{i-1,j-1})$ with $Q_{1,1}=\ell_{11}$, and all other cells of the first frame are $-\infty$. The table has $U$ rows and $T$ columns, and each cell looks at two others. So the time is proportional to $UT$. We go backwards from $Q_{U,T}$. Every token must get at least one frame, since a token without a frame would be a sound that is not spoken. The order must be kept because speech follows the order of the text.

**Exercise 159.8.** For a spread-spectrum watermark with amplitude $a$ in a signal of standard deviation $\sigma$, how many samples are needed for a mean detection score of $z=6$? Evaluate for $a=0.02$, $\sigma=0.32$ at 16 kHz.

*Solution.* The mean score is $z=a\sqrt n/\sigma$. Solve for $n$: first $\sqrt n=z\sigma/a$, then $n=(z\sigma/a)^2$. With the numbers, $6\cdot0.32/0.02=96$ and $96^2=9{,}216$ samples. At 16,000 samples per second this is 0.576 s. It is the length at which the *mean* score is 6. Single clips vary around it by about 1.

**Exercise 159.9.** Why does a biased autocorrelation estimate favour short lags, and how does that produce octave-up pitch errors?

*Solution.* The biased estimate adds $n-\tau$ products and divides by $n$. For a periodic signal every product has the same mean, so the peak at lag $\tau$ is multiplied by $1-\tau/n$. A longer lag has a smaller factor. Take $n=100$ and a period of 40. The factor is 0.6 at lag 40 and 0.8 at lag 20. If the second harmonic dominates, the true similarity at half the period may be 0.8 instead of 1. The results are $0.6\cdot1=0.60$ and $0.8\cdot0.8=0.64$. The short lag wins. The period appears half as long, so the pitch appears twice as high.

**Exercise 159.10.** Show that in a paired listening test with additive rater and item effects, these effects cancel in the per-rating difference between systems.

*Solution.* Let the mark for system $s$ from listener $i$ on sentence $j$ be $\mu_s+r_i+u_j+\epsilon_{sij}$. Here $r_i$ is the strictness of the listener, $u_j$ the difficulty of the sentence and $\epsilon_{sij}$ chance. Subtract the mark for A from that for B:

```math
(\mu_B+r_i+u_j+\epsilon_{Bij})-(\mu_A+r_i+u_j+\epsilon_{Aij})=\mu_B-\mu_A+\epsilon_{Bij}-\epsilon_{Aij}.
```

The terms $r_i$ and $u_j$ are gone. Two independent chance terms remain, so the variance is $2\sigma_\epsilon^2$. The average over $n$ pairs has standard error $\sqrt{2\sigma_\epsilon^2/n}$. For $\sigma_\epsilon=0.6$ and $n=800$ this is $\sqrt{0.72/800}=0.030$. The result depends on the assumption that the effects simply add. If some listeners prefer the style of system B, this preference does not cancel.

**Exercise 159.11.** Derive the NLMS update as a normalised gradient step and explain what goes wrong during double talk.

*Solution.* Let $d$ be the microphone signal and $e=d-w^\top x$. By the chain rule, the gradient of $\frac12e^2$ is $e$ times the gradient of $e$, and that is $-x$. So the gradient is $-ex$. A step against it adds a multiple of $ex$. We divide by $\lVert x\rVert^2$ and get $w\leftarrow w+\mu ex/\lVert x\rVert^2$. To see the effect of the division, compute the error for the same $x$ after the step: $d-w^\top x-\mu e\thinspace x^\top x/\lVert x\rVert^2=(1-\mu)e$. The error shrinks by the same factor for loud and quiet signals. During double talk, $d$ also contains the user's voice. It has nothing to do with $x$, but it is part of $e$. The steps become large and point in changing, useless directions, and $w$ leaves the room response.

### More practice, from easy to hard

All questions, numbers and solutions below are ours. Tables of measurements inside an exercise are invented for the exercise. The label “interview topic” marks subjects that public interview guides name, not questions reported from a particular company.

**Exercise 159.12 (easy).** A codec for 16 kHz audio moves forward by 640 samples per frame and uses four books of 256 entries. Find the frame rate, the length of a frame and the bit rate. How many times smaller is this than the waveform with 16 bits per sample?

*Solution.* There are $16{,}000/640=25$ frames per second, so a frame lasts 40 ms. An index into 256 entries needs 8 bits. The rate is $25\cdot4\cdot8=800$ bits per second. The waveform needs $16{,}000\cdot16=256{,}000$ bits per second. The ratio is 320.

**Exercise 159.13 (easy).** Quantise the vector (−2.7, 1.2) with the two books from the beginning of the chapter. Give the indices, the decoded vector and the squared error after each book.

*Solution.* In book 1 the nearest entry is index 1, (−3, 1). The residual is $(-2.7+3,\ 1.2-1)=(0.3,0.2)$, with squared error $0.09+0.04=0.13$. In book 2 the squared distances are $0.05^2+0.2^2=0.0425$ for index 0 and $0.3^2+0.05^2=0.0925$ for index 2. The other two are farther away. So we choose index 0 and decode $(-3,1)+(0.25,0)=(-2.75,1)$. The error is now 0.0425.

**Exercise 159.14 (easy).** A book has 8 entries. Two of them are used by 50 percent of the frames each. What is the perplexity? How many bits does an index cost, and how many bits of information does it carry at most?

*Solution.* The entropy is $-2\cdot0.5\ln0.5=\ln2$, and $e^{\ln2}=2$. So the book works like one with two entries. We pay $\log_28=3$ bits and carry at most $\log_22=1$ bit. Two thirds of the rate are wasted.

**Exercise 159.15 (easy, interview topic).** Synthesiser A needs 4 s for 10 s of sound and gives the first sound after 2 s. Synthesiser B needs 6 s for 10 s of sound and gives the first sound after 0.2 s. Which one do you choose for an audiobook and which one for a voice assistant?

*Solution.* The real-time factors are 0.4 and 0.6. Both are below 1, so neither has gaps on average. For an audiobook nobody waits for the first sound, and A costs less computation. For an assistant the first sound counts, so B is better. The real-time factor alone would have led to the wrong choice.

**Exercise 159.16 (easy).** A prompt with 60 characters lasts 4 s. Estimate the length and the number of mel frames for a text with 105 characters at 100 frames per second. Name a text for which this estimate is bad.

*Solution.* The speaker says $60/4=15$ characters per second. So the text lasts $105/15=7$ s, which is 700 frames. The estimate is bad for “In 1999”, for example. It has 7 characters, thus 0.47 s, but it is spoken as “in nineteen ninety-nine”. So count after the text normalisation. Pauses at commas are another source of error.

**Exercise 159.17 (medium).** Three phonemes and five frames. The log scores are

| | Frame 1 | Frame 2 | Frame 3 | Frame 4 | Frame 5 |
|---|---|---|---|---|---|
| Token 1 | −1 | −1 | −4 | −5 | −5 |
| Token 2 | −4 | −2 | −1 | −3 | −4 |
| Token 3 | −5 | −5 | −3 | −1 | −1 |

Fill the table of the alignment search and give the lengths of the phonemes.

*Solution.* The first row only adds up: −1, −2, −6, −11, −16. In the second row, frame 2 comes from the upper left: $-2+(-1)=-3$. Frame 3 is $-1+\max(-3,-2)=-3$, from the upper left. Frame 4 is $-3+\max(-3,-6)=-6$, and frame 5 is $-4+\max(-6,-11)=-10$. In the third row, frame 3 is $-3+(-3)=-6$. Frame 4 is $-1+\max(-6,-3)=-4$, from the upper left. Frame 5 is $-1+\max(-4,-6)=-5$, from the left. The best score is −5. Backwards: frame 5 token 3, frame 4 token 3, then token 2 in frame 3, then token 1 in frames 2 and 1. The lengths are 2, 1 and 2. Check: $-1-1-1-1-1=-5$.

**Exercise 159.18 (medium).** The codes do not fix whether a sample is +1 (probability 0.8) or −1. Which constant minimises the expected squared error, and which the expected absolute error? What does this mean for the sound?

*Solution.* The squared error is smallest at the mean, $0.8\cdot1+0.2\cdot(-1)=0.6$. For the absolute error, take $c$ between −1 and 1. The expected error is $0.8(1-c)+0.2(1+c)=1-0.6c$. It falls as $c$ grows, so $c=1$ is best. This is the median. The squared error gives a value that never occurs, here a quieter sample. The absolute error gives a real value, but always the same one, and the rarer version never appears. Neither gives the right variety. For that one needs sampling, or a loss that compares distributions.

**Exercise 159.19 (medium, interview topic).** A hum token has probability 0.7 in every step once it has appeared, and the nucleus is 0.9. The remaining probability is spread evenly over 30 tokens. How likely is a run of 50 further hums? What happens for a nucleus of 0.7?

*Solution.* Each other token has probability 0.01. The nucleus needs 0.9, so it takes the hum and 20 others. After scaling, the hum has $0.7/0.9=0.778$. Fifty in a row have probability $0.778^{50}\approx3.5\cdot10^{-6}$. With a nucleus of 0.7 only the hum is left, and the probability is 1. So a small change of the setting turns a very rare fault into a certain one. In a real model the probability of a repetition usually grows with the number of repetitions, so the first case is less safe than it looks.

**Exercise 159.20 (medium).** Pauses within a turn: 60 percent last 200 ms, 30 percent 450 ms and 10 percent 900 ms. Each speaker turn has two such pauses on average. How often per turn does the assistant interrupt for a timeout of 300, 500 and 1,000 ms? An interruption is as bad as 2,000 ms of waiting. Which of the three is best?

*Solution.* The shares of pauses that are longer are 0.4, 0.1 and 0. With two pauses per turn the assistant interrupts 0.8, 0.2 and 0 times. (This counts every such pause as an interruption, also a second one in the same turn.) The costs are $300+0.8\cdot2{,}000=1{,}900$, $500+0.2\cdot2{,}000=900$ and $1{,}000$. So 500 ms is best. If an interruption were as bad as 3,000 ms, the costs would be 2,700, 1,100 and 1,000, and the longest would win. The best timeout depends on what an interruption costs, and that must be found out from users.

**Exercise 159.21 (medium).** Three echo steps with $h=0.8$, $w=0$, $x=1$ in every step and $\mu=0.5$, $\delta=0$. Give $w$ after each step and the ERLE after the third. How does the ERLE grow with further steps, and why does it stop growing in reality?

*Solution.* The errors are 0.8, 0.4 and 0.2, and $w$ becomes 0.4, 0.6 and 0.7. The echo left after the third step is $0.8-0.7=0.1$. The ERLE is $10\log_{10}(0.8^2/0.1^2)=10\log_{10}64=18.1$ dB. Each step halves the remaining echo, so its energy falls to a quarter, which adds 6.0 dB per step. In reality there is noise in the microphone. It enters the error, and the filter then moves around the right value at random. A smaller $\mu$ makes this movement smaller, but the filter follows a changing room more slowly.

**Exercise 159.22 (medium).** You can pay for 1,200 marks. The deviations are 0.5 between listeners, 0.4 between sentences and 0.6 by chance. Compare 20 listeners with 60 sentences each and 60 listeners with 20 sentences each. Every listener hears all chosen sentences.

*Solution.* In the first case the variance is $0.25/20+0.16/60+0.36/1{,}200=0.0125+0.0027+0.0003=0.0155$, and the standard error is 0.124. In the second case it is $0.25/60+0.16/20+0.0003=0.0042+0.0080+0.0003=0.0125$, and the standard error is 0.112. Now the few sentences dominate. The best plan lies near equal contributions. If different listeners hear different sentences, one can have many of both, which is better still.

**Exercise 159.23 (medium, interview topic).** A stream needs one frame every 80 ms. The server computes a batch of $B$ streams in $15+0.7B$ ms. How many streams fit if you want 20 ms in reserve? The manager proposes to combine two frames per step, which costs $15+1.0B$ ms per step. What changes?

*Solution.* We need $15+0.7B\le60$, so $B\le64.3$, that is, 64 streams. With two frames per step there are 160 ms, and 140 ms after the reserve. Then $15+1.0B\le140$ gives $B=125$. Nearly twice as many streams fit. But the server has to wait for two frames, so the answer comes 80 ms later, and the reaction to an interruption becomes slower. For reading aloud this is a good exchange. For a conversation it uses up a large part of the time budget.

**Exercise 159.24 (medium).** A bank checks 200,000 calls per day for a watermark. One call in 10,000 contains marked, generated speech. The test finds 95 percent of the marks and has a false-alarm rate of $3\cdot10^{-5}$. How many alarms are there per day, and how many are right? May the bank conclude that the other calls are real voices?

*Solution.* There are 20 marked calls, of which 19 are found. The other 199,980 calls give $199{,}980\cdot3\cdot10^{-5}\approx6$ false alarms. So there are 25 alarms and 76 percent are right. An alarm is a reason to check, not to block an account. The conclusion about the other calls is wrong. A criminal will use a generator without a mark. The test says nothing about these calls.

**Exercise 159.25 (hard).** Show that a bigram model that sees only the previous step cannot avoid the averaging problem by predicting the mean, but can by sampling. Take a continuous latent that is $x_{t+1}=x_t+1$ or $x_t-1$ with equal probability, starting at 0. Compare the variance after $T$ steps for the mean predictor and for a sampler.

*Solution.* The mean of the next value is $x_t$. A model trained with squared error therefore outputs $x_{t+1}=x_t$, and starting from 0 it stays at 0 forever. The variance is 0. The sampler draws $+1$ or $-1$ at random. The steps are independent with variance 1, so after $T$ steps the variance is $T$, as in the data. The mean predictor has the smallest possible error in each step, and still its sequence looks like none of the real ones. A constant latent is a held sound or silence. This is why models with continuous latents need a small generative head.

**Exercise 159.26 (hard).** The best of $n$ versions is chosen by a reward $R=-E$. The error $E$ and the pitch range $P$ are normally distributed with standard deviations $\sigma_E$ and $\sigma_P$ and correlation $\rho>0$. How much does the expected pitch range fall if the expected error falls by $\Delta$? Check with the program of the chapter.

*Solution.* For normal variables the mean of $P$ given $E$ is $\mu_P+\rho\frac{\sigma_P}{\sigma_E}(E-\mu_E)$. The choice depends only on $E$. So the expected value of $P$ after the choice is this formula with the expected $E$ after the choice. The fall is $\rho\frac{\sigma_P}{\sigma_E}\Delta$. In the program, $E=5+0.5(P-4)+\text{noise}$ with $\sigma_P=1.5$ and a noise of 2. So the covariance is $0.5\cdot1.5^2=1.125$ and the variance of $E$ is $0.25\cdot2.25+4=4.5625$. The factor $\rho\sigma_P/\sigma_E$ is the covariance divided by the variance of $E$, which is 0.247. The error falls by about 3.0, so the pitch range falls by $3.0\cdot0.247\approx0.74$. The program shows about 0.7. The formula also says when there is no harm: if $\rho=0$. And more versions make $\Delta$ and therefore the damage larger.

**Exercise 159.27 (hard, interview topic).** Reported results for a new synthesiser:

| | Old | New |
|---|---|---|
| Word error rate | 4.0 % | 2.4 % |
| Speaker similarity | 0.72 | 0.79 |
| Predicted mark | 4.0 | 4.3 |
| Real-time factor | 0.30 | 0.25 |

In the test the prompt is also the reference for the similarity, and the texts are audiobook sentences. The product is a hotline that reads names, addresses and prices. Would you release it?

*Solution.* Not on the basis of this table. First, the similarity may be inflated. A model that copies the noise of the prompt gets a higher value. Use another recording of the same speaker. Second, the test texts do not fit the product. Names, addresses and prices are the difficult cases, and the recogniser may guess common names correctly although they were spoken badly. I would build a test from real templates with rare names and let people write down what they hear. Third, lower errors and a higher predicted mark can go together with flatter speech. A paired listening test would show it. Fourth, the real-time factor says nothing about the time to the first sound under load. If these tests agree with the table, I would start with a small share of the calls and watch how often callers ask for a repetition.

**Exercise 159.28 (hard, interview topic).** Design a service that translates a video call between German and English live. Each speaker hears the other in their own language, in a voice similar to the original. Give a delay budget and name the most important risks.

*Solution.* First clarify: two people or many, which topics, is a subtitle enough as a fallback, did everyone agree to the copy of the voice? For the delay, the largest part is not computation but waiting for enough words. As an example, take 1,500 ms of waiting for the meaning, 80 ms for the frame, 100 ms of computation, 80 ms of network and 40 ms of buffer, together 1,800 ms. A model that is twice as fast saves only 50 ms. A better decision when to begin translating may save several hundred.

As architecture I would start with a live recogniser, a text translation model that decides at each step whether to wait or to write, and a live synthesiser with a voice sample. Every part can be checked, and subtitles come for free. A direct speech-to-speech model can come later and keep emphasis better.

Spoken words cannot be taken back. A subtitle can still be corrected. So the voice should speak only the part that is certain, while the subtitle may run ahead. English and German texts have different lengths. If the translation takes 10 percent longer than the original, it falls behind by 6 seconds per minute. The system must speak a little faster, shorten the text or use pauses.

To evaluate, I report quality *and* delay as a curve, separately for each direction, because German verbs at the end make one direction harder. I add names, numbers and negations as separate tests, since a lost “not” is worse than a clumsy sentence. The main risks are a wrong translation that sounds confident, a voice used without consent, and echo that causes the system to translate its own output.

### Check the small calculations of this chapter

The next program repeats the calculations that we did by hand. If a number in the text were wrong, one of the tests would fail.

```python
# The small hand calculations of this chapter.
import numpy as np
near = lambda x, y, tol=6e-4: np.allclose(x, y, atol=tol, rtol=0)

# Mel scale, residual quantisation, rates.
mel = lambda f: 2595 * np.log10(1 + f / 700)
assert near([mel(200) - mel(100), mel(5100) - mel(5000)], [133, 20], 0.5)
book1, book2 = np.array([[3, -1], [-3, 1], [0, 3], [0, -3.]]), np.array([[.25, 0], [-.25, 0], [0, .25], [0, -.25]])
def rvq(v):
    r, idx, err = np.array(v, float), [], []
    for b in (book1, book2):
        i = ((r - b) ** 2).sum(1).argmin(); r = r - b[i]; idx.append(int(i)); err.append((r ** 2).sum())
    return idx, err
for v, idx, err in (((3.2, -1.1), [0, 0], [0.05, 0.0125]), ((-2.7, 1.2), [1, 0], [0.13, 0.0425])):
    got = rvq(v); assert got[0] == idx and near(got[1], err)
assert 75 * 8 * 10 == 6000 and 12.5 * 8 * 11 == 1100 and 25 * 4 * 8 == 800 and 256000 / 800 == 320

# Perplexity, scalar quantisation, nucleus, sway sampling, guidance.
p = np.array([.6, .3, .1]); H = -(p * np.log(p)).sum(); assert near([H, np.exp(H)], [0.898, 2.454], 1e-3)
grid = np.array([-1, -1 / 3, 1 / 3, 1]); q = [grid[abs(grid - v).argmin()] for v in (.8, -.2, .1, -.9)]; assert near(q, [1, -1 / 3, 1 / 3, -1])
assert near(0.65 ** 20, 0.0002, 5e-5) and near((0.7 / 0.9) ** 50 * 1e6, 3.5, 0.05)
assert near(1 - np.cos(np.pi * np.array([.25, .5, .75]) / 2), [0.076, 0.293, 0.617])
assert 1 + 2 * (3 - 1) == 5 and near(0.75 * -1 + 0.25 * 2, -0.25)

# Alignment search: the example and the exercise.
def mas_small(l):
    U, T = l.shape; Q = np.full((U, T), -np.inf); Q[0, 0] = l[0, 0]
    for j in range(1, T):
        for i in range(U): Q[i, j] = l[i, j] + max(Q[i, j - 1], Q[i - 1, j - 1] if i else -np.inf)
    i, dur = U - 1, [0] * U
    for j in range(T - 1, -1, -1):
        dur[i] += 1
        if j and i and Q[i - 1, j - 1] > Q[i, j - 1]: i -= 1
    return Q[-1, -1], dur
assert mas_small(np.array([[0, -1, -5], [-5, 0, 0.]])) == (0, [1, 2])
assert mas_small(np.array([[-1, -1, -4, -5, -5], [-4, -2, -1, -3, -4], [-5, -5, -3, -1, -1.]])) == (-5, [2, 1, 2])

# Autocorrelation of 1, 0, -1, 0 repeated; the octave error of exercise 159.9.
s = np.tile([1, 0, -1, 0], 3); ac = [int((s[:12 - k] * s[k:]).sum()) for k in (2, 4, 8)]; assert ac == [-5, 4, 2]
assert near([0.6 * 1, 0.8 * 0.8], [0.60, 0.64])

# Echo: two steps, one step of double talk; the exercise; decibels.
w = 0.0; trace = []
for user in (0, 0, 3): e = 0.5 * 2 + user - w * 2; w += 0.5 * e * 2 / 4; trace.append(w)
assert near(trace, [0.25, 0.375, 1.1875]) and near(10 * np.log10(64), 18.06, 0.01) and near(10 ** -0.54, 0.288)

# Listening tests.
se = lambda R, I, n: np.sqrt(0.25 / R + 0.16 / I + 0.36 / n)
assert near([se(20, 40, 800), np.sqrt(0.77 / 800), np.sqrt(0.72 / 800)], [0.130, 0.031, 0.030]) and near([se(20, 60, 1200), se(60, 20, 1200)], [0.124, 0.112])

# Watermark, latency, packets, timeouts.
assert near(0.02 * np.sqrt(8000) / np.sqrt(0.1), 5.66, 0.01) and near((6 * 0.32 / 0.02) ** 2, 9216) and near(0.02 * np.sqrt(16000 / 0.1), 8, 0.01)
assert [120 + 12 * c + 10 for c in (1, 4, 25)] == [142, 178, 430] and 500 + 60 + 200 + 120 + 80 + 40 == 1000
assert near([t + 2 * s * 2000 for t, s in ((300, .4), (500, .1), (1000, 0))], [1900, 900, 1000])

# Worked design.
assert 310 + 40 + 150 + 60 + 40 + 40 == 640 and 80 + 80 + 60 + 40 + 40 == 300 and 20 + 0.5 * 80 == 60
gpus = int(np.ceil(10000 / 80 * 1.25)); per_pos = 32 * 2 * 1024 * 2; call = per_pos * 3750 / 1e9
assert gpus == 157 and per_pos == 131072 and near([call, 80 * call, 4 * 80 * call], [0.49, 39.3, 157.3], 0.05)
assert gpus * 24 * 2 == 7536 and near(7536 / 7.2e6 * 100, 0.105)

# Remaining exercises.
assert near(0.8 * 1 - 0.2, 0.6) and int((60 - 15) / 0.7) == 64 and 140 - 15 == 125
assert near(199980 * 3e-5, 6.0, 0.01) and near(19 / 25, 0.76)
assert near(1.125 / 4.5625, 0.2466) and near(3 * 1.125 / 4.5625, 0.74, 0.01)
print("all small examples of this chapter: passed")
```

## Fundamentals and follow-up

### Codec rates and streaming delays

**Fundamentals.** A speech codec produces 50 frames per second with one eight-bit code per frame. What is its raw code rate?

**Follow-up.** Four eight-bit codebooks are emitted at each of those 50 frames per second. Find rate and distinguish it from algorithmic delay.

### Worked solutions

**Fundamentals.** Each frame has one code of 8 bits. With 50 frames per second the rate is $50\cdot8=400$ bits per second. Headers and protection against errors come on top.

**Follow-up.** Four codes of 8 bits are 32 bits per frame, and $50\cdot32=1{,}600$ bits per second. The delay is a different quantity. It says how much sound must have arrived before the first output is possible. A frame lasts $1000/50=20$ ms in both cases, so the rate is four times as high and the frame delay is the same. If the encoder also needs 40 ms of future sound, the delay rises to 60 ms and the rate does not change.

## Further reading

Neil Zeghidour et al., "SoundStream" (IEEE/ACM TASLP 2021); Alexandre Défossez et al., "High fidelity neural audio compression" (EnCodec, TMLR 2023); Rithesh Kumar et al., "High-fidelity audio compression with improved RVQGAN" (DAC, NeurIPS 2023); Wei-Ning Hsu et al., "HuBERT" (IEEE/ACM TASLP 2021); Xin Zhang et al., "SpeechTokenizer" (ICLR 2024); Zalán Borsos et al., "AudioLM" (IEEE/ACM TASLP 2023); Chengyi Wang et al., "Neural codec language models are zero-shot text to speech synthesizers" (VALL-E, 2023); Jade Copet et al., "Simple and controllable music generation" (MusicGen, NeurIPS 2023); Alexandre Défossez et al., "Moshi: a speech-text foundation model for real-time dialogue" (2024); Matthew Le et al., "Voicebox" (NeurIPS 2023); Yushen Chen et al., "F5-TTS" (2024); Zeqian Ju et al., "NaturalSpeech 3" (ICML 2024); Zhihao Du et al., "CosyVoice" (2024); Jungil Kong et al., "HiFi-GAN" (NeurIPS 2020); Hubert Siuzdak, "Vocos" (ICLR 2024); Jaehyeon Kim et al., "Glow-TTS" (NeurIPS 2020) and "VITS" (ICML 2021); Alec Radford et al., "Robust speech recognition via large-scale weak supervision" (Whisper, ICML 2023); Changli Tang et al., "SALMONN" (ICLR 2024); Yunfei Chu et al., "Qwen-Audio" (2023); Dong Zhang et al., "SpeechGPT" (Findings of EMNLP 2023); Tu Anh Nguyen et al., "SpiRit-LM" (TACL 2025); Jin Xu et al., "Qwen2.5-Omni technical report" (2025); Matthew Baas et al., "Voice conversion with just nearest neighbors" (Interspeech 2023); Tanya Stivers et al., "Universals and cultural variation in turn-taking in conversation" (PNAS 2009); Takaaki Saeki et al., "UTMOS" (Interspeech 2022); Robin San Roman et al., "Proactive detection of voice cloning with localized watermarking" (AudioSeal, ICML 2024). On codecs and quantisation: Fabian Mentzer et al., "Finite scalar quantization: VQ-VAE made simple" (ICLR 2024); Jungil Kong et al. (HiFi-GAN, above) for the multi-period discriminator and loss weights; Sang-gil Lee et al., "BigVGAN" (ICLR 2023). On synthesis: Jonathan Shen et al., "Natural TTS synthesis by conditioning WaveNet on mel spectrogram predictions" (Tacotron 2, ICASSP 2018); Yi Ren et al., "FastSpeech 2" (ICLR 2021); Sanyuan Chen et al., "VALL-E 2" (2024), for repetition-aware sampling and grouped code modelling; Sefik Emre Eskimez et al., "E2 TTS" (2024). On prosody: Alain de Cheveigné and Hideki Kawahara, "YIN, a fundamental frequency estimator for speech and music" (JASA 2002). On dialogue: Erik Ekstedt and Gabriel Skantze, "Voice activity projection" (Interspeech 2022); Simon Haykin, *Adaptive Filter Theory* (5th edition, 2014), for NLMS and echo cancellation. On listening tests: ITU-T Recommendation P.800 (MOS methodology) and P.808 (crowdsourced listening tests). Chapters 22–24, 33, 52, 86, 153 and 158 develop related topics.

*Added in December 2026.* On continuous latents: [Continuous Audio Language Models](https://arxiv.org/abs/2509.06926) (2025). On synthesis: [MaskGCT](https://arxiv.org/abs/2409.00750) (2024), [CosyVoice 2](https://arxiv.org/abs/2412.10117) (2024), [CosyVoice 3](https://arxiv.org/abs/2505.17589) (2025) and [Qwen3-TTS](https://arxiv.org/abs/2601.15621) (2026). On rewards and prosody: [No Verifiable Reward for Prosody](https://arxiv.org/abs/2509.18531) (2025). On the gap between spoken and written questions: [VERA](https://arxiv.org/abs/2509.26542) (2025) and [TARS](https://arxiv.org/abs/2601.05543) (2026). On full-duplex dialogue: [Full-Duplex-Bench](https://arxiv.org/abs/2503.04721) (2025), [PersonaPlex](https://arxiv.org/abs/2602.06053) (2026) and [D2](https://arxiv.org/abs/2610.17124) (2026). On simultaneous translation: [Hibiki](https://arxiv.org/abs/2502.03382) (2025) and [Hibiki-Zero](https://arxiv.org/abs/2602.11072) (2026). On evaluation and watermarks: [EmergentTTS-Eval](https://arxiv.org/abs/2505.23009) (2025) and [a robustness test of audio watermarks](https://arxiv.org/abs/2505.19663) (2025). For these papers we read the abstracts and search extracts, not every full text, and the numbers quoted in the chapter are those of the authors. Public interview guides, for example [an audio and text interview track](https://kennethli319.github.io/audio-text-ml-course/lessons/senior-ml-interview-track.html), name subjects such as streaming, alignment faults and evaluation. We found no list of questions reported by candidates for speech generation roles.

