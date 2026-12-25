# Real-time speech, audio, and streaming perception

Marta is cooking. Her hands are covered with dough, the extractor hood is loud, and a small loudspeaker on the shelf is playing music. She says: “Nora, set a timer for … twenty minutes.” Nora is the assistant that lives in the loudspeaker. A moment later a voice answers: “Twenty minutes, starting now.”

This looks simple, but look at the three dots. Marta paused because she had to read the recipe. Nora must decide whether the pause was the end of the request or only a pause. Answer too soon, and Nora interrupts her. Wait too long, and the conversation feels slow, even if every computer in the chain is fast. And this is only one decision. The microphone also hears the hood and Nora's own music. Somewhere a program must notice the word “Nora” among all the other words of the day, without sending the whole day to a server. Another one must turn sound into words while the sound is still arriving.

This chapter follows Marta's sentence from her mouth to the answer in her ear. At each station we ask the same three questions. What does this station need to know? What does a mistake cost? And above all: **how long must it wait before it can know?** The last question separates systems for sound from most other systems in this book. A web page can be loaded faster with a faster computer. Nobody can hear the end of a sentence before it has been spoken.

You need no knowledge of signal processing or of speech recognition. Chapter 52 of the first volume develops the models for speech with their theory, and Chapter 159 the generation of speech with language models. Where this chapter needs a result from there, it explains it again briefly. All programs run on an ordinary computer and make their own sounds. The numbers of the kitchen are invented.

## Anatomy of a voice pipeline

### One sentence, from the mouth to the answer

Most assistants are a **cascade**: a chain of separate programs, each of which hands its result to the next. Let us walk along the chain once, with the names that you will hear in an interview.

The microphone turns the pressure of the air into numbers. First the sound is cleaned. **Echo cancellation** removes the sound that the loudspeaker itself is playing, and **noise reduction** weakens the hood. Then the **wake-word detector** listens for one single word, “Nora”. It runs day and night on the device, so it must be tiny. As long as it hears nothing, no sound leaves the kitchen.

After the wake word, the sound goes to a larger program, on the device or on a server. **Voice activity detection** says for each short moment whether somebody is speaking. **Streaming automatic speech recognition** (ASR) writes down the words, and it does so while Marta is still speaking: first “set”, then “set a timer”. These unfinished texts are called **partial results**. The **endpointer** decides when the request is complete. The last text is then called the **final result**.

Now the text must be understood; the classic name for this station is **natural-language understanding**. A language model, or a simpler program for frequent commands, finds out what is wanted and calls a tool, here the clock. It writes an answer. **Speech synthesis**, or **text-to-speech** (TTS), turns the answer into sound, and the loudspeaker plays it.

Newer systems melt several of these stations into one model that hears and speaks directly. We come to them later in this chapter. But the questions stay the same, and so it is worth understanding the stations one by one.

### The latency budget

The user feels only one time: from the end of her speech to the beginning of the answer. We call it the **response time**, or response latency. It is not the time of any single program. Designers therefore write a **latency budget**, which gives each station a part of the total. Here is one for a target of about 800 milliseconds (ms).

| Station | Plausible part | What decides it |
|---|---|---|
| Decide that the user has finished | 200–300 ms | how much silence we wait for |
| Final text after that decision | 50–100 ms | the recognizer |
| Understand, and write the first phrase | 200–300 ms | the language model, and tools |
| First piece of speech | about 100 ms | the synthesizer |
| Network, buffers, loudspeaker | the rest | the connection |

These are typical allocations, not measurements. Two things are worth noticing. The first line is often the largest, and it is not a calculation at all but pure waiting. A faster computer does not shorten it. And it is the most delicate line, because saving here means interrupting people.

How fast is fast enough? People are the standard. A study of ten languages by [Stivers and others](https://doi.org/10.1073/pnas.0903616106) (2009) found that speakers everywhere avoid both talking at the same time and long silences between turns, and that the average gap of each language lies within 250 ms of the mean over all languages. People manage this because they do not wait for silence. They foresee the end of the sentence. A machine that only waits for silence can never be as quick as they are.

### Everything streams

What if each station waited for the complete result of the one before it? Marta speaks for three seconds, and the recognizer would then start on three seconds of sound. The language model would write its full answer of 60 words, and only then would the synthesis begin. The answer would come after many seconds.

The remedy is **streaming**: every station begins with the first piece of its input and passes on its first piece of output as soon as possible. The recognizer works while Marta is speaking, so at the end of her sentence almost all the work is done. The language model delivers word after word. As soon as the first phrase is there, the synthesizer starts with it, and while the phrase is being played, the rest is still being written.

So for the response time, only the *first piece* of each station counts. For the rest, each station must only be faster than the sound is played. This gives us two different measures. The **time to the first piece** is a delay. The **real-time factor**, RTF, is a speed:

```math
\mathrm{RTF}=\frac{\text{computing time}}{\text{duration of the sound}}.
```

If a recognizer needs 0.3 seconds for one second of sound, its RTF is 0.3. Some tables give the inverse, here 3.3, and call it RTFx. A value above 1 means that a live stream falls further and further behind. An excellent real-time factor says nothing about the delay: a program that waits for the end of a recording and then transcribes an hour in ten seconds has an RTF of 0.003, and it is useless for a live conversation.

### Starting on a guess

One can go one step further. The language model could start *before* we know that Marta has finished. After 200 ms of silence, the text so far is “set a timer for twenty minutes”. We let the language model write an answer, but we do not play it. If Marta goes on speaking, we throw it away. If not, a part of the waiting time was used. This is a **speculative start**.

When is it worth it? Let the endpointer wait $h$ seconds and the guess start after $s$ seconds of silence, with $s< h$. The language model needs $m$ seconds for the first phrase. Without the guess, the phrase is ready at $h+m$. With it, the phrase is ready at $s+m$, but it may not be played before $h$. So the time is $\max(h,s+m)$, and we save

```math
h+m-\max(h,s+m)=\min(m,\ h-s).
```

With $h=0.7$, $s=0.2$ and $m=0.3$ this is $\min(0.3,0.5)=0.3$ seconds: the language model has become free of charge in time. It is not free in money. Each pause longer than $s$ costs a started and wasted calculation. If a request contains on average 1.5 such pauses besides the true end, we pay for 2.5 starts per answer. And one rule must never be broken: a guess may *read*, but it may not *act*. Setting a timer or sending a message waits for the final decision.

### The second number: word error rate

Besides time, one more number accompanies us: how many words are wrong? Marta said “call anna on her mobile”, and the recognizer wrote “call ana on a mobile phone”. We compare both texts and count the smallest number of single changes that turn the true text, the **reference**, into the written one, the **hypothesis**. There are three kinds of change. A **substitution** replaces a word, a **deletion** loses one, and an **insertion** adds one. Here “anna” became “ana”, “her” became “a”, and “phone” was added. With $S$ substitutions, $D$ deletions, $I$ insertions and $N$ words in the reference, the **word error rate** is

```math
\mathrm{WER}=\frac{S+D+I}{N}=\frac{2+0+1}{5}=0.6.
```

It can be larger than 1, because there is no limit for insertions. A recognizer that writes ten words when somebody says “yes” has a WER of at least 9.

How does a computer find the *smallest* number of changes? With a table. Let $D_{ij}$ be the smallest number of changes between the first $i$ words of the reference and the first $j$ words of the hypothesis. To turn $i$ words into nothing, we need $i$ deletions, so $D_{i0}=i$, and in the same way $D_{0j}=j$. For the other cells, look at the last step. There are only three possibilities. Either the last word of the reference was deleted, and before that we had $D_{i-1,j}$ changes. Or the last word of the hypothesis was inserted, after $D_{i,j-1}$ changes. Or the two last words face each other, after $D_{i-1,j-1}$ changes, and this costs 1 if they differ and nothing if they are equal. We take the cheapest:

```math
D_{ij}=\min\left(D_{i-1,j}+1,\quad D_{i,j-1}+1,\quad D_{i-1,j-1}+[r_i\ne h_j]\right).
```

The bracket $[r_i\ne h_j]$ is 1 if the two words differ and 0 otherwise. A small example is “play next” against “play the next”. The table has the rows (nothing, play, next) and the columns (nothing, play, the, next).

| | – | play | the | next |
|---|---|---|---|---|
| – | 0 | 1 | 2 | 3 |
| play | 1 | 0 | 1 | 2 |
| next | 2 | 1 | 1 | 1 |

The corner shows one change, the inserted “the”. This is the **edit distance**, and Chapter 119 treats such tables in general. The program fills the table and then walks back from the corner, to count each kind of change separately.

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

The second hypothesis has a WER of 0.6, although a person would still understand most of it. The third loses “the” and adds “please” and gets 0.5, although it is completely right in meaning. So the WER is useful for comparing recognizers, but it does not say whether the right person was called. The section on evaluation comes back to this.

### Practice

**Question.** A colleague made the recognizer twice as fast and expects that the assistant now feels twice as fast. The budget is 300 ms for the end of speech, 80 for the final text, 250 for the first phrase, 100 for the first sound and 70 for the network. What do you answer?

*Answer.* The total is 800 ms. The recognizer has 80 of it, so the change saves 40 ms, or 5 percent. Waiting for the end of the sentence is the largest part. A better decision there, or a speculative start of the language model, saves much more.

**Question.** The endpointer waits 0.6 s, the guess starts after 0.25 s, and the first phrase takes 0.5 s. How much does the guess save?

*Answer.* $\min(0.5,\ 0.6-0.25)=0.35$ seconds. The phrase is ready 0.75 s after the last word instead of 1.1 s.

## Sound as numbers

### Samples

Sound is a small, fast change of the air pressure. A microphone measures this pressure many times per second and writes down a list of numbers, the **samples**. Speech systems usually take 16,000 samples per second. One says: the **sampling rate** is 16 kilohertz (kHz). Telephone lines traditionally use 8 kHz, and music on a CD 44.1 kHz.

A pure tone goes up and down regularly. The number of repetitions per second is its **frequency**, measured in **hertz** (Hz). How many samples are needed to describe it? At least a little more than two per repetition, one for the way up and one for the way down. So a rate of $f_s$ can represent only frequencies below $f_s/2$. This limit is the **Nyquist frequency**: 8,000 Hz for 16 kHz, and only 4,000 Hz for the telephone.

What happens to a higher tone? It does not disappear. It returns in disguise. Take a tone of 5,000 Hz and sample it 8,000 times per second. Sample number $n$ has the value $\cos(2\pi\cdot5000\thinspace n/8000)$. Now compare with a tone of 3,000 Hz: $\cos(2\pi\cdot3000\thinspace n/8000)$. Since $5000=8000-3000$, the first angle is $2\pi n-2\pi\cdot3000\thinspace n/8000$. Whole turns do not change a cosine, and neither does the sign of the angle. So all samples are equal. This is **aliasing**. Afterwards nobody can separate the false tone from a real one, so a filter must remove the high frequencies *before* sampling. If somebody converts recordings from 16 to 8 kHz by simply dropping every second sample, the recognizer gets worse for a reason that is hard to find.

A practical case of this kind is even more frequent. A recognizer was trained at 16 kHz and receives telephone sound that was converted from 8 to 16 kHz. The rate is right, but above 4 kHz there is nothing. The sounds “s” and “f” live mostly there. So one trains with telephone sound too, or with recordings whose upper half was removed on purpose.

### Loudness in decibels

The ear reacts to ratios. Therefore loudness is given on a logarithmic scale. If $P$ is the power of a sound, the mean of the squared samples, and $P_0$ a reference power, the level in **decibels** (dB) is

```math
L=10\log_{10}\frac{P}{P_0}.
```

Ten times the power is $+10$ dB, twice the power is about $+3$ dB, and half is $-3$ dB. Doubling the *samples* gives four times the power, about $+6$ dB. In a computer, one often takes a signal with mean square 1 as the reference, so normal levels are negative.

The most important ratio is the **signal-to-noise ratio**, SNR: the power of the speech divided by the power of everything else, in decibels. At 20 dB the speech has 100 times the power of the noise. At 0 dB both are equal, as in Marta's kitchen with the hood on the highest step.

### Frames and the spectrogram

A single sample says nothing about a vowel. A whole second contains several sounds. In between, there is a length at which speech hardly changes: about 25 ms. So one cuts the sound into **frames** of 25 ms, and a new frame starts every 10 ms. At 16 kHz a frame has 400 samples, and the step is 160 samples. The frames overlap, so that nothing at the edges is lost.

How many frames has a recording of $n$ samples? The first needs 400 samples, and every further one 160 more. So there are $1+\lfloor(n-400)/160\rfloor$ frames, where the brackets mean rounding down. One second has $1+\lfloor15600/160\rfloor=1+97=98$.

For each frame we ask which tones it contains. The **Fourier transform** answers this. It compares the frame with pure tones of many frequencies and gives the strength of each. Before that, the frame is faded in and out with a smooth **window**, because a hard edge would look like a mixture of all tones. All the strengths, written side by side over time, form the **spectrogram**: time to the right, frequency upwards, brightness for strength. In this picture one can see vowels as bright horizontal bars. The bars are the **formants**, resonances of the throat and mouth, and their heights distinguish an “ah” from an “ee”.

Finally the frequencies are grouped into bands which are narrow for low tones and wide for high ones, similar to the ear, and the logarithm is taken. The result is the **log-mel spectrogram**: for each 10 ms a row of, for example, 80 numbers. Chapter 52 derives the bands. This is the input of most recognizers.

All sounds of this chapter are artificial, because they must be created by the programs themselves. The first program builds a voice. A vowel is a sum of many tones, the multiples of the **pitch**, made stronger near two formants. An “s” is hissing noise. A word is a chain of such sounds. The program lets this voice say Marta's sentence, without “a” and “for”, and measures it.

```python
import numpy as np
# An artificial voice for the whole chapter. Vowels are sums of harmonics, shaped by
# two resonances (formants); S is hissing noise. Words are short chains of sounds.
KIT_RATE = 16_000
KIT_VOWELS = {"A": (700, 1200), "E": (500, 1900), "I": (300, 2300),
              "O": (500, 900), "U": (300, 700)}
KIT_WORDS = {"nora": "OUA", "set": "SE", "timer": "AIE", "twenty": "EUI",
             "ten": "EI", "minutes": "IUS", "stop": "SOU", "music": "UIU"}

def kit_sound(name, seconds, pitch, rng):
    t = np.arange(int(seconds * KIT_RATE)) / KIT_RATE
    if name == "S":
        x = np.diff(rng.standard_normal(len(t) + 1)) * 0.25
    else:
        f = pitch * np.arange(1, int(4000 / pitch) + 1)
        gain = sum(1 / (1 + ((f - peak) / 120) ** 2) for peak in KIT_VOWELS[name])
        phase = rng.uniform(0, 2 * np.pi, len(f))
        waves = np.sin(2 * np.pi * f[:, None] * t + phase[:, None])
        x = (gain[:, None] * waves).sum(0)
    fade = np.minimum(1, np.minimum(t, t[::-1]) / 0.015)
    return 0.1 * x / np.sqrt(np.mean(x ** 2)) * fade

def kit_say(words, rng, pitch=None, gap=(0.05, 0.12), lead=0.3, tail=0.3):
    """Return the waveform and, for each word, its start and end in seconds."""
    pitch = pitch or rng.uniform(100, 240)
    parts, spans, now = [np.zeros(int(lead * KIT_RATE))], [], lead
    for word in words:
        begin = now
        for name in KIT_WORDS[word]:
            piece = kit_sound(name, rng.uniform(0.08, 0.14), pitch, rng)
            parts.append(piece)
            now += len(piece) / KIT_RATE
        spans.append((word, begin, now))
        silence = np.zeros(int(rng.uniform(*gap) * KIT_RATE))
        parts.append(silence)
        now += len(silence) / KIT_RATE
    parts.append(np.zeros(int(tail * KIT_RATE)))
    return np.concatenate(parts), spans

def kit_frames(x, width=400, hop=160):
    return np.lib.stride_tricks.sliding_window_view(x, width)[::hop]

def kit_level(x):
    """Level in decibels relative to a signal of root mean square 1."""
    return 10 * np.log10(np.mean(x ** 2, axis=-1) + 1e-10)

kit_rng = np.random.default_rng(8610)
command = ["nora", "set", "timer", "twenty", "minutes"]
voice, spans = kit_say(command, kit_rng, pitch=180)
frames = kit_frames(voice)
print(f"{len(voice)} samples, {len(voice) / KIT_RATE:.2f} s, {len(frames)} frames")
for word, begin, end in spans:
    print(f"{word:8s} {begin:.2f} to {end:.2f} s")
spectrum = np.abs(np.fft.rfft(frames * np.hanning(400), 512)) ** 2
middle = int((spans[2][1] + 0.05) / 0.010)
strongest = np.argmax(spectrum[middle]) * KIT_RATE / 512
print(f"inside 'timer': strongest frequency {strongest:.0f} Hz, "
      f"level {kit_level(frames[middle]):.1f} dB; in the first pause "
      f"{kit_level(frames[5]):.0f} dB")
# Aliasing: a 5 kHz tone, sampled 8,000 times per second without a filter.
tone = np.cos(2 * np.pi * 5000 * np.arange(8000) / 8000)
heard = np.argmax(np.abs(np.fft.rfft(tone)))
print("5 kHz tone sampled at 8 kHz appears at", heard, "Hz")
```

The sentence lasts 2.65 seconds, which gives 42,452 samples and 263 frames. Inside “timer”, the strongest frequency is 719 Hz, close to 700, the first resonance that we gave to the vowel A. The last line shows the disguised tone: 5,000 Hz appears as 3,000 Hz.

### What a frame costs in time

Here waiting begins. A frame is complete only when its last sample has arrived. So the earliest news about a sound comes up to 25 ms later, before any calculation. This kind of delay is called **algorithmic latency**. It follows from how the method works, and even an infinitely fast computer has it. The other kind, **compute latency**, comes from calculation, and money can reduce it. Keep the two apart in every discussion about delay.

## Cleaning the sound

### Noise reduction, and why it can hurt

The hood makes an almost constant noise. In a moment without speech we can measure how strong it is at each frequency. Let $N$ be the power of the noise at one frequency, and $S$ the power of the speech in the present frame. The microphone delivers a mixture $X$ of both. We multiply it by a number $g$ between 0 and 1. Which $g$ brings $gX$ closest to the speech?

The error has two parts. The speech is reduced, and $(1-g)$ of it is missing. The noise that remains is $g$ times the old one. If speech and noise have nothing to do with each other, the powers of the two errors add up:

```math
E(g)=(1-g)^2S+g^2N.
```

Set the derivative to zero: $-2(1-g)S+2gN=0$, so $gS+gN=S$, and

```math
g=\frac{S}{S+N}.
```

This is the **Wiener gain**. If the speech has three times the power of the noise, $g=3/4$. Where there is only noise, $g=0$. Where there is only speech, $g=1$. The frequencies are treated one by one, so the hood is damped between the harmonics of the voice.

In reality we do not know $S$. We see only the total power $P$, and we estimate $S\approx P-N$. The noise jumps up and down around its mean, so the estimate is often too large or too small. This gives two well-known faults. Isolated remains of noise sound like small bells, the **musical noise**. And weak speech, such as an “f”, is taken for noise and removed. One can subtract more than $N$, to be sure, and one can set a **floor** for the gain, so that nothing is removed completely. The program tries this. It also applies the same gains to the clean speech alone, to see how much speech was lost.

```python
import numpy as np
# Noise reduction in the frequency domain with the Wiener gain S / (S + N).
nr_rng = np.random.default_rng(8611)

def nr_stft(x, width=512, hop=128):
    window = np.sqrt(np.hanning(width + 1)[:-1])
    return np.fft.rfft(kit_frames(x, width, hop) * window)

def nr_istft(X, length, width=512, hop=128):
    window = np.sqrt(np.hanning(width + 1)[:-1])
    out, weight = np.zeros(length), np.zeros(length)
    for k, frame in enumerate(np.fft.irfft(X, width)):
        out[k * hop:k * hop + width] += frame * window
        weight[k * hop:k * hop + width] += window ** 2
    return out / np.maximum(weight, 1e-3)

def nr_clean(noisy, strength, floor):
    X = nr_stft(noisy)
    power = np.abs(X) ** 2
    # Nobody speaks in the first 0.25 s: measure the noise there.
    noise = power[:30].mean(0)
    signal = np.maximum(power - strength * noise, 0)
    gain = np.maximum(signal / (signal + noise), floor)
    return nr_istft(X * gain, len(noisy)), gain, X

def nr_db(a, b):
    return 10 * np.log10(np.sum(a ** 2) / np.sum(b ** 2))

clean, _ = kit_say(command, nr_rng, pitch=180, lead=0.6)
# The hood: noise that is strong at low frequencies.
hood = np.zeros(len(clean))
white = nr_rng.standard_normal(len(clean))
for i in range(1, len(hood)):
    hood[i] = 0.9 * hood[i - 1] + white[i]
hood *= 0.07 / hood.std()
noisy = clean + hood
inside = slice(2048, -2048)
print(f"before: SNR {nr_db(clean[inside], (noisy - clean)[inside]):.1f} dB")
for strength, floor in [(1.0, 0.1), (3.0, 0.1), (10.0, 0.0)]:
    out, gain, _ = nr_clean(noisy, strength, floor)
    # The same gains applied to speech alone and to noise alone.
    voice_part = nr_istft(nr_stft(clean) * gain, len(clean))
    noise_part = nr_istft(nr_stft(hood) * gain, len(clean))
    print(f"strength {strength:4.1f}, floor {floor:.1f}: "
          f"noise {nr_db(noise_part[inside], hood[inside]):6.1f} dB, "
          f"speech lost {nr_db((voice_part - clean)[inside], clean[inside]):6.1f} dB, "
          f"total SNR {nr_db(clean[inside], (out - clean)[inside]):5.1f} dB")
```

| Strength, floor | Noise | Speech lost, relative to the speech | SNR in total |
|---|---|---|---|
| No reduction | 0 dB | nothing | 0.1 dB |
| 1, floor 0.1 | −6.4 dB | −14.7 dB | 5.8 dB |
| 3, floor 0.1 | −10.5 dB | −11.8 dB | 8.1 dB |
| 10, no floor | −17.0 dB | −7.6 dB | 7.2 dB |

The third column compares the damage with the speech itself: −14.7 dB are 3 percent of its energy, and −7.6 dB are 17 percent. The strongest cleaning removes the most noise, but in total it is no longer the best, because it destroys speech. Listeners like a quiet background. A recognizer sees it differently. It was trained with noise, and it can handle noise. It has never seen the holes that the cleaning leaves behind.

This is not only theory. [A study with medical recordings](https://arxiv.org/abs/2512.17562) (Chondhekar and others, 2025) compared four modern recognizers with and without one method of noise reduction. In all 40 combinations of model and noise condition, the original noisy sound gave fewer errors. [A second study](https://arxiv.org/abs/2603.04710) (Islam and others, 2026) found the same for a modern separation model in front of Whisper: the sound became cleaner by the usual measure, and the word error rate rose. So never judge noise reduction by the sound alone. Measure the error rate of *your* recognizer with and without it. Often the best answer is to clean the sound for people and to give the recognizer the original.

### The assistant hears itself

Nora speaks and plays music. The microphone sits a few centimetres away and hears it, much louder than Marta. Without a remedy, Nora would interrupt herself with her own voice.

But we know exactly what we are playing. If we also knew how the kitchen changes it on the way from the loudspeaker to the microphone, we could calculate the echo and subtract it. The way is described by a list of numbers $h_0,h_1,h_2,\dots$, one for each delay: how strongly does a sample arrive after 0, 1, 2 steps, directly or by a reflection from a wall? This list is the **impulse response** of the room. The echo at time $n$ is then

```math
\text{echo}[n]=h_0\thinspace x[n]+h_1\thinspace x[n-1]+h_2\thinspace x[n-2]+\dots,
```

where $x$ is the played signal. We do not know the $h_k$, but we can learn them during operation. Keep an estimate $w_k$ for each, predict the echo with it, and look at the error $e$ between the microphone and the prediction. If the error is positive, the prediction was too small, so increase the weights that belong to large played samples. This is one step of gradient descent on $\frac12e^2$, divided by the energy of the played samples so that loud music does not cause huge steps:

```math
w_k\leftarrow w_k+\mu\thinspace\frac{e\thinspace x[n-k]}{\sum_jx[n-j]^2+\delta}.
```

Here $\mu$ is the step size and $\delta$ a small number against division by zero. The method has the name **NLMS**, normalized least mean squares. For a room with the single number $h_0=0.5$, start with $w=0$ and play $x=2$. The microphone hears 1, and the error is 1. With $\mu=0.5$ the new weight is $0+0.5\cdot1\cdot2/4=0.25$. Next time the prediction is 0.5, the error 0.5, and the weight 0.375. The distance to the truth halves with each step.

Two things break the method. The first is **double talk**: Marta speaks at the same time. Then the error contains her voice, and the filter tries to learn it. So learning must pause as long as the microphone is louder than an echo could be. The second is time. The filter covers a limited number of delays, for example 16 ms. If the program believes that a sample was played now, but a sound card or a Bluetooth connection holds it back for another 25 ms, the echo lies outside this window and nothing can be learned.

The success is measured as **echo return loss enhancement**, ERLE: the power before divided by the power after, in decibels. The next program does something closer to our product. It counts how often a simple detector believes that the user is interrupting, although only Nora is speaking. In second 12, a real interruption comes. In the third variant, the reference reaches the canceller 25 ms too late, so the echo arrives before the sound that explains it.

```python
import numpy as np
# The assistant hears itself. Does an echo canceller prevent false interruptions?
ec_rng = np.random.default_rng(8612)
EC_RATE = 8_000

def ec_talk(seconds, on, off):
    """Noise-like speech in bursts; returns the signal and where it is active."""
    n = int(seconds * EC_RATE)
    active = np.zeros(n, bool)
    now = 0
    while now < n:
        length = int(ec_rng.uniform(*on) * EC_RATE)
        active[now:now + length] = True
        now += length + int(ec_rng.uniform(*off) * EC_RATE)
    colored = np.convolve(ec_rng.standard_normal(n), [1, 0.8, 0.5, 0.2], "same")
    return colored * active / colored.std(), active

far, _ = ec_talk(20, (0.5, 1.5), (0.1, 0.3))
room = ec_rng.standard_normal(96) * np.exp(-np.arange(96) / 20)
room *= 0.5 / np.linalg.norm(room)
echo = np.convolve(far, room)[:len(far)]
near = np.zeros(len(far))
near_on = slice(12 * EC_RATE, 13 * EC_RATE)
near[near_on] = 0.5 * ec_rng.standard_normal(EC_RATE)
mic = echo + near + 0.01 * ec_rng.standard_normal(len(far))

def ec_cancel(mic, played, taps=128, step=0.5, guard=True):
    w, out = np.zeros(taps), np.zeros(len(mic))
    padded = np.concatenate([np.zeros(taps - 1), played])
    for i in range(len(mic)):
        x = padded[i:i + taps][::-1]
        out[i] = mic[i] - w @ x
        # Do not learn while the microphone is louder than an echo could be.
        if not guard or abs(mic[i]) < 0.9 * np.abs(x).max():
            w += step * out[i] * x / (x @ x + 1.0)
    return out

def ec_events(x, threshold=0.12, need=8):
    """Frames of 20 ms; an interruption is 8 loud frames among the last 10."""
    loud = np.sqrt(np.mean(x.reshape(-1, 160) ** 2, 1)) > threshold
    votes = np.convolve(loud, np.ones(10))[:len(loud)] >= need
    start = np.flatnonzero(votes & ~np.r_[False, votes[:-1]])
    return start * 0.020

late = np.r_[np.zeros(200), far[:-200]]
for name, signal in [("no cancellation", mic),
                     ("canceller", ec_cancel(mic, far)),
                     ("reference 25 ms too late", ec_cancel(mic, late))]:
    calm = slice(8 * EC_RATE, 12 * EC_RATE)
    erle = 10 * np.log10(np.mean(mic[calm] ** 2) / np.mean(signal[calm] ** 2))
    t = ec_events(signal)
    true = t[(t >= 12) & (t < 13.2)]
    false = len(t) - len(true) - np.sum(t < 2)
    print(f"{name:25s}: echo {-erle:6.1f} dB, "
          f"false interruptions after 2 s: {false:2d}, real one noticed: "
          + (f"after {1000 * (true[0] - 12) + 20:.0f} ms" if len(true) else "no"))
```

| Setting | Remaining echo | False interruptions in 18 s | Real interruption |
|---|---|---|---|
| No cancellation | 0 dB | 16 | drowned |
| Canceller | −32.5 dB | 0 | noticed after 160 ms |
| Canceller, reference 25 ms wrong | 0.1 dB | 16 | drowned |

With a good canceller, the assistant can be interrupted. With a reference that is only 25 ms wrong, the same good algorithm is useless. This is why experienced people first ask for the delay between the played and the recorded signal, and check it on every type of device. A slow drift does the same damage. If the clock of the loudspeaker runs faster than the clock of the microphone by 100 millionths, the two signals move apart by $0.0001\cdot600=0.06$ seconds in ten minutes. So the drift must be measured and corrected. A small, overdriven loudspeaker adds tones that were not in the signal, and no linear filter can remove them. For this rest one adds a second stage, today often a small neural network. Chapter 159 shows with a program how double talk ruins the filter if learning does not stop.

### Several microphones

Many devices have several microphones. The sound of Marta's voice reaches them one after the other, because it needs time: about 343 metres per second. For two microphones at a distance $d$ and a sound that comes from the angle $\theta$ away from the front, the way to the second one is longer by $d\sin\theta$. So the delay is $\tau=d\sin\theta/c$, where $c$ is the speed of sound. With $d=4$ cm and $\theta=30$ degrees, this is $0.04\cdot0.5/343$ seconds, 58 millionths of a second, or a little less than one sample at 16 kHz.

Shift all signals back by their delay and take the mean. This is a **delay-and-sum beamformer**. Marta's voice is now equal in all signals and stays as it is. Noise that arises in each microphone separately is different everywhere, and the mean of $M$ independent noises has only $1/M$ of the power. Four microphones gain $10\log_{10}4=6$ dB. Sound from other directions is added with wrong shifts, so it cancels partly. The following program checks both.

```python
import numpy as np
# Four microphones in a row, 4 cm apart. Delay each signal and add: listen to one side.
bf_rng = np.random.default_rng(8613)
BF_SPEED, BF_GAP, BF_MICS, BF_N = 343.0, 0.04, 4, 32_000

def bf_arrive(x, angle):
    """The wave reaches microphone m later by m * gap * sin(angle) / speed."""
    delay = np.arange(BF_MICS) * BF_GAP * np.sin(np.radians(angle)) / BF_SPEED
    freq = np.fft.rfftfreq(len(x), 1 / KIT_RATE)
    turned = np.fft.rfft(x) * np.exp(-2j * np.pi * freq * delay[:, None])
    return np.fft.irfft(turned, len(x))

def bf_steer(mics, angle):
    delay = np.arange(BF_MICS) * BF_GAP * np.sin(np.radians(angle)) / BF_SPEED
    freq = np.fft.rfftfreq(mics.shape[1], 1 / KIT_RATE)
    aligned = np.fft.rfft(mics) * np.exp(2j * np.pi * freq * delay[:, None])
    return np.fft.irfft(aligned.mean(0), mics.shape[1])

own = bf_rng.standard_normal((BF_MICS, BF_N))
print(f"noise of the microphones themselves: "
      f"{10 * np.log10(np.var(bf_steer(own, 30)) / np.var(own)):.1f} dB")
t = np.arange(BF_N) / KIT_RATE
for f in [300, 1000, 3000]:
    row = []
    for angle in [30, 0, -60]:
        heard = bf_steer(bf_arrive(np.sin(2 * np.pi * f * t), angle), 30)
        row.append(10 * np.log10(2 * np.var(heard)))
    print(f"tone of {f:4d} Hz, steered to 30 degrees: from 30 {row[0]:5.1f} dB, "
          f"from 0 {row[1]:5.1f} dB, from -60 {row[2]:6.1f} dB")
```

The noise of the microphones falls by 6.0 dB, as calculated. A high tone of 3,000 Hz from the other side is reduced by 23 dB. But a low tone of 300 Hz passes almost unchanged. Its wave is more than a metre long, and a row of 12 cm is tiny compared with it. So a small device can hardly separate directions for low voices. In the other direction there is a limit as well. If the wave becomes shorter than twice the distance of the microphones, different directions give the same shifts, just as with aliasing. For 4 cm this happens above $343/(2\cdot0.04)\approx4{,}300$ Hz.

There is a second use. If Marta and her daughter speak at the same time, one can direct one beam at each of them. With a neural network that estimates which parts of the spectrogram belong to whom, this becomes **speaker separation**. Chapter 52 treats it.

### Practice

**Question.** In a frame, one frequency band has the total power 5, and the measured noise is 1. What is the Wiener gain? What if the total is 0.8?

*Answer.* The estimated speech power is 4, so $g=4/5=0.8$. In the second case, the estimate $-0.2$ is impossible. One sets it to zero, and the gain becomes zero or the floor.

**Question (debugging).** An assistant interrupts itself on one new telephone model, and on no other. Where do you look first?

*Answer.* At the time shift between the played and the recorded signal on this model. I record both, calculate for which shift they agree best, and compare with the shift that the canceller assumes. Next I check whether the shift changes over time, whether another program changes the volume after the reference is taken, and whether the loudspeaker distorts.

## Wake words, voice activity, and endpointing

Three small programs decide *when* the large ones may work. The wake word starts everything, the voice activity detection says where speech is, and the endpointer says when it is over. They are cheap to compute. But their mistakes are the ones that users remember.

### Is somebody speaking?

**Voice activity detection**, VAD, gives for each frame of 10 to 30 ms one of two answers: speech or no speech. It is needed for two reasons. The recognizer should not work during silence, because this costs money, and some recognizers invent words when there is nothing to hear. And the endpointer counts how long the silence has already lasted.

The simplest detector looks at the level: louder than −45 dB is speech. This works in a quiet room. Then Marta switches the hood on, and from now on everything is louder than −45 dB. A better detector learns the level of the background, the **noise floor**. The trick is simple: the floor follows downwards at once and rises only slowly. When somebody speaks, the level jumps up, and the floor does not have the time to follow. When the hood starts, the floor climbs until it has reached the new background.

Two more details make such a detector usable. First, one uses two thresholds. Speech begins at 9 dB above the floor and ends only when the level falls below 6 dB. With a single threshold, a level close to it would switch back and forth all the time. This is called **hysteresis**. Secondly, the detector stays switched on for a few frames after the level has fallen, because a “t” contains a tiny silence. This is the **hangover** of the detector. The program compares both detectors before and after the start of the hood.

```python
import numpy as np
# Voice activity detection by energy: a fixed threshold against a learned noise floor.
va_rng = np.random.default_rng(8614)

def va_day(sentences=40):
    """Sentences with pauses. From the middle on, the hood is running."""
    parts, truth = [], []
    for _ in range(sentences):
        words = list(va_rng.choice(list(KIT_WORDS), 4))
        x, spans = kit_say(words, va_rng, lead=0.8, tail=0.8)
        mark = np.zeros(len(x), bool)
        for _, a, b in spans:
            mark[int(a * KIT_RATE):int(b * KIT_RATE)] = True
        parts.append(x * va_rng.uniform(0.5, 1.5))
        truth.append(mark)
    x, truth = np.concatenate(parts), np.concatenate(truth)
    noise = 0.002 * va_rng.standard_normal(len(x))
    noise[len(x) // 2:] *= 10
    return x + noise, truth

def va_fixed(level, threshold=-45.0):
    return level > threshold

def va_adaptive(level, above=6.0, keep=3):
    """Noise floor: falls at once, rises slowly. Two thresholds, short after-run."""
    floor, on, quiet, out = level[:20].mean(), False, 0, []
    for value in level:
        floor = value if value < floor else floor + 0.03
        if value > floor + above + 3:
            on, quiet = True, 0
        elif value < floor + above:
            quiet += 1
            if quiet > keep:
                on = False
        out.append(on)
    return np.array(out)

sound, truth = va_day()
level = kit_level(kit_frames(sound))
speech = kit_frames(truth).mean(1) > 0.5
half = len(level) // 2
for name, found in [("fixed", va_fixed(level)), ("adaptive", va_adaptive(level))]:
    for part, s in [("hood off", slice(0, half)), ("hood on", slice(half, None))]:
        miss = np.mean(~found[s][speech[s]])
        alarm = np.mean(found[s][~speech[s]])
        print(f"{name:9s} {part:9s}: speech missed {miss:6.1%}, "
              f"silence taken for speech {alarm:6.1%}")
```

| Detector | Speech missed, hood off | Silence taken for speech, hood off | Speech missed, hood on | Silence taken for speech, hood on |
|---|---|---|---|---|
| Fixed −45 dB | 0.0 % | 3.6 % | 0.0 % | 100.0 % |
| Learned floor | 0.0 % | 9.9 % | 2.2 % | 12.0 % |

The fixed threshold is even a little better as long as the kitchen is quiet, because it has no after-run. With the hood it is worthless, since it calls everything speech. The learned floor works in both cases. Its false alarms come mostly from the after-run at the end of each word, which is there on purpose.

Energy has a clear limit. A radio voice, a dishwasher and a slammed door are loud, too. So modern systems use a small neural network which looks at the spectrogram and has learned what speech looks like. It returns a probability per frame, and the ideas about two thresholds and an after-run remain the same. A **personal** VAD goes one step further and asks: is *this* person speaking? It gets a vector that describes the voice of the person who said the wake word.

One more habit from practice. Speech begins softly, so a detector always notices it a little late. Therefore one keeps the last 300 ms of sound in a small ring memory and sends it along as soon as speech is found. Otherwise “set” arrives as “et”.

### The wake word

**Wake-word detection**, also called keyword spotting, runs without interruption on the device. It uses a small network with a few thousand up to some million weights on a processor that needs very little power. It looks at about the last second of sound and gives a score. If the score is above a threshold $\theta$, the device wakes up.

There are two mistakes. If Marta says “Nora” and nothing happens, this is a **false reject**. If the television says “the aurora” and the device wakes up, this is a **false accept**. The second one is worse than it looks, because now private sound is sent to a server. The threshold moves one mistake against the other. A higher threshold gives fewer false accepts and more false rejects.

[Apple describes such a detector](https://machinelearning.apple.com/research/hey-siri) (2017). A small network with five layers of 32 units runs on a processor that is always on. If its score exceeds a threshold, the main processor wakes up and checks the same sound with a larger network of five layers of 192 units. The article mentions a useful detail. If the score lies just below the threshold, the device becomes more sensitive for a few seconds. People who were not heard simply say the word again, and then it works.

Let us build one. The next program trains two networks on artificial voices, a tiny one with 685 weights and a larger one with 8,905. Each looks at log-mel frames with three layers of convolutions. A **convolution** is a small pattern detector that is moved along the time. The positive examples end shortly after “nora”. The negative examples contain other words. Then both networks listen to half an hour of kitchen talk without a wake word. The program looks for the threshold that allows a given number of false alarms per hour, and counts how many real calls are missed with it.

```python
import numpy as np
import torch
from torch import nn
# A small wake-word detector for "nora": log-mel features and three convolutions.
ww2_rng = np.random.default_rng(8615)
torch.manual_seed(8615)
torch.set_num_threads(4)

def kit_mel(x, bands=24, width=400, hop=160):
    """Log energy in 24 mel bands, one row per 10 ms."""
    top = 2595 * np.log10(1 + 8000 / 700)
    edge = 700 * (10 ** (np.linspace(0, top, bands + 2) / 2595) - 1)
    f = np.fft.rfftfreq(512, 1 / KIT_RATE)
    up = (f - edge[:-2, None]) / (edge[1:-1] - edge[:-2])[:, None]
    down = (edge[2:, None] - f) / (edge[2:] - edge[1:-1])[:, None]
    bank = np.maximum(0, np.minimum(up, down))
    power = np.abs(np.fft.rfft(kit_frames(x, width, hop) * np.hanning(width), 512)) ** 2
    return np.log(power @ bank.T + 1e-4).astype(np.float32)

WW_OTHER = [w for w in KIT_WORDS if w != "nora"]

def ww_noisy(x):
    x = x * ww2_rng.uniform(0.4, 1.5)
    return x + ww2_rng.uniform(0.005, 0.08) * ww2_rng.standard_normal(len(x))

def ww_example(positive):
    """One second of sound. A positive example ends shortly after 'nora'."""
    words = list(ww2_rng.choice(WW_OTHER, 3))
    x, spans = kit_say(words + ["nora"] if positive else words, ww2_rng, lead=1.0)
    end = spans[-1][2] + ww2_rng.uniform(0.0, 0.1) if positive else ww2_rng.uniform(
        1.1, len(x) / KIT_RATE)
    stop = int(end * KIT_RATE)
    return kit_mel(ww_noisy(x[stop - KIT_RATE:stop]))

class WakeNet(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(24, width, 5, stride=2), nn.ReLU(),
            nn.Conv1d(width, width, 5, stride=2), nn.ReLU(),
            nn.Conv1d(width, width, 5, stride=2), nn.ReLU())
        # The last layer looks at the newest eight steps, about 0.6 s of sound.
        self.head = nn.Conv1d(width, 1, 8)

    def forward(self, mel):
        x = self.body((mel.transpose(1, 2) + 4) / 4)
        return self.head(x)[:, 0]

WW_Y = ww2_rng.random(3000) < 0.5
WW_X = torch.from_numpy(np.stack([ww_example(p) for p in WW_Y]))
WW_Y = torch.from_numpy(WW_Y).float()

def ww_train(width, steps=600):
    net = WakeNet(width)
    adam = torch.optim.Adam(net.parameters(), 3e-3)
    for _ in range(steps):
        pick = torch.randint(len(WW_Y), (64,))
        logit = net(WW_X[pick])[:, -1]
        loss = nn.functional.binary_cross_entropy_with_logits(logit, WW_Y[pick])
        adam.zero_grad()
        loss.backward()
        adam.step()
    return net.eval()

def ww_events(score, threshold, step=0.080, quiet=1.0):
    """Neighbouring hits belong to one alarm: wait 1 s before counting again."""
    times, last = [], -9.0
    for k in np.flatnonzero(score > threshold):
        if k * step - last > quiet:
            times.append(k * step)
        last = k * step
    return times

# Half an hour of kitchen talk without the wake word, and 400 real calls.
talk = np.concatenate([kit_say(list(ww2_rng.choice(WW_OTHER, 8)), ww2_rng)[0]
                       for _ in range(520)])
talk = talk + 0.03 * ww2_rng.standard_normal(len(talk))
hours = len(talk) / KIT_RATE / 3600
talk_mel = torch.from_numpy(kit_mel(talk))[None]
calls = torch.from_numpy(np.stack([ww_example(True) for _ in range(400)]))
for width in [4, 24]:
    net = ww_train(width)
    size = sum(p.numel() for p in net.parameters())
    with torch.no_grad():
        background, positive = net(talk_mel)[0].numpy(), net(calls)[:, -1].numpy()
    print(f"width {width}: {size} weights, {hours:.2f} hours of background")
    for target in [60, 12]:
        # Lowest threshold that keeps the number of alarms within the target.
        grid = np.sort(background)[::-1][:400]
        ok = [t for t in grid if len(ww_events(background, t)) <= target * hours]
        theta = min(ok)
        raw = np.sum(background > theta)
        print(f"  at most {target} alarms/hour: threshold {theta:5.2f}, {raw} hits "
              f"in {len(ww_events(background, theta))} alarms, "
              f"calls missed {np.mean(positive <= theta):.1%}")
```

| Network | Alarms allowed per hour | Calls missed |
|---|---|---|
| 685 weights | 60 | 14.0 % |
| 685 weights | 12 | 31.5 % |
| 8,905 weights | 60 | 0.5 % |
| 8,905 weights | 12 | 5.0 % |

You see the trade-off between the two mistakes in each network, and you see what a larger network buys. Look at the scale, too. Even 12 alarms per hour would be unbearable in a home. Half an hour of sound cannot tell us anything about one alarm per day. How much sound do we need? And how can a rate of one per day be reached at all? This is the next section.

### False accepts per hour, and why detectors are cascaded

A detector that decides ten times per second makes $10\cdot3600=36{,}000$ decisions per hour. Suppose that background sound exceeds the threshold with probability $q$ in each decision. Then we expect $36{,}000\thinspace q$ false accepts per hour. If we allow one in ten hours, then $q=0.1/36{,}000\approx2.8\cdot10^{-6}$. So the detector may be wrong three times in a million decisions. This is why nobody reports a rate per decision. A value of 99.99 percent correct sounds excellent, and it would mean 3.6 false alarms per hour.

Many independent and rare chances together give a **Poisson** distribution. If on average $\lambda$ events happen per hour, then the probability of no event in $T$ hours is $e^{-\lambda T}$. This gives a very practical rule. Suppose that we have tested for $T$ hours and heard no false accept at all. Which rates can we exclude? A rate $\lambda$ is excluded with 95 percent confidence if it would have produced silence in fewer than 5 percent of the cases: $e^{-\lambda T}=0.05$, so

```math
\lambda=\frac{-\ln0.05}{T}\approx\frac3T.
```

This is the **rule of three**. To show a rate below one in ten hours, we need at least 30 hours without a single alarm. For one alarm per week, 168 hours, we need three weeks of sound. So companies collect thousands of hours of television, conversation and music for this test.

One correction is necessary. Neighbouring decisions look at almost the same sound. One disturbing word exceeds the threshold several times in a row. So after an alarm one counts nothing for about a second, the **refractory period**, and the number of really independent decisions is smaller than 36,000.

Now to the second question: how do we reach such rates without missing the real calls? With two stages, a **cascade**. The first stage is tiny, always on and generous. Say it lets $a_1$ false alarms per hour pass. The second stage is large and careful, but it runs only after an alarm of the first. It lets a part $b$ of the false alarms pass. So $a_1b$ false accepts per hour remain. A real call must pass both stages. If they miss it with the probabilities $r_1$ and $r_2$ independently, then it is lost with probability

```math
1-(1-r_1)(1-r_2).
```

With 3 false alarms per hour from the first stage and a second one that passes one in thirty, 0.1 per hour remain. If the stages miss 2 and 3 percent, together they miss $1-0.98\cdot0.97=4.9$ percent. The cost stays small, because the second stage works only a few times per hour.

The following program calculates with bell curves. The scores of background sound have a normal distribution with mean 0, those of wake words one with mean 5.5 in the first stage and 4 in the second. The target is always 0.1 false accepts per hour.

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

| Design | False accepts per hour | Calls missed |
|---|---|---|
| One stage | 0.1 | 16.9 % |
| Cascade, first stage at 10 per hour | 0.1 | 6.6 % |
| Cascade, first stage at 3 per hour | 0.1 | 5.6 % |
| Cascade, first stage at 1 per hour | 0.1 | 7.4 % |

With the same false alarms, the cascade misses only a third as many calls. The best first stage is neither very strict nor very generous. The last line of the program simulates 1,000 hours for the single stage. It finds 0.105 alarms per hour, and the variance is almost equal to the mean, as it must be for a Poisson distribution.

The whole gain rests on one assumption: the second stage makes *different* mistakes. If both stages are deceived by the same word, “aurora”, the second one does not help. So one trains the second stage with the false alarms of the first, and one tests it on them.

### Choosing the endpoint hangover

Now to the decision from the beginning: is Marta finished? The simplest **endpointer** waits. If there has been silence for $h$ seconds, the request is over. This $h$ is again called hangover, or silence timeout. Every answer comes $h$ seconds later because of it. And if a pause inside the request lasts longer than $h$, Marta is cut off.

What is the best $h$? We must put both kinds of trouble on one scale. Say a cut-off annoys the user as much as $C$ seconds of additional waiting, because she must repeat everything. Let a request contain $k$ pauses, and let $F(h)$ be the probability that a pause is at most $h$ long. All $k$ pauses are short enough with probability $F(h)^k$, if they are independent. So a cut-off happens with probability $1-F(h)^k$, and the expected cost per request in seconds is

```math
J(h)=h+C\big(1-F(h)^k\big).
```

At the best $h$ the derivative is zero. The derivative of $h$ is 1. For the second part we use the chain rule. The derivative of $F(h)^k$ is $kF(h)^{k-1}f(h)$, where $f$ is the density of the pauses, the derivative of $F$. So

```math
1=C\thinspace k\thinspace F(h)^{k-1}f(h).
```

In words: wait until one more second of waiting would save exactly one second of trouble from cut-offs. After that point, more patience costs more than it gives.

Let us check a value by hand. Pauses often have a **log-normal** distribution: the logarithm of the length follows a bell curve. Take a median of 0.35 seconds and a scatter of 0.6 for the logarithm. For $h=1.05$, the logarithm of $1.05/0.35=3$ is 1.10, and $1.10/0.6=1.83$ standard deviations. The normal table gives $F=0.966$. The density is $0.0746/(0.6\cdot1.05)=0.118$, where 0.0746 is the height of the bell curve at 1.83. With $k=3$ pauses and $C=3$ seconds, the right side is $3\cdot3\cdot0.966^2\cdot0.118=1.0$. So 1.05 seconds is the best waiting time. The cut-off rate is $1-0.966^3=0.10$. The program solves the equation and checks it by simulation.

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

| A cut-off is as bad as | Best $h$ | Cut-off rate | Cost with best $h$ | Cost with 0.5 s |
|---|---|---|---|---|
| 3 s of waiting | 1.05 s | 9.8 % | 1.34 s | 2.36 s |
| 10 s of waiting | 1.39 s | 3.2 % | 1.71 s | 6.71 s |

Even the best fixed rule is bad. Either one waits more than a second each time, or one interrupts often. The reason is not the choice of $h$. The rule simply knows too little.

The real number of pauses varies from request to request, and many requests have none. The next program lets the number of pauses scatter around 1.2 and compares four waiting times. The last lines give a first taste of a better rule. It assumes that an endpointer knows whether the sentence is complete, waits 0.3 seconds after a complete sentence and 1.0 seconds otherwise. In a tenth of the requests, it takes an inner pause for an end.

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

| Rule | Cut off | Waiting |
|---|---|---|
| 0.3 s | 52 % | 0.3 s |
| 0.5 s | 25 % | 0.5 s |
| 0.7 s | 9.5 % | 0.7 s |
| 1.0 s | 2.4 % | 1.0 s |
| Knows whether the sentence is complete | 7.6 % | 0.3 s after complete sentences |

### An endpointer that listens to the words

The better rule is a **learned endpointer**. After “set a timer for”, nobody would answer. After “for twenty minutes”, everybody would. So a good endpointer uses what was said. It also uses *how* it was said: at the end of a statement the pitch usually falls, and the last syllable becomes longer. And it can use the time of the silence itself. Let us combine these hints properly.

Look at one silence at the moment at which it begins. It is either the true end or an inner pause. With three inner pauses and one end per request, the probability of an end is $p=1/4$ before we look at anything. Now a small model listens and gives a number $e$, large if everything sounds complete. Suppose that $e$ scatters around $+\mu$ at true ends and around $-\mu$ inside requests, both times like a bell curve with standard deviation 1. **Bayes' rule** says: the odds after the observation are the odds before, times the ratio of the two densities. The ratio is

```math
\frac{e^{-(e-\mu)^2/2}}{e^{-(e+\mu)^2/2}}=\exp\left(\frac{(e+\mu)^2-(e-\mu)^2}{2}\right)=\exp(2\mu e),
```

because the squares $e^2$ and $\mu^2$ cancel and only $4\mu e/2$ remains. With $\mu=1.25$ and an observation $e=1.25$, the ratio is $\exp(3.125)=22.8$. The odds before were $1:3$, so afterwards they are $22.8/3=7.6$, and the probability of an end is $7.6/8.6=0.88$.

How long should we wait with this probability $p$? If it is the end, waiting costs $h$. If it is an inner pause, there is trouble $C$ only if the pause is longer than $h$. The expected cost is

```math
p\thinspace h+(1-p)\thinspace C\thinspace P(\text{pause}>h),
```

and it is smallest where $p=(1-p)\thinspace C\thinspace f(h)$. For a high $p$ this gives a short waiting time, and for a low $p$ a long one. So we do not get one number but a table: probability in, waiting time out.

Why does waiting help at all? Because the silence itself is evidence. After $s$ seconds of silence, all shorter pauses are excluded. By the same rule of Bayes, the probability of an end has grown to

```math
\frac{p}{p+(1-p)\thinspace P(\text{pause}>s)}.
```

With $p=1/4$ and no other hint, after 0.35 seconds half of the inner pauses are excluded, and we get $0.25/(0.25+0.375)=0.4$. After 0.7 seconds only 12.4 percent of the pauses are still possible, and the probability is 0.73. The fixed timeout uses only this evidence. The better endpointer adds the words and the melody. The program calculates the table and uses it on 20,000 requests with three pauses each.

```python
import numpy as np
from scipy.stats import lognorm
from scipy.optimize import brentq, minimize_scalar
# An endpointer that also hears whether the sentence sounds complete. A turn has
# three inner pauses and one true end, so a silence is the end with probability 1/4.
# Evidence e: normal with mean +1.25 at true ends and -1.25 inside the turn.
en_rng = np.random.default_rng(8616)
en_pause = lognorm(s=0.6, scale=0.35)
EN_COST, EN_PRIOR, EN_MEAN = 10.0, 0.25, 1.25

def en_wait(p_end):
    """Waiting time that minimizes p * h + (1 - p) * C * P(pause > h)."""
    cost = lambda h: p_end * h + (1 - p_end) * EN_COST * en_pause.sf(h)
    grid = np.linspace(0.05, 4, 400)
    start = grid[np.argmin(cost(grid))]
    return minimize_scalar(cost, bounds=(max(0.05, start - 0.02), start + 0.02),
                           method="bounded").x

def en_simulate(rule, n=20_000):
    inner = en_pause.rvs((n, 3), random_state=en_rng)
    e_in = en_rng.normal(-EN_MEAN, 1, (n, 3))
    e_end = en_rng.normal(EN_MEAN, 1, n)
    cut = np.any(inner > rule(e_in), axis=1)
    return cut.mean(), rule(e_end)

def en_learned(e):
    odds = EN_PRIOR / (1 - EN_PRIOR) * np.exp(2 * EN_MEAN * np.asarray(e))
    p = odds / (1 + odds)
    return np.interp(p, en_grid, en_table)

en_grid = np.linspace(0.001, 0.999, 300)
en_table = np.array([en_wait(p) for p in en_grid])
print("waiting time for P(end) = 0.1, 0.5, 0.9, 0.99:",
      np.round(np.interp([0.1, 0.5, 0.9, 0.99], en_grid, en_table), 2))
cut, wait = en_simulate(en_learned)
print(f"with evidence: cut off {cut:.3f}, wait mean {wait.mean():.2f} s, "
      f"median {np.median(wait):.2f} s, 95% {np.quantile(wait, 0.95):.2f} s")
for h in [0.5, wait.mean(), 1.39]:
    print(f"fixed {h:.2f} s:   cut off {1 - en_pause.cdf(h) ** 3:.3f}")
same = brentq(lambda h: 1 - en_pause.cdf(h) ** 3 - cut, 0.1, 5)
print(f"a fixed wait with the same cut-off rate needs {same:.2f} s")
```

| Rule | Cut off | Wait at the true end |
|---|---|---|
| Fixed 0.50 s | 62.1 % | 0.50 s |
| Fixed 0.64 s | 40.2 % | 0.64 s |
| Fixed 1.39 s | 3.2 % | 1.39 s |
| Fixed 1.48 s | 2.4 % | 1.48 s |
| With evidence | 2.4 % | 0.64 s on average, 0.60 s median |

For the same number of cut-offs, the evidence saves more than 0.8 seconds per answer on average. No other single change in the chain can save so much. But look at the last number of the program as well. In 5 percent of the requests this endpointer waits 1.69 seconds or more, because something sounded incomplete. The slow cases have not disappeared. They have become rare.

How is such a model built in practice? One way is a separate small network that is asked after each short silence. An open example is [Smart Turn](https://github.com/pipecat-ai/smart-turn), which looks at the last seconds of the sound itself, up to eight, and returns whether the turn is complete. According to its authors, it has about 8 million weights and needs from 10 ms on some processors to just under 100 ms on most rented cloud machines. Another way is to let the recognizer do it: it gets a special symbol for “end of the request” and learns to write it like a word ([Chang and others](https://doi.org/10.1109/ICASSP.2019.8683109), 2019, train endpointing together with recognition). A third way is to ask the language model whether the text so far is complete.

For all of them there is a trap in the training data. Marks for the end of a turn are usually set by people who heard the *whole* recording. At the moment of the decision, the model has heard only the past. If the label depends on the future, one asks for clairvoyance. [A study of 2026](https://arxiv.org/abs/2609.04225) found that this error alone made a good model look bad, and it proposes a rule that is easy to remember: each label must be computable from the sound up to the moment of the decision.

Some practical rules complete the picture. For a question that expects a number, such as a customer number, wait longer, because people read digits in groups. For “yes or no?” wait less. If the user goes on speaking within a second after the answer began, treat it as a cut-off: stop, join both parts, and answer again. And set an upper limit, because a television in the background never pauses.

### Practice

**Question.** A detector decides 20 times per second and is wrong in one of a million background decisions. How many false accepts per day are there?

*Answer.* There are $20\cdot86{,}400=1{,}728{,}000$ decisions per day, so about 1.7 false accepts. If neighbouring decisions belong together, there are fewer separate events.

**Question.** You tested 60 hours without a false accept. What may you claim?

*Answer.* With 95 percent confidence the rate is below $3/60=0.05$ per hour, about one in 20 hours. This holds only for sound of the same kind. Sixty hours of quiet office say nothing about a living room with a television.

**Question (calculation).** The probability of an end is 0.5 after the evidence, a cut-off costs 10 seconds, and pauses are as above. Is 1.1 seconds about right?

*Answer.* The condition is $p=(1-p)Cf(h)$, so $f(h)=0.1$. At $h=1.1$ the logarithm of $1.1/0.35$ is 1.145, divided by 0.6 this is 1.91, the bell curve has the height 0.0645, and $f=0.0645/(0.6\cdot1.1)=0.098$. Yes, 1.1 is right.

## Streaming speech recognition

### What a recognizer has to solve

The recognizer receives 100 rows of numbers per second, and it should produce perhaps three words per second. Nobody tells it which rows belong to which word. If Marta speaks slowly, “timer” fills 60 rows, otherwise 30. This unknown assignment is called the **alignment**. There are three main families of models, and they differ in how they handle it.

The first is **CTC**, connectionist temporal classification. The network gives for each step a probability for every symbol of its alphabet and for one additional symbol, the **blank**, which means “nothing new”. A path is one symbol per step. To read it, first merge equal neighbours, then remove the blanks. With “–” for the blank, the paths `t t – e e n` and `– t e – n n` both give “ten”. A double letter needs a blank in between: `l – l` is “ll”, and `l l` is only “l”. The probability of a text is the sum over all paths that give this text. For two steps with the probabilities 0.5 for “a” and 0.5 for the blank each, the text “a” has the paths `a a`, `a –` and `– a`, together 0.75, and the empty text has 0.25. During training one makes the sum for the right text large, and nobody has to provide an alignment. Chapter 52 shows how such sums are calculated quickly.

For streaming, CTC is comfortable. Each step is decided from the sound alone, and the only thing to remember is the last symbol. The weakness is the same fact. The model does not know what it has written before, so it knows little about language. It may write “set a timer four twenty”.

The second family is the **transducer**, in full recurrent neural network transducer, or RNN-T ([Graves](https://arxiv.org/abs/1211.3711), 2012). It has three parts. The **encoder** reads the sound. A **prediction network** reads the words that were already written. A small **joint network** takes both and decides: write a symbol, or move on to the next step of the sound. So it needs no look at the future, and it knows its own text. After “set a timer”, it finds “for” more probable than “four”. For these reasons it is the typical choice for streaming in products. [An early report from Google](https://arxiv.org/abs/1811.06621) (He and others, 2018) describes one that runs directly on telephones.

The third family is the **encoder–decoder with attention**. The decoder writes one symbol after another and may look at the whole recording each time. This is accurate, but it needs the whole recording. Whisper is of this kind. There are ways to make it stream, for example **monotonic chunkwise attention** ([Chiu and Raffel](https://arxiv.org/abs/1712.05382), 2017): the attention may only move forward, and it looks at a small window at a time.

Today the decoder is often a pretrained language model that receives the encoded sound as if it were text. It brings much knowledge about words. It also brings the habit of completing sentences, even if nobody has said them. More about this follows below.

### How a network works on pieces of sound

The encoder is usually a **conformer** ([Gulati and others](https://arxiv.org/abs/2005.08100), 2020). It mixes attention, which connects distant points in time, with convolutions, which look at the neighbourhood. In its normal form each step sees the whole sentence. For streaming one must limit this.

Three words are needed here. The **left context** is the past that a step may look at. It costs no waiting time, only memory. The **right context** or **look-ahead** is the future that it may look at. It costs waiting time, because the future must first happen. And a **chunk** is a piece of sound, for example 160 to 640 ms, that is processed in one go; this is **chunked processing**. A streaming encoder has a limited right context, and usually a limited left one too. Inside a chunk the steps may all look at each other.

Why look ahead at all? Because sounds influence their neighbours. When you say “set”, your mouth already prepares the “t” during the “e”. And in noise, a second hint is better than one. Usually the error rate falls quickly with the first 100 to 300 ms of future and only slowly after that.

There is an important technical point. When the next chunk arrives, the network must not start from zero, and it must not calculate the whole past again. Each layer keeps what it will need later: a convolution of width 5 keeps its last 4 inputs, and attention keeps the keys and values of the left context. This memory is the **state** of the stream. If it is done correctly, processing in pieces gives exactly the same numbers as processing the whole. That is a wonderful test, and you should offer it in an interview. If the training sees whole sentences and the operation sees pieces without a correct state, the error rate rises, and nobody finds an error message. A paper from NVIDIA ([Noroozi and others](https://arxiv.org/abs/2312.17279), 2023) describes this caching for a conformer, and also trains one model for several look-aheads at once.

The next program contains all of this in small. The vocabulary has the eight words of our kitchen. The network has three causal convolutions, that is, convolutions which see only the past, and one more layer that may look ahead by 0, 80 or 240 ms. It is trained with CTC on 1,500 artificial sentences with noise. One trick was necessary. At the beginning, CTC easily falls into a state in which the network writes only blanks. So for the first 250 steps we tell it roughly where each word ends. Then the program feeds one sentence in pieces of 160 ms, with and without the state.

```python
import numpy as np
import torch
from torch import nn
# A tiny streaming recognizer with CTC. Eight words; every 40 ms the network gives a
# probability for each word and for "blank" (nothing new).
sr_rng = np.random.default_rng(8617)
torch.manual_seed(8617)
SR_WORDS = [w for w in KIT_WORDS]

def sr_utterance(words=None, noise=None):
    words = words or list(sr_rng.choice(SR_WORDS, sr_rng.integers(3, 7)))
    x, spans = kit_say(words, sr_rng, tail=0.5)
    noise = noise or sr_rng.uniform(0.05, 0.35)
    x = x + noise * sr_rng.standard_normal(len(x))
    ends = [end for _, _, end in spans]
    # Two frames, 20 ms apart, make one step of 48 numbers.
    mel = (kit_mel(x, hop=320) - 1.5) / 1.5
    mel = mel[:len(mel) // 2 * 2].reshape(-1, 48)
    return mel, [SR_WORDS.index(w) + 1 for w in words], ends

class StreamNet(nn.Module):
    """Causal convolutions; only the last one looks `ahead` steps into the future."""
    def __init__(self, ahead, width=64):
        super().__init__()
        self.ahead, sizes = ahead, [48, width, width, width]
        pairs = zip(sizes, sizes[1:])
        self.conv = nn.ModuleList(nn.Conv1d(a, b, 5) for a, b in pairs)
        self.mix = nn.Conv1d(width, width, 5 + ahead)
        self.out = nn.Conv1d(width, len(SR_WORDS) + 1, 1)

    def start(self, batch=1):
        """The state of a new stream: the last inputs of every layer, here zeros."""
        left = [torch.zeros(batch, c.in_channels, 4) for c in self.conv]
        return left + [torch.zeros(batch, self.mix.in_channels, 4)]

    def step(self, x, state):
        """Process some new frames; return the scores and the state for next time."""
        new = []
        for conv, past in zip(self.conv, state):
            x = torch.cat([past, x], 2)
            new.append(x[:, :, -4:])
            x = conv(x)
            # Normalize each time step alone; that needs neither past nor future.
            x = torch.relu((x - x.mean(1, True)) / (x.std(1, keepdim=True) + 0.1))
        x = torch.cat([state[-1], x], 2)
        need = 4 + self.ahead
        new.append(x[:, :, -need:])
        if x.shape[2] <= need:
            return x.new_zeros(x.shape[0], len(SR_WORDS) + 1, 0), new
        return self.out(torch.relu(self.mix(x))), new

    def whole(self, x):
        future = x[:, :, -1:].expand(-1, -1, self.ahead)
        return self.step(torch.cat([x, future], 2), self.start(x.shape[0]))[0]

def sr_batch(items):
    longest = max(len(m) for m, _, _ in items)
    x = np.stack([np.pad(m, ((0, longest - len(m)), (0, 0)), "edge")
                  for m, _, _ in items])
    return torch.from_numpy(x.astype(np.float32)).transpose(1, 2)

SR_TRAIN = [sr_utterance() for _ in range(1500)]
SR_TEST = [sr_utterance() for _ in range(300)]

# In the warm start, blanks are frequent and count less.
SR_WEIGHT = torch.tensor([0.3] + [1.0] * len(SR_WORDS))

def sr_train(ahead, steps=700):
    net = StreamNet(ahead)
    adam = torch.optim.Adam(net.parameters(), 3e-3)
    for step in range(steps):
        items = [SR_TRAIN[i] for i in sr_rng.integers(0, len(SR_TRAIN), 24)]
        score = net.whole(sr_batch(items))
        logp = score.log_softmax(1).permute(2, 0, 1)
        target = torch.tensor([t for _, y, _ in items for t in y])
        loss = nn.functional.ctc_loss(
            logp, target, torch.tensor([len(m) for m, _, _ in items]),
            torch.tensor([len(y) for _, y, _ in items]))
        if step < 250:
            # Warm start: we know when each word ends, so say "blank" until then.
            hint = torch.zeros(score.shape[0], score.shape[2], dtype=torch.long)
            for row, (_, y, ends) in zip(hint, items):
                for word, end in zip(y, ends):
                    row[int(end / 0.04):int(end / 0.04) + 2] = word
            loss = nn.functional.cross_entropy(score, hint, weight=SR_WEIGHT)
        adam.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        adam.step()
    return net.eval()

def ctc_words(best, last=0):
    """Collapse: report a symbol when it is new and not blank. `last` is state too."""
    found = []
    for t, s in enumerate(best):
        if s != 0 and s != last:
            found.append((int(s), t))
        last = int(s)
    return found, last

def sr_errors(ref, hyp):
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        diag, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            diag, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diag + (r != h))
    return row[-1]

SR_NETS = {}
for ahead in [0, 2, 6]:
    net = SR_NETS[ahead] = sr_train(ahead)
    wrong = total = 0
    delay = []
    for mel, y, ends in SR_TEST:
        with torch.no_grad():
            found, _ = ctc_words(net.whole(sr_batch([(mel, y, ends)]))[0].argmax(0))
        wrong += sr_errors(y, [s for s, _ in found])
        total += len(y)
        if [s for s, _ in found] == y:
            # Step t needs all sound up to the end of step t + ahead.
            delay += [(t + ahead) * 0.04 + 0.045 - e for (_, t), e in zip(found, ends)]
    print(f"look-ahead {40 * ahead:3d} ms: word error rate {wrong / total:.3f}, "
          f"word appears {1000 * np.mean(delay):4.0f} ms after its end (90%: "
          f"{1000 * np.quantile(delay, 0.9):.0f} ms)")

# The same sound in pieces of 160 ms, with the state carried along, and without it.
net = SR_NETS[2]
mel, y, ends = SR_TEST[0]
x = sr_batch([(mel, y, ends)])
state, last, words, forgetful = net.start(), 0, [], []
largest, pieces = 0.0, []
with torch.no_grad():
    for k in range(0, x.shape[2], 4):
        scores, state = net.step(x[:, :, k:k + 4], state)
        new, last = ctc_words(scores[0].argmax(0), last)
        words += [s for s, _ in new]
        pieces.append(scores)
        alone, _ = net.step(x[:, :, k:k + 4], net.start())
        forgetful += [s for s, _ in ctc_words(alone[0].argmax(0))[0]]
    joined = torch.cat(pieces, 2)
    largest = (joined - net.whole(x)[:, :, :joined.shape[2]]).abs().max().item()
name = lambda s: " ".join(SR_WORDS[i - 1] for i in s)
print(f"spoken:        {name(y)}\nin pieces:     {name(words)}\n"
      f"without state: {name(forgetful)}\n"
      f"largest difference to the whole: {largest:.1e}")
```

| Look-ahead | Word error rate | Word appears after its end, mean | 90 % within |
|---|---|---|---|
| 0 ms | 9.0 % | 35 ms | 70 ms |
| 80 ms | 4.8 % | 114 ms | 145 ms |
| 240 ms | 5.4 % | 266 ms | 298 ms |

The first 80 ms of future almost halve the errors. The next 160 ms bring nothing more here. The small difference between the last two lines may be the chance of a single training; to find out, one would have to repeat it with several starting values. The words come later by about the look-ahead, as they should.

The last lines of the output show the test. In pieces, with the state, the network writes the same sentence as spoken, and the scores differ from those of the whole sentence only by $10^{-5}$, the rounding of the computer. Without the state it writes nothing at all. With real networks the damage is less obvious: a few words are lost at the borders of the pieces.

### Where streaming latency comes from

When does a word appear on the screen after it was spoken? Let us collect the parts.

The sound is processed in chunks of $c$ milliseconds. A word ends somewhere inside a chunk. In the best case it ends just before the end of the chunk, in the worst case just after its beginning. On average it waits for $c/2$. Then the look-ahead $l$ must arrive. Together this is the algorithmic latency, $c/2+l$ on average and at most $c+l$. Now the chunk is calculated, which takes $m$ milliseconds. And there is a last part that surprises many people: the model itself may hesitate. A transducer that was trained only for correct text gets the same reward for a word whether it writes it at once or half a second later. Later is easier, because more sound has been heard. So it learns to wait. This is the **emission delay** $e$. The mean total is

```math
\frac c2+l+m+e.
```

With chunks of 320 ms, 160 ms look-ahead, 40 ms of calculation and 150 ms hesitation, this is $160+160+40+150=510$ ms. The hesitation can be reduced in the training. The method **FastEmit** ([Yu and others](https://arxiv.org/abs/2010.11148), 2020) rewards sequences that write early. The authors report 150 to 300 ms less latency on voice search. The program simulates the four parts for three chunk sizes, with a mean hesitation of 150 and of 40 ms.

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

| Chunk | Hesitation 150 ms: mean, 90 % | Hesitation 40 ms: mean, 90 % |
|---|---|---|
| 160 ms | 431, 633 ms | 321, 396 ms |
| 320 ms | 512, 735 ms | 401, 530 ms |
| 640 ms | 675, 969 ms | 565, 817 ms |

The formula agrees with the simulation. It also tells you whom to call. Hesitation is a problem for the training team. Chunk and look-ahead are a decision about the architecture, paid for with errors. And the calculating time is a question of capacity, because it grows when many streams share a machine.

### Size a stream by how often chunks arrive

How many live streams can one worker serve? Take a live captioner. A new block of 40 ms arrives every 40 ms. The recognizer needs 20 ms of future sound to decide a block, and it calculates for 18 ms per block.

Follow the first block. Its sound arrives from 0 to 40 ms, and the future part is there at 60 ms. If the worker is free, the block is finished at 78 ms. The next block is ready to be calculated at 100 ms, the one after that at 140 ms. The look-ahead delays every block by the same amount, but the distance between blocks stays 40 ms.

So one stream keeps the worker busy for $18/40=0.45$ of its time. This is the **load**, the same as the real-time factor. Two streams need 0.90. If their blocks become ready at the same moment, the first is finished 18 ms later and the second 36 ms later, 4 ms before the next pair comes. That still works. Three streams bring 54 ms of work every 40 ms. In the first round, 14 ms of work remain undone, in the second 28 ms, and so on. The delay grows without an end.

Now you see why a test with a single stream says so little. Each call still takes only 18 ms, and yet the captions fall behind.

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

The first line of checks shows two streams, whose results arrive in the rhythm of the sound. The second shows three. The first block of the second round is finished 32 ms after it became ready, instead of 18.

In a real system the calculation times scatter, the packets arrive irregularly, and the sound must be unpacked first. So one plans for a load of perhaps 0.6 to 0.7 instead of 0.9. A recognizer that calculates a long window again at each step costs several times more than one that keeps its state. And besides the first partial words, look at the delay of the *final* ones and at how often words change. This is the next topic.

### Partial results that change

Marta sees her words on a small display. First it says “set a timer four”, then this becomes “set a timer for twenty”. Why does the text change?

A recognizer that decides each step for good never changes anything. But a better one searches for the best *whole* sentence. It keeps several candidates, for example eight, and after each new sound it compares them again. This is a **beam search**. After “four”, the candidate with “four” may lead. After “twenty minutes”, the candidate with “for” wins, because it fits better into the sentence. Then the display jumps back. The same happens with recognizers like Whisper that were made for whole recordings and are simply run again on the growing sound.

For the eye this is annoying. For a machine that acts on the text, it is worse. If the language model has already started with “cancel the four”, its work is lost. So the **stability** of partial results matters, and one marks which part of the text is stable. There are three common rules. Hold back the newest one or two words, because they change most often. Or run the search twice, and show only the beginning on which two runs in a row agree. This rule is called **local agreement**, and [Whisper-Streaming](https://arxiv.org/abs/2307.14743) (Macháček and others, 2023) uses it. Its authors report 3.3 seconds of latency on long recordings, so it is fine for captions of a lecture and too slow for a conversation. Or show everything, but the unstable words in grey.

The program builds a small decoder of this kind. There are 40 words. Always two of them sound almost the same, and each word has three frequent successors. The search uses the sound and these successors together. Since this is the first search over sentences in this chapter, look at how it works. For each word $w$ it stores the score of the best sentence that ends with $w$. When a new sound arrives, the best sentence that ends with $v$ is the best over all predecessors $w$ of (score of $w$ + how well $v$ follows $w$), plus how well $v$ fits the sound. This is the **Viterbi algorithm**, explained in Chapter 48. It remembers the best predecessor each time and can therefore read the sentence backwards.

```python
import numpy as np
# Partial results from a decoder that searches for the best whole sentence. New words
# can change its mind about old ones. When may a word be shown?
pr_rng = np.random.default_rng(8618)
PR_V = 40
# Every word has three likely successors; words 2k and 2k+1 sound nearly the same.
pr_next = np.full((PR_V, PR_V), 0.2 / PR_V)
for w in range(PR_V):
    pr_next[w, pr_rng.choice(PR_V, 3, replace=False)] += 0.8 / 3
pr_lm = np.log(pr_next / pr_next.sum(1, keepdims=True))

def pr_sentence(length=12):
    words = [pr_rng.integers(PR_V)]
    for _ in range(length - 1):
        words.append(pr_rng.choice(PR_V, p=np.exp(pr_lm[words[-1]])))
    return words

def pr_sound(word):
    """Log likelihood of the heard sound under every word of the vocabulary."""
    score = np.full(PR_V, -6.0)
    lean = pr_rng.normal(1.0, 1.5)
    score[word], score[word ^ 1] = lean / 2, -lean / 2
    return score

def pr_best(sounds):
    """Viterbi search: the best sentence for the sounds heard so far."""
    total, back = sounds[0].copy(), []
    for sound in sounds[1:]:
        step = total[:, None] + pr_lm
        back.append(step.argmax(0))
        total = step.max(0) + sound
    path = [int(total.argmax())]
    for b in back[::-1]:
        path.append(int(b[path[-1]]))
    return path[::-1]

def pr_same(a, b):
    k = 0
    while k < min(len(a), len(b)) and a[k] == b[k]:
        k += 1
    return k

PR_HOLD = [0, 1, 2]
changed = dict.fromkeys(PR_HOLD, 0)
agree_changed = agree_wait = greedy_wrong = final_wrong = count = 0
for _ in range(400):
    truth = pr_sentence()
    sounds = [pr_sound(w) for w in truth]
    runs = [pr_best(sounds[:n]) for n in range(1, len(truth) + 1)]
    greedy_wrong += sum(int(s.argmax()) != w for s, w in zip(sounds, truth))
    final_wrong += sum(a != b for a, b in zip(runs[-1], truth))
    count += len(truth)
    for hold in PR_HOLD:
        # Hide the newest `hold` words; count shown words that are changed later.
        shown = [r[:len(r) - hold] for r in runs]
        for old, new in zip(shown, shown[1:]):
            changed[hold] += len(old) - pr_same(old, new)
    done = []
    for old, new in zip(runs, runs[1:]):
        # Two runs in a row agree on this beginning.
        k = pr_same(old, new)
        agree_changed += len(done) - pr_same(done, new)
        agree_wait += sum(len(new) - 1 - i for i in range(len(done), k))
        done = new[:max(k, len(done))]
print(f"word errors: each word alone {greedy_wrong / count:.3f}, "
      f"best sentence {final_wrong / count:.3f}")
for hold in PR_HOLD:
    print(f"newest {hold} words hidden: "
          f"{changed[hold] / count:.3f} changes per spoken word")
print(f"shown after two equal runs: {agree_changed / count:.3f} changes "
      f"per spoken word, mean wait {agree_wait / count:.2f} words")
```

| What is shown | Words changed later, per spoken word | Delay |
|---|---|---|
| Everything at once | 0.084 | none |
| All but the newest word | 0.011 | one word |
| All but the two newest | 0.002 | two words |
| What two runs agree on | 0.006 | about one word |

The search is worth it. If each word is decided alone, 25.5 percent are wrong, and with the search 3.9 percent. The price is that 8 of 100 words change after they were shown. If one waits for one more word, most of these changes disappear. The agreement of two runs has about the same delay and half as many changes.

Two rates should therefore be reported besides the error rate: how many shown words are changed later, and how long a word needs until it is final. Recent models try to avoid the problem in the training. [Confucius4-R2T2](https://arxiv.org/abs/2611.06043) (Huang and others, 2026) was trained so that it never changes what it has written.

### Two passes

Often one takes two recognizers. The first is fast and streams. Its text is shown and used for guesses. When the request is complete, a second, larger one reads the whole sound, or only the best candidates of the first, and corrects them. This is a **two-pass** system. [Sainath and others](https://arxiv.org/abs/1908.10992) (2019) describe a transducer followed by an attention model and report 17 to 22 percent fewer errors than with the transducer alone, with little additional latency.

What does it cost? The second pass starts at the end of the request, so its time is fully added to the response time. If it takes 80 ms, the answer comes 80 ms later. There is a compromise: start the answer with the first text, and run the second pass at the same time. If the two texts differ in a way that matters, for example in the number of minutes, use the second one and start again.

### Names that nobody else knows

Marta says “call Ksenia”. The recognizer has hardly ever seen this name. So it writes “call Kenya”. For the general error rate this is one word. For Marta the assistant is useless.

But the device knows her contacts. **Contextual biasing** gives the recognizer a list of phrases that are likely for this user at this moment: contacts, the names of her lamps, the songs of her playlist. In the simplest form, every candidate of the beam search that is just spelling a phrase of the list gets a bonus $\beta$ per letter. The list is stored as a **trie**, a tree in which each path from the root spells a name, so one can see at once which letters may follow. If a candidate leaves the tree before the end of a name, it must give all the bonus back. Otherwise every word beginning with “an” would profit from “Annika”.

How strong should the bonus be? The score is a logarithm of a probability. A bonus of $\beta$ per letter for a name with $n$ letters multiplies its probability by $e^{\beta n}$. For $\beta=1$ and six letters, this is $e^6\approx400$. So a name may be 400 times less likely by its sound and still win. This explains both effects of the bonus. A small one repairs names. A large one puts names where nobody has said them.

The program recognizes letters. Names from the contact list are heard less clearly than ordinary words. It tries five strengths, with a list of 12 names and with one that contains 3,000 additional ones.

```python
import numpy as np
# Contextual biasing. The recognizer returns letters with probabilities. A trie of the
# user's contacts gives a bonus for every letter that continues a name in the list.
cb_rng = np.random.default_rng(8619)
CB_LETTERS = "abcdefghijklmnopqrstuvwxyz"
CB_NAMES = ["annika", "bojan", "chiara", "dmitri", "eilidh", "farouk", "giulia",
            "hieu", "ioana", "joaquin", "ksenia", "lubos"]
CB_WORDS = ["another", "boring", "chair", "dinner", "eleven", "farmer", "guitar",
            "hidden", "iowa", "joking", "kitchen", "lovely", "music", "timer"]

def cb_trie(names):
    root = {}
    for name in names:
        node = root
        for letter in name:
            node = node.setdefault(letter, {})
        node["end"] = True
    return root

def cb_hear(word, clear):
    """One row of log probabilities per letter; rare names are heard less clearly."""
    rows = []
    for letter in word:
        score = cb_rng.normal(0, 1.5, 26)
        score[CB_LETTERS.index(letter)] += clear
        rows.append(score - np.log(np.exp(score).sum()))
    return rows

def cb_decode(rows, trie, bonus, beam=16):
    """Beam search. A path that leaves the trie loses all its bonus."""
    paths = [("", 0.0, 0.0, trie)]
    for row in rows:
        new = []
        for text, sound, extra, node in paths:
            for k in np.argsort(-row)[:8]:
                letter = CB_LETTERS[k]
                child = node.get(letter) if node else None
                gain = extra + bonus if child else 0.0
                new.append((text + letter, sound + row[k], gain, child))
        paths = sorted(new, key=lambda p: -(p[1] + p[2]))[:beam]
    # Only complete names keep their bonus.
    best = max(paths, key=lambda p: p[1] + (p[2] if p[3] and "end" in p[3] else 0))
    return best[0]

calls = [(w, cb_hear(w, 3.5)) for w in CB_NAMES * 40]
other = [(w, cb_hear(w, 6.0)) for w in CB_WORDS * 40]
# The same names without their owner's list, and lists of growing size.
many = CB_NAMES + ["".join(cb_rng.choice(list(CB_LETTERS), 6)) for _ in range(3000)]
for size, trie in [(12, cb_trie(CB_NAMES)), (3012, cb_trie(many))]:
    names = set(CB_NAMES if size == 12 else many)
    for bonus in [0.0, 0.5, 1.0, 2.0, 4.0]:
        right = np.mean([cb_decode(r, trie, bonus) == w for w, r in calls])
        out = [cb_decode(r, trie, bonus) for _, r in other]
        kept = np.mean([o == w for o, (w, _) in zip(out, other)])
        ghost = np.mean([o in names for o in out])
        print(f"list of {size:4d}, bonus {bonus:.1f} per letter: "
              f"names right {right:.3f}, other words right {kept:.3f}, "
              f"turned into a name {ghost:.3f}")
```

| Bonus per letter | Names right, 12 in the list | Names right, 3,012 | Other words right, 12 | Other words right, 3,012 |
|---|---|---|---|---|
| 0 | 6.0 % | 6.0 % | 81.4 % | 81.4 % |
| 0.5 | 56.2 % | 55.0 % | 81.4 % | 81.4 % |
| 1 | 77.1 % | 72.1 % | 81.4 % | 81.2 % |
| 2 | 79.8 % | 73.8 % | 81.4 % | 79.8 % |
| 4 | 79.8 % | 73.8 % | 80.7 % | 23.0 % |

With a short list, the bonus helps a lot and does almost no harm. With a long list and a strong bonus, the ordinary words collapse. In 21.8 percent of the cases an ordinary word became a name. In others the names filled the beam and pushed the right word out. So keep the list short: first ask which twenty contacts are plausible now, and only then give a bonus. And measure two rates, the names that were found and the names that nobody said.

The modern form trains this. The network receives the list as an additional input and learns to pay attention to it ([Pundak and others](https://arxiv.org/abs/1808.02480), 2018). Then it can weigh the sound against the list for each word. But it can also learn to be lazy. If the spoken name was always in the list during training, the model learns to copy from the list. One must train with lists that do not contain the spoken word.

### When a recognizer invents words

A transducer that hears nothing writes nothing. A model with a language model as its decoder can write whole sentences that nobody has said, especially in silence, noise or music. This is **hallucination** in speech recognition. [Koenecke and others](https://arxiv.org/abs/2402.08021) (2024) examined Whisper, as it was in 2023. About one percent of the recordings contained invented phrases or sentences, and 38 percent of these contained harmful content, such as invented violence. It happened more often with people who make long pauses, for example because of aphasia, a language disorder.

Consider what this means in a doctor's office. The average error rate looks excellent, and still a sentence appears in the record that was never spoken. So test for it separately. Feed silence, the hood, music and a coughing person, and count the words that come out. As remedies, let a voice activity detector pass only speech to the recognizer. Compare the number of words with the duration of speech, since nobody says ten words in one second. Check the text against a CTC model, which is bound to the sound. And look for repeated phrases, because such decoders can also fall into a loop.

### Who is speaking?

In a meeting we want to know who said what. **Speaker diarization** answers the question “who spoke when?”. The usual way has three steps. Cut the speech into short pieces. Turn each piece into a **speaker embedding**, a list of numbers from a network that was trained so that two pieces of the same voice get similar lists, whatever was said. Then group similar pieces. In a recording one can group everything at the end. Live, a decision must be made at once for each piece: does it belong to a known speaker, or is somebody new here?

How is this measured? With the **diarization error rate**, DER. Three kinds of time are wrong: missed speech, silence that was given to a speaker, and speech that was given to the wrong speaker. Their sum is divided by the total time of speech:

```math
\mathrm{DER}=\frac{T_{\text{missed}}+T_{\text{false}}+T_{\text{confused}}}{T_{\text{speech}}}.
```

The system does not know any names. It says “speaker 1” and “speaker 2”. So one first looks for the assignment of its numbers to the real people that makes the error smallest.

Here is an example with one letter per second. The truth is `A A A A – B B B B B`, and the system says `2 2 2 1 1 1 1 1 1 –`. The best assignment is 2 = A and 1 = B. The fourth second is confused, the fifth is a false alarm, the last one is missed. So the DER is $(1+1+1)/9=33$ percent. The program contains this example and then a longer conversation of three people. It compares each new piece with the mean of every known speaker. If the best similarity is above a threshold, the piece belongs to this speaker, otherwise a new one is opened.

```python
import numpy as np
from scipy.optimize import linear_sum_assignment
# Who spoke when? Online clustering of voice vectors, and the diarization error rate.
di_rng = np.random.default_rng(8620)

def di_meeting(speakers=3, turns=60):
    """One label per 0.5 s. Label -1 means that nobody speaks."""
    who, last = [], -1
    for _ in range(turns):
        s = di_rng.choice([k for k in range(speakers) if k != last])
        who += [s] * int(di_rng.integers(2, 13)) + [-1] * int(di_rng.integers(0, 3))
        last = s
    return np.array(who)

def di_vectors(who, noise):
    center = di_rng.standard_normal((who.max() + 1, 32))
    center /= np.linalg.norm(center, axis=1, keepdims=True)
    v = center[who] + noise * di_rng.standard_normal((len(who), 32)) / np.sqrt(32)
    v[who < 0] = 0
    return v

def di_online(v, threshold):
    """Compare with the mean vector of each known speaker; else open a new one."""
    means, out = [], []
    for x in v:
        if not x.any():
            out.append(-1)
            continue
        cos = [x @ m / np.linalg.norm(x) / np.linalg.norm(m) for m in means]
        if cos and max(cos) > threshold:
            k = int(np.argmax(cos))
            means[k] = means[k] + x
        else:
            k = len(means)
            means.append(x.copy())
        out.append(k)
    return np.array(out)

def di_error(truth, guess):
    """Missed + false alarm + confused time, for the best matching of the names."""
    table = np.zeros((truth.max() + 1, max(guess.max() + 1, 1)))
    for t, g in zip(truth, guess):
        if t >= 0 and g >= 0:
            table[t, g] += 1
    matched = table[linear_sum_assignment(-table)].sum()
    missed = np.sum((truth >= 0) & (guess < 0))
    alarm = np.sum((truth < 0) & (guess >= 0))
    return (missed + alarm + table.sum() - matched) / np.sum(truth >= 0)

print("small example:", di_error(np.array([0, 0, 0, 0, -1, 1, 1, 1, 1, 1]),
                                 np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, -1])))
who = di_meeting()
v = di_vectors(who, noise=2.0)
for name, vectors in [("0.5 s pieces", v),
                      ("mean over the last 1.5 s", None)]:
    if vectors is None:
        # Longer windows: calmer vectors, but they mix speakers at a change.
        vectors = np.array([v[max(0, i - 2):i + 1].sum(0) if who[i] >= 0 else 0 * v[i]
                            for i in range(len(v))])
    for threshold in [0.1, 0.3, 0.5]:
        guess = di_online(vectors, threshold)
        print(f"{name:25s} threshold {threshold:.1f}: "
              f"{guess.max() + 1:3d} speakers found, "
              f"error rate {di_error(who, guess):.3f}")
```

| Embedding from | Threshold | Speakers found (true: 3) | DER |
|---|---|---|---|
| 0.5 s | 0.1 | 5 | 26.5 % |
| 0.5 s | 0.3 | 29 | 60.7 % |
| the last 1.5 s | 0.1 | 3 | 10.0 % |
| the last 1.5 s | 0.3 | 14 | 40.9 % |

Short pieces are too uncertain. Longer ones are better, but they see two people around each change of speakers, and this is where the remaining errors are. And everything depends on the threshold. If it is slightly too high, the meeting suddenly has 14 participants. In a live system there is one more difficulty. A label that was given wrongly at the beginning cannot be taken back, or the display must change names afterwards.

Newer systems learn the whole task at once. **Sortformer** ([Park and others](https://arxiv.org/abs/2409.06656), 2024) numbers the speakers in the order in which they first speak, and by this simple rule avoids the question of the assignment. A [streaming version](https://arxiv.org/abs/2507.18446) (2025) keeps a small memory of typical moments for each speaker. And before you build any of this, ask whether you need it. In a video call, each participant has a separate microphone. In a telephone recording, the two sides are often on two channels. Then you know who is speaking without any model.

Do not confuse three tasks. Diarization asks who spoke when, without names. **Speaker verification** asks whether this is Marta, and the answer is yes or no. **Speaker separation** splits a mixture into one signal per person.

### From spoken words to written text

A recognizer that writes “set a timer for twenty five minutes” is right, but people want to read “Set a timer for 25 minutes.” Two small steps follow. The first adds **punctuation and capital letters**. The second, **inverse text normalization**, writes numbers, dates, amounts and units as usual. The word “inverse” comes from the opposite step in speech synthesis, where “25” becomes “twenty five”.

This looks trivial and is full of traps. “Seven thirty” is a time after “at”, and something else after “row”. “One of them” should not become “1 of them”. A telephone number is read digit by digit. So the rules look at the words around a number. The program shows a small version.

```python
import re
# From spoken words to readable text (inverse text normalization), for small numbers.
IT_ONES = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
IT_TENS = {w: 10 * i for i, w in enumerate(
    "twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}

def it_number(words, i):
    """Read a number from position i; return (value, next position) or None."""
    if i < len(words) and words[i] in IT_TENS:
        value, i = IT_TENS[words[i]], i + 1
        if i < len(words) and 1 <= IT_ONES.get(words[i], 0) <= 9:
            value, i = value + IT_ONES[words[i]], i + 1
    elif i < len(words) and words[i] in IT_ONES:
        value, i = IT_ONES[words[i]], i + 1
    else:
        return None
    if i < len(words) and words[i] == "hundred":
        value, i = value * 100, i + 1
        rest = it_number(words, i + 1 if words[i:i + 1] == ["and"] else i)
        if rest:
            value, i = value + rest[0], rest[1]
    return value, i

def it_write(text):
    words, out, i = text.split(), [], 0
    while i < len(words):
        found = it_number(words, i)
        if not found:
            out.append(words[i])
            i += 1
            continue
        value, j = found
        second = it_number(words, j)
        if words[i - 1:i] in (["at"], ["for"]) and second and value <= 12 \
                and 10 <= second[0] < 60:
            out.append(f"{value}:{second[0]:02d}")
            j = second[1]
        elif words[j:j + 1] in (["dollar"], ["dollars"]):
            out.append(f"${value}")
            j += 1
        elif value < 10 and words[j:j + 1] not in (["minutes"], ["percent"]):
            out.append(words[i])
        else:
            out.append(str(value))
        i = j
    text = re.sub(r"(\d+) percent", r"\1%", " ".join(out))
    return text[:1].upper() + text[1:]

for spoken in ["set a timer for twenty five minutes", "it costs twenty five dollars",
               "wake me at seven thirty",
               "one of them wants two hundred and five grams",
               "add ten percent", "call me at four five five one"]:
    print(f"{spoken!r} -> {it_write(spoken)!r}")
```

| Spoken | Written |
|---|---|
| set a timer for twenty five minutes | Set a timer for 25 minutes |
| it costs twenty five dollars | It costs `$25` |
| wake me at seven thirty | Wake me at 7:30 |
| one of them wants two hundred and five grams | One of them wants 205 grams |
| add ten percent | Add 10% |
| call me at four five five one | Call me at four five five one |

The last line shows the limit of this little program. A person would write 4551. In products, one uses large collections of such rules per language, or a small model with rules as a safety net. For numbers, rules are preferred, because a model may write 26 instead of 25, and this looks as convincing as the truth. For streaming there is one more wrinkle: “twenty” may still become “twenty five”. So the numbers at the end of a partial text must be treated as unstable.

### Several languages and many accents

Marta's mother speaks Italian with her, and both mix in English words. Changing the language inside a sentence is called **code-switching**: “metti un timer for twenty minutes”. A system that first decides on one language and then loads the matching recognizer must fail here. It is also slow, because **language identification** needs a second or two of speech. A single model for several languages avoids the choice. If you must choose, start two recognizers at the same time for the first two seconds and stop the one that is less sure.

An **accent** is a systematic change of the sounds, and a **dialect** also has its own words and grammar. If they are rare in the training data, the recognizer makes more errors. This is well documented. [Koenecke and others](https://doi.org/10.1073/pnas.1915768117) (2020) tested the systems of Amazon, Apple, Google, IBM and Microsoft on interviews with 73 black and 42 white speakers in the United States. The average word error rate was 0.35 for black and 0.19 for white speakers. The difference was just as large when both said identical phrases, so the reason lay mainly in the acoustic part and not in the choice of words.

What can one do? First, measure each group separately, with enough speakers. Then collect speech of the groups with many errors, with consent and fair payment, and give these recordings more weight in the training. Artificial changes of speed and pitch help a little, but they do not create an accent. Check the word list too: a local expression cannot be recognized if it never appears as a candidate. And do not ask people to change how they speak. A study with African American users by [Mengesha and others](https://doi.org/10.3389/frai.2021.725911) (2021) describes that they feel excluded by such errors, and that they adapt their speech in order to be understood.

### Practice

**Question.** The recognizer uses chunks of 480 ms, a look-ahead of 240 ms, 60 ms of calculation and hesitates for 100 ms. What is the mean delay of a word? What is the best improvement without a new model?

*Answer.* $240+240+60+100=640$ ms. If the model was trained for different chunk sizes, chunks of 240 ms save 120 ms at the cost of some errors and more calculation per second of sound. The hesitation needs new training.

**Question (debugging).** In the test, the streaming recognizer has 6 percent errors, in the product 9 percent, on the same recordings. What do you compare?

*Answer.* I feed one recording into both and compare the numbers layer by layer, as in the program above. Typical reasons are a state that is not passed on, a different size of the last chunk, a different normalization of the features (over the whole recording in the test, over the past in the product), a lost beginning because of the voice activity detection, and sound that was converted from 8 to 16 kHz.

**Question.** The path `– s s – e e t t t –` comes from a CTC model. What was written? What about `s e – e t`?

*Answer.* “set” and “seet”. The blank between the two e's keeps them apart.

## Understanding and responding in a voice context

### Text from sound is not like typed text

The text that comes out of a recognizer differs from typed text in three ways. It has no reliable punctuation. It contains the repairs of spoken language: “set a timer for ten, no, twenty minutes”. And it contains recognition errors. A model that was trained only on clean text can stumble over each of them. So one trains with texts that come from a recognizer, or one inserts typical errors into clean texts on purpose.

One can also give the model more than the single best text. The recognizer has several candidates with scores, the **N-best list**. If the first candidate is “call anna's mobile” and the second “call hannah's mobile”, the contact list can decide, because it contains only Hannah. Some systems pass on the whole net of candidates, a **lattice**. Here is a small calculation. The recognizer gives “anna” 0.6 and “hannah” 0.4. From the last months we know that Marta calls Hannah in 90 percent of the cases when one of these two names is possible. Multiply: $0.6\cdot0.1=0.06$ against $0.4\cdot0.9=0.36$. So the probability of Hannah is $0.36/0.42=0.86$.

Classic assistants use **intent classification and slot filling**. The **intent** is the kind of request, “set_timer”, and the **slots** are its details, “duration = 20 minutes”. A fixed program then does the work. This is fast, cheap and can be tested. Newer assistants let a language model read the conversation and call tools. This handles free sentences much better. Many products use both. Frequent commands take the short way and are answered in milliseconds, and everything else goes to the language model. The rules for tools and permissions are the same as for text agents in Chapter 92.

### When should the assistant ask again?

Recognition errors can turn a harmless request into a harmful one: “send fifty” into “send fifteen”. Should Nora confirm everything? That would be unbearable. Let us calculate. Let $p$ be the probability that the request was understood correctly. If Nora acts at once, an error costs $K$. If she asks, this costs the user a little effort $a$, always, and we assume that the answer to the question then clears up everything. Asking is better if

```math
(1-p)\thinspace K>a\qquad\text{or}\qquad p<1-\frac aK.
```

Count in seconds of trouble. A question costs 4 seconds. A wrong timer costs perhaps 20 seconds, so Nora asks only if she is less than 80 percent sure. A message to the wrong person costs far more, say 1,000 seconds, so she asks below 99.6 percent, which means practically always. So the rule “confirm consequential actions” is not a matter of taste. It follows from the ratio of the two costs.

Good confirmations are short and contain the critical detail: “Send fifty euros to Anna?” There is also a cheaper form, the **implicit** confirmation. “Twenty minutes, starting now” is the answer and at the same time shows what was understood. For actions that can be undone, this is enough.

### Answers for the ear

A text of ten lines can be scanned by the eye in a second. The ear must take everything in sequence. At about 2.5 words per second, an answer of 100 words lasts 40 seconds. So a voice answer has one or two sentences, no tables, no links, no list of nine items. It says the most important thing first, because the user may interrupt after that. If there is a display, the details go there.

If a tool needs three seconds, silence is the worst solution, because the user believes that the connection is broken. A short “Let me look” is honest and buys time. But one must not count it as a fast answer in the statistics. Measure the time to the first *useful* content separately.

## Speech synthesis

### From an answer to a voice

Speech synthesis first makes the text speakable: “25” becomes “twenty five”, and “Dr.” becomes “doctor” or “drive”. Then a model decides how the sentence should sound, and produces a short description, for example a spectrogram or a sequence of audio tokens. A last network, the **vocoder** or decoder, turns it into samples. Chapter 159 explains all of these parts. For the system, four questions remain.

The first is the **time to the first sound**. The synthesis should not wait for the whole answer. The text is cut into phrases. The first phrase should be short, so that it is ready soon, but not so short that the melody becomes wrong. “It is” alone would be spoken with a falling pitch, as if the sentence were over. A good place to cut is after a comma or a full stop. Frequent phrases, such as “one moment, please”, can be stored as finished sound.

The second question is whether the sound arrives in time. The synthesis must on average be faster than playback, so its real-time factor must be below 1. But the average is not enough. Let piece $n$ be ready at the time $r_n$, and let each piece contain $d$ seconds of sound. If playback starts at the time $t_0$, piece $n$ is needed at $t_0+(n-1)d$. There is no gap if $r_n\le t_0+(n-1)d$ for every $n$. So the earliest start without any gap is

```math
t_0=\max_n\big(r_n-(n-1)\thinspace d\big).
```

For example, pieces of 0.2 s are ready at 0.1, 0.2, 0.7 and 0.8 seconds. The differences are 0.1, 0.0, 0.3 and 0.2. So playback should begin at 0.3 seconds. The third piece decides, although it comes long after the start. In real operation we do not know the future, so we keep a reserve: we start only when a few pieces are ready. The program tests one and three pieces, with a calculation time that scatters and sometimes gets stuck.

```python
import numpy as np
# Speech synthesis in pieces: when does playback stumble?
pb_rng = np.random.default_rng(8622)

def pb_gaps(make, length, reserve):
    """make[k]: time to compute piece k; length: seconds of sound per piece."""
    ready = np.cumsum(make)
    clock, silent, stops = ready[reserve - 1], 0.0, 0
    for r in ready:
        if r > clock:
            silent += r - clock
            stops += 1
            clock = r
        clock += length
    return ready[reserve - 1], silent, stops

for mean, name in [(0.08, "average factor 0.4"), (0.17, "average factor 0.85")]:
    for reserve in [1, 3]:
        runs = []
        for _ in range(2000):
            # 40 pieces of 0.2 s; computing times scatter, 3% are very slow.
            make = pb_rng.gamma(4, mean / 4, 40)
            make[pb_rng.random(40) < 0.03] += 0.4
            runs.append(pb_gaps(make, 0.2, reserve))
        start, silent, stops = np.mean(runs, 0)
        clean = np.mean([r[2] == 0 for r in runs])
        print(f"{name}, start with {reserve} pieces: first sound after "
              f"{1000 * start:3.0f} ms, answers without a gap {clean:.1%}, "
              f"mean silence {1000 * silent:3.0f} ms")
```

| Average real-time factor | Pieces in reserve | First sound after | Answers without a gap |
|---|---|---|---|
| 0.4 | 1 | 94 ms | 90.1 % |
| 0.4 | 3 | 280 ms | 99.6 % |
| 0.85 | 1 | 180 ms | 29.2 % |
| 0.85 | 3 | 538 ms | 78.1 % |

With a fast synthesizer, a small reserve makes gaps rare. With a slow one, no reasonable reserve helps. Its computing time leaves almost nothing to catch up. A real-time factor of 0.85 looks acceptable in a table, and it is not. One more trick helps in the middle: at the beginning send single small pieces, and once a second of reserve has been built up, larger and more efficient ones.

The third question is the pronunciation of rare names. The spelling “Siobhan” does not reveal that it is spoken “shi-VAWN”. A **pronunciation lexicon** stores such words with their sounds, and users should be able to correct entries. The fourth question is quality. Listeners give marks from 1 to 5, and the mean is the **mean opinion score**, MOS. Intelligibility is tested by letting a recognizer write down the synthetic speech and calculating the WER. And whether the melody fits the sentence is asked separately, since a voice can be natural and still stress the wrong word. Chapter 159 shows how uncertain such marks are.

### Cloned voices need consent

A few seconds of a recording are enough today to imitate a voice. This has good uses. A person who will lose her voice through an illness can keep it. An actor can license hers. And it has bad ones: a call in the voice of a grandson who urgently needs money.

So a responsible service builds in barriers. The person whose voice is to be copied must agree, and the service checks this instead of asking for a tick in a box. For example, the person reads aloud a random sentence that is shown at this moment, and a comparison of the voices checks that it belongs to the uploaded recording. The consent is stored with its purpose and its duration, and it can be withdrawn. Then the voice model is deleted. Voices of public figures are blocked. Everything that is generated is logged with the account that did it, and is marked with an inaudible **watermark**. When it receives a complaint, the service must be able to check quickly whether a recording came from it, and it must be able to stop it.

The law points in the same direction. The communications authority of the United States [ruled in February 2024](https://docs.fcc.gov/public/attachments/FCC-24-17A1.pdf) that voices generated by AI count as “artificial” in the law on automated calls. Such calls need the prior consent of the called person, apart from emergencies and exceptions. In the European Union, the AI Act demands since August 2026 that people are told when they are talking to an AI system, unless this is obvious, and that synthetic sound is marked so that machines can detect it. The [summary of a law firm](https://www.goodwinlaw.com/en/insights/publications/2026/08/alerts-technology-dpc-eu-ai-act-transparency-obligations-now-in-force) mentions a transition period for the marking until December 2026 for systems that were already on the market. This book gives no legal advice. In a design interview it is enough to say that disclosure, consent and marking belong to the requirements, and that a lawyer checks the details for each country.

How reliable are the technical marks? Limited. On the telephone, sound passes through strong compression. [A study of December 2026](https://arxiv.org/abs/2612.29798) asked whether the called person could still detect a watermark in the voice of an AI caller. No tested method met the requirements on every mobile path. So a mark helps with honest providers, and its absence proves nothing.

## Full-duplex speech-to-speech systems

### Taking turns

So far, one side speaks and the other one listens. This is called **half-duplex**, like a radio with a button. People do something else. They say “mm-hm” while the other one speaks. They interrupt. They notice that somebody takes a breath to begin. A **full-duplex** system listens all the time, even while it is speaking.

Interrupting a speaking assistant has the name **barge-in**. For that, the echo must be removed first, as we saw. And then a decision is needed, because not every sound is an interruption.

| Marta makes this sound while Nora speaks | What it means | What Nora should do |
|---|---|---|
| “No, wait, thirty” | interruption | stop at once and listen |
| “mm-hm”, “okay” | **backchannel**: I am listening | go on speaking |
| a cough, a falling pan | noise | go on speaking |
| “Leave that, Tom!” | speaks to somebody else | go on, perhaps more quietly |

A detector for voice activity cannot tell the first two apart. Let us see what waiting brings. A backchannel is short, perhaps 0.35 seconds on average. If Nora stops only when speech has lasted more than 0.6 seconds, she ignores most of the backchannels. But at a real interruption, she goes on speaking for 0.6 seconds, and this feels stubborn. It helps to separate two reactions. After 0.2 seconds, lower the volume, which can be undone. Meanwhile decide with the first words what it was. Then stop or return to the normal volume.

Two mistakes must be reported here, always together: interruptions that were missed, and stops without a reason. An assistant that never stops has no false stops at all, and one that stops at each cough misses nothing.

### What must happen at an interruption

An interruption is a small emergency for the whole chain. The loudspeaker still has sound in its memory. The synthesizer is producing the next piece. The language model is still writing. And pieces are on their way through the network. If one only sends the message “please stop” to everybody, a late piece can still arrive and be played after the user has begun to speak.

The clean solution is a number. Each answer gets a new number, its **epoch**. Each piece of text and sound carries the number of its answer. The place just before the loudspeaker checks the number and refuses everything that does not belong to the present epoch. At an interruption, first raise the number. From this moment nothing old can be played. Then empty the memory of the loudspeaker, and only after that tell the other parts to stop their work.

The second task is the memory of the conversation. Nora had written “you need milk and eggs and flour and sugar”, but Marta heard only “you need milk and eggs”. The history must contain only what was heard. Otherwise Nora says later “as I mentioned, the sugar …”, and Marta is confused. For actions, the opposite is true. If a tool has already set the timer, it stays set, whatever was heard.

How do we know what was heard? Some synthesizers return the time of each word. Otherwise one lets a recognizer listen to the played sound and compares its text with the planned one. Both may contain repetitions, because the voice can start a phrase again. Finding the spoken part is a pretty programming problem, and it has been reported as an interview question at ElevenLabs. The program contains it, together with a small controller.

```python
from dataclasses import dataclass, field
# The controller of one conversation. Every answer has a number, its epoch. When the
# user interrupts, the epoch goes up, and everything with an old number is refused.

def heard_part(script, spoken):
    """How many words of the script were spoken? Words may be repeated, not skipped."""
    done, k = 0, 0
    while k < len(spoken):
        if done < len(script) and spoken[k] == script[done]:
            done += 1
            k += 1
            continue
        # Otherwise the speaker goes back to an earlier word and repeats from there.
        earlier = [j for j in range(done) if script[j] == spoken[k]]
        if not earlier:
            break
        back = earlier[-1]
        while back < done and k < len(spoken) and spoken[k] == script[back]:
            back, k = back + 1, k + 1
    return done

@dataclass
class Talk:
    epoch: int = 0
    state: str = "listening"
    queue: list = field(default_factory=list)
    history: list = field(default_factory=list)
    script: list = field(default_factory=list)
    played: list = field(default_factory=list)
    refused: int = 0

    def user_finished(self, text):
        self.history.append(("user", text))
        self.epoch += 1
        self.state, self.script, self.played = "speaking", [], []
        return self.epoch

    def piece(self, epoch, words):
        """A piece of synthesized speech arrives, perhaps too late."""
        if epoch != self.epoch or self.state != "speaking":
            self.refused += 1
            return
        self.script += words
        self.queue.append(words)

    def play(self):
        if self.queue:
            self.played += self.queue.pop(0)

    def interrupt(self):
        """Refuse old pieces first, then empty the loudspeaker, then write history."""
        self.epoch += 1
        self.queue.clear()
        self.state = "listening"
        k = heard_part(self.script, self.played)
        self.history.append(("assistant", " ".join(self.script[:k]) + " [interrupted]"))

talk = Talk()
first = talk.user_finished("what is on my list")
talk.piece(first, ["you", "need", "milk"])
talk.piece(first, ["and", "eggs"])
talk.piece(first, ["and", "flour"])
talk.play()
talk.play()
talk.interrupt()
# This piece was already on its way when the user began to speak.
talk.piece(first, ["and", "sugar"])
second = talk.user_finished("add butter")
talk.piece(first, ["and", "salt"])
talk.piece(second, ["added", "butter"])
talk.play()
print(talk.history)
print(f"pieces refused: {talk.refused}; now playing: {' '.join(talk.played)}")
script = "i can help you book an air ticket".split()
for spoken in ["i can can help you book", "i can can", "i can help i can help you"]:
    print(spoken, "->", " ".join(script[:heard_part(script, spoken.split())]))
```

Read the output from the top. The history ends after “eggs”. The two late pieces, “and sugar” and “and salt”, were refused because they carried the old number, and then the answer to the new request was played. The function `heard_part` walks through the spoken words. If the next word is the next one of the script, it goes on. If not, the speaker must have gone back, so it looks for the last earlier position of this word and follows the repetition from there. In the worst case it looks at all earlier words each time, so the time grows with the product of both lengths. There is an ambiguity that no program can resolve. If the script itself contains “that that”, one spoken “that that” may be the script or a repetition.

### One model instead of a chain

A cascade loses information. The text “fine” does not show whether Marta is content or annoyed. Every border between two programs also costs time. So newer systems use one model that takes sound and produces sound, a **speech-to-speech** model.

The best-known open one is **Moshi** ([Défossez and others](https://arxiv.org/abs/2410.00037), 2024). Sound is represented by discrete tokens from a neural codec, a network that compresses sound. The model processes two streams at the same time, its own voice and that of the user, in steps of 80 ms. There are no turns. Silence is simply a frame in which it generates silence. Before each piece of sound it writes the matching text, the **inner monologue**, which improves the quality of the language. The authors give 160 ms as the theoretical delay and 200 ms in practice. Chapter 159 explains the construction.

What changes for the system? The decisions about the end of a turn and about interruptions move into the model. There is no longer a timeout that one could adjust. The model works in every step of 80 ms, even in silence, so its memory grows with the time and not with the number of words. In ten minutes there are $600/0.08=7{,}500$ steps. A [paper of December 2026](https://arxiv.org/abs/2612.29415) deals with nothing but the question of which of these entries may be forgotten. And for each user, a part of an accelerator is occupied during the whole conversation.

Checks become harder too. In a cascade, there is a text between the stations. It can be logged, filtered and searched for forbidden requests. With a single model one needs the inner text, or a second recognizer that runs along, and one must check the sound before it is played. How can one check something that is to be played within 80 ms? One delays the sound a little, or one accepts that the check can only stop the rest of a sentence.

A third form combines both. A fast full-duplex model leads the conversation, and a slower, stronger model thinks in the background and uses tools. OpenAI describes [GPT-Live](https://openai.com/index/introducing-gpt-live) (July 2026) in this way: the voice model listens and speaks at the same time, decides many times per second whether to speak, to listen or to call a tool, and hands difficult tasks to a larger model, while the conversation goes on.

| | Cascade | One speech-to-speech model |
|---|---|---|
| Delay | the sum of the stations | small |
| Tone of voice | lost at the text | kept |
| Interruptions, “mm-hm” | must be built around it | learned |
| Tools, rules, logs | simple, because there is text | need a parallel text |
| Exchange one part | easy | train again |
| Cost | mostly while somebody speaks | during the whole session |

In 2026 both forms are in use. For a bank or a hotline with strict rules, the cascade is still a good answer in an interview. For free conversation, the single model or the mixture is the natural choice.

## Serving stateful streams

### Each conversation has a memory

A normal web request can go to any server. A live stream cannot. The state of the recognizer, that is the stored inputs of its layers, its candidates and its last words, lies in the memory of one machine. So all packets of a conversation must go to the same machine. This is called **routing with affinity**. Usually the client opens one lasting connection, and the choice is made at its beginning.

What if this machine fails? The state is lost. But the state can be calculated again from the sound. So the client keeps the last seconds of sound, together with a running number for each packet. The server confirms from time to time: “everything up to packet 700 is final”. After a failure, the client connects to another server and sends the rest again.

How long does it take until the new server has caught up? Suppose that $B$ seconds of sound must be sent again, and the recognizer works with the real-time factor $r$. While it is catching up, new sound arrives. After $t$ seconds it has processed $t/r$ seconds of sound, and $B+t$ seconds have accumulated in total. They are equal when $t/r=B+t$, so

```math
t=\frac{B\thinspace r}{1-r}.
```

With $B=5$ and $r=0.2$, this is $1/0.8=1.25$ seconds. With $r=0.8$, it is 20 seconds. This is another reason to keep machines away from full load.

Two mistakes with state are dangerous. If the state is not deleted at the end of a conversation, the next caller continues the sentence of the previous one, and private words reach a stranger. And if a network problem opens a second connection, two workers may process the same conversation and answer twice. So a conversation has exactly one owner at each time, and it changes only with a new number, as with the epochs.

### Many streams in one batch

An accelerator is efficient when it calculates many streams at once. The program for this runs in a rhythm. It takes all pieces that are waiting, calculates them together in one **batch**, returns the results and begins again.

Suppose that a batch of $b$ pieces needs $8+0.35\thinspace b$ milliseconds. Each stream delivers one piece of 80 ms every 80 ms. For $n$ streams, a batch may take at most 80 ms if it contains one piece of each: $8+0.35\thinspace n\le80$, so $n\le205$. That is the limit. What happens before it?

```python
import numpy as np
# One accelerator serves many live streams. Every stream delivers 80 ms of sound every
# 80 ms. A batch of b pieces needs 8 + 0.35 b milliseconds.
sv_rng = np.random.default_rng(8623)

def sv_run(streams, together, wait=0.0, seconds=20, first=8.0, each=0.35, piece=80.0):
    """Delay of each piece, from its arrival to the end of its batch, in ms."""
    phase = np.zeros(streams) if together else sv_rng.uniform(0, piece, streams)
    ticks = np.arange(int(1000 * seconds / piece))
    arrive = (ticks[:, None] * piece + phase).ravel()
    arrive = np.sort(arrive + sv_rng.exponential(4.0, len(arrive)))
    delay, k, free = np.empty(len(arrive)), 0, 0.0
    sizes = []
    while k < len(arrive):
        start = max(free, arrive[k] + wait)
        # Take everything that is waiting at this moment.
        stop = np.searchsorted(arrive, start, side="right")
        free = start + first + each * (stop - k)
        delay[k:stop] = free - arrive[k:stop]
        sizes.append(stop - k)
        k = stop
    return delay, np.mean(sizes)

for streams in [50, 100, 150, 200, 220]:
    row = []
    for together in [False, True]:
        delay, size = sv_run(streams, together)
        row.append(f"{size:5.0f} per batch, 99% of the pieces within "
                   f"{np.quantile(delay, 0.99):5.0f} ms")
    print(f"{streams} streams\n  spread:   {row[0]}\n  together: {row[1]}")
```

| Streams | 99 % of the pieces within, arrivals spread | 99 % within, all together |
|---|---|---|
| 50 | 22 ms | 33 ms |
| 100 | 30 ms | 50 ms |
| 150 | 47 ms | 68 ms |
| 200 | 129 ms | 146 ms |
| 220 | 412 ms, and growing | 406 ms, and growing |

There is no sharp edge at first. The batches become larger, and so each piece waits longer. Close to 205 the delay explodes. Above it, the queue grows as long as the test lasts. If we allow 60 ms for this station, about 150 streams are the honest capacity, not 205, and even that only if the pieces of different streams arrive spread over time. So one may give new conversations a slightly different start.

For planning, one needs the number of **concurrent streams**. **Little's law** (Chapter 69) gives it: the mean number of conversations equals the arrivals per second times the mean duration. With 100 new calls per second and 180 seconds each, there are 18,000 at the same time. This is the mean. If the calls arrive independently, the number has a Poisson distribution, whose standard deviation is the root, here 134. Three standard deviations give 18,400. So chance hardly matters for a large service. For a small one it matters a lot: with a mean of 9 calls, three standard deviations mean 18, twice as many. Much more important for the large one are the daily peak, an event that makes everybody call at once, and the failure of a data centre.

### When there is too much

For a web page, a queue is acceptable: the user waits a second longer. For live sound a queue is poison, because the delay remains for the rest of the conversation. So the system must refuse work *before* it gets into trouble. This is called **backpressure**, or **admission control** at the door. A machine with 150 streams accepts no further one. The new caller gets a smaller model, or recognition on the device, or an honest “all lines are busy”. What one should not do is accept everybody and let all conversations stutter.

If a stream has fallen behind, one must not simply throw away pieces of sound. The missing piece may contain the word “not”. Better remove silence first, then switch off optional work, such as the second pass or the speaker labels.

### Sound on the network

The sound travels in small packets, usually 20 ms each. Uncompressed, 16,000 samples per second with 16 bits are 256 kilobits per second (kbit/s). A **codec** compresses this. On the internet, **Opus** is the usual one ([RFC 6716](https://www.rfc-editor.org/rfc/rfc6716), 2012). For speech, 16 to 32 kbit/s are enough.

The telephone network uses an old and simple codec called **G.711**: 8,000 samples per second with 8 bits each, so 64 kbit/s. Only 8 bits, 256 steps, for loud and soft sounds? With equal steps, soft speech would be destroyed. So the steps are logarithmic, small near zero and large for loud samples. The American version, the **mu-law**, stores for a sample $x$ between $-1$ and 1 the value

```math
y=\mathrm{sign}(x)\thinspace\frac{\ln(1+\mu\vert x\vert)}{\ln(1+\mu)},\qquad\mu=255.
```

The factor $\ln(1+\mu)$ makes sure that 1 becomes 1. What is the effect? The sample 0.01 becomes $\ln(3.55)/\ln(256)=1.267/5.545=0.228$. So a sample with one percent of the full height already uses 23 percent of the scale. The program compares equal and logarithmic steps for three volumes. It also measures how much of a sound is lost because the telephone transmits nothing above 4 kHz, and what the packets cost.

```python
import numpy as np
# The telephone: 8,000 samples per second, 8 bits each, on a logarithmic scale.
tl_rng = np.random.default_rng(8621)

def tl_mu(x, mu=255):
    y = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    code = np.round(y * 127)
    return np.sign(code) * ((1 + mu) ** (np.abs(code) / 127) - 1) / mu

def tl_linear(x):
    return np.round(x * 127) / 127

def tl_snr(x, y):
    return 10 * np.log10(np.mean(x ** 2) / np.mean((x - y) ** 2))

for level in [0.3, 0.03, 0.003]:
    x = np.clip(level * tl_rng.standard_normal(50_000), -1, 1)
    print(f"level {level:5.3f}: even steps {tl_snr(x, tl_linear(x)):5.1f} dB, "
          f"logarithmic steps {tl_snr(x, tl_mu(x)):5.1f} dB")
# How much of each sound lies above 4,000 Hz and never enters a telephone line?
for name in "SAI":
    x = kit_sound(name, 1.0, 150, tl_rng)
    power = np.abs(np.fft.rfft(x)) ** 2
    share = power[4000:].sum() / power.sum()
    print(f"sound {name}: {share:.0%} of the energy is above 4 kHz")
for name, bits, frame in [("telephone codec", 64_000, 20),
                          ("Opus at 24 kbit/s", 24_000, 20),
                          ("Opus, 60 ms packets", 24_000, 60)]:
    packets = 1000 / frame
    header = 40 * 8 * packets
    print(f"{name:20s}: sound {bits / 1000:.0f} + headers {header / 1000:.1f} "
          f"= {(bits + header) / 1000:.1f} kbit/s")
```

| Volume of the speech | Equal steps | Logarithmic steps |
|---|---|---|
| 0.3 | 42.4 dB | 38.0 dB |
| 0.03 | 22.4 dB | 37.1 dB |
| 0.003 | 2.7 dB | 31.2 dB |

The numbers are signal-to-noise ratios. With equal steps, a soft voice is almost buried in rounding errors. With logarithmic steps, loud and soft voices are transmitted almost equally well. The vowels of our artificial voice pass through the telephone undamaged. But 82 percent of the energy of the “s” lies above 4 kHz and is lost. This is why one spells names on the telephone: “S as in Sierra”.

Look at the last lines too. Each packet carries about 40 bytes of addresses and numbers (20 for IP, 8 for UDP and 12 for RTP, the protocol for live media). With 50 packets per second these are 16 kbit/s, almost as much as the sound itself. Longer packets save headers, but they must be filled first. A packet of 60 ms waits 40 ms longer than one of 20.

Which protocol should carry the sound? **TCP** guarantees that everything arrives in order. If a packet is lost, all later ones wait until it has been sent again. For live sound this is wrong: an old packet is worthless, and the new ones are stuck behind it. **UDP** sends without any guarantee. The usual package for browsers and phones is **WebRTC**. It uses UDP and brings encryption, echo cancellation, a jitter buffer and a repair of losses. A **WebSocket** runs over TCP and is much simpler. Between two servers in a good network this is fine, and many telephone providers deliver calls in this way. For a user on a train, it is a bad choice. [A measurement of 2026](https://arxiv.org/abs/2612.30159) describes how retransmission breaks the even playback of speech over long distances when packets are lost.

If a packet is missing, there are three remedies. The receiver can invent it from its neighbours, **packet-loss concealment**, which works for 20 ms and not for 200. The sender can add a coarse copy of the previous packet to each packet, **forward error correction**, which costs rate and one packet of delay. Or, if there is time, one sends it again. Note the difference between ear and recognizer. The listener needs the sound now. A recognizer could wait a little longer and then get the true sound instead of an invented one.

### Sizing a jitter buffer

The packets leave every 20 ms. They do not arrive every 20 ms. One needs 45 ms, the next 70. This irregularity is called **jitter**. If the receiver played each packet at once, the speech would tear. So it waits a little. A packet that was sent at the time $s$ is played at $s+d$, with a fixed delay $d$. Packets that arrive earlier wait in the **jitter buffer**. A packet that needs longer than $d$ comes too late and counts as lost.

So the share of lost packets is $P(\text{delay}>d)$. Choosing $d$ is choosing a quantile. If we can hide one percent of losses, then $d$ is the 99 percent quantile of the delays. For example, of 100 packets, 90 need 50 ms, 9 need 80 ms, and one needs 200. With $d=80$, one packet is lost. For the last one we would have to delay everything by another 120 ms.

And the network changes. In the evening it is slower, and Marta walks into the garden. A fixed $d$ is then either too large most of the time or too small in bad minutes. An **adaptive** buffer looks at the last packets and follows their quantile. It changes $d$ preferably during silence, where nobody hears a pause that is 30 ms longer. The classic papers on this are from the 1990s ([Ramjee and others](https://doi.org/10.1109/INFCOM.1994.337672), 1994; [Moon and others](https://doi.org/10.1007/s005300050073), 1998).

The program sends 30,000 packets. In 20 seconds of every minute, the network is bad and the jitter four times as large.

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

| Buffer | Mean delay | Lost in total | Lost in good periods | Lost in bad periods |
|---|---|---|---|---|
| Fixed 80 ms | 80 ms | 14.6 % | 2.2 % | 39.5 % |
| Fixed 120 ms | 120 ms | 4.4 % | 0.2 % | 12.9 % |
| Fixed 200 ms | 200 ms | 0.81 % | 0.01 % | 2.4 % |
| Adaptive | 141 ms | 1.56 % | – | – |

The adaptive buffer waits 95 ms on average in good periods and 232 ms in bad ones. It spends delay only where the network demands it. A fixed buffer with the same delay of 141 ms would lose 2.7 percent, as you can check by adding this value to the list in the program. For an assistant, every millisecond of the buffer is part of the response time from the beginning of the chapter, twice if there is a buffer in both directions. The recognizer on the server, however, does not need a constant rhythm. It can take the packets as they come, and only sort them by number.

### Practice

**Question.** A pool has 300 machines with 150 streams each. One of three data centres may fail, and the peak has 25,000 conversations. Is this enough?

*Answer.* After the failure, 200 machines with 30,000 places remain. This is enough for 25,000, with a load of 83 percent. I would check whether 150 was measured with the tail of the delay, and how the roughly 8,300 conversations of the failed centre are moved within a few seconds, because their recovery produces additional load.

**Question.** A server at 0.5 real-time factor fails, and the client sends 8 seconds again. When has the new one caught up?

*Answer.* $8\cdot0.5/(1-0.5)=8$ seconds. If the client had received confirmations every two seconds, it would have sent only 2 seconds again, and the time would be 2 seconds.

## On-device and cloud partitioning

Where should the recognizer run, in Marta's loudspeaker or on a server? On the device, there is no network delay. It works without internet. The sound never leaves the kitchen, and no server must be paid. On the other side, the memory and the power are limited, and a new model must be sent to millions of devices, some of which are never updated.

Let us calculate the size. A recognizer with 80 million weights needs 320 MB with 4 bytes per weight. With one byte per weight, which is called **quantization**, it is 80 MB, and with half a byte 40 MB. Chapter 87 shows how this works and what it costs in accuracy. Recognizers for telephones today are in the range of tens to some hundreds of megabytes. A [report of December 2026](https://arxiv.org/abs/2612.14803) describes models with only 24 and 28 million weights that stream on cheap telephones.

For a device with a battery, always listening is the expensive part. Suppose that the main processor needs 1 watt while it is awake. A telephone battery holds about 15 watt-hours, so after 15 hours it would be empty from listening alone. A special small processor needs perhaps 1 to 5 milliwatts for the first wake-word stage. With 5 milliwatts, the day costs 0.12 watt-hours, less than one percent of the battery. This is the second reason for the cascade: the large processor sleeps until the small one wakes it up.

A **hybrid** design uses both. The device recognizes frequent commands by itself, so the timer works even if the internet is down. Long or difficult requests go to the server. Who decides? Often both begin at the same time. If the device is sure and the request is one of its commands, its result counts at once. Otherwise one waits for the server, but only up to a limit, and then takes what the device has. There is a catch. If the two write numbers differently or know different names, the assistant behaves inconsistently, and users notice this. So both must go through the same normalization and the same tests.

Personal data are best used where they already are. The names of the contacts can influence the recognition on the device without ever being sent. If a server needs them, send only the names that are plausible now.

## Audio fingerprinting

### Recognizing a song by its peaks

Marta hears a song and asks: “Nora, what is this?” Now no words are wanted. A short, noisy recording must be found in a catalogue of millions of songs. The famous method comes from the company Shazam ([Wang](https://www.princeton.edu/~cuff/ele201/files/Wang03-shazam.pdf), 2003).

The idea is to keep only what survives noise. Calculate the spectrogram and look for **local peaks**, points that are stronger than everything around them. The hood may cover the quiet parts of the music, but the strongest tones remain visible. The song becomes a pattern of points, like stars on a night sky.

A single point says almost nothing, since every song has a peak at 440 Hz somewhere. So one takes **pairs**. For each point one chooses a few of the following points and stores three numbers: the two frequencies and the time between them. This triple is the **hash**. It does not depend on where in the song the recording begins. In a large table, each hash leads to a list of entries (song, time in the song).

What do pairs bring? The paper gives this calculation. If a frequency has 10 bits and the time difference also 10, then a pair has 30 bits instead of 10. A given hash is then $2^{20}$, about a million times rarer than a single frequency. If one takes $F=10$ partners per point, the catalogue and the query each have ten times as many entries. So the search becomes about $10^6/10^2=10{,}000$ times faster, for ten times the memory.

And what do they cost? A pair survives only if both points survive. If each does so with probability $p$, this is only $p^2$. With $p=0.5$, 25 percent of the pairs remain. But each point has ten partners. The probability that at least one pair with a given first point survives is $p\thinspace[1-(1-p)^F]=0.5\cdot(1-0.5^{10})\approx0.4995$. Almost nothing is lost.

### Voting for a time shift

For each hash of the query, the table returns entries from many songs, most of them by chance. How does one recognize the right song? In the true song, all hits have the same **time shift**: the time in the song minus the time in the recording. If the recording begins at second 47, the shift is 47 for all of them. Hits by chance have scattered shifts. So one counts votes for each combination of song and shift, and the largest number wins.

Here is a tiny example. The recording has hashes at the times 0, 2 and 5. Song A returns the times 47, 49 and 52, so the shifts are 47, 47 and 47: three votes for one shift. Song B returns 12, 80 and 33, so 12, 78 and 28: one vote each. Song A wins, although both songs have three hits.

The program builds 30 songs from tones, creates the catalogue, cuts out pieces of five seconds, adds noise as strong as the music, and tries to find the song.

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

It recognizes 17 of 20 pieces. In the three others, the noise has moved too many peaks. A longer recording or more peaks per frame would help. One should not only return the best song but also check whether it has enough votes. A song that is not in the catalogue should give the answer “unknown”.

Fingerprints find the *same* recording. A live version or a hummed melody has other peaks. For this one needs an embedding that is trained to give similar vectors for the same melody, and a vector search as in Chapter 82.

## Evaluation

### What to measure

One number cannot describe a voice product. The next table assigns to each station the numbers that should be known.

| Station | Quality | Time |
|---|---|---|
| Wake word | calls missed; false accepts per hour | from the end of the word to the reaction |
| Voice activity, endpoint | cut-off rate; share of noise that starts a request | waiting time after the true end |
| Recognizer | word error rate; errors in names and numbers; invented words | first partial result; final result; changes of shown words |
| Dialogue | task solved; unnecessary questions; wrong actions | first useful content |
| Synthesis | naturalness; intelligibility; wrong pronunciations | first sound; gaps |
| Interruptions | missed; unnecessary stops | from her first sound to silence |
| Everything | tasks solved per conversation; calls passed to a person | response time: median, 95 and 99 percent |

The times of the recognizer have names that you will hear in interviews: the **first-partial latency** until the first words appear, the **final-result latency** from the end of the speech to the final text, and the **endpointing latency** from the end of the speech to the decision that it has ended.

Two of the measures deserve a remark. First, the errors in important words. If a sentence has eight words and one is wrong, the WER is 12.5 percent, whether “please” or the amount of money is wrong. So one also counts how many of the names, numbers and dates are completely right. Secondly, the response time must be measured *at the user*. A log line “stop sent” does not mean silence. The honest way is to record both sides of the conversation and to measure on this recording the distance between the end of her voice and the beginning of the answer.

Before the texts are compared, both must be normalized in the same way: “25” and “twenty five”, “OK” and “okay”. Otherwise one counts differences of spelling. But every normalization can also hide true errors. So the rules must be published together with the result. For Chinese or Japanese, where words are not separated by spaces, one counts characters, the **character error rate**. The [Open ASR Leaderboard](https://arxiv.org/abs/2510.06961) compares many recognizers with one common normalization and also reports their speed.

### Do not add up percentiles

Each team reports that its station needs at most 200 ms in 95 percent of the cases. There are five stations. Is the response then below one second in 95 percent of the cases? Usually it is better than that, because the stations are rarely slow at the same time. If they were always slow together, the sum would be exact. The program at the end of the chapter measures both for one assistant: the 95 percent values of the stations add up to 2.59 seconds, while the 95 percent value of the sum is 2.22. So percentiles must be measured for the whole path. Means, by contrast, may be added.

### Practice reading a streaming latency trace

A **trace** is a protocol of a single request with the start and end of each step. Let us read one. All times are in milliseconds from the start of the stream. The recognizer reads chunks of 40 ms and needs 20 ms of future sound.

The first chunk is complete at 40, and its look-ahead at 60. It waits in a queue for 12 and is calculated for 18. So the first partial text is ready at 90, without the time on the network. The speaker stops at 900. The endpointer waits for 250 ms of silence, so it can decide at 1,150 at the earliest. The final text takes 30, the answer of the language model 120, and the first packet of speech 60. So the packet is ready at $1{,}150+30+120+60=1{,}360$. The user waited $1{,}360-900=460$ ms. More than half of it was the silence.

Here all steps came one after the other. If steps overlap, you must not add their durations. Look at a system that starts a search in its documents already when the user stops speaking. The search takes 180 ms, but the endpoint needs 250 anyway. Only the **critical path** counts: the chain of steps in which each one waited for the one before. The program finds it by going backwards. Which step finished last? Which one did it wait for? And so on to the beginning. Then it makes each step twice as fast, one after the other.

```python
# A trace with stages that overlap. Which stages decide the answer time?
# Each stage: duration in ms, and the stages that must be finished before it starts.
TRACE = {
    "endpoint": (250, []),
    "final text": (30, ["endpoint"]),
    "early search": (180, []),
    "first phrase": (120, ["final text", "early search"]),
    "first sound": (60, ["first phrase"]),
}

def trace_times(stages):
    """Start and end of every stage; time 0 is the end of the user's speech."""
    times = {}
    for name, (length, needs) in stages.items():
        start = max([times[n][1] for n in needs], default=0)
        times[name] = (start, start + length)
    return times

def critical_path(stages):
    times = trace_times(stages)
    path = [max(times, key=lambda n: times[n][1])]
    while stages[path[-1]][1]:
        path.append(max(stages[path[-1]][1], key=lambda n: times[n][1]))
    return path[::-1], times[path[0]][1]

path, total = critical_path(TRACE)
print(f"{total} ms:", " -> ".join(path))
for name in TRACE:
    faster = dict(TRACE)
    faster[name] = (TRACE[name][0] // 2, TRACE[name][1])
    print(f"{name:13s} twice as fast: {critical_path(faster)[1]} ms")
```

| Step made twice as fast | Response time |
|---|---|
| none | 460 ms |
| Endpoint | 360 ms |
| Final text | 445 ms |
| Search | 460 ms |
| First phrase | 400 ms |
| First sound | 430 ms |

The search is the second longest step, and still it is not worth any work, because nobody waits for it. If the endpoint becomes much faster, this changes: then the search lies on the critical path.

In real operation, test the unpleasant cases as well. Delay the last chunk. Lose packets. Then check separately whether the partial texts came in time and whether words are missing. If the user cancels, everything that belongs to this stream must stop, and its memory must become free, but only after the running calculation has let go of it. And compare the times per language and per type of network. A good mean can hide that all calls over a certain mobile network are slow.

### How certain is a WER, and is a difference real?

We tested 1,000 sentences and found a WER of 8.1 percent. How sure is this number? A tempting answer treats each word as an independent trial. With $N$ words, the standard error of a share $w$ is $\sqrt{w(1-w)/N}$. For 16,000 words this is $\sqrt{0.08\cdot0.92/16{,}000}=0.0021$, so the uncertainty would be twice this, 0.4 percentage points.

This is wrong, because errors come in groups. If a recording is noisy or the speaker has a strong accent, five words are wrong at once. If a name is misheard, the next word is often wrong too. So 1,000 sentences are closer to 1,000 independent pieces of information than to 16,000.

The honest way is the **bootstrap** ([Bisani and Ney](https://doi.org/10.1109/ICASSP.2004.1326009), 2004). Draw 1,000 sentences at random from the 1,000, with repetition, so that some appear twice and others not at all. Calculate the WER as the sum of all errors divided by the sum of all words. Repeat this 1,000 times. The middle 95 percent of the results form the interval. What is drawn is the whole sentence with all its errors, so the groups stay together. If the test has several sentences per speaker, draw speakers instead.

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

| Method | Interval for one test set | Contains the true value |
|---|---|---|
| Words as independent trials | ± 0.42 points | in 66.2 % of 500 tests |
| Bootstrap over sentences | 7.25 % to 8.95 % | in 94 % of 100 tests |

The naive interval promises 95 percent and keeps only 66. The right one is twice as wide. So an improvement of 0.3 points on such a test set disappears in the uncertainty, if one looks at each system alone.

But one can do better. Test both systems on the *same* sentences. A noisy sentence is difficult for both, and in the difference this common part cancels. So draw the sentences once, and calculate the difference of the two error rates on this draw. This is the **paired bootstrap**. An older alternative is the matched-pairs test on the errors per segment ([Gillick and Cox](https://doi.org/10.1109/ICASSP.1989.266481), 1989).

The program creates two recognizers whose errors have mostly the same causes, and B is better by 0.3 points. At the end it shows a second danger: a total can improve although an important group gets worse.

```python
import numpy as np
# Two recognizers, one test set: is the difference real? And is the total honest?
pt_rng = np.random.default_rng(8624)

def pt_sets(n=1000, better=0.003):
    """Errors of A and B on the same sentences. Both find the same sentences hard."""
    words = pt_rng.integers(3, 31, n)
    rate = pt_rng.beta(0.4, 4.6, n)
    # 85% of the errors have a common cause; the rest is independent.
    common = pt_rng.binomial(words, 0.85 * rate)
    a = common + pt_rng.binomial(words, 0.15 * rate)
    b = common + pt_rng.binomial(words, 0.15 * rate)
    b -= pt_rng.binomial(b, better / 0.08)
    return words, a, b

def pt_interval(words, a, b, paired, draws=1000):
    n = len(words)
    i = pt_rng.integers(0, n, (draws, n))
    j = i if paired else pt_rng.integers(0, n, (draws, n))
    diff = b[j].sum(1) / words[j].sum(1) - a[i].sum(1) / words[i].sum(1)
    return np.quantile(diff, [0.025, 0.975])

words, a, b = pt_sets()
print(f"WER A {a.sum() / words.sum():.4f}, B {b.sum() / words.sum():.4f}")
for paired in [False, True]:
    low, high = pt_interval(words, a, b, paired)
    print(f"{'same' if paired else 'separate'} sentences drawn: "
          f"difference between {low:+.4f} and {high:+.4f}")
for n in [1000, 3000, 10_000]:
    found = [pt_interval(*pt_sets(n), True, 300)[1] < 0 for _ in range(60)]
    print(f"{n:6d} sentences: improvement of 0.3 points proved in {np.mean(found):.0%}")
# The mixture can hide a loss: errors and words for quiet and noisy recordings.
old = {"quiet": (400, 8000), "noisy": (600, 2000)}
new = {"quiet": (720, 18_000), "noisy": (640, 2000)}
for name, table in [("old", old), ("new", new)]:
    e, w = np.sum(list(table.values()), 0)
    parts = {k: round(x / y, 3) for k, (x, y) in table.items()}
    print(name, parts, f"total {e / w:.3f}")
```

| Comparison on 1,000 sentences | Interval for B minus A |
|---|---|
| Sentences drawn separately | −1.50 to +0.92 points |
| Same sentences for both | −0.57 to −0.11 points |

With the same data, the first analysis sees nothing, and the second one shows an improvement. In repeated experiments, 1,000 paired sentences were enough in 70 percent of the cases, and 3,000 in 98 percent. This depends on the common part of the errors, which we assumed to be 85 percent.

Now the last two lines of the output. For quiet recordings, the error rate falls from 5 to 4 percent. For noisy ones, it rises from 30 to 32. The total falls from 10.0 to 6.8 percent and looks like a triumph. The main reason is that the new test contains many more quiet recordings. So compare the groups one by one, on the same recordings, and decide beforehand which groups must not become worse.

### Testing a conversation

A recording cannot test a conversation, because the user reacts to what the assistant says. If the new version asks a question that the old one did not ask, the recording has no answer to it. So three kinds of test are used together. First, fixed recordings for each station, repeated in real time and with the disturbances of the network. Secondly, a **simulated user**: a language model with a goal and a voice, which interrupts, hesitates and speaks with noise and different accents. Thirdly, real users, first a few, then more, with an experiment as in Chapter 96.

How far is the way from text to voice? The test [tau-voice](https://arxiv.org/abs/2603.13686) (Ray and others, 2026) lets agents solve 278 tasks in customer service, with a simulated user. A strong model that worked with text solved 85 percent. Voice agents solved 31 to 51 percent with clean sound, and 26 to 38 percent with noise and accents. The authors attribute most of the failures to the behaviour of the agents. So a good recognizer alone does not make a good voice agent.

### Practice

**Question.** A test has 200 sentences from 10 speakers. Which unit do you draw in the bootstrap, and what is the problem?

*Answer.* The speakers, because the sentences of one person resemble each other in accent, microphone and room. But ten speakers are few, so the interval will be wide and itself unreliable. For a statement about an accent I need more people, not more sentences per person.

**Question (calculation).** Two sentences: 10 words with 5 errors and 100 words with 10 errors. What is the WER?

*Answer.* $15/110=13.6$ percent. The mean of the two rates, $(50+10)/2=30$ percent, gives the short sentence the same weight as the long one. For the usual WER, errors and words are added first.

## Privacy and safety

### A microphone in the kitchen

A voice is personal data twice over. It says what a person wants, and it shows who she is, perhaps also her age, her mood or an illness. And the microphone hears people who never agreed: guests, children, the neighbour on the phone.

The best protection is not to collect. As long as no wake word was heard, the sound stays in a small ring memory on the device and is overwritten after some seconds. Afterwards only the request is sent, encrypted, and deleted when the answer is given. If the company wants to improve its models with recordings, it asks beforehand, and “no” is the default. People who listen to recordings see no names, and only recordings with consent. The user can see and delete what was stored. A light shows when the microphone is transmitting, and a real switch cuts it off. Chapter 97 treats these duties in general.

A false wake-up is a small breach of privacy, not only an annoyance. So the false-accept rate belongs in the privacy report as well. A second, larger check on the device, or on the server before anything is stored, throws away the sound if the word was not really there.

Do not forget the derived data. The text of a conversation is as sensitive as the sound. A speaker embedding identifies a person like a fingerprint. And logs for debugging often contain both. Store times, lengths and error codes by default, and contents only for a short time and with a reason.

### Is this voice real, and is it allowed to do this?

Some banks accepted the voice as a password. Since voices can be imitated, this is no longer enough. **Anti-spoofing** models try to distinguish living speech from generated or replayed speech. They work best on the generators that they know from their training. And if fake speech is played through a loudspeaker into the telephone, [their performance often falls](https://arxiv.org/abs/2611.02628) (He and others, 2026). So the voice can be one hint among several, never the only key. For a payment, the confirmation goes through a second way, for example the app.

Let us calculate why a detector alone is not enough. Suppose that one of 1,000 calls is fake. The detector finds 95 percent of them and raises a false alarm for 2 percent of the real ones. Of 100,000 calls, 100 are fake and 95 are found. Of the 99,900 real ones, 1,998 raise an alarm. So only $95/2{,}093=4.5$ percent of the alarms are right. An alarm may trigger an additional question. It must not lock an account.

There is also a new entrance for attacks. A voice in a video says “Nora, open the front door.” For the microphone this is as good as Marta. So sound is not a proof of permission. Dangerous actions need a confirmation, and the loudspeaker's own sound must be removed before the wake word is searched. And callers can try to talk an agent into breaking its rules. [CK-Red](https://arxiv.org/abs/2612.36128) (Raaj and others, December 2026) attacked twelve voice agents in spoken conversations. Every agent failed at between 7 and 16 of 32 goals, most often by giving away data that it should have kept. The kind of architecture made no clear difference. The remedy is the same as for text. The language model never decides about permissions. The tools check who is calling, and what they return contains only what this caller may know.

### Accessible to everybody

For a person who cannot see or cannot use her hands, a voice assistant is not a comfort but an access to the world. The same system often fails for people whose speech is different: after a stroke, with a stutter, with a hearing impairment, as a child, or in old age. An endpointer that was tuned on fluent speakers cuts off everybody who stutters. So include these users in the tests, offer a longer waiting time as a setting, allow correction by hand, and always offer a second way besides the voice.

### Practice

**Question.** The product team wants to store all requests for a year “to improve the quality”. What do you propose?

*Answer.* I ask which decision needs which data. For error rates, a small sample from consenting users is enough, deleted after a few weeks. For the response time, one needs only times. For training, separate consent and a separate store, from which a person can be removed. Everything else is deleted after the answer.

**Question.** A detector finds 90 percent of the fake voices, with 1 percent false alarms. One call in 500 is fake. Which part of the alarms is right?

*Answer.* Of 50,000 calls, 100 are fake and 90 are found. Of the 49,900 real ones, 499 raise an alarm. So $90/589=15$ percent.

### Research state, 2024–2026

What follows was compared with the abstracts of the papers, not with the full texts.

**Full-duplex models.** Moshi (2024) showed that one model can listen and speak at the same time, as described above. How good are such systems at interruptions? [FD-Bench](https://arxiv.org/abs/2507.19040) (Peng and others, 2025) tested three open ones, Moshi, Freeze-Omni and VITA-1.5, on 293 simulated conversations with 1,200 interruptions. All of them still had difficulties, for example by not reacting to interruptions, when disturbances were frequent and the surroundings noisy. [Full-Duplex-Bench](https://arxiv.org/abs/2503.04721) (Lin and others, 2025) scores pauses, backchannels, turn changes and interruptions separately. A newer approach, [D2](https://arxiv.org/abs/2610.17124) (Chang and others, October 2026), converts finished half-duplex models into full-duplex ones, and reports for one of them successful turn changes in 99.2 percent of the test cases with 521 ms of latency.

**Knowing the end of a turn.** Several works of 2026 move the endpoint into the recognizer or try to foresee it. The study already mentioned ([Li and Shi](https://arxiv.org/abs/2609.04225)) adds a small adapter to an open recognizer, and finds 97 percent of the turn ends with a median delay of 0.39 seconds. [Endpoint Anticipation](https://arxiv.org/abs/2606.13450) (Udupa and others) predicts the end up to 2.56 seconds ahead. Used in a complete system, this saved 505 ms on average, for 28.4 percent more speculative calculation. This is exactly the trade that we calculated at the beginning of the chapter. Earlier, **voice activity projection** ([Ekstedt and Skantze](https://arxiv.org/abs/2205.09812), 2022) had shown that such foresight can be learned without labels, by predicting the future voice activity of both speakers.

**Streaming recognition as good as offline.** [Voxtral Realtime](https://arxiv.org/abs/2602.11298) (2026) was trained for streaming from the beginning. Its authors report that it is on a par with Whisper at a delay of 480 ms. [SPARC](https://arxiv.org/abs/2612.38703) (Jain and others, December 2026) writes down words and speakers at the same time, in chunks, without a separate diarization.

**Fairness and language models.** Do large language models in the recognizer make the treatment of different groups worse? [A comparison of nine models](https://arxiv.org/abs/2604.21276) (Ginjala and others, 2026) found that they do not increase the differences between ethnic groups on clean sound. It also found that inserted silence made Whisper's disadvantage for some accents much larger, because it triggered invented words.

**Thinking while speaking.** Voice agents have little time to think. [Pine Voice](https://arxiv.org/abs/2612.28768) (December 2026) alternates short pieces of reasoning, speech and tool calls, and reports a median of 0.75 seconds to the first sound. GPT-Live, mentioned above, leaves the hard thinking to a second model.

What does this mean for a design? The questions of this chapter do not disappear in the new models. They change their place. The end of a turn is no longer a parameter but a behaviour, and one can influence it only through training data. So the evaluation must become better. It must contain pauses, backchannels, interruptions and overlapping speech, because neither the word error rate nor the mean response time sees them.

## Worked design: a voice assistant

*“Design a voice assistant for a smart speaker and for phones. It sets timers, plays music, sends messages, answers questions and controls the lamps.”*

**The task and its limits.** I begin with questions. Which languages? How many users? Which actions can do harm? Is there a display? Then I state goals. I assume 20 million devices, 10 requests per day each, and requests of 5 seconds. The median response time should be below one second, measured from the end of the speech to the first sound of the answer, and the 95 percent value below two. The false accepts should be below one in ten hours of background sound. Word errors are reported per accent and noise level, and no group may be left far behind. Messages and door locks need a confirmation.

**How much load is this?** There are 200 million requests per day, on average 2,315 per second. I assume a peak of four times the mean, so 9,300 per second. A stream lasts for 5 seconds of speech and about 1 second of silence. By Little's law, $9{,}300\cdot6\approx56{,}000$ streams run at the same time. With 150 streams per accelerator, this makes 373, and with a reserve for the failure of one of three data centres 560. If the device answers half of the requests itself, 280 are enough. This one decision saves more than any optimization on the server.

**On the device.** The microphones deliver sound to echo cancellation and to the first wake-word stage on a small processor. After a hit, the second stage checks on the main processor. Then the voice activity detection, a small streaming recognizer with a contact list, and the endpointer start. Frequent commands, such as timers, lamps and volume, are done locally.

**On the server.** Everything else is streamed, beginning with the 300 ms before the speech was noticed. A transducer with a cached state writes stable partial results. The language model starts on a guess after 200 ms of silence, without any right to act. The tools check the permissions themselves. The synthesizer speaks the first phrase while the rest is still being written. Each answer has its epoch, so interruptions are clean.

**The time.** The budget is written for a typical and a slow case. All numbers are assumptions.

| Step | Typical | Slow |
|---|---|---|
| Endpoint, with evidence | 500 ms | 1,300 ms |
| First phrase, after a start on a guess at 200 ms | +0 ms | +100 ms |
| First sound | 100 ms | 200 ms |
| Network and buffer | 120 ms | 250 ms |
| Sum | 720 ms | 1,850 ms |

In the typical case the language model needs 250 ms and begins at 200, so it is ready at 450, before the endpoint. In the slow case, the endpoint dominates. If the goal is missed, I work there first.

**Evaluation.** Before the release: false accepts on thousands of hours of television and conversation, the word error rate and name errors per accent, the cut-off rate per speaker group, complete conversations with a simulated user. After the release: the response time at the device, the share of requests that are repeated within ten seconds, cancelled actions, and false wake-ups from voluntary samples. A repeated request is the best cheap sign that something went wrong.

**What can fail.** No internet: local commands continue, and Nora says honestly what is not possible now. Overload: new requests go to the smaller model on the device. A wrong action: undo for a few seconds. A new song with the word “Nora” in the text: the second stage gets it as a negative example, and until then a fingerprint of the song blocks the wake-up.

## Worked design: live captioning for video calls

*“Show captions during a video call, with the name of the speaker, in 20 languages.”*

**The task.** Captions are read by people who cannot hear well, or who do not know the language perfectly. So there is no answer and no endpoint in the sense of a conversation. The important goals are different: words within about a second, few changes in the text, the right names, readable punctuation. For people who depend on captions, a missing sentence is worse than a late one.

**The structure.** In a call, each participant has a separate microphone, and the server gets the streams separately. So I recognize each stream alone. This makes diarization unnecessary, except for a meeting room in which five people share one microphone. A voice activity detector on each stream saves most of the work: of eight participants usually one is speaking.

Each active stream has a recognizer with chunks of 320 ms and 160 ms of look-ahead. The mean delay is about 400 ms if the hesitation has been trained away. The newest words are grey and may change. After a pause, or at the latest after a few seconds, a second pass writes the final text with punctuation and numbers, and this text no longer changes. The language is set per participant, with a suggestion from the first seconds. The names of the participants and the title of the meeting are given to the recognizer as a context list.

**The size.** I assume 200,000 calls at the peak with 5 participants. That would be one million streams. On average, 1.2 people per call speak at a time, counting overlaps, so 240,000 streams are active. With 150 per accelerator, this gives 1,600, and with 30 percent reserve 2,080. Without the voice activity detection it would be more than four times as many.

**Overload and privacy.** If there is too little capacity, calls switch to a smaller model, and somebody who needs captions keeps the good one. The delay may not grow. The sound is only processed in memory. The text is stored only if the meeting is recorded and everybody knows it.

**Evaluation.** Word error rate per language and accent, errors in names, words that were changed after they were shown, delay until shown and until final, right speaker names, and reports from people who use captions every day.

## Worked design: a voice agent on the telephone

*“A restaurant chain wants an agent that answers calls and takes bookings.”*

**What is different from the kitchen.** There is no wake word, because a call is already a clear wish. The sound comes from a telephone line with 8 kHz. The caller cannot see anything. And the agent acts: it writes a booking into a system.

**The conversation.** At the beginning, the agent says that it is an automatic assistant, and how to reach a person. It needs four details: date, time, number of people, name. A structured state keeps them and their certainty. The language model leads the conversation, but the state and not the model decides whether something is missing. At the end the agent repeats everything in one sentence: “Friday the eighth at half past seven, four people, under the name Rossi. Is that right?” Only after a “yes” does it book.

**The booking.** The tool offers only free tables. It receives a unique key for this call. If the network breaks during the booking and the request is sent again, the same key prevents a second booking. If the caller interrupts while the booking is running, the booking is not simply lost. The agent asks the system what happened and tells the caller.

**Special cases of the telephone.** The recognizer was trained with telephone sound. Digits are spelled in groups, so the endpointer waits longer after “my number is”. A caller can press keys, which is safer than speech for numbers. The answering machine of another company does not need a conversation. A caller who says nothing gets one question and then a goodbye. Anger, a third misunderstanding, an allergy or a large group lead to a person, together with a summary, so that the caller need not repeat everything.

**The numbers.** I assume 500 restaurants with 40 calls per day, 2.5 minutes each. That is 20,000 calls. If 20 percent fall into the busiest hour, there are 4,000 per hour, or 1.11 per second, and with 150 seconds each about 167 calls at the same time. With three standard deviations, $167+3\sqrt{167}\approx206$. Two accelerators would do for the recognition, and I take three for the case of a failure.

**How do we know that it works?** The main number is the share of calls that end with a correct booking, without a person. It is checked against the real arrivals in the restaurant and not against what the agent believes. Next to it stand wrong bookings, calls that were broken off, and passes to a person. A cascade fits here: we need the text for the check, the voice need not laugh, and each part can be exchanged. I start with the calls outside opening hours, where the alternative is that nobody answers at all.

## Running the system

What do people see who operate such a system? The following table collects typical complaints with their usual causes. In an interview, it is good to know the first question for each.

| Complaint | Frequent causes | First look |
|---|---|---|
| “It interrupts me” | waiting time too short; new user group; echo starts an interruption | cut-off rate by group; echo level by device |
| “It is slow” since Monday | endpoint falls back to the long timeout; more load; new language model | critical path of slow requests |
| Late words during the evening peak | load above the capacity, queue in the batch | delay of the pieces by number of streams |
| It answers a question that nobody asked | false wake-up; invented words in silence | sound before the request; level of the speech |
| First words are missing | voice activity detected too late; no memory before the start | the first 300 ms of the recording |
| Worse on one new device | other delay of the loudspeaker; other microphone; automatic volume | shift between reference and echo |
| It mentions things the user did not hear | history contains the planned and not the played text | history against playback |
| Error rate better, users unhappier | more easy recordings; names wrong; slower | the groups one by one |

**Releases.** A new recognizer changes the texts, and everything behind it was tuned to the old ones. So test the chain and not only the part. First let it run in the shadow: it receives the same sound, and its text is compared but not used. Then give it to a few users. Conversations that are already running keep the old version, because the state of one model does not fit another.

**Drift.** Words change: new songs, new products, a new name in the news. A recognizer without these words gets worse although nothing broke. So collect the words that users correct or repeat, and renew the context lists daily and the model from time to time.

**Cost.** Count per minute of conversation, not per request. A cascade costs mostly while somebody speaks. A full-duplex model costs in every second of the connection. If a user leaves the session open and walks away, one pays for silence. So close or pause sessions after some time without speech, after a short question.

## Implementation laboratory

The programs of this chapter have looked at single stations. This last one puts the stations together and asks the question of the beginning: how soon can Nora answer without interrupting?

There are 20,000 requests with three pauses each. The endpointer is either a fixed waiting time or the one with evidence. The final text needs 0.1 seconds. The language model needs for its first phrase a time with a median of 0.25 seconds that sometimes becomes much longer. The synthesizer needs about 0.1 seconds, and the network with the buffer about the same. With an *early start*, the language model begins after 0.2 seconds of silence on a guess. If the user goes on speaking, this work is thrown away. The response time is calculated for the requests that were not cut off.

```python
import numpy as np
from scipy.stats import lognorm
# The complete assistant: 20,000 turns, five ways to decide when to answer.
as_rng = np.random.default_rng(8625)
AS_N = 20_000
as_pause = lognorm(s=0.6, scale=0.35).rvs((AS_N, 3), random_state=as_rng)
as_in = as_rng.normal(-EN_MEAN, 1, (AS_N, 3))
as_end = as_rng.normal(EN_MEAN, 1, AS_N)
# Times in seconds: final text, first phrase, first sound, network and playback.
as_text = np.full(AS_N, 0.10)
as_phrase = lognorm(s=0.5, scale=0.25).rvs(AS_N, random_state=as_rng)
as_sound = lognorm(s=0.3, scale=0.10).rvs(AS_N, random_state=as_rng)
as_net = 0.06 + as_rng.gamma(2, 0.02, AS_N)

def as_run(rule, early=None):
    """`early`: start the language model after this much silence, on a guess."""
    cut = np.any(as_pause > rule(as_in), axis=1)
    decide = np.maximum(rule(as_end), as_text)
    if early is None:
        phrase_ready = decide + as_phrase
        thrown_away = 0.0
    else:
        phrase_ready = np.maximum(decide, np.maximum(early, as_text) + as_phrase)
        # The language model started in a pause, but the user went on speaking.
        thrown_away = np.mean(np.sum(as_pause > early, axis=1))
    answer = phrase_ready + as_sound + as_net
    good = answer[~cut]
    return cut.mean(), np.median(good), np.quantile(good, 0.95), thrown_away

fixed = lambda h: (lambda e: np.full(np.shape(e), h))
print("rule                          cut off  median   95%   discarded starts per turn")
for name, rule, early in [("fixed 0.5 s", fixed(0.5), None),
                          ("fixed 1.4 s", fixed(1.4), None),
                          ("fixed 1.4 s, early start", fixed(1.4), 0.2),
                          ("evidence", en_learned, None),
                          ("evidence, early start", en_learned, 0.2)]:
    cut, median, high, waste = as_run(rule, early)
    print(f"{name:28s} {cut:7.1%} {median:6.2f} s {high:6.2f} s {waste:8.2f}")
# Percentiles do not add up.
stages = [en_learned(as_end), as_phrase, as_sound, as_net]
print(f"sum of the 95% values of the stages: "
      f"{sum(np.quantile(s, 0.95) for s in stages):.2f} s; "
      f"95% of the sum: {np.quantile(sum(stages), 0.95):.2f} s")
```

| Rule | Cut off | Response, median | Response, 95 % | Useless starts per request |
|---|---|---|---|---|
| Fixed 0.5 s | 62.3 % | 0.96 s | 1.29 s | 0 |
| Fixed 1.4 s | 3.2 % | 1.86 s | 2.18 s | 0 |
| Fixed 1.4 s, early start | 3.2 % | 1.60 s | 1.68 s | 2.47 |
| Evidence | 2.5 % | 1.07 s | 2.22 s | 0 |
| Evidence, early start | 2.5 % | 0.88 s | 1.92 s | 2.47 |

Four lessons are in this table. The fixed half second looks best if one reports only the time, and it is unusable, because it interrupts almost two of three requests. So never show one of the two numbers without the other. The endpointer with evidence lowers the median from 1.86 to 1.07 seconds, with even fewer cut-offs. But its slow cases are as slow as those of the long timeout. If the product promises a time for 95 percent of the requests, the evidence alone does not help, and one needs a limit for the waiting time or better evidence. And the early start saves 0.2 to 0.5 seconds, for about two and a half useless starts per request. Whether this is worth it depends on the price of a start. One could begin only if the evidence for an end is at least moderate.

What does this simulation not show? The users always pause in the same way, whether Nora is fast or slow. The quality of the answer does not depend on the time. And the evidence is a bell curve that we have invented. With real recordings, one would take the scores of the real endpointer and repeat the same calculation.

## Interview questions with model answers

The questions marked as reported were found on a page that collects them from candidates. We give them in our own words. The answers are ours.

**“Where does the latency of a voice assistant come from?”** From five places: waiting until I know that the user has finished, the final text, the first phrase of the answer, the first piece of speech, and the network with its buffers. The first is often the largest, and it is waiting and not calculation. So I work on the endpoint first, with a model that uses the words and the melody of the sentence. I let all stations stream, so that only their first pieces count, and I start the language model on a guess during the silence. I measure at the user's ear, as median and 95 percent value.

**“How do you serve streaming ASR for millions of concurrent users?”** Each stream has a state in the memory of one machine, so I route all its packets there. The machine collects pieces of many streams into batches. I measure how many streams it can serve while 99 percent of the pieces stay within their time, and this number is my unit of capacity. The number of simultaneous streams follows from Little's law, arrivals times duration, plus a reserve for the peak and the failure of a data centre. When a machine is full, it accepts no new stream. If one fails, the client sends the last seconds of sound again to another one.

**“How do you improve recognition of contact names?”** I give the recognizer the contact list. In the beam search, candidates that spell a name from the list get a bonus, and they lose it if they leave the name. The list must be short and plausible, because a strong bonus with thousands of names turns ordinary words into names. I measure both, the names that were recognized and the names that nobody said. Ideally this happens on the device, so the contacts need not leave it.

**“How do you evaluate an ASR system fairly?”** I calculate the word error rate and the errors in names and numbers separately for accents, dialects, age groups, noise and devices, with enough *speakers* in each group and with intervals that draw speakers or sentences and not words. A single average hides large differences. In a study of 2020, five commercial systems made almost twice as many errors for black as for white speakers in the United States. If a group is worse, I collect data there and set a limit that every new version must respect.

**“How does music recognition work at scale?”** I take the strongest local peaks of the spectrogram, form pairs, and use the two frequencies and the time difference as a key. A table leads from the key to songs and times. In the right song, all hits have the same shift between the time in the song and the time in the recording. So I count votes for each song and shift. Noise destroys many pairs, but a few dozen equal shifts are enough.

**“CTC, transducer or attention: which one for live captions?”** For live sound I take a transducer or CTC, because both can decide from the past and a small look-ahead. The transducer also knows the text that it has written, so it makes fewer errors in language. CTC is simpler and faster and gives good times. An attention decoder is accurate, but it wants the whole recording, and it can invent words in silence. I would use it as a second pass for the final text.

**“Design a real-time AI voice system.”** *(Reported: Decagon, PracHub, 2026, in our wording.)* I begin with the questions: telephone or browser, which actions, which languages, how many calls at the same time? Then I draw the chain from echo cancellation to synthesis, with a time for each part and a total below one second. A controller holds the state of the conversation, and each answer has a number, so that nothing old is played after an interruption. The tools check permissions themselves and confirm what cannot be undone. I follow each request with a trace, and I report response time and cut-offs always together. For overload I refuse new calls or send them to a person, and I do not let the running ones stutter.

**“An assistant talks to shoppers on the website of a shoe shop. The shopper interrupts in the middle of a sentence and changes the size. What happens in each component, and what enters the history?”** *(Reported: ElevenLabs, PracHub, 2026, in our wording.)* The browser removes the echo and reports speech. After about 200 ms the voice becomes quieter, and with the first words the system decides that this is an interruption. The number of the answer goes up, the memory of the loudspeaker is emptied, and language model and synthesizer stop. The history receives only the part that was really played, with a remark that it was interrupted. Then the new size arrives. The search for stock is a tool call that only reads, so an old one may simply be forgotten. If something had already been put into the basket, it stays there, and the assistant says so and corrects it.

**“A transcription service works on complete files. Make it live, for several speakers. How do you handle late, repeated or missing pieces and texts that change?”** *(Reported: Distyl, PracHub, 2026, in our wording.)* Each piece of sound has the number of the conversation, a running number and its time. The server sorts by number, drops repeated ones, waits for missing ones for a short fixed time, and then continues with a marked gap. The text comes in segments. A segment has a number, a version, a state (changing or final) and a speaker, and the client replaces a segment by its newest version. Final ones never change. Separate channels per speaker make the assignment trivial. Otherwise I use live diarization with labels that may be corrected in the final version. If the client delivers faster than we calculate, the server tells it to slow down, and it must not collect without limit. If a worker dies, the next one starts at the last confirmed number.

**“Your first sentences, please: a voice agent for bookings by telephone.”** “A call is already a wish, so I need no wake word. I need a recognizer for telephone sound, an endpointer that is patient with numbers, a dialogue that collects date, time, people and name, and a tool that books with a unique key. I promise an answer within about a second. Before booking, the agent repeats everything and waits for a yes. It says at the beginning that it is a machine, and it passes difficult calls to a person. I judge it by correct bookings, not by the word error rate.” This names the difference to other voice products, the structure, the main risk and the measure.

## Hard interview questions with worked answers

**Q1 (endpointing). “Users complain the assistant cuts them off, and the team proposes increasing the silence threshold from 500 to 900 ms. What is the cost, and what do you propose instead?”** Every answer becomes 400 ms slower, also for the users who never had a problem. With a budget of 800 ms this is half of it. And the gain is limited. With the pauses of this chapter (three per request, median 0.35 s) the cut-off rate falls from 62 to 16 percent, which is still far too high. I would first look at who is cut off: all users or a group, such as people who read numbers or speak a second language? Then I propose an endpointer that estimates from the words and the melody how probable the end is, and chooses the waiting time from it. In the simulation it had 2.4 percent cut-offs with 0.64 seconds of waiting on average. As a quick repair, I would let the assistant notice a cut-off: if the user goes on speaking within a second, it stops, joins both parts and answers again. In the test I report cut-offs, median and 95 percent value of the waiting time together.

**Q2 (capacity). “A captioning service expects 2 million concurrent streams at peak. One accelerator handles 400 streams at the latency target. Plan capacity and failure handling.”** $2{,}000{,}000/400=5{,}000$ accelerators are needed for the peak itself. If one of three zones fails, the other two must carry everything, so each zone gets half: factor 1.5, or 7,500. In addition I keep 30 percent for irregular load and for updates: $7{,}500\cdot1.3=9{,}750$. Before I buy them, I ask two questions. Are all streams active? In calls, usually one person speaks, and a voice activity detector may reduce the work by more than half. And was 400 measured with the 99 percent value of the delay at full load? For failures: a machine loses 400 streams. The clients keep the last seconds of sound, connect to other machines and send them again. With 5 seconds and a real-time factor of 0.2, a stream has caught up after 1.25 seconds. The reconnections are spread over a second or two, so that they do not create a new peak. Under overload, new streams get a smaller model or recognition on the device, and none waits in a queue.

**Q3 (cascade versus end-to-end). “Should the assistant move to a single speech-to-speech model?”** Not as a matter of principle. I ask what hurts today. If it is the stiff turn-taking and the loss of the tone, a single model helps, because it hears while it speaks. If it is wrong actions, it does not help and makes the search for errors harder, since there is no text between the stations. It also occupies an accelerator during the whole session. My plan is a mixture. The speech model leads the conversation, a parallel text is written for logs and checks, and tools and difficult thinking run behind it with their own permissions. Timers and similar commands keep their fixed programs. I compare both versions with the same simulated users: tasks solved, response time, missed interruptions, unnecessary stops, broken rules and cost per minute.

**Q4 (wake word). “Product wants the false-reject rate of the wake word halved without more false accepts. The model team says the detector is already at its limit.”** For a single detector, this may be true. The allowed false accepts fix the threshold far out in the tail of the background scores, and the rejected calls follow from it. But the limit holds for one stage. A generous first stage with several false alarms per hour, followed by a larger check, reaches the same final rate with fewer losses. In this chapter's program, 16.9 percent of the calls were missed with one stage and 5.6 percent with two. This assumes that the second stage makes other mistakes than the first. So I train it with the false alarms of the first one, and test it with them. The costs are small: the large model runs only a few times per hour, plus perhaps 100 ms at each wake-up. There is also a cheap trick for the user interface. After a score just below the threshold, the device becomes more sensitive for some seconds, because people repeat themselves. I count alarms as events, with a pause of one second after each, and I need at least $3/0.1=30$ hours without an alarm to claim a rate of one in ten hours.

**Q5 (WER claim). “A new recognizer lowers WER from 8.1% to 7.8% on our 1,000-utterance test set. Ship it?”** Not because of this number alone. Errors come in groups within a sentence, so the interval of a single error rate on such a set is about $\pm0.85$ points in the example of this chapter, twice as wide as the simple formula says. But both systems were tested on the same sentences, so I calculate the paired bootstrap of the difference. It is much narrower, and in our simulation it recognized a real improvement of 0.3 points in 70 percent of the cases with 1,000 sentences. If the interval excludes zero, the improvement is probably real *on this kind of data*. Then I look at the groups: accents, noise, telephone. I look at names and numbers, at invented words in silence, and at the delay, because a larger look-ahead can buy a better error rate. Only then comes a test with some users.

**Q6 (overload). “At 200 streams per accelerator the mean delay of a piece is fine, but some customers report growing delays. The batch needs $8+0.35b$ ms, and pieces come every 80 ms.”** The theoretical limit is $(80-8)/0.35\approx205$ streams. At 200, the load is $(8+70)/80=97.5$ percent. The smallest disturbance, for example a slow batch of 200 ms, produces a queue that hardly shrinks: per 80 ms only 2 ms of reserve are gained, so removing 120 ms of delay takes 60 rounds, almost five seconds. In the simulation, the 99 percent value was already 129 ms. The mean hides this. I would limit a machine to about 150 streams, where the 99 percent value is 47 ms, distribute the start times of the streams, and define the scaling signal by the delay of the pieces and not by the use of the processor. I also check whether some streams drop out and connect again at the same time, which makes the load worse.

**Q7 (barge-in). “On our loudspeaker the assistant stops in the middle of its own sentences. On the phone it never does.”** Probably it hears itself. On the phone the loudspeaker is quiet and close to the ear. I record the played and the received signal on the affected device and ask three questions. What is the shift between them, and is it inside the window of the canceller? Is it constant, or do the clocks drift apart? How much echo is left after cancellation, and does it grow with the volume, which would mean distortion? In the simulation of this chapter, a reference that was 25 ms late made the canceller useless and caused 16 false interruptions in 18 seconds. If the echo is small and it still stops, I look at the decision: a cough or “mm-hm” should lower the volume and not end the answer. As an immediate measure, I raise the threshold for interruptions while the device itself is speaking, but only on this device.

**Q8 (silence). “Our medical transcription has an excellent word error rate, but doctors find sentences in the notes that nobody said.”** This is a decoder that invents fluent text when the sound gives it nothing: in pauses, noise or at the end of a recording. The average hides it, because it concerns perhaps one percent of the segments. First I stop the harm. Segments with much silence are marked and shown for checking, and the sound remains playable next to the text. Then I measure it separately, as words per minute in sound without speech, and as inserted passages of several words. The repairs: only pass on parts in which the voice activity detector hears speech; compare the number of words with the duration; check each passage with a model that is bound to the sound, such as CTC; and detect repetitions. For the choice of the next model, this number counts as much as the error rate. It also needs a check by groups, because patients with long pauses are affected more often.

**Q9 (long tail). “The median response time is 0.9 seconds and everybody is happy. But 5 percent of the answers take more than two seconds. The teams report that each component meets its 95 percent goal.”** The goals of the parts say little about the whole. I take the traces of the slow requests and calculate for each the critical path. Then I count which step was the reason. In this chapter's simulation it was mostly the endpointer, because uncertain sentences get a long waiting time. Other typical reasons are a tool that sometimes takes three seconds, a cold start of the synthesizer, and a network with large jitter. The remedies differ: an upper limit for the waiting time, a short true sentence such as “Let me look” during a tool call, a time limit for the tool, warm machines. For the goals of the teams, I would give the budget of the whole path and measure each contribution to it.

**Q10 (static files). “A platform with millions of uploaded sound clips must find clips that break the rules or are unusable. How do you build it?”** *(Reported: Roblox, PracHub, 2025, in our wording.)* Here nobody waits, so everything is different from a live system. Each upload creates an event. A cheap first stage decodes the file, measures loudness, clipping and silence, and compares a fingerprint with known clips, so that copies need no second analysis. Clips with speech go to a recognizer, in large batches and with the complete context, and the text goes to a text classifier. A second classifier looks directly at the sound, for screams or for music. Rules join the scores into three results: fine, forbidden, unclear. The unclear ones go to people, and a part of the clear ones too, so that errors of the machine become visible. All results carry the versions of model and rules. If a rule changes, I can calculate again from the stored text and scores and need not touch the sound. I plan the size in hours of sound per day times the real-time factor. For 100,000 hours per day and a factor of 0.01, these are 1,000 machine hours, or about 42 accelerators at full load.

**Q11 (dialects). “For one group of speakers the error rate is 18 percent, for the others 7. The team says that there are no more data.”** I first check the measurement: are microphone, noise and topic the same for both groups? If not, I record the same tasks under the same conditions, and compute the interval by drawing speakers. Then I listen to the errors. If they lie in sounds, the acoustic part needs data. If they lie in words and grammar, the list of words and the language model need texts. “No more data” is rarely the last word. One can record with consent and payment, use unlabelled speech of this group with labels from a stronger model that people check in part, and give the existing recordings more weight. With a limited budget, choose the recordings on which the present model is unsure. For the release I set a limit for the difference and not only for the mean. Until then the product must allow easy correction and another way of input.

**Q12 (speculation). “Starting the language model on partial text costs us 40 percent more. Is it worth it?”** I calculate with the numbers of the product. Let one start cost $c$ and save on average $\Delta$ seconds for the user. With $k$ useless starts per answer, the additional price of a second is $kc/\Delta$. For $k=2.5$, $c=0.1$ cents and $\Delta=0.2$ s, that is 1.25 cents per saved second. Then I reduce $k$ before I decide. Start only if the probability of an end is above a limit. Start only the cheap part, for example the processing of the input, and not the writing. Keep the calculated state of the conversation, so that a new start only needs the new words. Whether the time is worth the money is shown by an experiment: do people finish more tasks, and do they come back? A guess must never trigger an action, whatever it costs.

## Exercises

**Exercise 86.1.** A reference has 12 words; the hypothesis has 2 substitutions, 1 deletion and 2 insertions. What is the WER?

*Solution.* $(2+1+2)/12\approx0.42$.

**Exercise 86.2.** Average voice sessions last 40 seconds and 50,000 sessions start per second at peak. How many concurrent streams must be served?

*Solution.* By Little's law, $50{,}000\times40=2{,}000{,}000$.

**Exercise 86.3.** A streaming encoder uses 320 ms chunks and 160 ms of lookahead. What is the minimum algorithmic latency before a word at the start of a chunk can be emitted?

*Solution.* The chunk must be complete, and its look-ahead must have arrived. For sound at the beginning of the chunk this takes $320+160=480$ ms, and the calculation comes on top. A word that ends just before the end of the chunk waits only for the 160 ms.

**Exercise 86.4.** Why does a wake-word system report false accepts per hour rather than a false-positive rate per frame?

*Solution.* Users experience alarms in time. At ten decisions per second there are 36,000 decisions per hour, so a rate per decision that looks tiny can still be unbearable. In addition, neighbouring decisions are not independent, and the number of decisions per second is a technical detail that differs between systems. “One per day” can be compared and understood.

**Exercise 86.5.** A detector makes 20 decisions per second; the target is one false accept per 24 hours. What per-decision false-positive probability is allowed, and what if a verifier passes 2% of first-stage false triggers?

*Solution.* There are $20\times86{,}400=1{,}728{,}000$ decisions per day, so $q\approx5.8\times10^{-7}$. With the verifier, the first stage may produce 50 false alarms per day, because 2 percent of 50 is 1. Then $q\approx2.9\times10^{-5}$, fifty times more.

**Exercise 86.6.** A streaming recognizer uses 480 ms chunks, 240 ms lookahead, 60 ms compute per chunk and has a mean emission delay of 100 ms. Estimate the mean word latency and the effect of halving the chunk.

*Solution.* $480/2+240+60+100=640$ ms. With chunks of 240 ms, the first term is 120 instead of 240, so the mean is 520 ms. This holds as long as the calculation of a chunk needs less time than the chunk lasts, with a margin.

### More practice, from easy to hard

**Exercise 86.7 (easy).** Sound is recorded with 16,000 samples per second and 16 bits per sample. How many megabytes does one hour need? How many with a codec at 24 kbit/s?

*Solution.* $16{,}000\cdot2\cdot3600=115.2$ million bytes, about 115 MB. With the codec, $24{,}000/8\cdot3600=10.8$ MB.

**Exercise 86.8 (easy).** A tone of 7 kHz is sampled at 10 kHz without a filter. Which tone appears?

*Solution.* $10-7=3$ kHz. The samples of the two cosines are equal. The Nyquist frequency is 5 kHz, so 7 kHz cannot be represented.

**Exercise 86.9 (easy).** Speech has a mean square of 0.04 and the noise 0.0004. What is the SNR? What if the noise becomes ten times as strong in power?

*Solution.* $10\log_{10}100=20$ dB. Then $10\log_{10}10=10$ dB.

**Exercise 86.10 (easy).** How many frames of 25 ms with a step of 10 ms does a sound of 3 seconds at 16 kHz have?

*Solution.* $1+\lfloor(48{,}000-400)/160\rfloor=1+297=298$.

**Exercise 86.11 (easy).** Collapse the CTC paths `– a a – b b –`, `a – a b` and `– – –`.

*Solution.* “ab”, “aab”, and the empty text. In the second path, the blank separates the two a's.

**Exercise 86.12 (easy).** The recognizer transcribes 90 minutes of sound in 4.5 minutes. What are RTF and RTFx? Can it be used live?

*Solution.* RTF $=4.5/90=0.05$, and RTFx is 20. This says only that it is fast enough. Whether it can stream depends on how much future it needs.

**Exercise 86.13 (easy).** Name for each case the wrong decision: the assistant answers after “add milk and …”; the lamp goes on during a film; Marta calls three times and nothing happens.

*Solution.* A cut-off by the endpointer; a false accept of the wake word; a false reject. The first two may have further causes, such as a voice from the film after a real wake word.

**Exercise 86.14 (easy).** Fill the edit-distance table for the reference “stop the music” and the hypothesis “stop music now”. What is the WER?

*Solution.* The rows are: nothing (0, 1, 2, 3), stop (1, 0, 1, 2), the (2, 1, 1, 2), music (3, 2, 1, 2). The corner is 2: “the” is deleted and “now” is inserted. The alternative, two substitutions, also costs 2. The WER is $2/3$.

**Exercise 86.15 (medium).** The Wiener gain minimizes $E(g)=(1-g)^2S+g^2N$. Calculate the smallest error. What does it say for $S=N$?

*Solution.* Insert $g=S/(S+N)$ and $1-g=N/(S+N)$: $E=(N^2S+S^2N)/(S+N)^2=SN/(S+N)$. For $S=N$, this is $S/2$. The error without any change ($g=1$) would be $N=S$. So the filter halves the error, but half of the error remains, partly as missing speech.

**Exercise 86.16 (medium).** Continue the NLMS example: $h_0=0.5$, $w=0.375$, $x=2$, $\mu=0.5$, $\delta=0$. Now Marta speaks and adds 3 to the microphone. What is the new weight? What does a guard “do not learn if the microphone is louder than the played signal” do?

*Solution.* The microphone hears $0.5\cdot2+3=4$. The prediction is 0.75 and the error 3.25. The new weight is $0.375+0.5\cdot3.25\cdot2/4=1.1875$, far from the truth. Since $4>2$, the guard would have prevented the step.

**Exercise 86.17 (medium).** Two microphones are 6 cm apart. How large is the delay for sound from 90 degrees (from the side)? How many samples are this at 16 kHz? Above which frequency do directions become ambiguous?

*Solution.* $0.06/343=175$ microseconds, or $0.000175\cdot16{,}000=2.8$ samples. Ambiguity begins when half a wave is shorter than the distance: $343/(2\cdot0.06)=2{,}858$ Hz.

**Exercise 86.18 (medium).** The first wake-word stage has 6 false accepts per hour and misses 1 percent of the calls. The second passes 1 percent of the false alarms and misses 4 percent. What are the final rates? How often does the large model run per day because of false alarms?

*Solution.* $6\cdot0.01=0.06$ per hour, one in about 17 hours. Missed: $1-0.99\cdot0.96=4.96$ percent. The large model runs $6\cdot24=144$ times per day.

**Exercise 86.19 (medium).** In 45 hours of test sound there was no false accept. May you claim fewer than one per day? How many hours do you need?

*Solution.* With 95 percent confidence, one can exclude rates above $3/45=0.067$ per hour, which is 1.6 per day. So no. One per day is $1/24$ per hour, and $3\cdot24=72$ hours without an alarm are needed.

**Exercise 86.20 (medium).** All inner pauses last exactly 0.6 or 1.2 seconds, with probabilities 0.8 and 0.2. A request has two pauses. A cut-off costs 5 seconds. Compare the waiting times just above 0, 0.6 and 1.2 seconds.

*Solution.* Just above 0: every request is cut off, cost 5. Just above 0.6: a cut-off happens if at least one pause is long, $1-0.8^2=0.36$, so the cost is $0.6+1.8=2.4$. Just above 1.2: no cut-off, cost 1.2. The longest time is best here. With a cut-off cost of 1 second, the costs would be 1.0, 0.96 and 1.2, and 0.6 seconds would win.

**Exercise 86.21 (medium).** A silence is a true end with probability 0.3. The hint “the sentence sounds complete” appears at 80 percent of the true ends and at 10 percent of the inner pauses. What is the probability of an end with and without the hint?

*Solution.* With the hint: $0.3\cdot0.8/(0.3\cdot0.8+0.7\cdot0.1)=0.24/0.31=0.77$. Without: $0.3\cdot0.2/(0.3\cdot0.2+0.7\cdot0.9)=0.06/0.69=0.087$.

**Exercise 86.22 (medium).** A biasing bonus is 0.8 per letter. By which factor may the name “ksenia” be less probable by its sound than the word that wins without the bonus? A recognizer gives the name $10^{-3}$ and the word 0.02. Which one wins?

*Solution.* Six letters give $4.8$, and $e^{4.8}=122$. The word is only 20 times more probable, so the name wins.

**Exercise 86.23 (medium).** Calculate the DER for the truth `A A B B – A A` and the output `1 1 1 2 2 1 –`, one letter per second.

*Solution.* Compare 1 = A and 2 = B. Second 3 is confused, second 5 is a false alarm, second 7 is missed. There are six seconds of speech, so the DER is $3/6=50$ percent. The other assignment is worse, because then four seconds are confused.

**Exercise 86.24 (medium).** A wrong timer costs 30 seconds of trouble, a question 3 seconds. Below which certainty should the assistant ask? What if a wrong order costs 600 seconds?

*Solution.* $1-3/30=0.9$, and $1-3/600=0.995$.

**Exercise 86.25 (medium).** Pieces of speech of 0.25 seconds are ready at 0.15, 0.30, 0.45, 1.20 and 1.30 seconds. When may the playback begin at the earliest without a gap? What happens if it begins at 0.15?

*Solution.* The differences $r_n-(n-1)\cdot0.25$ are 0.15, 0.05, $-0.05$, 0.45 and 0.30. So the earliest start is 0.45. With a start at 0.15, the fourth piece is needed at 0.90 and comes at 1.20: a gap of 0.3 seconds. Afterwards the fifth is needed at 1.45 and is there.

**Exercise 86.26 (medium).** One accelerator needs $10+0.5b$ ms for $b$ pieces, and each stream sends one piece per 100 ms. What is the theoretical limit? How many accelerators do 30,000 streams need at two thirds of this limit?

*Solution.* $10+0.5n\le100$, so $n\le180$. Two thirds are 120, and $30{,}000/120=250$.

**Exercise 86.27 (medium).** What is the total bit rate of a stream with 32 kbit/s of sound, packets of 20 ms and 40 bytes of headers? And with packets of 40 ms? How much longer does a sample wait in the worst case?

*Solution.* 50 packets per second with 320 bits each are 16 kbit/s, so 48 in total. With 40 ms, the headers are 8 and the total 40 kbit/s. The first sample of a packet waits 20 ms longer.

**Exercise 86.28 (medium).** Calculate the mu-law value of 0.001 and of 0.1. How many of the 127 steps does the range from 0.1 to 1 receive?

*Solution.* $\ln(1.255)/5.545=0.041$ and $\ln(26.5)/5.545=0.591$. The range from 0.1 to 1 receives the share $1-0.591=0.409$, about 52 steps. With equal steps it would receive 114.

**Exercise 86.29 (hard).** Fingerprints: each peak survives with probability 0.3, and each point has 5 partners. How many pairs survive? What is the probability that a surviving first point has at least one surviving pair? A recording has 200 points. How many correct hits do you expect?

*Solution.* A pair survives with $0.3^2=0.09$. For a surviving first point, $1-0.7^5=0.832$. There are $200\cdot5=1{,}000$ pairs, so 90 correct hits. Even if chance produces some hits for other songs, they are spread over many shifts, so 90 votes for one shift stand out.

**Exercise 86.30 (hard).** A request has a geometric number of inner pauses: after each stretch of speech, it ends with probability $\pi$. Pauses are independent of it. Show that a fixed waiting time $h$ leads to a cut-off with probability $\frac{(1-\pi)\thinspace S}{(1-\pi)\thinspace S+\pi}$, where $S=P(\text{pause}>h)$. Calculate it for $\pi=1/4$ and $S=0.1$.

*Solution.* Look at the first event that decides. After each stretch, one of three things happens: the true end ($\pi$), a pause that is longer than $h$ ($(1-\pi)S$), or a short pause, after which everything starts again. The probability that the cut-off comes before the true end is therefore the ratio of its chance to the sum of both deciding chances. For the numbers: $0.075/(0.075+0.25)=0.23$.

**Exercise 86.31 (hard).** Two recognizers are compared on $n$ sentences of equal length. The error rates per sentence have the variance $v$ in each system and the correlation $\rho$. Derive the variance of the mean difference for the same and for separate sentences. By which factor can the test be smaller for $\rho=0.85$?

*Solution.* For one sentence, $\mathrm{Var}(b-a)=v+v-2\rho v=2v(1-\rho)$. The mean over $n$ independent sentences has the variance $2v(1-\rho)/n$. With separate sentences, the covariance is zero, and the variance is $2v/n$. So the same accuracy needs only the part $1-\rho=0.15$ of the sentences, almost seven times fewer.

**Exercise 86.32 (hard, programming).** Extend the function `heard_part` of this chapter so that it can be used while words are still arriving, without starting from the beginning.

*Solution.* Keep the state: `done`, the number of script words that were spoken, and `back`, the position inside a repetition, or `None`. For each new word: if `back` is set and the word equals `script[back]`, increase `back`; if it then reaches `done`, set it to `None`. Otherwise the repetition is over, so set `back` to `None`. If the word equals `script[done]`, increase `done`. If not, look for the last earlier position of the word and set `back` behind it, or to `None` if this position is already the last one before `done`. If there is no such position, the rest was not in the script, so stop. Each word needs at most one search through the earlier words, so the cost per word is $O(m)$ for a script of $m$ words. A table from word to positions makes it faster.

**Exercise 86.33 (hard, design).** A museum wants a voice guide for visitors with their own phones. It should work in 12 languages, in halls with much noise and bad reception. Sketch the design in one paragraph.

*Solution.* The visitor presses a button to speak, so there is no wake word and no false wake-up in a full hall. The phone runs a small recognizer with a list of the works in this hall, and the language is chosen once at the beginning. Answers about the works are prepared, checked by the museum and stored as finished sound in all 12 languages, so the most frequent questions need no network. Free questions go to a server as compressed sound, and if there is no reception, the phone says so and offers the prepared topics. Headphones avoid the echo. The sound is not stored. I measure the share of questions with a useful answer per language, the time to the first sound, and how often visitors give up.

**Exercise 86.34 (hard, debugging).** After an update, the median response time fell from 1.0 to 0.8 seconds, the word error rate is unchanged, but users repeat 30 percent more requests. Give an explanation and a test for it.

*Solution.* Probably the waiting time of the endpointer became shorter. More requests are cut off, and the cut-off part is transcribed correctly, so the word error rate on *finished segments* does not see it. Test: compare the share of requests after which the user goes on speaking within a second, and score the texts against the complete request instead of the cut segment. The missing words then appear as deletions at the end. A second possibility is the loss of the first words, for example because the memory before the wake word was shortened. Then the deletions are at the beginning.

### Check the small calculations of this chapter

```python
# The small hand calculations of this chapter.
import math
import numpy as np
from math import exp, log, log10, sqrt
from scipy.stats import lognorm, norm

def near(x, y, tol=0.006):
    return np.allclose(x, y, rtol=tol, atol=1e-12)

# Budget, guess, edit distance.
def saved(m, h, s):
    return h + m - max(h, s + m)
assert near([saved(0.3, 0.7, 0.2), saved(0.5, 0.6, 0.25)], [0.3, 0.35])
assert 300 + 80 + 250 + 100 + 70 == 800
assert near([10 / 3600, 40 / 800], [0.0028, 0.05], 0.02)
def table(ref, hyp):
    r, h = ref.split(), hyp.split()
    D = [[i + j if i * j == 0 else 0 for j in range(len(h) + 1)]
         for i in range(len(r) + 1)]
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1,
                          D[i - 1][j - 1] + (r[i - 1] != h[j - 1]))
    return D
assert table("play next", "play the next") == [[0, 1, 2, 3], [1, 0, 1, 2], [2, 1, 1, 1]]
assert table("stop the music", "stop music now")[1:] == [[1, 0, 1, 2], [2, 1, 1, 2],
                                                        [3, 2, 1, 2]]
assert near([10 ** -1.47, 10 ** -0.76], [0.034, 0.174], 0.01)
# Sound, gain, echo, microphones.
frames = lambda n: 1 + (n - 400) // 160
assert [frames(16_000), frames(48_000), frames(42_452)] == [98, 298, 263]
assert near([10 * log10(2), 20 * log10(2), 10 * log10(4)], [3.01, 6.02, 6.02])
gain = lambda S, N: S / (S + N)
assert near([gain(3, 1), gain(4, 1)], [0.75, 0.8])
def nlms(w, near_end=0.0, h=0.5, x=2.0, mu=0.5):
    return w + mu * (h * x + near_end - w * x) * x / x ** 2
assert near([nlms(0), nlms(0.25), nlms(0.375, 3.0)], [0.25, 0.375, 1.1875])
assert near([1e6 * 0.04 * 0.5 / 343, 343 / 0.08, 0.06 / 343 * 16_000, 343 / 0.12],
            [58.3, 4288, 2.8, 2858])
# Wake words.
assert near([0.1 / 36_000, 1e-4 * 36_000, -log(0.05), 1 - 0.98 * 0.97],
            [2.8e-6, 3.6, 3.0, 0.049], 0.02)
assert near([1.728, 1 / 1_728_000, 50 / 1_728_000, 1 - 0.99 * 0.96, 24 * 3 / 45],
            [1.728, 5.8e-7, 2.9e-5, 0.0496, 1.6], 0.01)
# Endpoint.
pause = lognorm(s=0.6, scale=0.35)
assert near([pause.cdf(1.05), pause.pdf(1.05), 1 - pause.cdf(1.05) ** 3],
            [0.966, 0.118, 0.098], 0.01)
assert near([9 * pause.cdf(1.05) ** 2 * pause.pdf(1.05), pause.pdf(1.1)],
            [1, 0.098], 0.01)
assert near([exp(2 * 1.25 ** 2), exp(3.125) / 3, 7.6 / 8.6], [22.8, 7.6, 0.88])
stay = lambda p, s: p / (p + (1 - p) * pause.sf(s))
assert near([stay(0.25, 0.35), pause.sf(0.7), stay(0.25, 0.7)],
            [0.4, 0.124, 0.73], 0.01)
assert near([1 - pause.cdf(h) ** 3 for h in (0.5, 0.9)], [0.62, 0.16], 0.03)
assert near([0.24 / 0.31, 0.06 / 0.69, 0.075 / 0.325], [0.77, 0.087, 0.23], 0.01)
two = lambda h, C: h + C * (1 - {0: 0, 0.6: 0.8, 1.2: 1}[h] ** 2)
assert near([two(h, C) for C in (5, 1) for h in (0, 0.6, 1.2)],
            [5, 2.4, 1.2, 1, 0.96, 1.2])
# Recognition.
def collapse(path):
    return "".join(s for i, s in enumerate(path) if s != "-" and path[i - 1:i] != s)
assert [collapse(p) for p in ("tt-een", "-te-nn", "l-l", "ll")] == [
    "ten", "ten", "ll", "l"]
assert [collapse(p) for p in ("-ss-eettt-", "se-et")] == ["set", "seet"]
assert [collapse(p) for p in ("-aa-bb-", "a-ab", "---")] == ["ab", "aab", ""]
assert 320 / 2 + 160 + 40 + 150 == 510 and 480 / 2 + 240 + 60 + 100 == 640
assert near([exp(6), exp(4.8), 0.36 / 0.42], [403, 122, 0.86], 0.01)
assert near([1 - 4 / 20, 1 - 4 / 1000, 1 - 3 / 30, 1 - 3 / 600],
            [0.8, 0.996, 0.9, 0.995])
# Playback, streams, network.
start = lambda ready, d: max(r - k * d for k, r in enumerate(ready))
assert near([start([0.1, 0.2, 0.7, 0.8], 0.2),
             start([0.15, 0.3, 0.45, 1.2, 1.3], 0.25)], [0.3, 0.45])
catch = lambda B, r: B * r / (1 - r)
assert near([catch(5, 0.2), catch(5, 0.8), catch(8, 0.5)], [1.25, 20, 8])
assert (int(72 / 0.35), int(90 / 0.5)) == (205, 180) and near(78 / 80, 0.975)
assert near([sqrt(18_000), 18_000 + 3 * sqrt(18_000), 9 + 3 * 3], [134, 18_402, 18])
assert (16_000 * 16, 8000 * 8, 40 * 8 * 50) == (256_000, 64_000, 16_000)
mu = lambda x: log(1 + 255 * x) / log(256)
assert near([mu(0.01), mu(0.001), mu(0.1), 127 * (1 - mu(0.1))],
            [0.228, 0.041, 0.591, 52], 0.01)
assert near([600 / 0.08, 25_000 / 30_000, 25_000 / 3], [7500, 0.833, 8333])
# Device, fingerprints, evaluation, safety.
assert near([0.005 * 24, 0.12 / 15, 0.5 * (1 - 0.5 ** 10)], [0.12, 0.008, 0.4995])
assert near([2 ** 20 / 100, 0.3 ** 2, 1 - 0.7 ** 5, 1000 * 0.09],
            [10_486, 0.09, 0.832, 90])
assert near([sqrt(0.08 * 0.92 / 16_000), 15 / 110, 95 / 2093, 90 / 589],
            [0.0021, 0.136, 0.0454, 0.153], 0.025)
assert 40 + 20 + 12 + 18 == 90 and 900 + 250 + 30 + 120 + 60 == 1360
# Designs.
assert near([2e8 / 86_400, 4 * 2315, 9300 * 6, 56_000 / 150, 373 * 1.5],
            [2315, 9260, 55_800, 373, 560])
assert 500 + 100 + 120 == 720 and 1300 + 100 + 200 + 250 == 1850
assert near([200_000 * 1.2 / 150 * 1.3, 4000 / 3600 * 150, 167 + 3 * sqrt(167)],
            [2080, 167, 206])
assert 2_000_000 / 400 * 1.5 * 1.3 == 9750 and near(1000 / 24, 41.7)
assert near(2.5 * 0.1 / 0.2, 1.25)
# Exercises.
assert near([16_000 * 2 * 3600 / 1e6, 24_000 / 8 * 3600 / 1e6], [115.2, 10.8])
assert near([32 + 16, 32 + 8, 1 - 0.85, 5 / 12], [48, 40, 0.15, 0.42], 0.01)
print("all small calculations of this chapter: passed")
```

## Fundamentals and follow-up

### Chunked audio latency

**Fundamentals.** An audio model waits for a complete 40 ms chunk. A sound begins at the start of the chunk. How much acquisition delay passes before that chunk is ready?

**Follow-up.** A decoder also needs 20 ms of future audio after the chunk. Compare the earliest possible output with a causal decoder, and propose what to measure.

### Worked solutions

**Fundamentals.** The sound that comes at the beginning of the chunk waits until the last sample of the chunk has arrived, so 40 ms. On average, over all positions inside the chunk, it is 20 ms. Calculation, transport and buffers come on top.

**Follow-up.** The causal decoder has all its input after 40 ms, and the one with look-ahead after 60 ms, both counted from the beginning of the chunk. These are the earliest possible times for an output. To find out whether the 20 ms are worth it, I let both read the same recordings in real time and compare three things: the time until a word appears and until it is final, the errors, especially at the borders of the chunks, and how often shown words change. An early word helps only if it is right and stays.

## Further reading

Alex Graves, "Sequence transduction with recurrent neural networks" (2012), introduces RNN-T; Yanzhang He et al., "Streaming end-to-end speech recognition for mobile devices" (ICASSP 2019); Anmol Gulati et al., "Conformer" (Interspeech 2020); Tara Sainath et al., "Two-pass end-to-end speech recognition" (2019). Shuo-Yiin Chang et al., "Joint endpointing and decoding with end-to-end models" (ICASSP 2019). Golan Pundak et al., "Deep context: end-to-end contextual speech recognition" (2018). Avery Wang, "An industrial-strength audio search algorithm" (ISMIR 2003). Allison Koenecke et al., "Racial disparities in automated speech recognition" (PNAS 2020). Alexandre Défossez et al., "Moshi: a speech-text foundation model for real-time dialogue" (2024). Chapter 52 develops the speech models. Jiahui Yu et al., "FastEmit: low-latency streaming ASR with sequence-level emission regularization" (ICASSP 2021). Maximilian Bisani and Hermann Ney, "Bootstrap estimates for confidence intervals in ASR performance evaluation" (ICASSP 2004); Laurence Gillick and Stephen Cox, "Some statistical issues in the comparison of speech recognition algorithms" (ICASSP 1989). Ramachandran Ramjee et al., "Adaptive playout mechanisms for packetized audio applications in wide-area networks" (INFOCOM 1994). Yizhou Peng et al., "FD-Bench" (2025).

**Primary course material (Appendix E).** [D01: Machine Learning Systems, Volume I: Introduction to Machine Learning Systems](source:D01).

*Added in December 2026.* What was read for this edition, and how far.

**Models for recognition.** Read as abstracts, and compared with the sentences of this chapter: Alex Graves, ["Sequence transduction with recurrent neural networks"](https://arxiv.org/abs/1211.3711) (2012); Yanzhang He et al., ["Streaming end-to-end speech recognition for mobile devices"](https://arxiv.org/abs/1811.06621) (2018); Anmol Gulati et al., ["Conformer"](https://arxiv.org/abs/2005.08100) (2020); Tara Sainath et al., ["Two-pass end-to-end speech recognition"](https://arxiv.org/abs/1908.10992) (2019); Golan Pundak et al., ["Deep context"](https://arxiv.org/abs/1808.02480) (2018); Jiahui Yu et al., ["FastEmit"](https://arxiv.org/abs/2010.11148) (2020); Chung-Cheng Chiu and Colin Raffel, ["Monotonic chunkwise attention"](https://arxiv.org/abs/1712.05382) (2017); Vahid Noroozi et al., ["Stateful conformer with cache-based inference"](https://arxiv.org/abs/2312.17279) (2023); Alec Radford et al., ["Robust speech recognition via large-scale weak supervision"](https://arxiv.org/abs/2212.04356) (Whisper, 2022); Dominik Macháček et al., ["Turning Whisper into real-time transcription system"](https://arxiv.org/abs/2307.14743) (2023); ["Voxtral Realtime"](https://arxiv.org/abs/2602.11298) (2026); Daniel Huang et al., ["Confucius4-R2T2"](https://arxiv.org/abs/2611.06043) (2026); Mingjie Chen et al., ["VoxNexus-ASR-v1"](https://arxiv.org/abs/2612.14803) (2026); Vaibhav Srivastav et al., ["Open ASR Leaderboard"](https://arxiv.org/abs/2510.06961) (2025).

**Cleaning, speakers, invented words, groups of speakers.** Also read as abstracts: Sujal Chondhekar et al., ["When de-noising hurts"](https://arxiv.org/abs/2512.17562) (2025); Akif Islam et al., ["When audio separation hurts zero-shot ASR"](https://arxiv.org/abs/2603.04710) (2026); Taejin Park et al., ["Sortformer"](https://arxiv.org/abs/2409.06656) (2024); Ivan Medennikov et al., ["Streaming Sortformer"](https://arxiv.org/abs/2507.18446) (2025); Abhinav Jain et al., ["End-to-end streaming speaker-attributed ASR for continuous audio"](https://arxiv.org/abs/2612.38703) (SPARC, 2026); Allison Koenecke et al., ["Careless Whisper"](https://arxiv.org/abs/2402.08021) (2024) and ["Racial disparities in automated speech recognition"](https://doi.org/10.1073/pnas.1915768117) (PNAS, 2020); Zion Mengesha et al., [on the experience of African American users with recognition errors](https://doi.org/10.3389/frai.2021.725911) (2021); Srishti Ginjala et al., ["Do LLM decoders listen fairly?"](https://arxiv.org/abs/2604.21276) (2026).

**Turns, dialogue, agents.** Also read as abstracts: Tanya Stivers et al., ["Universals and cultural variation in turn-taking in conversation"](https://doi.org/10.1073/pnas.0903616106) (PNAS, 2009); Erik Ekstedt and Gabriel Skantze, ["Voice activity projection"](https://arxiv.org/abs/2205.09812) (2022); Bojie Li and Noah Shi, ["The trade-off was in the labels"](https://arxiv.org/abs/2609.04225) (2026); Sathvik Udupa et al., ["Endpoint anticipation for low-latency spoken dialogue"](https://arxiv.org/abs/2606.13450) (2026); Alexandre Défossez et al., ["Moshi"](https://arxiv.org/abs/2410.00037) (2024); Yizhou Peng et al., ["FD-Bench"](https://arxiv.org/abs/2507.19040) (2025); Guan-Ting Lin et al., ["Full-Duplex-Bench"](https://arxiv.org/abs/2503.04721) (2025); Cheng-Kuang Chang et al., ["D2"](https://arxiv.org/abs/2610.17124) (2026); Jungwon Choi et al., ["DuplexKV"](https://arxiv.org/abs/2612.29415) (2026); Hao Fu et al., ["Pine Voice 1.0"](https://arxiv.org/abs/2612.28768) (2026); Soham Ray et al., ["tau-voice"](https://arxiv.org/abs/2603.13686) (2026); Li Chen, ["BabelFish"](https://arxiv.org/abs/2612.30159) (2026).

**Safety.** Also read as abstracts: Raaghav Raaj et al., ["CK-Red"](https://arxiv.org/abs/2612.36128) (2026); Xuechun Luo et al., ["Can a callee still detect an AI caller's watermark?"](https://arxiv.org/abs/2612.29798) (2026); Miao He et al., ["ReplayFactor"](https://arxiv.org/abs/2611.02628) (2026). Of the [ruling of the FCC](https://docs.fcc.gov/public/attachments/FCC-24-17A1.pdf) (FCC 24-17, 2024) we saw a summary made from the document, and for the AI Act a machine-made summary of the [page of the law firm Goodwin](https://www.goodwinlaw.com/en/insights/publications/2026/08/alerts-technology-dpc-eu-ai-act-transparency-obligations-now-in-force) (August 2026). The dates were compared with [Article 111](https://ai-act-service-desk.ec.europa.eu/en/ai-act/article-111) of the AI Act on the pages of the European Commission. Apart from that, we did not read the laws themselves.

**Read in parts.** The sections on hashing and searching in Avery Wang, ["An industrial-strength audio search algorithm"](https://www.princeton.edu/~cuff/ele201/files/Wang03-shazam.pdf) (ISMIR 2003). From the standards, the introduction of [RFC 6716](https://www.rfc-editor.org/rfc/rfc6716) (Opus) and the paragraph on G.711 in [RFC 3551](https://www.rfc-editor.org/rfc/rfc3551). Apple's article ["Hey Siri"](https://machinelearning.apple.com/research/hey-siri) (2017), OpenAI's page ["Introducing GPT-Live"](https://openai.com/index/introducing-gpt-live) (July 2026) and the page of [Smart Turn](https://github.com/pipecat-ai/smart-turn) were read through a tool that summarizes pages.

**Not opened, only their titles checked.** Shuo-Yiin Chang et al., ["Joint endpointing and decoding with end-to-end models"](https://doi.org/10.1109/ICASSP.2019.8683109) (2019); Bisani and Ney, ["Bootstrap estimates for confidence intervals in ASR performance evaluation"](https://doi.org/10.1109/ICASSP.2004.1326009) (2004); Gillick and Cox, ["Some statistical issues in the comparison of speech recognition algorithms"](https://doi.org/10.1109/ICASSP.1989.266481) (1989); Ramjee et al., ["Adaptive playout mechanisms"](https://doi.org/10.1109/INFCOM.1994.337672) (1994); Moon, Kurose and Towsley, ["Packet audio playout delay adjustment"](https://doi.org/10.1007/s005300050073) (1998). What we take from them is derived or simulated in the text.

Most works of 2026 are preprints, and the numbers about their own systems come from the authors. We did not repeat their experiments. Statements without a source, for example on telephone lines, WebRTC or the power of processors, are common technical knowledge or marked as assumptions.

The questions marked as reported come from PracHub: [real-time voice system](https://prachub.com/interview-questions/design-a-real-time-ai-voice-system) (Decagon), [voice assistant for a shoe shop](https://prachub.com/interview-questions/design-an-ai-voice-chat-assistant-for-a-sneaker-retailers-website) and [longest spoken prefix](https://prachub.com/interview-questions/longest-spoken-prefix-with-repeated-words-review-an-lcs-version-then-rewrite-it) (ElevenLabs), [streaming speech and chat](https://prachub.com/interview-questions/design-streaming-speech-and-multi-model-chat-systems) (Distyl), and [static audio detection](https://prachub.com/interview-questions/design-a-static-audio-detection-system-2) (Roblox). We saw them as summaries of the pages. The wording and the solutions are ours. Whether these questions were really asked at these companies was not verified. The company Microsoft appears on the same site with a [platform for a voice receptionist](https://prachub.com/interview-questions/design-a-voice-and-chat-ai-receptionist-platform), whose full text we could not read. The third worked design is close to this topic.
