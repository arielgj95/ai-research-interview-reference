# Language modelling foundations, tokenization, and decoding

How much should a language model expect “york” after “new”? A simple approach is to count how often the pair appears. A model that can use more context might make a different prediction after “I live in New” and “We need a new.” Both models assign probabilities to the next token, and those probabilities give us a way to score a whole sequence. This chapter works through what gets counted, how a tokenizer decides what a token is, and how the model's predicted probabilities become a generated answer.

## Classical text representations

**Bag-of-words.** Represent a document by its vector of token counts over a vocabulary, discarding order. "Dog bites man" and "man bites dog" are identical. With $V$ in the tens of thousands, vectors are sparse. Bag-of-words with a linear classifier or naive Bayes (Chapter 8) remains a strong baseline for topic classification, where word presence carries most of the signal.

**TF-IDF** reweights counts so that words frequent in a document but rare across the corpus count most:

```math
\mathrm{tfidf}(t,d)=\mathrm{tf}(t,d)\cdot\log\frac{N}{\mathrm{df}(t)},
```

with $N$ documents and $\mathrm{df}(t)$ the number containing term $t$. A word appearing in every document gets weight $\log1=0$; a word in one document gets the maximum $\log N$. Variants use log-scaled or normalized term frequencies, and documents are usually L2-normalized, so cosine similarity measures overlap in distinctive terms. BM25 refines TF-IDF with saturation and length normalization and is still the standard sparse retrieval function (Chapter 34).

**Worked example.** Take three documents: "the cat sat", "the dog sat" and "the cat ran away". The word "the" is in all three, so its inverse document frequency is $\log(3/3)=0$. The words "cat" and "sat" are in two documents and get $\log(3/2)=0.405$. The words "dog", "ran" and "away" are in one and get $\log 3=1.099$. Every word occurs at most once per document, so these numbers are also the TF-IDF weights.

Now compare the first two documents with cosine similarity, the dot product divided by the product of the lengths. With raw counts they share "the" and "sat", and the cosine is $2/(\sqrt3\sqrt3)=0.667$. With TF-IDF the shared "the" contributes nothing. Only "sat" remains in the dot product, $0.405^2=0.164$. The lengths are $\sqrt{0.405^2+0.405^2}=0.573$ and $\sqrt{1.099^2+0.405^2}=1.171$, so the cosine is $0.164/(0.573\cdot1.171)=0.245$. The documents look less alike because the word they mostly shared carries no information about the topic, while the word that separates them, "dog", has the largest weight.

**A robust baseline** (TF-IDF features with logistic regression, or a fine-tuned small encoder) is often more informative than a large model as a first experiment: it is fast, reveals whether the task is mostly lexical, and exposes leakage when it scores suspiciously well.

## n-gram language models

### The Markov approximation

Let $w_{1:T}=(w_1,\ldots,w_T)$ be a sequence of tokens. The probability of the sequence is the probability of its first token times the conditional probability of each later token given all earlier tokens. To see the product, repeatedly write $p(w_{1:t})=p(w_{1:t-1})p(w_t\mid w_{1:t-1})$ for prefixes with positive probability. If a prefix has zero probability, any sequence extending it has zero probability too.

An $n$-gram model uses only the last $n-1$ tokens of the prefix to predict the next token. A bigram has $n=2$. A trigram has $n=3$. At the start of a document, an implementation can pad the history with designated start tokens. It may add an end token as a prediction target if the model should learn when the document ends.

Write $h$ for the truncated history. In the training corpus, let $c(h,w)$ count occurrences where the next token after $h$ is $w$. Let $c(h)=\sum_w c(h,w)$ count all such predictions. For $c(h)>0$, define observed proportions $q(w)=c(h,w)/c(h)$. The likelihood for any proposed probability vector $p(\cdot\mid h)$ is the product of its probabilities of the observed next tokens. Its negative log-likelihood per occurrence is

```math
-\sum_w q(w)\log p(w\mid h)
=-\sum_w q(w)\log q(w)
 +\sum_{w:q(w)>0} q(w)\log\frac{q(w)}{p(w\mid h)}.
```

The first term depends only on the counts. The second is a KL divergence, which is nonnegative and vanishes when $p=q$. This gives the maximum-likelihood rule $\hat p(w\mid h)=c(h,w)/c(h)$. If $c(h)=0$, there is no evidence about the probabilities after that history and the formula is undefined. Smoothing can assign probabilities to those histories too.

**Quick exercise.** In a vocabulary consisting of $\lbrace\mathrm{york},\mathrm{ideas},\mathrm{plan}\rbrace$, the bigram counts after “new” are $8,2,0$. What does the unsmoothed model predict? What changes if we add one to each count?

**Solution.** The original total is $10$, so the probabilities are $0.8,0.2,0$. Adding one gives counts $9,3,1$ and total $13$, so the probabilities are $9/13,3/13,1/13$. The pseudocount gives “plan” one positive count before all three counts are divided by the new total.

### Sparsity and smoothing

The number of possible $n$-grams grows as $V^n$, so most never appear in training data, and the maximum-likelihood estimate assigns them probability zero, which makes the probability of any sentence containing one zero and its perplexity infinite. Smoothing reallocates probability mass to unseen events.

**Additive (Laplace) smoothing** adds $\alpha$ to every count, $\hat p(w\mid h)=\frac{c(h,w)+\alpha}{c(h)+\alpha V}$ (Chapter 8); with large vocabularies it gives far too much mass to unseen events. **Interpolation** mixes orders, $\hat p(w\mid h_2)=\lambda_3p_3+\lambda_2p_2+\lambda_1p_1$, with weights tuned on held-out data. **Backoff** uses the highest order with nonzero counts and backs off to lower orders otherwise, with discounting so that probabilities still sum to one (Katz backoff). **Kneser-Ney smoothing**, the best classical method, subtracts a fixed discount $d$ (about 0.75) from each nonzero count and redistributes it to a lower-order distribution, and its key idea is that the lower-order distribution should reflect how many different contexts a word appears in, not its raw frequency. "Francisco" is frequent but appears almost only after "San", so as a backoff prediction in a new context it should be rare; its continuation probability

```math
p_{\text{cont}}(w)=\frac{|\lbrace w':c(w',w)>0\rbrace|}{|\lbrace(w',w''):c(w',w'')>0\rbrace|}
```

counts distinct preceding words. Modified Kneser-Ney with interpolation was the standard for decades.

#### Kneser-Ney by hand

The complete bigram formula has two parts. For a history $h$ with $c(h)>0$,

```math
p_{\text{KN}}(w\mid h)=\frac{\max(c(h,w)-d,0)}{c(h)}+\lambda(h)\thinspace p_{\text{cont}}(w),
\qquad \lambda(h)=\frac{d\thinspace N_{1+}(h)}{c(h)}.
```

Here $N_{1+}(h)$ is the number of *different* words seen after $h$. The value of $\lambda(h)$ is not a tuning choice. Each of those $N_{1+}(h)$ words gave up $d$ counts, so exactly $d\thinspace N_{1+}(h)$ counts out of $c(h)$ are free to be redistributed. This is why the probabilities sum to one whenever $d\le1$.

Suppose the whole training table of bigrams is the following.

| Bigram | Count |
|---|---:|
| san francisco | 6 |
| reading glasses | 1 |
| new glasses | 1 |
| broken glasses | 1 |
| dark chocolate | 3 |
| dark night | 1 |

We want the probability of each word after "dark", with $d=0.75$. "Dark" was followed by something $c(h)=4$ times, by two different words, so the reserved mass is $\lambda=0.75\cdot2/4=0.375$.

The next question is who receives it. There are six different bigrams in the table. "Glasses" completes three of them, so $p_{\text{cont}}(\text{glasses})=3/6$. "Francisco" completes one, so it gets $1/6$, although it is the most frequent second word. "Chocolate" and "night" also get $1/6$ each. The four numbers sum to one. Putting the parts together:

| Word after "dark" | Discounted count part | Share of reserved mass | Total |
|---|---:|---:|---:|
| chocolate | (3 − 0.75)/4 = 0.5625 | 0.375/6 = 0.0625 | 0.6250 |
| night | (1 − 0.75)/4 = 0.0625 | 0.0625 | 0.1250 |
| glasses | 0 | 0.375 · 3/6 = 0.1875 | 0.1875 |
| francisco | 0 | 0.0625 | 0.0625 |

If the reserved mass had been shared by raw frequency instead, "francisco", with 6 of the 13 observed second words, would get $0.375\cdot6/13=0.173$, and "glasses" would get $0.375\cdot3/13=0.087$. The order would be reversed. Raw frequency answers "how common is this word?", but at the moment of backing off the useful question is "how readily does this word appear after a history where we have not seen it?". The number of different histories is evidence about the second question. Exercise 33.17 derives the same rule from a condition on the marginal probabilities.

$n$-gram models cannot generalize across similar contexts: "the cat sat" and "the dog sat" share no statistical strength unless both were observed. Neural language models (Bengio et al., 2003) solved this by embedding words in a continuous space where similar words have similar vectors, so a prediction learned for one context transfers to similar contexts.

### Perplexity

For a held-out sequence of $T$ tokens with average negative log-likelihood $\mathcal{L}=-\frac1T\sum_t\log p(w_t\mid w_{< t})$ (natural logarithms),

```math
\mathrm{PPL}=e^{\mathcal{L}},
```

the effective branching factor (Chapter 3). Perplexity depends on the tokenization: models with different vocabularies predict different numbers of tokens per text, so their perplexities are not comparable. Bits per byte, $\frac{T\mathcal{L}}{B\ln2}$ for a text of $B$ bytes, normalizes by the raw text length and supports more meaningful cross-tokenizer comparisons when text bytes, normalization, conditioning and scoring protocols agree. Canonical-tokenization probability need not equal the marginal probability of every token sequence decoding to the same text. Perplexity also depends on the evaluation domain, whether documents are processed with full context or in short windows, and on handling of the first tokens of each window.

**Worked example.** A model gives the four tokens of a text the probabilities $1/2$, $1/4$, $1/8$ and $1/4$. In base 2 the losses are $1,2,3,2$ bits, which sum to 8 and average 2 bits per token. The perplexity is $2^2=4$. The base does not matter as long as the same one is used for the logarithm and the exponent. On average the model is as uncertain as if it chose uniformly among four tokens. The same number comes from the product of the probabilities, $1/256$, as $(1/256)^{-1/4}=4$: perplexity is the inverse of the geometric mean of the token probabilities. This also shows why a single probability of zero makes it infinite.

Suppose the text has 10 bytes. The model spends $8/10=0.8$ bits per byte. A second model uses a tokenizer that produces only two tokens for the same text and gives each the probability $1/16$. Its perplexity is 16, four times larger, yet its total is again $4+4=8$ bits, or 0.8 bits per byte. The two models assign the observed text the same total score. Only the number of tokens in the average changed.

## Tokenization

### Why subwords

Word-level vocabularies suffer from out-of-vocabulary words (new names, typos, morphological variants), must be huge for morphologically rich languages, and cannot represent everything. Character-level models have no unknown tokens but produce very long sequences, which is costly for attention and makes learning long-range dependencies harder. Subword tokenization splits rare words into frequent pieces and keeps common words whole, bounding the vocabulary (typically 32,000 to 256,000 tokens) while representing any string.

### Byte-pair encoding

BPE (Sennrich, Haddow, and Birch, 2016, adapting a compression algorithm) learns merges from a corpus:

1. Start with each word as a sequence of characters (with an end-of-word marker or a leading-space convention).
2. Count all adjacent symbol pairs, weighted by word frequency.
3. Merge the most frequent pair into a new symbol, add it to the vocabulary, and record the merge.
4. Repeat until the vocabulary reaches the target size.

**Worked example.** Corpus words with frequencies: "low" (5), "lower" (2), "newest" (6), "widest" (3), written as characters with end marker `_`. Initial pair counts include `e s` = 6 + 3 = 9 (from newest and widest), `s t` = 9, `t _` = 9, `l o` = 7, `o w` = 7, `w e` = 2 + 6 = 8. The first merge is a tie among the pairs with count 9, broken by order, say `e s` → `es`. Then `es t` has count 9 → `est`; then `est _` → `est_`; then `l o` → `lo` (7); then `lo w` → `low` (7); and so on. After a few merges, "newest" becomes `n e w est_` and "lowest", never seen, tokenizes as `low est_` using learned pieces. Encoding new text applies the learned merges in the order in which they were learned.

**Encoding, step by step.** The position of a merge in the learned list is its **rank**. To encode a word, split it into base symbols, find the adjacent pair with the lowest rank, merge it, and repeat until no adjacent pair is in the list. For example, let the learned merges be `b c` (rank 1) and `a b` (rank 2), and encode "abc". Both pairs are present. The pair `b c` has the lower rank, so the result is `a bc`. After this merge the pair `a b` no longer exists, and the encoding is finished.

A common mistake in interviews is to encode by looking for the longest vocabulary entry from the left. The vocabulary here is `a`, `b`, `c`, `bc`, `ab`, so that rule would give `ab c`. The decoded text is the same, but the token ids are different, and the model was never trained on that segmentation of "abc". The encoder must follow the same rule in training and in serving.

**Byte-level BPE** (GPT-2) runs BPE over UTF-8 bytes rather than Unicode characters, so the base vocabulary is the 256 byte values and any string, including emoji and unseen scripts, is representable without unknown tokens. A pre-tokenization step splits text on spaces and punctuation (with a regular expression) so merges do not cross word boundaries, and a leading space is attached to words, which is why " the" and "the" are different tokens.

**WordPiece** (BERT) scores a pair by $\frac{c(ab)}{c(a)c(b)}$ instead of by its count, and marks pieces that continue a word with `##`. The next subsection works through both of these differences. **Unigram language-model tokenization** (Kudo, 2018; SentencePiece) starts from a large vocabulary and iteratively removes pieces whose removal least decreases the corpus likelihood under a unigram model over pieces; it can sample multiple segmentations of the same text (subword regularization), which acts as data augmentation. SentencePiece treats text as a raw character stream with the space as a symbol (`▁`), making tokenization reversible and language-independent.

### WordPiece: a different merge score and a different encoder

BPE asks which pair is most frequent. WordPiece asks which pair is most frequent *compared with how frequent its two parts are*. If $c(ab)$ counts the adjacent pair and $c(a)$, $c(b)$ count the symbols, the score is

```math
\mathrm{score}(a,b)=\frac{c(ab)}{c(a)\thinspace c(b)}.
```

The idea comes from the likelihood of the corpus under independent pieces. A pair with a large ratio occurs together much more often than two unrelated symbols would, so joining it explains the corpus better.

**Worked merge.** Let the training words be "the" (10 times), "this" (4), "ten" (6) and "quit" (2). WordPiece separates a letter that starts a word from the same letter inside a word, so "the" starts as `t ##h ##e`. The symbol counts are `t` 20, `##h` 14, `##e` 16, `##i` 6, `##s` 4, `##n` 6, `q` 2, `##u` 2 and `##t` 2. Three of the pairs are enough to see the difference:

| Pair | Count | WordPiece score |
|---|---:|---:|
| `t ##h` | 14 | 14/(20 · 14) = 0.050 |
| `##i ##s` | 4 | 4/(6 · 4) = 0.167 |
| `q ##u` | 2 | 2/(2 · 2) = 0.500 |

BPE merges `t` and `h` first, because 14 is the largest count. WordPiece merges `q` and `##u` into `qu`, because in this corpus neither ever appears without the other. The example also shows the weakness of the ratio: a pair seen only twice wins. Implementations therefore usually require a minimum pair count. Google did not publish the training code of BERT's vocabulary, so this score is the usual published description of the method and not something that can be checked against the original implementation.

**Encoding.** BERT's encoder does not replay merges. It uses only the final vocabulary and works through each word from left to right, always taking the longest piece that matches. This is called greedy longest-match-first, or MaxMatch. With the vocabulary `play`, `re`, `##play`, `##ing`, `##in`, `##g`, `##s`, the word "replaying" becomes `re ##play ##ing`. At the third step `##ing` is preferred to `##in` because it is longer. "Plays" becomes `play ##s`.

If at some position nothing in the vocabulary matches, the *whole word* becomes the unknown token `[UNK]`, including the part that had already matched. "Playful" becomes `[UNK]` here, because no piece begins with `##f`. The greedy rule never goes back to try a shorter piece. With the vocabulary `a`, `ab`, `##bc`, the word "abc" matches `ab` first, finds no `##c`, and becomes `[UNK]`, although `a ##bc` was possible. Real vocabularies include the single characters of their alphabet, which prevents this failure for ordinary words. A character outside that alphabet, such as an emoji, still loses the whole word. Byte-level BPE does not have this problem, since every byte is in the vocabulary.

### Consequences of tokenization

Tokenization is not neutral. Numbers split into irregular chunks ("2023" may be one token, "2024" two), which hurts arithmetic; many models split digits individually for this reason. Languages underrepresented in the tokenizer's training data are split into many more tokens per word, which increases cost per character and reduces effective context length for those languages, and can lower quality. Character-level tasks (counting letters, spelling, reversing words) are hard for a model that never sees characters. Leading spaces, capitalization, and Unicode normalization create near-duplicate tokens. Glitch tokens, tokens present in the vocabulary but nearly absent from training data, can produce erratic behaviour. Tokenizer changes require retraining the embedding and output layers, and evaluation numbers such as perplexity or "tokens per second" must be interpreted with the tokenizer in mind.

## Word embeddings

### The idea and the objective

The distributional hypothesis, summarized as "you shall know a word by the company it keeps" (Firth), motivates representing words by their contexts. Word2vec (Mikolov et al., 2013) learns embeddings by predicting context words from a centre word (skip-gram) or the reverse (CBOW). Skip-gram with negative sampling maximizes, for observed (word, context) pairs and $k$ sampled negative contexts,

```math
\log\sigma(v_c^\top u_w)+\sum_{i=1}^k\log\sigma(-v_{n_i}^\top u_w),
```

a binary classification of real versus random pairs; negatives are drawn from the unigram distribution raised to the $\frac34$ power, which upweights rare words. Levy and Goldberg (2014) showed that this objective implicitly factorizes a shifted pointwise mutual information matrix, $u_w^\top v_c\approx\mathrm{PMI}(w,c)-\log k$, connecting it to classical count-based methods; GloVe factorizes log co-occurrence counts directly. The subsections below derive these statements.

Embeddings capture similarity and some analogies through vector arithmetic, but they assign one vector per word type, conflating senses ("bank" of a river and of money), and encode biases present in the training text. Contextual embeddings from language models (ELMo, BERT, GPT) give each token occurrence a representation depending on its context, which resolved the sense problem and became the basis of modern NLP.

### Why negative sampling is needed

Each word has two vectors of dimension $d$: $u_w$ is used when it is the centre word, and $v_c$ when it is a context word. In the sentence "the black cat sat down" with a window of one, the centre "cat" gives two training pairs, (cat, black) and (cat, sat). **Skip-gram** predicts each context word from the centre. **CBOW** (continuous bag of words) averages the context vectors and predicts the centre from the average. CBOW makes one prediction per position and is faster. Skip-gram makes one per pair, which gives rare centre words more updates and tends to serve them better.

The direct objective for skip-gram is a softmax over the vocabulary:

```math
p(c\mid w)=\frac{e^{u_w^\top v_c}}{\sum_{j=1}^V e^{u_w^\top v_j}}.
```

The denominator needs one dot product per vocabulary word. With $V=100{,}000$ and $d=300$ that is 30 million multiplications for a single training pair, and the gradient changes all 100,000 context vectors. Negative sampling replaces the question "which of the $V$ words is the context?" by "is this pair real or random?". With $k=5$ random words, one pair needs 6 dot products, or 1,800 multiplications.

### One gradient step by hand

Write the loss to minimize for one real context $c$ and one negative word $n$ as

```math
L=-\log\sigma(u^\top v_c)-\log\sigma(-u^\top v_n),\qquad \sigma(s)=\frac1{1+e^{-s}}.
```

The derivative of $-\log\sigma(s)$ is $\sigma(s)-1$, and the derivative of $-\log\sigma(-s)$ is $\sigma(s)$. The chain rule gives

```math
\frac{\partial L}{\partial u}=(\sigma(u^\top v_c)-1)\thinspace v_c+\sigma(u^\top v_n)\thinspace v_n.
```

Both coefficients have the form "predicted probability minus label", with label 1 for the real pair and 0 for the random one, exactly as in logistic regression (Chapter 7).

Let $u=(1,0)$, $v_c=(0.5,1)$ and $v_n=(1,-1)$. The scores are $0.5$ and $1$, so $\sigma(0.5)=0.622$ and $\sigma(1)=0.731$. The model gives the random pair a higher probability than the real one. The loss is $0.474+1.313=1.787$. The gradient is

```math
-0.378\thinspace(0.5,1)+0.731\thinspace(1,-1)=(0.542,-1.109).
```

A step with learning rate $0.1$ moves $u$ to $(0.946,0.111)$. The real score rises to $0.584$, the random one falls to $0.835$, and the loss falls to $1.639$. The vector moved towards its real context and away from the random word. In training, $v_c$ and $v_n$ are updated at the same time.

### What the optimum means

Consider one pair $(w,c)$ in isolation and let $x=u_w^\top v_c$. Suppose the pair occurs $\ell=20$ times in a corpus with $D=10{,}000$ pairs, $w$ occurs in 100 pairs, $c$ occurs in 50, and $k=5$ negatives are drawn from the plain unigram distribution. The pair then appears as a *negative* about $m=k\cdot100\cdot50/10{,}000=2.5$ times. Its share of the objective is $\ell\log\sigma(x)+m\log\sigma(-x)$. The derivative is $\ell(1-\sigma(x))-m\sigma(x)$, and it is zero when

```math
\sigma(x)=\frac{\ell}{\ell+m}=\frac{20}{22.5}=0.889,\qquad x=\log\frac{\ell}{m}=\log 8=2.079.
```

So the classifier learns the fraction of times this pair was real. Now read the same number in another way. If $w$ and $c$ were independent, we would expect $100\cdot50/10{,}000=0.5$ occurrences. We saw 20, which is 40 times more. The logarithm of that ratio is the **pointwise mutual information**, $\mathrm{PMI}=\log40=3.689$, and $x=\log40-\log5=\mathrm{PMI}-\log k$. Exercise 33.3 writes this for general counts.

Two conditions are hidden in this result. Each pair was given its own free $x$, which is possible only if $d$ is large enough. With a small $d$ the embeddings give a weighted low-rank approximation. Also, the negatives came from the plain unigram distribution. With the $\frac34$ power used in practice, the context probability inside the PMI is replaced by the smoothed one. The effect of the power is easy to see on two words with frequencies $0.9$ and $0.1$: it gives $0.924$ and $0.178$, and after normalization $0.839$ and $0.161$, so the rare word is drawn more often.

Word2vec also **subsamples** very frequent words. A word with corpus frequency $f$ is kept with probability $\min(1,\sqrt{t/f})$, with $t$ around $10^{-5}$. A word such as "the" with $f=0.05$ is kept only 1.4 percent of the time. Pairs with "the" say little about a word's meaning, and removing them saves a large part of the work.

### GloVe

GloVe starts from the full co-occurrence table. Let $X_{ij}$ be how often word $j$ occurs near word $i$. It fits

```math
J=\sum_{i,j:X_{ij}>0} f(X_{ij})\left(u_i^\top v_j+a_i+b_j-\log X_{ij}\right)^2,
\qquad f(x)=\min\left(1,(x/100)^{3/4}\right).
```

The biases $a_i$ and $b_j$ absorb how frequent each word is by itself, so the dot product is left to explain the association, much like PMI. The weight $f$ gives a pair seen 10 times the weight $0.178$ and stops growing at 100, so noisy rare counts and very frequent words do not dominate. Pairs with $X_{ij}=0$ are left out, because $\log0$ is not defined. That omission has a cost: GloVe receives no direct signal that two words *never* occur together, while negative sampling does.

## Sequence tagging and sequence-to-sequence

Part-of-speech tagging and named-entity recognition assign a label to each token. Entity spans are encoded with BIO tags (beginning, inside, outside), and structured models enforce valid tag sequences: a conditional random field over the tag sequence, decoded with the Viterbi algorithm, adds transition scores so that, for example, `I-PER` cannot follow `O` (Chapter 48). With subword tokenization, labels must be aligned to subword pieces, commonly by labelling only the first piece of each word. Evaluation is at the span level (exact match of entity boundaries and type), not per token.

Sequence-to-sequence models map an input sequence to an output sequence of different length with an encoder and decoder (Chapter 15), trained with teacher forcing; translation, summarization, and question answering were the classic applications.

## Applied NLP tasks: sentiment, named entities and transfer learning before large language models

Applied-science interviews, Amazon's in particular, still ask about the tasks and methods that came before instruction-tuned language models: sentiment analysis of reviews, named-entity recognition (NER) and attribute extraction for product catalogues, and the transfer-learning recipes (ELMo, ULMFiT, BERT fine-tuning) that made pretrained models standard. The questions test whether the candidate can formulate the task, evaluate it correctly, and say what a simple model gets wrong.

### Sentiment analysis

**Formulations.** Document-level sentiment assigns one polarity (or a star rating) to a whole review; sentence-level sentiment does so per sentence; **aspect-based sentiment analysis** (ABSA) first extracts aspects ("battery", "delivery") and then a polarity for each, which is what a product team usually needs, because a three-star review is often five stars for the product and one for the courier. Labels are commonly derived from star ratings, which is cheap but noisy: three-star reviews are ambiguous, ratings mix product and service, and the class distribution is skewed towards five stars. Report macro-averaged F1 or per-class recall, not accuracy alone.

**Methods, in historical order.** Lexicon methods sum word polarities from a dictionary, with rules for negation, intensifiers and punctuation (VADER; Hutto and Gilbert, 2014); they need no training data and are transparent, but miss domain-specific polarity ("unpredictable" is good for a film plot, bad for a car's steering). Linear models on n-grams are strong baselines: naive Bayes features inside an SVM (NB-SVM; Wang and Manning, 2012) were competitive on review datasets until neural models. Sequence models (recursive networks over parse trees, Socher et al., 2013; LSTMs) handle composition and negation scope, and fine-tuned pretrained encoders (below) became the standard. Today a zero- or few-shot prompted LLM is a quick baseline and a labelling aid, but a fine-tuned small encoder is usually cheaper and better calibrated at scale.

**What goes wrong.** *Negation and scope*: a unigram model cannot represent that "not good" is negative, because the feature "good" has one weight; bigrams fix the simplest cases but not long-range scope ("I wouldn't say the battery is good"). *Domain shift*: a model trained on book reviews loses accuracy on kitchen appliances (Blitzer, Dredze and Pereira, 2007, built a benchmark on exactly this), so evaluate per category and monitor drift. *Sarcasm, comparisons and mixed reviews* need context or aspects. *Spurious features*: product names, review length or reviewer identity can predict the label in the training data; check with counterfactual edits (change only the polarity word) and slices.

### Named-entity recognition

**Task and encoding.** NER marks spans of text that refer to entities of given types: persons, organisations and locations in CoNLL-2003; brands, product types, sizes and colours in product titles. It is cast as token classification with a tagging scheme: **BIO** (B-X begins an entity of type X, I-X continues it, O is outside) or **BIOES**, which adds E (end) and S (single-token) tags so that boundaries are explicit and transitions more informative. Nested entities ("[[Bank of [America]_LOC]_ORG") cannot be encoded by one tag per token; they need span-based models that score every candidate span, layered taggers, or generative extraction.

**Models.** Feature-based HMMs, maximum-entropy Markov models and linear-chain CRFs (Chapter 48) used word shape, affixes, capitalisation and gazetteer features. The BiLSTM-CRF (Lample et al., 2016) learned features with a bidirectional LSTM over word and character embeddings and kept a CRF output layer, whose transition scores forbid invalid sequences such as O followed by I-PER. Fine-tuned Transformer encoders (BERT with a token-classification head) became the default; with subword tokenization, the label is usually predicted on the first subword of each word and the others are ignored in the loss. A CRF on top of a strong encoder adds little accuracy but guarantees valid tag sequences. For product catalogues, attribute-value extraction from titles and descriptions (for example OpenTag; Zheng et al., KDD 2018, from Amazon) is NER with open-ended attribute values, often trained with distant supervision from existing structured catalogue fields, which gives many but noisy labels.

**Evaluation.** The standard metric is entity-level precision, recall and F1 with exact match of both boundaries and type (the CoNLL `conlleval` convention, implemented in the `seqeval` library). Token accuracy is misleading because most tokens are O: a tagger that predicts O everywhere has high token accuracy and zero entity recall. Partial-match schemes (MUC; SemEval-2013 Task 9) give credit for overlapping spans and separate boundary errors from type errors, which is useful for error analysis. NER is distinct from **entity linking**, which maps a recognised mention to an entry in a knowledge base ("Paris" to the city or to a person).

### Transfer learning: ELMo, ULMFiT and the fine-tuning recipe

Before 2018, transfer in NLP mostly meant initialising the first layer with word2vec or GloVe vectors (above), which give one vector per word type regardless of context. Three papers in 2018 transferred whole pretrained language models. **ELMo** (Peters et al., 2018) trained forward and backward LSTM language models and gave each downstream task a learned, task-specific weighted sum of their layers' hidden states as contextual features, keeping the language model frozen. **ULMFiT** (Howard and Ruder, 2018) fine-tuned the whole language model instead, and showed that fine-tuning needs specific care to avoid forgetting what pretraining learned. **GPT** (Radford et al., 2018) and then **BERT** (Devlin et al., 2019) applied the same pretrain-then-fine-tune approach to Transformers.

ULMFiT has three stages. (1) Pretrain a three-layer LSTM language model (AWD-LSTM, with heavy dropout regularisation) on a general corpus, Wikitext-103 with about 103 million words. (2) Fine-tune the language model on the *unlabelled* text of the target domain, because the target distribution differs from Wikipedia. (3) Add a classifier head (pooling of the last hidden states: the last state, max-pooling and mean-pooling concatenated) and fine-tune on the labelled data. Three devices control stages 2 and 3:

- **Discriminative fine-tuning**: each layer $l$ has its own learning rate, $\eta^{l-1}=\eta^l/2.6$, so lower layers, which encode general features, change less than upper layers. Modern practice for Transformers calls this layer-wise learning-rate decay, with a factor such as 0.9–0.95 per layer.
- **Slanted triangular learning rates**: a short linear warm-up to $\eta_{\max}$ over the first 10% of steps and a long linear decay, so the model first moves quickly to a suitable region and then refines. This is the warm-up-plus-decay schedule now used for nearly all Transformer fine-tuning.
- **Gradual unfreezing**: train only the head for one epoch, then also unfreeze the top layer, and so on, so that the randomly initialised head does not send large, noisy gradients into the pretrained layers.

Howard and Ruder reported error reductions of 18–24% on most of six text-classification datasets relative to the previous state of the art, and that with 100 labelled examples (plus target-domain language-model fine-tuning on unlabelled text) ULMFiT matched training from scratch on many times more labelled data. The ablations attributed the gains to the target-domain language-model fine-tuning and to the three devices. For BERT-style models, later studies found that fine-tuning on small datasets is unstable across random seeds, mostly because of optimisation problems early in training (vanishing gradients with the original optimiser settings), and that longer training with bias correction in Adam and warm-up removes much of the instability (Mosbach, Andriushchenko and Klakow, 2021). This is the modern form of ULMFiT's lesson: a small fine-tuning set needs a careful schedule.

### Laboratory: entity-level evaluation, negation, and the ULMFiT schedule

The first block implements BIO decoding with the CoNLL convention (an I-X that does not continue an X entity starts a new one) and entity-level precision, recall and F1, and compares them with token accuracy.

```python
import numpy as np
# Laboratory 1: entity-level evaluation of BIO tags (CoNLL convention) versus token accuracy.
def bio_spans(tags):
    """Return the set of (start, end, type) entities in a BIO sequence; end is exclusive.
    CoNLL convention: an I-X that does not continue an X entity starts a new entity."""
    spans, start, typ = [], None, None
    for i, t in enumerate(list(tags) + ["O"]):
        boundary = t == "O" or t.startswith("B-") or (t.startswith("I-") and t[2:] != typ)
        if boundary and start is not None:
            spans.append((start, i, typ)); start, typ = None, None
        if t.startswith("B-") or (t.startswith("I-") and start is None):
            start, typ = i, t[2:]
    return set(spans)

def entity_prf(gold_seqs, pred_seqs):
    tp = fp = fn = 0
    for g, p in zip(gold_seqs, pred_seqs):
        G, P = bio_spans(g), bio_spans(p)
        tp += len(G & P); fp += len(P - G); fn += len(G - P)
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    return prec, rec, 2 * prec * rec / max(prec + rec, 1e-12)

gold = ["B-ORG I-ORG I-ORG O O B-PER I-PER O B-LOC O".split(),
        "O B-PRODUCT I-PRODUCT O O O B-ORG O".split()]
pred = ["B-ORG I-ORG O O O B-PER I-PER O B-ORG O".split(),      # truncated ORG, wrong type for LOC
        "O B-PRODUCT I-PRODUCT O O O B-ORG O".split()]
tok_acc = np.mean([g == p for G, P in zip(gold, pred) for g, p in zip(G, P)])
print(f"token accuracy {tok_acc:.3f}; entity precision/recall/F1 = {tuple(round(x, 3) for x in entity_prf(gold, pred))}")
assert bio_spans("I-PER I-PER O".split()) == {(0, 2, "PER")}    # a leading I- starts an entity
assert bio_spans("B-PER I-LOC".split()) == {(0, 1, "PER"), (1, 2, "LOC")}
# An all-O tagger: high token accuracy, zero entity recall.
all_o = [["O"] * len(g) for g in gold]
print(f"all-O tagger: token accuracy {np.mean([t == 'O' for g in gold for t in g]):.3f}, entity F1 {entity_prf(gold, all_o)[2]:.3f}")
```

In the two example sentences, the prediction truncates the organisation and gives the location the wrong type; 8 of 10 tokens in the first sentence and all 8 in the second are right, so token accuracy is 0.889, but only three of the five gold entities are found exactly and two of the five predicted entities are wrong, so entity precision, recall and F1 are all 0.600. The tagger that predicts O everywhere has token accuracy 0.500 even in these entity-dense sentences and entity F1 0.000; in a real corpus, where most tokens are O, its token accuracy would be much higher.

The second block trains logistic regression on synthetic reviews in which 30% of sentences negate the polarity word.

```python
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
# Laboratory 2: why unigram bag-of-words sentiment models fail on negation, and what bigrams buy.
sa_rng = np.random.default_rng(3302)
sa_pos, sa_neg = ["good", "great", "excellent", "sturdy", "fast"], ["bad", "poor", "broken", "flimsy", "slow"]
sa_items = ["charger", "case", "blender", "lamp", "kettle"]
def sa_review(label, negate, rng):
    w = rng.choice(sa_pos if label != negate else sa_neg)         # a negated word has the opposite polarity
    return f"the {rng.choice(sa_items)} is {'not ' if negate else ''}{w}", label
def sa_corpus(n, p_neg, rng):
    rows = [sa_review(int(rng.random() < 0.5), bool(rng.random() < p_neg), rng) for _ in range(n)]
    return [r[0] for r in rows], np.array([r[1] for r in rows])
sa_Xtr, sa_ytr = sa_corpus(2000, 0.3, sa_rng); sa_Xte, sa_yte = sa_corpus(1000, 0.3, sa_rng)
sa_negtest = [s for s in sa_Xte if " not " in s]; sa_negy = sa_yte[[" not " in s for s in sa_Xte]]
for ngram in [(1, 1), (1, 2)]:
    vec = CountVectorizer(ngram_range=ngram, token_pattern=r"\b\w+\b")
    clf = LogisticRegression(max_iter=1000).fit(vec.fit_transform(sa_Xtr), sa_ytr)
    print(f"n-grams {ngram}: test accuracy {clf.score(vec.transform(sa_Xte), sa_yte):.3f}, "
          f"on negated reviews {clf.score(vec.transform(sa_negtest), sa_negy):.3f}")
```

With unigram features, test accuracy is 0.686 and accuracy on the negated reviews is 0.000: the model can only learn that "good" is positive, so every negated review is misclassified; "not" occurs equally often in both classes and carries no signal on its own. Adding bigrams makes "not good" a feature with its own weight and gives accuracy 1.000 here. The data were constructed so that negation always immediately precedes the polarity word; in real text, negation scope varies, which is why sequence models and pretrained encoders, not n-grams, are the practical fix.

The third block writes the three ULMFiT devices as reusable PyTorch utilities and checks them.

```python
import math, torch, torch.nn as nn
# Laboratory 3: the three ULMFiT fine-tuning devices as code, with checks of what each does.
def stlr(t, T, lr_max, cut_frac=0.1, ratio=32):
    """Slanted triangular learning rate (Howard and Ruder, 2018): short linear warm-up, long linear decay."""
    cut = math.floor(T * cut_frac)
    p = t / cut if t < cut else 1 - (t - cut) / (cut * (1 / cut_frac - 1))
    return lr_max * (1 + p * (ratio - 1)) / ratio

def discriminative_groups(layers, lr_top, factor=2.6):
    """One optimiser parameter group per layer; each layer below the top gets lr divided by `factor`."""
    n = len(layers)
    return [{"params": list(layer.parameters()), "lr": lr_top / factor ** (n - 1 - i)} for i, layer in enumerate(layers)]

def gradual_unfreeze(layers, epoch):
    """Epoch 0 trains only the top layer, epoch 1 the top two, and so on."""
    n = len(layers)
    for i, layer in enumerate(layers):
        for p in layer.parameters():
            p.requires_grad_(i >= n - 1 - epoch)

T = 1000
sched = [stlr(t, T, 0.01) for t in range(T + 1)]
print(f"STLR: start {sched[0]:.5f}, peak {max(sched):.5f} at step {sched.index(max(sched))}, end {sched[-1]:.5f}")
torch.manual_seed(3303)
ul_layers = nn.ModuleList([nn.Embedding(100, 16), nn.LSTM(16, 16, batch_first=True), nn.LSTM(16, 16, batch_first=True), nn.Linear(16, 2)])
groups = discriminative_groups(ul_layers, 1e-2)
print("per-layer learning rates:", [f"{g['lr']:.2e}" for g in groups])
for epoch in range(4):
    gradual_unfreeze(ul_layers, epoch)
    print(f"epoch {epoch}: trainable layers", [i for i, l in enumerate(ul_layers) if all(p.requires_grad for p in l.parameters())])
assert abs(max(sched) - 0.01) < 1e-12 and abs(sched[0] - 0.01 / 32) < 1e-12
```

For 1,000 steps and $\eta_{\max}=0.01$, the slanted triangular schedule starts at $0.01/32=0.00031$, peaks at step 100 and decays back to 0.00031. With a factor of 2.6 over four layers, the embedding layer's learning rate is $0.01/2.6^3=5.69\times10^{-4}$, about 18 times smaller than the head's, and gradual unfreezing makes one more layer trainable per epoch. In practice, pass `discriminative_groups(...)` to the optimiser and call `gradual_unfreeze(layers, epoch)` at the start of each epoch.

## The three Transformer families

**Encoder-only models** (BERT, RoBERTa) use bidirectional self-attention and are pretrained with masked language modelling (Chapter 25). Every token sees the whole input, which makes them strong encoders for classification, tagging, retrieval, and reranking, and efficient for those tasks because one forward pass gives representations for all tokens. They do not define a normalized sequence likelihood and are not natural generators.

**Decoder-only models** (GPT and nearly all current LLMs) use causal self-attention and next-token prediction. Every position provides a training target, generation is natural, and in-context learning emerges with scale; a single model handles understanding and generation through prompting. Their dominance comes from the simplicity and density of the objective, the efficiency of KV-cached generation, and the uniformity of treating every task as text continuation.

**Encoder-decoder models** (the original Transformer, T5, BART) encode the input bidirectionally and decode the output causally with cross-attention. They suit tasks with a distinct input and output, such as translation and summarization; T5 cast every NLP task as text-to-text with span-corruption pretraining. A prefix language model is a decoder with bidirectional attention over a prefix and causal attention after it, interpolating between the two designs.

## Decoding

### The main policies

A trained language model defines $p(y_t\mid y_{< t},x)$; generating text requires a decoding policy. The model is the same whatever the policy: a model is generative because it defines a distribution over sequences, regardless of whether it is decoded greedily.

**Greedy decoding** picks $\arg\max_yp(y\mid\cdot)$ at each step. It is deterministic and cheap but does not find the most probable sequence: a locally best token can lead to poor continuations. If $P(A)=0.51$ with best continuation probability 0.5, while $P(B)=0.49$ with best continuation 0.99, greedy yields $A$ with joint probability 0.255, while $B$ followed by its continuation has 0.485.

**Beam search** keeps the $k$ highest-scoring partial sequences, extends each by every token, and retains the best $k$ by cumulative log-probability. It often finds higher-probability sequences than greedy, but pruning means there is no general guarantee of monotonic final score with beam width, and it was standard in machine translation, where outputs are constrained by the input. Because log-probabilities are negative and accumulate, raw scores favour short sequences, so beam search uses length normalization, dividing the score by $|y|^\alpha$ with $\alpha$ between 0.6 and 1. Larger beams can produce worse outputs (the "beam search curse"), because the highest-probability sequences under the model can be degenerate: short, generic, or repetitive. For open-ended generation, the most probable text is not the best text; human text lies in the typical set rather than at the mode (Chapter 22), and maximization produces repetition loops.

**Sampling** draws $y_t\sim p(\cdot\mid y_{< t})$, producing diverse and human-like text but risking incoherent choices from the long tail of low-probability tokens, whose total mass over a 100,000-token vocabulary can be substantial.

**Temperature** rescales logits, $p_i\propto e^{z_i/T}$: $T<1$ sharpens toward the mode, $T>1$ flattens (Chapter 3). **Top-$`k`$ sampling** keeps only the $k$ most probable tokens and renormalizes. A fixed $k$ is too many when the distribution is peaked (admitting junk) and too few when it is flat (cutting plausible options). **Top-$`p`$ (nucleus) sampling** (Holtzman et al., 2020) keeps the smallest set of most probable tokens whose cumulative probability reaches $p$ (typically 0.9 to 0.95), so the candidate set adapts to the distribution's shape. **Min-$`p`$ sampling** keeps tokens whose probability is at least a fraction of the top token's. These methods change the decoding distribution; lowering temperature sharpens a fixed-logit distribution, but raising it increases entropy. Truncation controls support, and its quality effect is task dependent. **Repetition and frequency penalties** down-weight tokens that have already appeared, a heuristic remedy for loops.

### One distribution through every sampling rule

Suppose the model's next-token probabilities, sorted, are $(0.5,0.2,0.15,0.1,0.05)$ for the tokens A, B, C, D and E.

*Temperature.* Let $T=0.5$. Dividing logits by $T$ is the same as raising each probability to the power $1/T$ and normalizing again. Here the power is 2. The squares are $0.25,0.04,0.0225,0.01,0.0025$, with sum $0.325$. The new probabilities are $0.769,0.123,0.069,0.031,0.008$. The order is unchanged and no token is removed.

*Top-k.* Let $k=2$. Keep A and B, whose sum is $0.7$, and divide by it: $0.714$ and $0.286$.

*Top-p.* Let $p=0.8$. The cumulative sums are $0.5$, $0.7$, $0.85$. The first one that reaches $0.8$ is the third, so A, B and C are kept. The token that crosses the threshold is included. Dividing by $0.85$ gives $0.588,0.235,0.176$.

*Min-p.* Let the fraction be 0.15. The threshold is $0.15\cdot0.5=0.075$. A, B, C and D pass, E does not.

**The order of the operations matters.** Libraries usually apply the temperature first. After $T=0.5$ the cumulative sums are $0.769$ and $0.892$, so top-p with $p=0.8$ now keeps two tokens and not three. Two systems with the same settings but a different order sample from different distributions.

**Repetition penalties.** Let $z_i$ be the logit of a token that has already appeared $n_i$ times. The multiplicative penalty with parameter $\theta>1$ (popularized by the CTRL model; Keskar et al., 2019) is usually implemented as

```math
z_i\leftarrow\begin{cases}z_i/\theta,&z_i>0,\\ z_i\theta,&z_i\le0.\end{cases}
```

With $\theta=1.2$, a logit of $2$ becomes $1.667$ and a logit of $-1$ becomes $-1.2$. The two cases are needed because dividing a negative logit by $1.2$ would *raise* it. The additive form subtracts $\alpha_{\mathrm f}n_i+\alpha_{\mathrm p}$ from the logit of every token with $n_i\ge1$. The first term is the frequency penalty, which grows with each repetition. The second is the presence penalty, which is paid once. All of them also punish repetitions that are correct, such as brackets in code, a name in a biography, or the word "the". For this reason code generation normally runs without them.

### Length normalization by hand

A beam search has two finished hypotheses. The first has two tokens with log-probabilities $-0.5$ and $-0.7$, a total of $-1.2$. The second has four tokens with $-0.4$ each, a total of $-1.6$. The raw score prefers the short one, although every token of the long one is more probable.

Dividing by $|y|^\alpha$ with $\alpha=1$ gives the averages $-0.6$ and $-0.4$, and the long one wins. With $\alpha=0.6$ the divisors are $2^{0.6}=1.516$ and $4^{0.6}=2.297$, and the scores are $-0.792$ and $-0.696$, so the long one still wins. The two are equal when $1.2/2^\alpha=1.6/4^\alpha$, which means $2^\alpha=4/3$ and $\alpha=0.415$. Below this value the short hypothesis is returned. The parameter $\alpha$ is therefore a preference about length, and it has to be tuned on held-out data with the metric that matters.

### Constraints and reinforcement learning

**Constrained and structured decoding** masks tokens that would violate a constraint, such as a JSON schema, a grammar, or a list of allowed outputs, by setting their logits to $-\infty$ before sampling; with a correct tokenizer-aware grammar state, permitted EOS transitions and a complete terminating generation, accepted outputs satisfy the implemented grammar. Truncation, parser mismatches and semantic constraints require separate checks. Because constraints are applied to the model's own distribution, they can distort it if the constraint is strongly at odds with what the model would produce, which is why models are also trained to produce structured outputs.

**Decoding and RL.** In RL fine-tuning, the sampling policy defines the action distribution: the log-probabilities used in policy-gradient ratios must correspond to the distribution actually sampled from, so sampling with temperature, top-$`p`$, or penalties during rollouts creates a mismatch with log-probabilities computed from the raw model unless handled consistently (Chapter 36). Speculative decoding accelerates sampling without changing the distribution (Chapter 44).

### Checking the worked examples

The next block recomputes the numbers used so far: TF-IDF, Kneser-Ney, perplexity, the two tokenizers, the embedding step and the decoding rules.

```python
import math
from collections import Counter
import numpy as np

# TF-IDF: cosine similarity before and after weighting.
s33_docs = [d.split() for d in ["the cat sat", "the dog sat", "the cat ran away"]]
s33_vocab = sorted({w for d in s33_docs for w in d})
s33_idf = {w: math.log(len(s33_docs) / sum(w in d for d in s33_docs)) for w in s33_vocab}
def s33_cos(a, b): return a @ b / np.linalg.norm(a) / np.linalg.norm(b)
s33_raw = np.array([[d.count(w) for w in s33_vocab] for d in s33_docs], float)
s33_w = s33_raw * np.array([s33_idf[w] for w in s33_vocab])
print("cosine, counts and TF-IDF:", round(s33_cos(*s33_raw[:2]), 3), round(s33_cos(*s33_w[:2]), 3))
assert abs(s33_cos(*s33_raw[:2]) - 2 / 3) < 1e-12 and abs(s33_cos(*s33_w[:2]) - 0.245) < 5e-4

# Interpolated Kneser-Ney on the table in the text.
s33_big = {("san", "francisco"): 6, ("reading", "glasses"): 1, ("new", "glasses"): 1,
           ("broken", "glasses"): 1, ("dark", "chocolate"): 3, ("dark", "night"): 1}
s33_words = sorted({w for _, w in s33_big})
def s33_cont(w): return sum(b == w for _, b in s33_big) / len(s33_big)
def s33_kn(w, h, d=0.75, low=s33_cont):
    total = sum(n for (a, _), n in s33_big.items() if a == h)
    types = sum(a == h for a, _ in s33_big)
    return max(s33_big.get((h, w), 0) - d, 0) / total + d * types / total * low(w)
s33_after = {w: s33_kn(w, "dark") for w in s33_words}
print("after 'dark':", s33_after)
assert np.allclose([s33_after[w] for w in ("chocolate", "night", "glasses", "francisco")], [.625, .125, .1875, .0625])
assert abs(sum(s33_after.values()) - 1) < 1e-12
s33_uni = Counter()
for (_, w), n in s33_big.items(): s33_uni[w] += n
def s33_freq(w): return s33_uni[w] / sum(s33_uni.values())
assert abs(s33_kn("francisco", "dark", low=s33_freq) - .173) < 5e-4
assert abs(s33_kn("glasses", "dark", low=s33_freq) - .087) < 5e-4

# Perplexity and bits per byte for two segmentations of a 10-byte text.
for probs, ppl in [([1/2, 1/4, 1/8, 1/4], 4), ([1/16, 1/16], 16)]:
    bits = -np.log2(probs)
    assert abs(2 ** bits.mean() - ppl) < 1e-12 and abs(bits.sum() / 10 - 0.8) < 1e-12

# BPE encoding by merge rank.
def s33_bpe(word, merges):
    rank = {pair: r for r, pair in enumerate(merges)}
    s = list(word)
    while len(s) > 1:
        i = min(range(len(s) - 1), key=lambda j: rank.get((s[j], s[j + 1]), math.inf))
        if (s[i], s[i + 1]) not in rank: break
        s[i:i + 2] = [s[i] + s[i + 1]]
    return s
assert s33_bpe("abc", [("b", "c"), ("a", "b")]) == ["a", "bc"]

# WordPiece: merge score, then greedy longest-match-first encoding.
s33_corpus = {"the": 10, "this": 4, "ten": 6, "quit": 2}
s33_sym, s33_pair = Counter(), Counter()
for word, n in s33_corpus.items():
    pieces = [word[0]] + ["##" + ch for ch in word[1:]]
    for a in pieces: s33_sym[a] += n
    for a, b in zip(pieces, pieces[1:]): s33_pair[a, b] += n
s33_score = {p: n / (s33_sym[p[0]] * s33_sym[p[1]]) for p, n in s33_pair.items()}
print("BPE merges", max(s33_pair, key=s33_pair.get), " WordPiece merges", max(s33_score, key=s33_score.get))
assert max(s33_pair, key=s33_pair.get) == ("t", "##h") and max(s33_score, key=s33_score.get) == ("q", "##u")
assert abs(s33_score["t", "##h"] - .05) < 1e-12 and abs(s33_score["##i", "##s"] - 1 / 6) < 1e-12

def s33_wordpiece(word, vocab):
    out, start = [], 0
    while start < len(word):
        for end in range(len(word), start, -1):
            piece = ("##" if start else "") + word[start:end]
            if piece in vocab: break
        else:
            return ["[UNK]"]                       # one failure loses the whole word
        out.append(piece); start = end
    return out
s33_v = {"play", "re", "##play", "##ing", "##in", "##g", "##s"}
assert s33_wordpiece("replaying", s33_v) == ["re", "##play", "##ing"]
assert s33_wordpiece("plays", s33_v) == ["play", "##s"] and s33_wordpiece("playful", s33_v) == ["[UNK]"]
assert s33_wordpiece("abc", {"a", "ab", "##bc"}) == ["[UNK]"]

# One negative-sampling step, checked against finite differences.
def s33_sig(s): return 1 / (1 + np.exp(-s))
s33_u, s33_vc, s33_vn = np.array([1., 0.]), np.array([.5, 1.]), np.array([1., -1.])
def s33_loss(u): return -np.log(s33_sig(u @ s33_vc)) - np.log(s33_sig(-u @ s33_vn))
s33_g = (s33_sig(s33_u @ s33_vc) - 1) * s33_vc + s33_sig(s33_u @ s33_vn) * s33_vn
s33_num = [(s33_loss(s33_u + e) - s33_loss(s33_u - e)) / 2e-5 for e in 1e-5 * np.eye(2)]
s33_new = s33_u - 0.1 * s33_g
print("gradient", s33_g.round(3), "loss", round(s33_loss(s33_u), 3), "->", round(s33_loss(s33_new), 3),
      "new u", s33_new.round(3), "scores", round(s33_new @ s33_vc, 3), round(s33_new @ s33_vn, 3))
assert np.allclose(s33_g, s33_num, atol=1e-8) and np.allclose(s33_g, [.542, -1.109], atol=6e-4)
assert abs(s33_loss(s33_u) - 1.787) < 6e-4 and abs(s33_loss(s33_new) - 1.639) < 6e-4

# The optimum for one pair: PMI minus log k.
s33_x = np.linspace(-5, 8, 130001)
s33_best = s33_x[np.argmax(20 * np.log(s33_sig(s33_x)) + 2.5 * np.log(s33_sig(-s33_x)))]
assert abs(s33_best - (math.log(40) - math.log(5))) < 2e-4 and abs(s33_sig(s33_best) - 8 / 9) < 1e-4
s33_pow = np.array([.9, .1]) ** .75
assert np.allclose(s33_pow / s33_pow.sum(), [.839, .161], atol=5e-4)
assert abs(math.sqrt(1e-5 / .05) - .0141) < 5e-5 and abs((10 / 100) ** .75 - .178) < 5e-4

# Sampling rules on one distribution, and length normalization.
s33_p = np.array([.5, .2, .15, .1, .05])
s33_cold = s33_p ** 2 / (s33_p ** 2).sum()
def s33_topp(p, mass): return int(np.searchsorted(np.cumsum(p), mass) + 1)
assert np.allclose(s33_cold, [.769, .123, .069, .031, .008], atol=6e-4)
assert np.allclose(s33_p[:2] / s33_p[:2].sum(), [.714, .286], atol=5e-4)
assert np.allclose(s33_p[:3] / s33_p[:3].sum(), [.588, .235, .176], atol=6e-4)
assert s33_topp(s33_p, .8) == 3 and s33_topp(s33_cold, .8) == 2 and (s33_p >= .15 * s33_p[0]).sum() == 4
s33_norm = lambda a: (-1.2 / 2 ** a, -1.6 / 4 ** a)
print("alpha 0.6:", np.round(s33_norm(.6), 3), "crossover", round(math.log2(4 / 3), 3))
assert s33_norm(0)[0] > s33_norm(0)[1] and s33_norm(.6)[0] < s33_norm(.6)[1]
assert np.isclose(*s33_norm(math.log2(4 / 3)))
```

## NLP data leakage and evaluation pitfalls

Text datasets are highly vulnerable to leakage. Near-duplicate documents (reposts, boilerplate, templated pages) can appear in both training and test splits, inflating scores; deduplication with MinHash or suffix-array exact-substring matching before splitting is standard. Splits by random sentence leak information when documents span both splits; split by document, author, or time. Benchmarks published on the web leak into pretraining data (contamination), which requires decontamination by n-gram overlap and evaluation on fresh or private test sets (Chapter 37). Annotation artifacts let models solve tasks from superficial cues (in natural language inference, the word "not" in a hypothesis correlates with contradiction), which hypothesis-only baselines expose.

## From a token objective to a probability model of text

### The chain rule needs a termination convention

A decoder supplies normalized next-token distributions. For a complete response $y_1,\ldots,y_T$ followed by EOS, its probability is the product of the token conditionals and the EOS conditional. Including EOS distinguishes a complete response from a prefix that could continue. If a model can avoid EOS forever with positive probability, the sum over finite completed strings is less than one; some probability mass belongs to infinite continuations. A fixed generation cap defines another stopping protocol and must be stated in evaluations of length and success.

Teacher forcing evaluates the conditionals on observed prefixes, so the sum of token cross-entropies is exactly the negative log-likelihood of the observed token sequence under the specified factorization. It is not an approximation that becomes a different objective merely because all positions run in parallel. The train/serve difference arises because generated prefixes at inference can differ from data prefixes, and errors can move the system into poorly learned contexts.

Minimizing population next-token log loss is a proper probability-estimation objective when the data distribution and conditioning are fixed and the model class is sufficient. It does not separately guarantee factual accuracy, useful interaction, tool correctness or safe behavior. Those properties depend on data, task definitions and post-training. Treating the next-token objective as useless because it is not a truth objective, or treating it as a proof of every downstream capability, are both overstatements.

### Token-weighted and example-weighted learning differ

For example $i$ with $T_i$ scored tokens, write its total loss $\ell_i$. Global token averaging minimizes $\sum_i\ell_i/\sum_iT_i$. Equal-example averaging minimizes $M^{-1}\sum_i\ell_i/T_i$. The first weights examples proportionally to scored length; the second gives each example the same total weight. Neither is a universally correct default for every fine-tuning dataset.

Take two responses with lengths one and nine, and per-token losses two and zero. Token averaging reports $0.2$; example averaging reports one. A change in response-length distribution can therefore move a reported loss without changing either per-example prediction behavior. Log both token counts and the reduction rule when comparing runs. A loss mask that excludes prompts changes $T_i$ to the number of valid response targets, not the visible context length.

Packing adds another choice: if one document's last token predicts the next document's first token, the objective contains a cross-document transition. EOS can mark the boundary but does not remove the transition or prevent attention to earlier documents. If the intended task is independent documents, define the boundary target and attention mask accordingly. If continuous-stream pretraining is intended, document that objective rather than calling the two protocols equivalent.

## Tokenization is part of the modeled sample space

### Canonical encodings and text marginals

Let an encoder map a text string $s$ to a canonical token sequence $e(s)$ and a decoder map token sequences back to text. The model probability of $e(s)$ is one token-path probability. If several token sequences decode to the same text, the full text marginal is

```math
p_{\text{text}}(s)=\sum_{z:\thinspace \mathrm{decode}(z)=s}p_{\text{tokens}}(z).
```

Common language-model evaluations score the canonical path, not this potentially expensive sum. That is a defensible protocol, but the distinction matters when calling probabilities "the probability of this text" or comparing tokenizers. EOS conventions and invalid byte/token sequences also belong to the definition.

Bits per byte converts a scored total negative log-likelihood into a common raw-byte denominator. It does not repair differing normalization, document boundaries, allowed conditioning or path-marginalization conventions. To compare two tokenizers, keep the original byte strings and scoring protocol fixed, then report total scored nats and bytes as well as the ratio. Per-token perplexity alone can fall simply because the tokenization changed.

For example, the same eight-byte text might use four tokens at one nat each in tokenizer A and two tokens at two nats each in tokenizer B. Their per-token perplexities differ, but both assign canonical-path loss four nats and have the same bits-per-byte value. A lower token count is an efficiency gain only after accounting for vocabulary-head cost, embedding memory, learning behavior and downstream quality.

### BPE merges, boundaries and reproducibility

A BPE tokenizer is defined by more than its vocabulary strings. Merge order, tie-breaking, pre-tokenization, normalization, byte mapping, added tokens and the handling of special tokens affect the output. Two systems can share a vocabulary file and still encode a prompt differently. A reproducibility test should compare token IDs on whitespace, Unicode combining characters, punctuation, source code, malformed or unsupported input conventions, and the chat-template boundary markers used in deployment.

Normalization can be lossy. Lowercasing, Unicode normalization or whitespace rewriting may intentionally identify different strings, but then exact reconstruction of the original bytes is no longer guaranteed by the tokenizer alone. Byte-level encoding avoids unknown byte values; it does not automatically avoid normalization losses introduced before bytes reach the merge algorithm. Likewise, a token can correspond to an incomplete UTF-8 fragment even when a completed decoded string is valid.

Encoding a prefix separately and then appending the encoding of a suffix need not equal encoding their concatenation. A merge may cross that boundary, unless pre-tokenization or explicit separators prevent it. Streaming applications need a stable incremental tokenization protocol or must retain enough trailing input to reconsider boundary merges. Cached token-prefix equality should be tested at the token level, not inferred from visibly identical substrings.

### Vocabulary size has two opposing costs

Larger vocabularies can reduce sequence length, which lowers attention interactions and the number of autoregressive steps for the same text. They also increase the input embedding and output-head matrices. With width $D$, each untied vocabulary matrix contributes $VD$ weights. The final projection for $T$ hidden states costs about $2TDV$ forward FLOPs. A tokenizer decision therefore changes both the sequence axis and the vocabulary axis of the model.

A matched-text comparison should use empirical token counts across relevant languages and domains. A vocabulary optimized on English prose may compress source code or another script poorly. A byte-complete vocabulary ensures representability, but the resulting fragmentation can still make optimization and serving less efficient for some users. The relevant units may be cost per answered request, per document or per byte, rather than cost per token alone.

## Smoothing as an explicit conservation-of-mass argument

For a bigram history $h$, absolute discounting removes $d$ from each observed continuation count, floored at zero. If $0< d<1$ and counts are integers, the removed probability mass is $dN_1^+(h,\cdot)/c(h)$, where $N_1^+$ counts distinct observed continuations. Assign this mass to a normalized lower-order distribution $p_0$:

```math
p(w\mid h)=\frac{\max(c(h,w)-d,0)}{c(h)}
+\frac{dN_1^+(h,\cdot)}{c(h)}p_0(w).
```

Summing over $w$ proves normalization: the discounted first term sums to one minus the removed mass, and the second returns exactly that mass. If the history was never seen, $c(h)=0$ and a separate backoff rule is necessary; the displayed formula is not defined there. Kneser-Ney changes the lower-order distribution to a continuation distribution rather than using raw unigram frequency.

For a history with counts $(3,1,0)$ and discount one half, the discounted probabilities are $(0.625,0.125,0)$ and the leftover mass is one quarter. With lower-order distribution $(0.2,0.3,0.5)$, the final distribution is $(0.675,0.2,0.125)$. A previously unseen continuation now has nonzero probability, and the sum remains one. This is a good small test for a smoothing implementation: verify both the new mass and the boundary case, not merely a lower held-out perplexity.

## Decoding defines a new policy

### Search does not optimize an unspecified notion of quality

Greedy decoding optimizes a local choice, while beam search approximates a sequence-score search. Neither procedure samples the model distribution. A wider beam is not a universal guarantee of better final sequence likelihood after intermediate pruning, and better likelihood is not a universal guarantee of more useful text. Length penalties, EOS handling and completed-beam retention alter the search objective further.

A fixed-length counterexample illustrates pruning. Let the first token choose A with probability $0.51$ or B with $0.49$. After A, ten continuations each have probability $0.1$; after B, two continuations each have probability $0.5$. Greedy follows A, then one of its children, giving prefix probability $0.051$. Beam width two retains the two B children at probability $0.245$ each and drops the greedy path. If A's chosen child then has a deterministic final token while each B child has 100 equally likely final tokens, greedy ends at $0.051$ while beam width two's best result is $0.00245$. The example is artificial, but disproves a claimed monotonic theorem.

For a response scored by average log-probability, maximizing that average is a different objective from maximizing its total probability. A stopping rule that compares incomplete and completed hypotheses must use compatible bounds or explicit heuristics. An interviewer may ask for a counterexample rather than another named beam-search variant; constructing a small probability tree makes the assumptions visible.

### Temperature has a derivable entropy effect

For fixed logits $z_i$ and temperature $T>0$, write $p_i(T)=e^{z_i/T}/Z(T)$. The entropy is $H(T)=\log Z(T)-\mathbb E_T[z]/T$. Differentiation gives

```math
\frac{dH}{dT}=\frac{\mathrm{Var}_T(z)}{T^3}\ge0.
```

Thus increasing temperature cannot decrease the entropy of this fixed-logit categorical distribution. The equality case has identical logits on the effective support. This does not say that a complete generated text becomes more semantically diverse in a monotonic way: later logits depend on previously sampled tokens, and an answer's meaning groups many different token paths.

Top-$`p`$ truncation then sorts probabilities and keeps the minimal prefix whose cumulative mass reaches the chosen threshold. Equality at a cumulative boundary matters. For probabilities $(0.5,0.3,0.2)$ and threshold $0.5$, retaining both the first and second token is not the minimal-prefix rule. Ties and numerical roundoff need a documented convention. Tests should include exact boundary probabilities, a threshold near one and a nearly deterministic distribution.

### Local grammar filtering is not global conditioning

A grammar-aware sampler masks next tokens that would make the current prefix invalid. This can guarantee membership in the implemented language for completed accepted outputs when token decoding, grammar transitions and EOS are handled correctly. It does not automatically sample the base model conditioned on eventual validity. That conditional distribution would weight each next token by the probability mass of all valid future completions from the resulting prefix.

For example, two currently legal tokens may lead to prefixes with very different probabilities of a valid finish. Renormalizing only over currently legal tokens ignores those different completion masses. A maximum-token cap can also leave a syntactically unfinished output, and syntactic validity does not establish factual or semantic correctness. The production contract needs a failure outcome for nontermination, budget exhaustion and empty allowed sets.

## Why speculative sampling can preserve a target distribution

Let $q$ be the proposal distribution and $p$ the intended target distribution at a fixed prefix. Draw a candidate $x\sim q$ and accept it with probability $\min(1,p(x)/q(x))$ on proposal-supported tokens. The unconditional accepted mass at $x$ is $\min(p(x),q(x))$. If rejected, sample from the normalized residual proportional to $`(p-q)_+`$. The total rejected mass equals the sum of that residual because both distributions sum to one. Therefore the final mass is

```math
\min(p(x),q(x))+(p(x)-q(x))_+=p(x).
```

The proof handles proposal zeros because a zero-probability proposal token is never sampled; target-only mass is supplied by the residual. If $p=q$, rejection never occurs and the zero residual is never needed. Implementations must avoid attempting to normalize that unused zero vector.

For $p=(0.5,0.3,0.2)$ and $q=(0.2,0.5,0.3)$, the accepted masses are $(0.2,0.3,0.2)$, whose sum is $0.7$. The rejection residual supplies mass $0.3$ to the first token, reproducing $p$ exactly. Deterministically replacing rejected candidates by the target argmax would not reproduce arbitrary target distributions.

In a multi-token proposal, the target conditionals must be computed at each proposed prefix, acceptance stops at the first rejection, and cache state after an accepted prefix must match the target model's state. A target distribution modified by temperature, grammar or truncation must be used consistently in the correction. Correctness applies to that intended distribution; it does not mean any arbitrary collection of sampler transformations can be mixed without recomputing the ratios.

Under the simplified assumption of independent equal acceptance probability $a$ for a proposal of length $\gamma$, an iteration that also emits a target correction or bonus token produces expected length $\sum_{j=0}^{\gamma}a^j$. Real acceptance varies with the prefix, so measure the actual distribution. Speed also depends on proposal cost, verification cost, cache work and batching. Acceptance rate alone is not a latency model.

### Executable probability and decoding checks

```python
# LLM-core derivation checks: loss weighting, smoothing, exact speculation.
def language_derivation_checks():
    import numpy as np
    token_average = (1*2+9*0)/10
    example_average = (2+0)/2
    assert token_average == .2 and example_average == 1
    counts = np.array([3.,1.,0.]); discount = .5
    continuation = np.array([.2,.3,.5])
    smoothed = np.maximum(counts-discount,0)/counts.sum()
    smoothed += discount*(counts>0).sum()/counts.sum()*continuation
    assert np.allclose(smoothed,[.675,.2,.125]) and np.isclose(smoothed.sum(),1)
    p = np.array([.5,.3,.2]); q = np.array([.2,.5,.3])
    accepted = np.minimum(p,q); residual = np.maximum(p-q,0)
    assert np.isclose(1-accepted.sum(),residual.sum())
    assert np.allclose(accepted+residual,p)
    # Directly enumerate output mass, not a noisy sampling approximation.
    acceptance = np.minimum(1,p/q)
    exact = q*acceptance + (1-(q*acceptance).sum())*residual/residual.sum()
    assert np.allclose(exact,p)
    keep = np.cumsum(p)-p < .5
    assert np.array_equal(keep,[True,False,False])
    nats, nbytes = 4., 8
    assert np.isclose((4*1)/(nbytes*np.log(2)), (2*2)/(nbytes*np.log(2)))
    print('Language model: token/example losses',token_average,example_average,
          'smoothed probabilities',smoothed,'speculative target',exact)
language_derivation_checks()
```

## Multi-token prediction

Standard pretraining predicts only the next token. Multi-token prediction (Gloeckle et al., 2024) attaches $n$ output heads to a shared trunk, where head $k$ predicts the token $k$ positions ahead, and sums their cross-entropy losses. Each position therefore supplies $n$ training signals instead of one, and the trunk is pushed to represent information about the next several tokens, which favours planning-like features. The reported effects depend on scale: small models were not helped or were slightly hurt, while billion-parameter-scale models improved on code-generation benchmarks, where predicting several tokens of a structured continuation is natural. The extra heads cost memory for their logits, so implementations run the heads' forward and backward passes sequentially, accumulating gradients into the trunk, rather than materializing all logit tensors at once.

DeepSeek-V3 uses a sequential variant: each additional module takes the previous module's representation together with the embedding of the next true token, which keeps the causal chain of predictions intact, and it is used mainly to densify the training signal. Both designs give a free draft model at inference. The extra heads propose the next few tokens, the main head verifies them in one forward pass, and accepted tokens are kept, as in speculative decoding (earlier in this chapter). With chained acceptance probabilities $a_1,a_2,\ldots$, one forward pass yields $1+a_1+a_1a_2+\cdots$ tokens on average; with three extra heads each accepted with probability 0.8 given the previous one, that is $1+0.8+0.64+0.512\approx2.95$ tokens, an upper bound on speed-up before accounting for the verification cost. Whether multi-token training improves a given model's quality must be tested at the target scale; its benefit is not uniform across tasks.

```python
# Multi-token prediction: expected tokens per verification step with chained acceptance.
def mtp_check():
    import numpy as np
    a = np.array([.8, .8, .8])
    expected = 1 + np.cumprod(a).sum()
    rng = np.random.default_rng(0)
    sims = 1 + np.cumprod(rng.uniform(size=(200000, 3)) < a, axis=1).sum(1)
    assert abs(expected - 2.952) < 1e-9 and abs(sims.mean() - expected) < .01
    print('Multi-token prediction: expected tokens per step', expected)
mtp_check()
```

## Cross-entropy as code length

The earlier sections treated cross-entropy as a loss and perplexity as its exponential. An expert is expected to explain *why* this is the right loss and what its value means, and the answer comes from information theory: a language model is a compressor, and its cross-entropy on a text is, to within two bits, the length of the shortest code it can produce for that text.

### Entropy, cross-entropy and the entropy rate

Let $X_{1:n}$ be text drawn from a source $P$ and let $Q$ be a model. The expected code length that a model-based code assigns, $\mathbb E_P[-\log_2Q(X_{1:n})]$, decomposes exactly as

```math
\mathbb E_P\big[-\log_2Q(X_{1:n})\big]=H(X_{1:n})+\mathrm{KL}\big(P_{1:n}\Vert Q_{1:n}\big),
```

where $H(X_{1:n})=\mathbb E_P[-\log_2P(X_{1:n})]$ is the entropy of the source. The proof is one line: add and subtract $\log_2P(X_{1:n})$ inside the expectation. Since the KL term is nonnegative and zero only when $Q=P$, the cross-entropy is minimised by the true distribution, which is the sense in which log loss is a *proper scoring rule*. The chain rule makes both terms sums of per-token conditional quantities, so the per-token training loss is the per-token share of this decomposition.

For a stationary source the per-symbol entropy $\frac1nH(X_{1:n})$ converges to the **entropy rate** $\mathcal H=\lim_{n\to\infty}H(X_n\mid X_{< n})$, the irreducible uncertainty per symbol once the whole past is known. The Shannon–McMillan–Breiman theorem (Cover and Thomas, 2006) strengthens this for stationary ergodic sources: $-\frac1n\log_2P(X_{1:n})\to\mathcal H$ almost surely, so a single long text already reveals the entropy rate. A model's per-symbol cross-entropy on a long held-out text therefore estimates $\mathcal H$ plus the model's per-symbol KL excess. Two consequences follow. A scaling law of the form $L(N)=E+AN^{-\alpha}$ (Chapter 12) is naturally read with $E$ as an estimate of the entropy rate of the data in the model's units, and the reducible part as the KL excess. And no model can reach a loss below the entropy rate, so a reported loss that falls below a careful estimate of $\mathcal H$ signals leakage between training and evaluation text.

### Arithmetic coding turns a model into a compressor

Arithmetic coding makes the code length concrete. Start with the interval $[0,1)$. To encode symbol $x_t$, split the current interval into subintervals proportional to $Q(\cdot\mid x_{< t})$ in a fixed symbol order and keep the subinterval of $x_t$. After $n$ symbols the interval has width exactly $w=Q(x_{1:n})$. Any number inside it identifies the text, given the model, because the decoder can replay the same splits. To make the code prefix-free, transmit the shortest binary fraction $m/2^k$ whose whole dyadic interval $[m/2^k,(m+1)/2^k)$ lies inside $[\mathrm{low},\mathrm{low}+w)$. Such an interval exists as soon as $2^{-k}\le w/2$, so

```math
-\log_2Q(x_{1:n})\le k\le\lceil-\log_2Q(x_{1:n})\rceil+1<-\log_2Q(x_{1:n})+2.
```

The lower bound holds because a dyadic interval of width $2^{-k}$ cannot fit inside an interval of width $w$ unless $2^{-k}\le w$. Prediction and compression are therefore the same problem: a model with cross-entropy $L$ bits per token compresses a long text to $L$ bits per token plus a constant. The laboratory implements the coder with exact rational arithmetic and a character bigram model: a 47-character test sentence has model log-loss 71.75 bits and is coded in 73 bits, inside the two-bit window, and decodes back to the original. Production coders use finite-precision integer intervals with renormalisation, which adds a small per-symbol overhead but keeps the same bound in practice.

Delétang et al. (2023) used this equivalence to evaluate pretrained models as general compressors and report, for example, that Chinchilla 70B compresses ImageNet patches to 43.4 percent and LibriSpeech samples to 16.4 percent of their raw size, better than PNG and FLAC. Rates of this kind do not charge for the decoder's parameters; a description-length argument that counts the model's own size changes the comparison for small datasets. The equivalence also gives a clean way to compare tokenizers: the code length of the raw bytes is tokenizer independent, which is why bits per byte is the right cross-tokenizer unit.

### Unseen events: Good–Turing and the missing mass

Smoothing exists because a sample never contains every event. Good (1953), developing an idea of Turing's, gave the classical estimate of how much probability the unseen events carry. Draw $n$ tokens independently from a distribution $p$ over a large vocabulary, and let $N_1$ be the number of types seen exactly once. The **missing mass** $M_0=\sum_ip_i\mathbf 1[\text{type }i\text{ unseen}]$ is estimated by

```math
\widehat M_0=\frac{N_1}{n}.
```

*Derivation.* $\mathbb E[M_0]=\sum_ip_i(1-p_i)^n$ and $\mathbb E[N_1]=\sum_inp_i(1-p_i)^{n-1}$, so

```math
\mathbb E\Big[\frac{N_1}n\Big]-\mathbb E[M_0]=\sum_ip_i^2(1-p_i)^{n-1}\le\max_ip_i(1-p_i)^{n-1}\sum_ip_i\le\frac1n,
```

since $u(1-u)^{n-1}\le1/n$ on $[0,1]$. The estimator is biased upward by at most $1/n$, whatever the distribution. McAllester and Schapire (2000) showed that it also concentrates. The laboratory draws 20,000 tokens from a Zipf distribution over 20,000 types with exponent 1.1: averaged over 200 samples, the true missing mass is 0.1349 and $N_1/n$ is 0.1349, the exact bias formula gives $2.94\times10^{-6}$, and the standard deviation of the estimation error across samples is 0.0031.

The same quantity reappears twice later in the book. It tells a smoothing method how much mass to reserve: absolute discounting and Kneser–Ney reserve $dN_1^+(h,\cdot)/c(h)$, and the Good–Turing view explains why a discount near one count is about right for singletons. And in Chapter 37 it gives a lower bound on hallucination: facts that appear once in training behave like the singletons here, and a calibrated generator cannot be accurate on the mass they represent.

## When an autoregressive model is a distribution over finite strings

At step $t$, an autoregressive model assigns some probability $h_t(x_{< t})$ to EOS, the token that ends the string. The mass still generating after $T$ steps is a sum over all length-$`T`$ prefixes with no EOS. To express that sum, define $q_t(a\mid x_{< t})$ as the model's next-token distribution conditioned on choosing a token other than EOS at that prefix. For each non-EOS token $a$, its original probability factors into $[1-h_t(x_{< t})]q_t(a\mid x_{< t})$. Multiplying along each prefix and summing gives

```math
\Pr(\text{no EOS in the first }T\text{ steps})
=\mathbb E_q\!\left[\prod_{t=1}^T(1-h_t(X_{< t}))\right].
```

The expectation draws a prefix one token at a time from the conditional continuation probabilities $q_t$. At a prefix where EOS has probability one, define any continuation rule, because the factor $1-h_t$ already makes that path's weight zero. A model is called **tight** if the mass still generating tends to zero as $T$ grows.

**Practice.** Suppose the first token is A with probability $0.6$ and B with probability $0.4$, and EOS is impossible on that first step. On the second step, its probability is $0.1$ after A and $0.9$ after B. The two survival factors on that step are $0.9$ and $0.1$. The mass still generating is $0.6\cdot0.9+0.4\cdot0.1=0.58$. Neither pathwise factor by itself answers the question.

Take first the simplest case, a hazard that does not depend on the prefix, $h_t=h(t)$. Then the survival probability is $\prod_{s=1}^{T}(1-h(s))$, and since $\log(1-h)\le-h$, it tends to zero whenever $\sum_th(t)=\infty$. Conversely, if $\sum_th(t)< \infty$ and every $h(t)<1$, the product converges to a positive number and mass leaks to infinite strings. Du et al. (2022) prove the general version: if the EOS probability at step $t$ is bounded below by $f(t)$ for every prefix, and $\sum_tf(t)$ diverges, the model is tight. A softmax output layer over a finite vocabulary with bounded logits gives EOS a probability bounded below by a positive constant, so Transformer language models with bounded hidden states are tight; the authors show that recurrent models whose hidden-state norm can grow fast enough need not be.

The laboratory computes three cases over $10^6$ steps. A constant hazard of 0.01 puts mass 1.000000 on finite strings. A hazard of $1/(t+1)^2$ has a convergent series and puts exactly one half there, because $\prod_{t\ge1}\big(1-\frac1{(t+1)^2}\big)=\frac12$; the other half is still generating at step $10^6$. The hazard $1/(t+1)$ is tight, but only barely: the survival probability after $T$ steps is $1/(T+1)$, so $10^{-6}$ of the mass is still running at the cap. A practical model is tight in this formal sense and yet can place noticeable mass on very long generations, which is why the generation cap, and how capped outputs are scored, belong to the definition of any evaluation of length or success.

## Tokenization as a statistical model

### The unigram language-model tokenizer, derived

Kudo’s unigram tokenizer treats segmentation as a latent variable. A vocabulary $\mathcal V$ of pieces carries probabilities $\theta_v$. For an observed string $s$, score each segmentation $z$ by the product of its pieces’ probabilities and sum the scores of every segmentation that spells $s$. This is a score for the fixed observed string in the segmentation objective.

```math
p_\theta(s)=\sum_{z:\thinspace\mathrm{concat}(z)=s}\ \prod_{v\in z}\theta_v.
```

The piece weights normalize the posterior *over segmentations of a given string* after dividing by $p_\theta(s)$ as defined above. They do not specify when to stop generating strings. For each fixed number of pieces $m$, the products sum to one over every length-$`m`$ piece sequence. Adding over all piece counts without a length distribution or a stopping probability adds one for every $m$. To use the pieces as a generative model of arbitrary finite strings, specify that extra rule.

The sum is computed by a forward recursion over the segmentation lattice, $\alpha_j=\sum_{i< j:\thinspace s_{i:j}\in\mathcal V}\alpha_i\theta_{s_{i:j}}$ with $\alpha_0=1$ and $p_\theta(s)=\alpha_{|s|}$, the same dynamic programme as for an HMM. Training uses expectation–maximisation. In the E-step a backward recursion $\beta_i$ gives the posterior expected count of each piece occurrence, $\alpha_i\theta_{s_{i:j}}\beta_j/\alpha_{|s|}$. In the M-step the probabilities are set to normalised expected counts. With a fixed vocabulary and exact updates, EM does not decrease the corpus objective. Vocabulary selection also prunes pieces, which changes the model class: pieces whose removal reduces the likelihood least are dropped until the target size is reached, always keeping single characters so that every string remains representable. Encoding uses the **Viterbi** segmentation, the maximum-probability path through the lattice, and subword regularisation samples segmentations from the posterior instead.

The laboratory runs this on the toy corpus of the BPE example, seeded with all substrings of up to four characters. The log-likelihood rises monotonically from $-123.39$ to $-61.26$ over six iterations with pruning to 28 pieces, and the Viterbi segmentations of the unseen words are `low|est` and `new|er`. BPE and unigram differ in kind: BPE is a deterministic greedy compressor defined by its merge list, while unigram defines a probability model whose segmentations can be scored, sampled and marginalised.

### Why tokenization helps a model: Markov sources

Tokenization is often defended by sequence length alone. Rajaraman, Jiao and Ramchandran (2024) give a statistical reason. They observe that Transformers trained on characters from simple $k$-th order Markov sources can get stuck predicting the character marginals, a unigram model, whose cross-entropy can be far above the entropy rate; with a suitable tokenizer, even a unigram model *over tokens* approaches the entropy rate, because long tokens capture the dependence that the per-token model ignores. Their analysis bounds the cross-entropy of the token-unigram model in terms of the dictionary.

The laboratory shows the mechanism without training a Transformer. A binary source switches symbol with probability 0.1, so its entropy rate is $H_b(0.1)=0.469$ bits per character while its character marginals are uniform. A unigram model over characters therefore pays 1.000 bit per character. After BPE merges learned on part of the training text, a unigram model fitted over the resulting tokens pays 0.707 bits per character with 4 merges, 0.631 with 16, 0.582 with 64 and 0.564 with 256, while the tokens grow from one character to 12.90 characters on average. The gap to the entropy rate shrinks as the dictionary grows but does not vanish, because a unigram model over tokens still ignores dependence across token boundaries. The experiment establishes only the cross-entropy side of the argument; whether a given Transformer would learn more than the marginals on characters is the empirical observation of the paper.

### Optimal tokenization is NP-hard, and vocabulary size scales with compute

BPE is greedy. Whittington, Bachmann and Pimentel (2024) proved that two natural exact versions of the problem, choosing a vocabulary that compresses a dataset to at most $\delta$ symbols directly or by a sequence of merges, are NP-complete. Greedy merging is therefore a heuristic, not a solution to a well-posed optimisation, and different tokenizers with similar compression can still behave differently downstream. Zouhar et al. (2023) proposed that what matters is efficient use of the channel to the model, measured by Rényi entropy of the token distribution rather than by compressed length, and report that Rényi efficiency with $\alpha=2.5$ correlated with translation BLEU at 0.78 across tokenizers where compressed length correlated at $-0.32$; this is a correlation across one task family, not a law.

Vocabulary size has an optimum that moves with scale. Tao et al. (2024) fit scaling laws including vocabulary size for models from 33 million to 3 billion parameters and conclude that the compute-optimal vocabulary grows with compute; they predict, for example, that Llama 2 70B would have been better served by at least 216K tokens than by its 32K, and report downstream gains from modestly larger vocabularies at fixed compute. The mechanism is the two-cost trade-off described earlier: larger vocabularies shorten sequences and add rare-token parameters that larger models can afford to train.

### Superword and tokenizer-free models

Two 2024–2025 lines question the subword unit itself. SuperBPE (Liu et al., 2025) learns ordinary subwords first and then allows merges across whitespace, so frequent multi-word expressions become single tokens. At a fixed 200K vocabulary it encodes text with up to 33 percent fewer tokens, and an 8-billion-parameter model trained with it at fixed model size, vocabulary size and training compute improved by 4.0 points on average over 30 downstream tasks while needing 27 percent less inference compute, according to the paper. The Byte Latent Transformer (Pagnoni et al., 2024) removes the fixed vocabulary: a small byte-level model estimates the entropy of the next byte, a patch boundary is placed where that entropy exceeds a threshold, and a large latent Transformer operates on the variable-length patches, with small local encoders and decoders mapping between bytes and patches. Predictable stretches become long patches and consume little compute; hard stretches get more. The paper reports a FLOP-controlled scaling study to 8 billion parameters and 4 trillion bytes in which BLT matches tokenizer-based models and scales better at fixed inference cost. Both results come from the papers' own controlled comparisons and have not yet been widely replicated.

## The prompt-boundary problem and exact byte-level probabilities

A tokenized model conditions on *tokens*, while a user's prompt ends at an arbitrary character. When the prompt ends inside what would canonically be a longer token, the model sees a token sequence that its training data never contained, and its next-token distribution is biased. The bias can be derived exactly. Let the canonical tokenizer merge `a` followed by `b` into the single token `ab`. In canonically tokenized training text, the token `a` is never followed by a token that begins with `b`, because the tokenizer would have merged them. A model that fits the training distribution therefore assigns probability near zero to "next character `b`" after a prompt that ends in the token `a`, even when `b` is common in the underlying text.

The correct character-level conditional is a marginal over token paths. If the prompt ends with a character string whose canonical encoding ends with token $u$, the text continuation after it can be produced either by tokens that follow $u$ or by tokens that *replace* $u$ with a longer token beginning with the same characters. In the simplest case (back up one token), with $c$ the token before $u$,

```math
P(\text{next char}=\texttt b\mid\ldots\texttt a)=\frac{\sum_{v\ \text{starts with}\ \texttt{ab}}Q(v\mid\ldots c)}{\sum_{v\ \text{starts with}\ \texttt a}Q(v\mid\ldots c)}.
```

Token healing implements this approximation: remove the last prompt token and constrain the next token to begin with its characters. Phan et al. (2024) give the general construction (a byte–token representation lemma) that converts a tokenized model into an exactly equivalent byte-level model, and report gains on fill-in-the-middle coding tasks, where prompts routinely end mid-token, and for ensembling models with different vocabularies.

The laboratory makes the bias visible. Characters are drawn uniformly and independently from $\lbrace\texttt a,\texttt b,\texttt c\rbrace$, so the true probability that the next character is `b` is $1/3$. Text is tokenized greedily with vocabulary $\lbrace\texttt a,\texttt b,\texttt c,\texttt{ab}\rbrace$, and a token-bigram model is fitted to 400,000 characters. After a prompt ending in the token `a`, the model gives the next character `b` probability 0.0000; the healed estimate, which backs up over `a`, gives 0.3351 against the true 0.3333. The same mechanism produces subtler errors with real tokenizers, for example after a trailing space or a partial number.

## Decoding as a decision problem

### Minimum Bayes risk

Beam search approximates the mode of the sequence distribution, $\hat y=\arg\max_yp(y\mid x)$. That is the Bayes decision only for a 0–1 utility, under which every output other than the exact target is equally wrong. With a graded utility $u(y,y')$, such as BLEU, chrF, a semantic similarity or answer equivalence, the decision that maximises expected utility under the model is the **minimum Bayes risk** (MBR) output (Kumar and Byrne, 2004):

```math
\hat y_{\mathrm{MBR}}=\arg\max_{y\in\mathcal H}\ \mathbb E_{y'\sim p(\cdot\mid x)}\big[u(y,y')\big].
```

The mode and the MBR output differ when probability is spread over many similar outputs. A single isolated output can be the most probable, while a cluster of near-variants, none individually as probable, carries most of the mass; MBR picks the centre of the cluster, because it agrees in part with every member. The laboratory builds that situation with four-token outputs: an isolated output with probability 0.10, a centre with 0.06, and 20 single-token variants of the centre with 0.042 each. Under the utility "fraction of positions that agree", the mode has expected utility 0.100 and the centre 0.690. In practice the expectation and the hypothesis set are both estimated from $N$ samples, and each candidate is scored against the others as pseudo-references, at a cost of $O(N^2)$ utility evaluations. The sample-based rule picks the centre in 0.168 of trials with $N=4$, 0.63 with $N=16$ and 0.98 with $N=64$: small $N$ fails mainly because the centre is often not among the candidates.

Self-consistency (Chapter 36) is MBR with the utility "final answers are equal" over sampled reasoning chains, which is why it inherits MBR's dependence on the mass of clusters rather than on any single path. MBR's weakness is the utility: the output is only as good as the utility's agreement with human judgement, and optimising a learned metric such as COMET this way can exploit that metric's blind spots, the same Goodhart pattern as reward overoptimization (Chapter 35).

### Truncation as desmoothing

Why do truncation rules help at all, if they move samples away from the model's distribution? Hewitt, Manning and Liang (2022) give a clean model of the reason. A trained model must assign nonzero probability to every token, or its cross-entropy is infinite on rare events, so it behaves like a mixture $q=(1-\lambda)p+\lambda u$ of the true next-token distribution $p$ and a smoothing distribution $u$ spread over the vocabulary. Each junk token then has probability of order $\lambda/V$, tiny individually, but together they carry mass $\lambda$, and a long generation samples from them often: with $\lambda=0.1$, a 200-token sample is expected to contain about 20 junk tokens. Truncation is an attempt to estimate the support of $p$ and discard the rest, so a good rule should remove every token whose probability is at the smoothing level and keep every token above it, whatever the shape of $p$.

The rules differ in how their threshold adapts. Top-$`k`$ keeps a fixed number of tokens and fails in both directions. Top-$`p`$ keeps the smallest set with cumulative mass $\ge\tau$; when the junk mass $\lambda$ exceeds $1-\tau$, it must include junk to reach $\tau$. Min-$`p`$ (Nguyen et al., 2024) keeps tokens with $q_i\ge r\max_jq_j$, a threshold relative to the top token. $\eta$-sampling keeps tokens with $q_i\ge\eta$, $\eta=\min\big(\epsilon,\sqrt\epsilon\thinspace e^{-H(q)}\big)$, an absolute threshold lowered when the distribution has high entropy. Locally typical sampling (Meister et al., 2022) keeps tokens whose surprisal $-\log q_i$ is closest to the entropy $H(q)$ until mass $\tau$ is reached, motivated by the observation that human text has per-token information close to its expected value.

The laboratory applies each rule to three contexts whose true supports have 3, 30 and 300 tokens out of 5,000 (peaked, medium and flat Zipf shapes), smoothed with $\lambda=0.1$, and records the junk mass in the truncated sampling distribution and the share of true mass kept. Without truncation the junk mass is 0.100, 0.099 and 0.094. Top-$`p`$ at 0.95 and typical sampling at 0.95 halve it (0.053, 0.052, 0.046) but cannot remove it, because the junk is 10 percent of the mass. Top-$`k`$ at 50 removes the junk but keeps only 0.384 of the true mass in the flat context. Min-$`p`$ at 0.05 removes the junk but keeps only 0.901 of the true mass in the medium context, cutting real tail tokens below 5 percent of the top one. $\eta$ at $3\times10^{-4}$ removes all junk and keeps all true mass in all three contexts. The example is constructed to match the desmoothing model, so it shows what each threshold *can* do under that model, not which rule produces the best text; the papers report human evaluations, and the right threshold depends on the model and the task.

### Constrained decoding: the exact conditional

The local-versus-global argument earlier in this chapter can now be made exact. Let $\mathcal L$ be the set of valid outputs. The conditional distribution we want is $p(y\mid y\in\mathcal L)=p(y)\mathbf 1[y\in\mathcal L]/p(\mathcal L)$. Write the **expected future grammaticality** of a prefix as the model mass of its valid completions,

```math
\mathrm{EFG}(y_{< t})=\sum_{y:\thinspace y\text{ extends }y_{< t},\ y\in\mathcal L}p(y\mid y_{< t}).
```

Then the exact conditional factorises token by token as

```math
p(y_t\mid y_{< t},\ y\in\mathcal L)=\frac{p(y_t\mid y_{< t})\thinspace\mathrm{EFG}(y_{\le t})}{\mathrm{EFG}(y_{< t})},
```

which follows from Bayes' rule applied to the event "the completion will be valid". Grammar-constrained decoding replaces $\mathrm{EFG}(y_{\le t})$ by an indicator of whether *any* valid completion exists, so it treats a prefix with one unlikely valid completion the same as a prefix with many likely ones. Park et al. (2024) call the exact problem grammar-aligned decoding and propose ASAp, which starts from the indicator as an over-approximation of EFG and refines it with the probability mass of invalid continuations observed in earlier samples, converging to the exact conditional as samples accumulate.

The laboratory uses bracket strings of at most five symbols that must be balanced, with a bigram model that rarely closes brackets. The model puts total mass 0.325 on valid strings. Sampling with the exact factorisation reproduces the conditional distribution to $10^{-12}$. Local masking has a KL divergence of 2.078 nats from it: its most likely output, `(())`, gets probability 0.610 under local masking but only 0.012 under the exact conditional, whose most likely output is the empty string with 0.834 (local masking gives it 0.274). Local masking commits to an opening bracket that the model likes, then forces the closing brackets that the model dislikes; the exact conditional accounts for that future cost before committing.

## Pretraining objectives as factorizations

The three Transformer families of this chapter differ in which factorisation of $p(x)$ they train. A causal language model uses the left-to-right chain rule, which gives an exact likelihood and a training target at every position. A masked language model (BERT) predicts a fixed fraction (15 percent) of tokens from the rest; this is a pseudo-likelihood, a sum of conditionals that does not define a normalised joint distribution, which is why BERT is not a generator. Span corruption (T5) predicts masked spans with a decoder, which is a conditional likelihood of the spans given the corrupted input. A prefix language model applies the chain rule only to the suffix.

Masked **diffusion** language models restore the likelihood view to masking. In the formulation used by LLaDA (Nie et al., 2025), a masking ratio $t$ is drawn uniformly from $(0,1]$, each token of $x_0$ is masked independently with probability $t$ to give $x_t$, and the network predicts every masked token from $x_t$. The training loss

```math
\mathcal L(\theta)=-\mathbb E_{t,x_0,x_t}\Big[\frac1t\sum_{i=1}^L\mathbf 1[x_t^i=\mathrm M]\log p_\theta(x_0^i\mid x_t)\Big]
```

has been proved to upper-bound the negative log-likelihood of the model distribution defined by the reverse unmasking process (the LLaDA paper cites Shi et al., Sahoo et al. and Ou et al. for the proof). It is therefore a masked-language-model loss with two changes: the masking ratio varies over the whole interval instead of being fixed, and the weight $1/t$ corrects for the expected number $tL$ of masked tokens. Removing the $1/t$ weight, as MaskGIT's heuristic objective does, loses the connection to the likelihood. Generation unmasks tokens in parallel over a number of steps, so the order of generation is no longer fixed left to right. LLaDA reports an 8-billion-parameter model trained this way that is competitive with autoregressive models of similar size on several benchmarks; whether masked diffusion matches autoregressive models at equal compute across tasks is still an open empirical question in 2026.

Multi-token prediction (earlier in this chapter) is a fourth variant: it keeps the left-to-right factorisation but adds auxiliary conditionals $p(x_{t+k}\mid x_{\le t})$ that marginalise over the intervening tokens. These are not needed for the likelihood, and their value is as a training signal and a drafter, not as a different model of text.

### Laboratory: information, tokenization and decoding theory

The block below checks the claims of the five preceding sections: arithmetic coding of a sentence with a bigram model, Good–Turing estimation on a Zipf distribution, tightness under three EOS hazards, unigram-tokenizer EM with Viterbi segmentation, token-unigram cross-entropy on a Markov source, the prompt-boundary bias and its correction, MBR against the mode, truncation rules under the desmoothing model, and grammar-constrained decoding against the exact conditional. Every number quoted in those sections is printed here. Each check uses its own seed; the block runs in about three seconds on a CPU.

```python
# Chapter 33 theory checks: arithmetic coding, Good-Turing missing mass, tightness of EOS hazards,
# unigram-tokenizer EM with Viterbi, token-unigram cross-entropy on a Markov source, the prompt-boundary
# bias, minimum-Bayes-risk selection, truncation as desmoothing, and grammar-aligned decoding.
import itertools, math
from collections import Counter
from fractions import Fraction
import numpy as np


def p33_arithmetic_coding():
    train = ("the cat sat on the mat and the dog sat on the log while the cat saw the dog "
             "and the dog saw the cat on the mat ") * 3
    test = "the dog sat on the mat and the cat saw the log "
    alphabet = sorted(set(train) | set(test))
    pair = Counter(zip(train, train[1:])); single = Counter(train[:-1])
    def cond(prev):                                    # add-1/2 character bigram, exact rationals
        tot = single[prev] + Fraction(len(alphabet), 2)
        return {c: (pair[(prev, c)] + Fraction(1, 2)) / tot for c in alphabet}
    low, width, prev = Fraction(0), Fraction(1), " "
    for ch in test:                                    # narrow the interval symbol by symbol
        p = cond(prev); cum = Fraction(0)
        for c in alphabet:
            if c == ch: break
            cum += p[c]
        low, width, prev = low + width * cum, width * p[ch], ch
    nll_bits = -math.log2(width)
    k = 1                                              # shortest dyadic interval inside [low, low + width)
    while True:
        m = math.ceil(low * 2 ** k)
        if Fraction(m + 1, 2 ** k) <= low + width: break  # the whole interval fits: prefix-free
        k += 1
    code = Fraction(m, 2 ** k)
    out, prev, lo, w = [], " ", Fraction(0), Fraction(1)   # decode to check the code is lossless
    for _ in range(len(test)):
        p = cond(prev); cum = Fraction(0)
        for c in alphabet:
            if lo + w * (cum + p[c]) > code: break
            cum += p[c]
        out.append(c); lo, w, prev = lo + w * cum, w * p[c], c
    assert "".join(out) == test and nll_bits <= k <= nll_bits + 2
    return len(test), nll_bits, k


def p33_good_turing(V=20000, s=1.1, n=20000, trials=200, seed=33):
    g = np.random.default_rng(seed)
    p = 1 / np.arange(1, V + 1) ** s; p /= p.sum()
    true_missing, gt = [], []
    for _ in range(trials):
        counts = np.bincount(g.choice(V, n, p=p), minlength=V)
        true_missing.append(p[counts == 0].sum()); gt.append((counts == 1).sum() / n)
    exact_bias = (p ** 2 * (1 - p) ** (n - 1)).sum()   # E[N1/n] - E[M0], derived in the text
    return np.mean(true_missing), np.mean(gt), exact_bias, np.std(np.array(gt) - np.array(true_missing))


def p33_tightness(T=10 ** 6):
    t = np.arange(1, T + 1, dtype=float)
    def finite_mass(eos):                              # sum_t eos_t prod_{s<t} (1 - eos_s)
        survive = np.concatenate([[1.0], np.cumprod(1 - eos)[:-1]])
        return (eos * survive).sum(), np.prod(1 - eos)
    return finite_mass(np.full(T, 0.01)), finite_mass(1 / (t + 1) ** 2), finite_mass(1 / (t + 1))


n_chars, nll_bits, code_bits = p33_arithmetic_coding()
print(f"arithmetic coding: {n_chars} characters, model log-loss {nll_bits:.2f} bits, code {code_bits} bits")
m_true, m_gt, bias, sd = p33_good_turing()
print(f"Good-Turing: true missing mass {m_true:.4f}, N1/n {m_gt:.4f}, exact bias {bias:.2e}, sd of error {sd:.4f}")
for name, (fin, surv) in zip(["constant 0.01", "1/(t+1)^2", "1/(t+1)"], p33_tightness()):
    print(f"EOS {name:13s}: mass on finite strings {fin:.6f}, still running at T {surv:.2e}")


def p33_unigram_em(iters=6, keep=24):
    words = Counter({"low": 5, "lower": 2, "lowest": 3, "newest": 6, "widest": 3, "new": 4, "wide": 2})
    cand = Counter()                                   # seed vocabulary: substrings up to length 4
    for w, f in words.items():
        for i in range(len(w)):
            for j in range(i + 1, min(len(w), i + 4) + 1): cand[w[i:j]] += f
    logp = {t: math.log(c) for t, c in cand.items()}; Z = math.log(sum(cand.values()))
    logp = {t: v - Z for t, v in logp.items()}
    chars = {c for w in words for c in w}
    def lse(a, b): return b if a == -math.inf else (a if b == -math.inf else max(a, b) + math.log1p(math.exp(-abs(a - b))))
    history = []
    for it in range(iters):
        counts, total_ll = Counter(), 0.0
        for w, f in words.items():                     # forward-backward over the segmentation lattice
            n = len(w); al = [-math.inf] * (n + 1); al[0] = 0.0
            for j in range(1, n + 1):
                for i in range(max(0, j - 4), j):
                    if w[i:j] in logp: al[j] = lse(al[j], al[i] + logp[w[i:j]])
            be = [-math.inf] * (n + 1); be[n] = 0.0
            for i in range(n - 1, -1, -1):
                for j in range(i + 1, min(n, i + 4) + 1):
                    if w[i:j] in logp: be[i] = lse(be[i], logp[w[i:j]] + be[j])
            total_ll += f * al[n]
            for i in range(n):
                for j in range(i + 1, min(n, i + 4) + 1):
                    if w[i:j] in logp: counts[w[i:j]] += f * math.exp(al[i] + logp[w[i:j]] + be[j] - al[n])
        history.append(total_ll)
        Z = math.log(sum(counts.values())); logp = {t: math.log(c) - Z for t, c in counts.items() if c > 0}
        if it >= 2:                                    # prune to the most useful pieces, keeping all characters
            ranked = sorted(logp, key=lambda t: -logp[t])
            kept = set(ranked[:keep]) | chars
            Z = math.log(sum(math.exp(logp[t]) for t in kept)); logp = {t: logp[t] - Z for t in kept}
    def viterbi(w):
        best = [(-math.inf, None)] * (len(w) + 1); best[0] = (0.0, None)
        for j in range(1, len(w) + 1):
            for i in range(max(0, j - 4), j):
                if w[i:j] in logp and best[i][0] + logp[w[i:j]] > best[j][0]: best[j] = (best[i][0] + logp[w[i:j]], i)
        seg, j = [], len(w)
        while j > 0: i = best[j][1]; seg.append(w[i:j]); j = i
        return seg[::-1]
    return history, viterbi("lowest"), viterbi("newer"), len(logp)


def p33_markov_tokens(delta=0.1, n_train=200_000, n_test=100_000, seed=331):
    g = np.random.default_rng(seed)
    def sample(n):                                     # binary source that switches symbol with probability delta
        flips = g.random(n) < delta; return "".join("ab"[b] for b in np.cumsum(flips) % 2)
    train, test = sample(n_train), sample(n_test)
    h = -(delta * math.log2(delta) + (1 - delta) * math.log2(1 - delta))
    rows = []
    for n_merges in (0, 4, 16, 64, 256):
        seq = list(train[:50_000]); merges = []
        for _ in range(n_merges):                      # BPE merges learned on a prefix of the training text
            pairs = Counter(zip(seq, seq[1:])); a, b = max(pairs, key=pairs.get); merges.append((a, b))
            out, i = [], 0
            while i < len(seq):
                if i + 1 < len(seq) and seq[i] == a and seq[i + 1] == b: out.append(a + b); i += 2
                else: out.append(seq[i]); i += 1
            seq = out
        def encode(s):
            s = list(s)
            for a, b in merges:
                out, i = [], 0
                while i < len(s):
                    if i + 1 < len(s) and s[i] == a and s[i + 1] == b: out.append(a + b); i += 2
                    else: out.append(s[i]); i += 1
                s = out
            return s
        tr, te = encode(train), encode(test)
        cnt = Counter(tr); V = len(set(tr) | set(te)); tot = sum(cnt.values())
        bits = -sum(math.log2((cnt[t] + 0.5) / (tot + 0.5 * V)) for t in te)  # unigram model over tokens
        rows.append((n_merges, len(set(tr)), bits / len(test), len(test) / len(te)))
    return h, rows


def p33_prompt_boundary(n=400_000, seed=332):
    g = np.random.default_rng(seed)
    text = "".join(g.choice(list("abc"), n))           # i.i.d. uniform characters: P(next = b) = 1/3
    def tokenize(s):                                   # greedy longest match with vocabulary {a, b, c, ab}
        out, i = [], 0
        while i < len(s):
            if s[i:i + 2] == "ab": out.append("ab"); i += 2
            else: out.append(s[i]); i += 1
        return out
    toks = tokenize(text); big = Counter(zip(toks, toks[1:])); first = Counter(toks[:-1])
    p_next = lambda prev, t: big[(prev, t)] / first[prev]          # a token-bigram language model
    naive = p_next("a", "b")                                          # prompt ends in token "a": only token "b" starts with b
    healed = p_next("c", "ab") / (p_next("c", "a") + p_next("c", "ab"))  # back up over "a", require a token starting with "a"
    return naive, healed


hist, seg1, seg2, vsize = p33_unigram_em()
print("unigram EM log-likelihood by iteration:", [round(x, 2) for x in hist])
print("Viterbi segmentations:", seg1, seg2, " final vocabulary size", vsize)
h, rows = p33_markov_tokens()
print(f"Markov source entropy rate {h:.3f} bits/char")
for m, v, bpc, cpt in rows:
    print(f"  {m:3d} merges, {v:3d} token types: unigram-over-tokens {bpc:.3f} bits/char, {cpt:.2f} chars/token")
naive, healed = p33_prompt_boundary()
print(f"prompt boundary: P(next char b | prompt ends 'a') naive {naive:.4f}, healed {healed:.4f}, truth 0.3333")


def p33_mbr(seed=333):
    g = np.random.default_rng(seed)
    centre = (1, 2, 3, 4)
    hyps = {(0, 0, 0, 0): 0.10}                        # a single isolated output: the mode
    variants = [centre[:i] + (v,) + centre[i + 1:] for i in range(4) for v in (5, 6, 7, 8, 9)]
    hyps[centre] = 0.06
    for h in variants: hyps[h] = 0.84 / len(variants)  # 20 near-copies of the centre at 0.042 each
    H = list(hyps); P = np.array([hyps[h] for h in H])
    util = lambda a, b: np.mean(np.array(a) == np.array(b))           # fraction of positions that agree
    U = np.array([[util(a, b) for b in H] for a in H])
    exp_util = U @ P
    mode, mbr = H[int(P.argmax())], H[int(exp_util.argmax())]
    hits = {}
    for N in (4, 16, 64):                              # sample-based MBR: candidates and pseudo-references are samples
        ok = 0
        for _ in range(500):
            S = g.choice(len(H), N, p=P)
            score = U[np.ix_(S, S)].mean(1)
            ok += H[S[score.argmax()]] == centre
        hits[N] = ok / 500
    return mode, exp_util[H.index(mode)], mbr, exp_util[H.index(mbr)], hits


def p33_truncation(V=5000, lam=0.1, seed=334):
    g = np.random.default_rng(seed)
    contexts = []
    for k, s in ((3, 2.0), (30, 1.0), (300, 0.5)):    # true supports: peaked, medium, flat
        p = np.zeros(V); sup = g.choice(V, k, replace=False)
        w = 1 / np.arange(1, k + 1) ** s; p[sup] = w / w.sum()
        contexts.append((p, (1 - lam) * p + lam / V))  # model = true distribution smoothed toward uniform
    def keep_top_p(q, t=0.95):
        o = np.argsort(-q); c = np.cumsum(q[o]); m = np.zeros(len(q), bool); m[o[:np.searchsorted(c, t) + 1]] = True; return m
    def keep_top_k(q, k=50):
        m = np.zeros(len(q), bool); m[np.argsort(-q)[:k]] = True; return m
    def keep_eta(q, eps=3e-4):
        H = -(q * np.log(q)).sum(); return q >= min(eps, math.sqrt(eps) * math.exp(-H))
    def keep_min_p(q, r=0.05): return q >= r * q.max()
    def keep_typical(q, t=0.95):
        H = -(q * np.log(q)).sum(); o = np.argsort(np.abs(-np.log(q) - H)); c = np.cumsum(q[o])
        m = np.zeros(len(q), bool); m[o[:np.searchsorted(c, t) + 1]] = True; return m
    rules = {"none": lambda q: np.ones(len(q), bool), "top-p 0.95": keep_top_p, "top-k 50": keep_top_k,
             "eta 3e-4": keep_eta, "min-p 0.05": keep_min_p, "typical 0.95": keep_typical}
    table = {}
    for name, rule in rules.items():
        row = []
        for p, q in contexts:
            m = rule(q); r = np.where(m, q, 0); r /= r.sum()
            row.append((r[p == 0].sum(), p[m].sum()))  # junk mass sampled, true mass kept
        table[name] = row
    return table


def p33_grammar(L=6, seed=335):
    g = np.random.default_rng(seed)
    toks = ["(", ")", "$"]                             # "$" ends the string; valid strings are balanced
    T = g.dirichlet(np.ones(3) * 0.7, size=4)          # bigram model; row 3 is the start state
    T[:, 1] *= 0.3; T /= T.sum(1, keepdims=True)       # the model rarely closes brackets
    def p_seq(s):
        prev, pr = 3, 1.0
        for t in s: pr *= T[prev, t]; prev = t
        return pr
    def valid(s):
        d = 0
        for t in s[:-1]:
            d += 1 if t == 0 else -1
            if d < 0: return False
        return d == 0
    strings = [s + (2,) for n in range(L) for s in itertools.product((0, 1), repeat=n)]
    exact = {s: p_seq(s) for s in strings if valid(s)}
    Z = sum(exact.values()); exact = {s: v / Z for s, v in exact.items()}
    def allowed(prefix):                               # local grammar mask: keep tokens that can still complete
        d = sum(1 if t == 0 else -1 for t in prefix); left = L - 1 - len(prefix)  # content slots left
        return [t for t in range(3) if (t == 0 and d + 1 <= left - 1) or (t == 1 and d >= 1) or (t == 2 and d == 0)]
    local = {}
    def walk(prefix, pr):
        a = allowed(prefix); prev = prefix[-1] if prefix else 3
        w = np.array([T[prev, t] for t in a]); w /= w.sum()
        for t, wt in zip(a, w):
            if t == 2: local[prefix + (2,)] = pr * wt
            else: walk(prefix + (t,), pr * wt)
    walk((), 1.0)
    def efg(prefix):                                   # expected future grammaticality: model mass of valid completions
        return sum(p_seq(s[len(prefix):]) if not prefix else
                   p_seq((prefix[-1],) + s[len(prefix):]) / T[3, prefix[-1]]
                   for s in strings if s[:len(prefix)] == prefix and valid(s))
    aligned = {}
    def walk_aligned(prefix, pr):                      # weight each token by the model probability times EFG
        prev = prefix[-1] if prefix else 3; e0 = efg(prefix)
        for t in allowed(prefix):
            wt = T[prev, t] * (1.0 if t == 2 else efg(prefix + (t,))) / e0
            if t == 2: aligned[prefix + (2,)] = pr * wt
            else: walk_aligned(prefix + (t,), pr * wt)
    walk_aligned((), 1.0)
    assert max(abs(aligned[s] - exact[s]) for s in exact) < 1e-12
    kl = sum(local[s] * math.log(local[s] / exact[s]) for s in local)
    mass_unconstrained = Z
    top_local = max(local, key=local.get); top_exact = max(exact, key=exact.get)
    fmt = lambda s: "".join(toks[t] for t in s)
    return mass_unconstrained, kl, fmt(top_local), local[top_local], exact[top_local], fmt(top_exact), exact[top_exact], local[top_exact]


mode, u_mode, mbr, u_mbr, hits = p33_mbr()
print(f"MBR: mode {mode} expected utility {u_mode:.3f}; MBR choice {mbr} expected utility {u_mbr:.3f}")
print("  sample-based MBR picks the centre with frequency", hits)
for name, row in p33_truncation().items():
    print(f"  {name:13s}" + "  ".join(f"junk {j:.3f} kept {k:.3f}" for j, k in row))
Zv, kl, tl, tl_loc, tl_ex, te, te_ex, te_loc = p33_grammar()
print(f"grammar: valid mass under the model {Zv:.3f}; KL(local || exact) {kl:.3f} nats")
print(f"  most likely under local masking {tl}: local {tl_loc:.3f}, exact {tl_ex:.3f}; most likely exact {te}: exact {te_ex:.3f}, local {te_loc:.3f}")
```

## Implementation laboratory

```python
import math, re
from collections import Counter, defaultdict
import numpy as np

# Learn byte merges from a toy corpus; unseen bytes remain representable.
corpus = {"low": 5, "lower": 2, "newest": 6, "widest": 3}

def merge_pair(symbols, pair):
    merged = []
    i = 0
    while i < len(symbols):
        if i + 1 < len(symbols) and (symbols[i], symbols[i + 1]) == pair:
            merged.append(symbols[i] + symbols[i + 1])
            i += 2
        else:
            merged.append(symbols[i])
            i += 1
    return tuple(merged)

def byte_symbols(word):
    return tuple(bytes([b]) for b in word.encode("utf-8"))

def learn_merges(words, limit):
    training = Counter({byte_symbols(word): count for word, count in words.items()})
    merges = []
    for _ in range(limit):
        pairs = Counter()
        for symbols, count in training.items():
            for pair in zip(symbols, symbols[1:]):
                pairs[pair] += count
        if not pairs:
            break
        # Break frequency ties by ascending byte-pair order.
        best = min(pairs, key=lambda pair: (-pairs[pair], pair))
        merges.append(best)
        updated = Counter()
        for symbols, count in training.items():
            updated[merge_pair(symbols, best)] += count
        training = updated
    return merges

def encode(word, merges):
    symbols = byte_symbols(word)
    for pair in merges:
        symbols = merge_pair(symbols, pair)
    return symbols

merges = learn_merges(corpus, 8)
assert merges == learn_merges(dict(reversed(list(corpus.items()))), 8)
assert learn_merges({"b": 1, "a": 1}, 8) == []
for word in ("lowest", "newer", "café", "\U0001F408", ""):
    assert b"".join(encode(word, merges)).decode("utf-8") == word
print("learned merges:", merges)
print("lowest:", encode("lowest", merges), "café:", encode("café", merges))

# A bigram model with add-k and absolute-discount interpolation; perplexity on held-out text.
text = ("the cat sat on the mat . the dog sat on the log . the cat saw the dog . "
        "a dog sat on a mat . the cat sat on a log . ") * 20
train, held_out = text.split()[:-40], text.split()[-40:] + ["the", "cow", "sat", "."]
unknown = "<unk>"
vocabulary = set(train) | {unknown}
V = sorted(vocabulary)
test = [token if token in vocabulary else unknown for token in held_out]
bigram = Counter(zip(train, train[1:]))
outgoing = Counter()
followers = defaultdict(set)
preceders = defaultdict(set)
for (previous, token), frequency in bigram.items():
    outgoing[previous] += frequency
    followers[previous].add(token)
    preceders[token].add(previous)
n_bigram_types = len(bigram)

def p_addk(token, previous, k=1.0):
    return (bigram[previous, token] + k) / (outgoing[previous] + k * len(V))

def p_kn(token, previous, discount=0.75):
    cont = (len(preceders[token]) + 1e-3) / (n_bigram_types + 1e-3 * len(V))
    total = outgoing[previous]
    if total == 0:
        return cont
    backoff_weight = discount * len(followers[previous]) / total
    return max(bigram[previous, token] - discount, 0) / total + backoff_weight * cont

assert "cow" not in vocabulary and unknown in test
assert outgoing[train[-1]] == train.count(train[-1]) - 1
for name, probability in [("add-1", p_addk), ("Kneser-Ney", p_kn)]:
    for previous in V:
        assert math.isclose(sum(probability(token, previous) for token in V), 1.0)
    nll = -np.mean([math.log(probability(token, previous)) for previous, token in zip(test, test[1:])])
    print(f"{name:10s} held-out perplexity {math.exp(nll):.2f}")

# Greedy versus beam search with an explicit end-of-sequence token.
EOS = "<eos>"
model = {(): {"A": 0.6, "B": 0.4},
         ("A",): {"x": 0.3, "r": 0.25, "s": 0.24, "t": 0.21, "impossible": 0.0},
         ("B",): {"z": 0.9, "w": 0.1}}
for prefix in list(model)[1:]:
    for token, probability in model[prefix].items():
        if probability > 0:
            model[prefix + (token,)] = {EOS: 1.0}

def beam(table, width, max_steps):
    beams = [((), 0.0)]
    for _ in range(max_steps):
        candidates = []
        for sequence, logp in beams:
            if sequence and sequence[-1] == EOS:
                candidates.append((sequence, logp))
                continue
            for token, probability in table[sequence].items():
                if probability > 0:
                    candidates.append((sequence + (token,), logp + math.log(probability)))
        beams = sorted(candidates, key=lambda item: (-item[1], item[0]))[:width]
        if all(sequence[-1] == EOS for sequence, _ in beams):
            break
    return [(sequence, math.exp(logp), bool(sequence and sequence[-1] == EOS))
            for sequence, logp in beams]

greedy_seq, greedy_prob, greedy_finished = beam(model, 1, 3)[0]
best_seq, best_prob, best_finished = beam(model, 2, 3)[0]
assert greedy_finished and greedy_seq == ("A", "x", EOS)
assert best_finished and best_seq == ("B", "z", EOS)
assert math.isclose(greedy_prob, 0.18) and math.isclose(best_prob, 0.36)
assert not beam(model, 2, 2)[0][2]
early_stop = {(): {EOS: 0.4, "A": 0.6}, ("A",): {EOS: 0.5, "x": 0.5}}
assert beam(early_stop, 2, 2)[0] == ((EOS,), 0.4, True)
print("greedy:", greedy_seq, greedy_prob, "beam:", best_seq, best_prob)

# Nucleus sampling keeps an adaptive number of tokens.
def nucleus_size(probs, p=0.9):
    s = np.sort(probs)[::-1]; return int(np.searchsorted(np.cumsum(s), p) + 1)
peaked = np.array([0.92] + [0.08 / 99] * 99); flat = np.full(100, 0.01)
print("tokens kept by top-p 0.9: peaked", nucleus_size(peaked), " flat", nucleus_size(flat))

# Temperature changes entropy, not the argmax.
z = np.array([2.0, 1.0, 0.5, -1.0])
for T in [0.5, 1.0, 2.0]:
    p = np.exp(z / T); p /= p.sum()
    print(f"T={T}: argmax {p.argmax()}, entropy {-(p * np.log(p)).sum():.3f} nats")

# TF-IDF weights.
docs = ["the cat sat", "the dog sat", "the cat ran away"]
df = Counter(w for d in docs for w in set(d.split()))
tfidf = [{w: c * math.log(len(docs) / df[w]) for w, c in Counter(d.split()).items()} for d in docs]
print("tf-idf of doc 3:", {w: round(v, 3) for w, v in tfidf[2].items()})
```

### Keep finished hypotheses in a beam

Give the first tokens A and B probabilities 0.6 and 0.4. The most likely continuation of A has probability 0.3, while the best continuation of B has probability 0.9. Suppose both continuations then emit the end-of-sequence token, abbreviated EOS, with probability 1. Greedy takes A and returns a string with probability $0.6\cdot0.3=0.18$. A beam of width two keeps A and B after the first step, then ranks B's continuation first because $0.4\cdot0.9=0.36$. Use sums of log-probabilities in code to avoid underflow. Skip zero-probability candidates and never append to a completed sequence. If the time budget runs out before EOS, record that the hypothesis is unfinished. When using a length penalty, keep the modified ranking score distinct from the original probability.

The byte-pair lab breaks ties by byte order and keeps every UTF-8 byte in the base vocabulary. That is why a word containing an unseen character can still round-trip. The bigram lab has a different vocabulary contract. It maps unseen words to an unknown token chosen during training. An outgoing-bigram count must only include tokens with a recorded successor. A final token at the end of training supplies no extra outgoing count.

## Interview questions with model answers

**"How does BPE work?"** Start from characters (or bytes), repeatedly merge the most frequent adjacent pair into a new symbol until the vocabulary reaches its target size, and encode new text by applying the merges in order; rare words decompose into frequent pieces, and byte-level BPE can encode any string.

**"Why is Kneser-Ney better than simple backoff?"** It discounts observed counts by a fixed amount and backs off to a continuation distribution based on how many distinct contexts a word follows, so words like "Francisco" that occur in few contexts get little backoff probability.

**"Why are perplexities across tokenizers not comparable?"** Perplexity is per token; different tokenizers produce different numbers of tokens for the same text. Normalize per byte or per character.

**"Why does greedy decoding not find the most probable sequence, and why is the most probable sequence not always wanted?"** A locally best token can lead to low-probability continuations; beam search approximates the mode better. For open-ended text the mode is often degenerate (repetitive, generic), so sampling with nucleus truncation produces better text.

**"Top-$`k`$ versus top-$`p`$?"** Top-$`k`$ keeps a fixed number of tokens regardless of the distribution's shape; top-$`p`$ keeps the smallest set reaching a probability mass, adapting to peaked and flat distributions.

**"Encoder-only, decoder-only, or encoder-decoder?"** Encoders for understanding, classification, and retrieval; decoders for generation and general-purpose prompting; encoder-decoders for conditional generation with a distinct input. Decoder-only dominates general models because of the dense next-token objective and efficient generation.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Language-model fundamentals are asked at every lab; the hard questions concern the consequences of tokenization, the cost of the output layer, and decoding algorithms whose correctness can be proved.

**Q1 (math). "Prove that speculative decoding samples exactly from the target model, and compute its expected speedup."** A small draft model $q$ proposes a token $x\sim q$; the target model $p$ accepts it with probability $\min(1,p(x)/q(x))$, and on rejection samples from the residual distribution $r(x)=\max(0,p(x)-q(x))/Z$, with $Z=\sum_x\max(0,p(x)-q(x))$. The probability of outputting $x$ is $q(x)\min(1,p(x)/q(x))+P(\text{reject})\thinspace r(x)=\min(q(x),p(x))+Z\cdot\max(0,p(x)-q(x))/Z=p(x)$, using $P(\text{reject})=1-\sum_x\min(p,q)=Z$. So the output distribution is exactly $p$, with no approximation (Leviathan et al., 2023; Chen et al., 2023). With $\gamma$ draft tokens per step and acceptance probability $\alpha$ per token (assumed independent), the expected number of tokens produced per target forward pass is $(1-\alpha^{\gamma+1})/(1-\alpha)$: with $\alpha=0.8$ and $\gamma=4$, about $3.36$. The wall-clock speedup is smaller, because the draft model's passes cost time and the target pass over $\gamma+1$ positions costs slightly more than one decoding step; it is largest when decoding is memory-bound, so verifying several tokens costs about the same as generating one (Chapter 18, Q8).

**Q2 (math). "With a vocabulary of 128K, how much memory do the logits of one training batch take, and how do you avoid it?"** For a micro-batch of 8 sequences of 4,096 tokens, the logits are $8\times4096\times128{,}256$ values, $4.2\times10^9$; in float32, as needed for a stable softmax, that is $16.8$ GB, plus the same again for their gradient, exceeding the memory of the rest of the activations of a mid-sized model. Remedies: compute the loss in chunks of tokens, materializing logits for one chunk at a time and recomputing them in the backward pass; fused linear-cross-entropy kernels that compute the log-sum-exp and the gradient blockwise without ever storing the full logit matrix (as in Liger kernels or Apple's cut cross-entropy); and computing logits only for positions that contribute to the loss (for example, not for prompt tokens in SFT). The vocabulary choice itself is a trade-off: a larger vocabulary shortens sequences (fewer tokens per text, so less compute per document) but adds $Vd$ parameters to the embedding and the head and this output cost, and rare tokens receive few updates.

**Q3 (depth). "How does tokenization affect arithmetic, spelling, and multilingual performance?"** Byte-pair encoding merges frequent character sequences, so numbers are split inconsistently: "1234" might be one token and "1235" two, which makes digit-level algorithms such as addition harder to learn, since the model must learn arithmetic over irregular chunks. Splitting numbers into single digits (LLaMA, PaLM) or into right-aligned groups of three improves arithmetic. The model never sees characters inside a token, so tasks such as counting letters in a word or reversing a string require it to have memorized each token's spelling. For languages underrepresented in the tokenizer's training data, the same content needs several times more tokens (Chapter 37's short questions discuss this), which raises cost, shortens the effective context, and correlates with lower quality. Byte-level BPE guarantees that any string can be encoded, without unknown tokens, but rare scripts fall back to multi-byte sequences.

**Q4 (math). "What does temperature do to the entropy of the sampling distribution, and what are its limits?"** Sampling from $p_T(x)\propto\exp(z_x/T)$ interpolates between greedy decoding ($T\to0$, all mass on the argmax) and the uniform distribution ($T\to\infty$). The entropy is monotonically increasing in $T$ for non-constant logits, since $`\frac{d}{dT}H(p_T)=\mathrm{Var}_{p_T}(z)/T^3>0`$. Temperature changes all tokens' probabilities in the same way relative to their logits, so it cannot remove the long tail of individually unlikely but collectively substantial tokens: at $T=1$, a model may assign 10% total probability to thousands of poor continuations, and each sampled token from the tail can derail the text. Truncation methods address this: top-$`k`$ keeps a fixed number of tokens, top-$`p`$ (nucleus) keeps the smallest set whose probability exceeds $p$, and min-$`p`$ keeps tokens whose probability is at least a fraction of the top token's, adapting to the model's confidence. Truncation changes the distribution, so outputs are no longer samples from the model, which matters when the samples are used to estimate probabilities, as in RL.

**Q5 (depth). "Why does beam search prefer short outputs, and how is that corrected?"** Beam search maximizes the log-probability of the whole sequence, a sum of negative per-token terms, so every additional token lowers the score, and hypotheses that end early (by emitting the end token) are favoured. In translation this produces outputs that are too short; for open-ended generation, beam search also produces repetitive, bland text, because high-probability sequences are often degenerate (the "likelihood trap"; Holtzman et al., 2020). Length normalization divides the score by the length, or by a function such as $((5+\vert y\vert)/6)^\alpha$ in Google's NMT system, and coverage penalties discourage ignoring parts of the source. A notable empirical result is that exact search for the most probable translation often finds the empty sequence (Stahlberg and Byrne, 2019), showing that the model's mode is not a good output and that beam search's errors partly compensate for model errors.

**Q6 (depth). "You constrain an LLM to output valid JSON by masking invalid tokens. Does that change the model's answers?"** Masking tokens that would violate the grammar and renormalizing the remaining probabilities guarantees syntactic validity, but it changes the distribution over contents. The model might have assigned most of its probability to an invalid continuation that would have been fixed later, for example starting with an explanation before the JSON; masking redistributes that mass to valid tokens in proportion to their logits, which can favour contents the model considered unlikely. Token boundaries add another distortion: a grammar defined over characters must be mapped to tokens, and forbidding tokens that span a constraint boundary can force unusual tokenizations that the model has rarely seen, lowering quality ("token healing" addresses one version of this). Mitigations include letting the model reason in free text before a constrained final answer, designing schemas that follow natural orderings, and evaluating the accuracy of constrained outputs, not only their validity.

**Q7 (stats). "How do you compute the perplexity of a model with a 2,048-token context on a 100,000-token document?"** Splitting the document into disjoint 2,048-token chunks gives the tokens at the start of each chunk almost no context, which overestimates perplexity. A sliding window with stride $s<2048$ evaluates each window but counts the loss only on its last $s$ tokens, so every scored token has at least $2048-s$ tokens of context; smaller strides give more context per token and lower perplexity, at proportionally higher cost (stride 1 is exact but needs one forward pass per token). Report the stride, and compute perplexity as $\exp$ of the average negative log-likelihood per token over the whole document, not as the average of per-window perplexities, which overweights hard windows. To compare models with different tokenizers, convert to bits per byte: total negative log-likelihood in bits divided by the number of UTF-8 bytes (Chapter 3, Q3).

**Q8 (depth). "Why does training on deduplicated data matter?"** Web corpora contain many exact and near duplicates (boilerplate, mirrored pages, templated text). Lee et al. (2022) found that deduplication reduced the rate at which models emitted memorized training text by roughly ten times, lowered train–test overlap that had inflated evaluation results, and gave equal or better perplexity with fewer training steps. Duplicates are effectively repeated epochs over a subset of the data, which wastes compute and encourages memorization; extraction attacks recover sequences most easily when they are duplicated many times (Carlini et al., 2021). Near-duplicate detection uses MinHash over $n$-gram shingles with locality-sensitive hashing; exact substring deduplication uses suffix arrays. Deduplication must also be applied between training data and evaluation sets, which is the contamination problem of Chapter 37.

```python
# Checks for the interview answers of this section.
import numpy as np, torch
rng = np.random.default_rng(0)

# Q1: speculative sampling reproduces the target distribution; expected tokens per step.
V = 6; p = rng.dirichlet(np.ones(V)); q = rng.dirichlet(np.ones(V)); n = 1_000_000
x = rng.choice(V, n, p=q); accept = rng.random(n) < np.minimum(1, p[x] / q[x])
resid = np.maximum(p - q, 0); resid /= resid.sum(); out = np.where(accept, x, rng.choice(V, n, p=resid))
print("Q1 max |empirical - p|:", np.abs(np.bincount(out, minlength=V) / n - p).max().round(4), " acceptance rate:", accept.mean().round(4), " sum min(p,q):", np.minimum(p, q).sum().round(4))
a, g = 0.8, 4; print("Q1 expected tokens per target pass:", round((1 - a ** (g + 1)) / (1 - a), 3))

# Q2: logits memory.
print(f"Q2 logits float32: {8 * 4096 * 128256 * 4 / 1e9:.1f} GB")
# chunked cross-entropy equals the full computation
torch.manual_seed(0); h = torch.randn(64, 32); W = torch.randn(1000, 32); y = torch.randint(0, 1000, (64,))
full = torch.nn.functional.cross_entropy(h @ W.T, y, reduction='sum')
chunked = sum(torch.nn.functional.cross_entropy(h[i:i + 16] @ W.T, y[i:i + 16], reduction='sum') for i in range(0, 64, 16))
print("Q2 chunked vs full cross-entropy:", (full - chunked).abs().item())

# Q4: entropy increases with temperature; derivative equals Var(z)/T^3.
z = torch.tensor([3.0, 1.0, 0.5, -1.0, -2.0])
def H(T): pT = torch.softmax(z / T, 0); return -(pT * pT.log()).sum()
for T in (0.25, 0.5, 1.0, 2.0):
    Tt = torch.tensor(T, requires_grad=True); h_ = H(Tt); h_.backward(); pT = torch.softmax(z / T, 0)
    var = (pT * z ** 2).sum() - (pT * z).sum() ** 2
    print(f"Q4 T={T}: entropy {h_.item():.4f}, dH/dT {Tt.grad.item():.4f}, Var(z)/T^3 {(var / T ** 3).item():.4f}")

# Q7: context available to each scored token, disjoint chunks vs a sliding window with stride s,
# on a toy model whose loss decreases with the available context (a made-up curve).
L_doc, ctx = 100_000, 2048
loss_given_context = lambda c: 2.0 + 1.5 / np.sqrt(1 + c)
pos = np.arange(L_doc)
disjoint_ctx = pos % ctx                                   # token i of each chunk sees i previous tokens
def stride_ctx(s):
    c = np.empty(L_doc, int); c[:ctx] = pos[:ctx]          # first window scores all of its tokens
    for e in range(ctx + s, L_doc + s, s):                 # later windows [e - ctx, e) score their last s tokens
        lo, hi = e - s, min(e, L_doc); c[lo:hi] = pos[lo:hi] - (e - ctx)
    return c
for name, c in (("disjoint chunks", disjoint_ctx), ("stride 512", stride_ctx(512)), ("stride 64", stride_ctx(64))):
    print(f"Q7 {name:15s}: min context of scored tokens {c[ctx:].min():4d}, perplexity {np.exp(loss_given_context(c).mean()):.4f}")
```

### Worked chains on information, tokenization and decoding theory

**Q9 (math). "Your model reports 0.6 bits per byte on held-out web text. What does that number mean, and what is its floor?"** It is a code length: arithmetic coding with the model compresses the held-out bytes to 0.6 bits each, plus at most two bits for the whole text, because the coder's output length lies between $-\log_2Q(x)$ and $-\log_2Q(x)+2$. The expected code length decomposes as entropy plus KL, so 0.6 is the source's entropy rate plus the model's excess, and no model can go below the entropy rate. If a new model reports a value below a careful estimate of that floor (for instance below the irreducible term of a scaling-law fit for the same data), suspect overlap between training and evaluation text before celebrating. Bits per byte is the right unit across tokenizers because the code length of the bytes does not depend on how they were segmented.

**Q10 (math). "How much probability should a bigram model reserve for continuations it has never seen after a context?"** The Good–Turing estimate is the fraction of continuations seen exactly once, $N_1/n$; it is biased upward by $\sum_ip_i^2(1-p_i)^{n-1}\le1/n$, whatever the distribution. On a Zipf distribution with 20,000 draws the laboratory finds a true missing mass of 0.1349 and an estimate of 0.1349. Absolute discounting and Kneser–Ney reserve $dN_1^+/c(h)$, which for $d$ near one count is close to the Good–Turing reserve when most observed continuations are singletons; Kneser–Ney then decides *where* the reserved mass goes by continuation counts.

**Q11 (depth). "Why does the unigram tokenizer need EM, and how does it differ from BPE?"** Because the segmentation is latent: a string's likelihood sums over all segmentations, so the maximum-likelihood piece probabilities are those whose *expected* counts, under the posterior over segmentations, reproduce themselves. The forward–backward recursion over the lattice gives those expected counts in $O(|s|\cdot\ell_{\max})$ per string. BPE is a greedy, deterministic merge procedure with no probability model; unigram defines a model, so it can score, sample (subword regularisation) and marginalise segmentations. Exact optimal tokenization in the compression sense is NP-complete, so both are heuristics with respect to that goal.

**Q12 (depth). "A code-completion product sends prompts that end in the middle of an identifier, and completions are worse than in offline tests. Why, and how do you fix it?"** The model conditions on a token sequence that canonical tokenization never produces: a prefix ending in `get_us` would canonically continue as part of a longer token, so the token sequence ending in `us` is out of distribution and some next characters receive almost no probability. In the laboratory's three-letter example, the model gives the true next character probability 0.0000 instead of 0.3333. Back up the last token and constrain the next token to begin with its characters (token healing), which gives 0.3351 there, or use an exact byte-level conversion (Phan et al., 2024), which also handles boundaries spanning several tokens.

**Q13 (depth). "Explain why beam search and MBR can return different answers, and when you would use MBR."** Beam search approximates the mode, the Bayes decision under 0–1 utility. MBR maximises expected utility under the model, so it prefers an output that agrees partially with most of the probability mass over an isolated output that is individually most likely. In the laboratory the mode has expected utility 0.100 and the MBR choice 0.690. Use MBR when outputs vary in surface form but a meaningful utility exists (translation with a quality metric, answers with an equivalence check), and when $O(N^2)$ utility evaluations over $N$ samples are affordable; beware that the decision inherits the utility's blind spots.

**Q14 (depth). "Top-$`p`$ at 0.95 still produces occasional garbage tokens. Why, and what would you change?"** Under the desmoothing view, the model is the true distribution mixed with smoothing mass $\lambda$ spread over the vocabulary. If $\lambda$ exceeds $1-\tau$, top-$`p`$ must include junk to reach mass $\tau$: in the laboratory, with $\lambda=0.1$, top-$`p`$ 0.95 leaves junk mass of about 0.05 in every context. An absolute, entropy-adjusted threshold ($\eta$-sampling) or a relative one (min-$`p`$) removes tokens at the smoothing level; the laboratory shows that min-$`p`$ can also cut genuine tail tokens in flat contexts (it keeps 0.901 of the true mass there), so the threshold must be tuned on the task.

**Q15 (design). "A team constrains a model to output a JSON schema and finds the content worse than unconstrained outputs that happened to be valid. Explain and propose a fix."** Masking renormalises over tokens that *can* lead to valid output, not over tokens weighted by how much valid probability lies ahead. The exact conditional multiplies each token's probability by its expected future grammaticality. In the laboratory, local masking has a KL of 2.078 nats from the exact conditional, and its favourite output has exact conditional probability 0.012. Fixes: let the model write free text and constrain only a final extraction step; order schema fields so that the model's natural continuation is valid; approximate the expected-future term (ASAp-style refinement from earlier samples, or a learned estimate); and measure semantic accuracy, not only validity.

**Q16 (math). "Is a masked diffusion language model a likelihood model?"** Yes in the LLaDA-style formulation: with masking ratio $t$ uniform on $(0,1]$ and each token masked independently, the masked-token cross-entropy weighted by $1/t$ upper-bounds the negative log-likelihood of the distribution defined by the reverse unmasking process. A BERT-style loss with a fixed 15 percent ratio is a pseudo-likelihood and defines no joint distribution. The $1/t$ weight compensates for the expected $tL$ masked tokens; dropping it loses the bound.

**Q17 (breadth). "How would you build and evaluate NER for product titles?"** Define the attribute types with the catalogue team; get labels by distant supervision (match known structured attribute values in titles), then correct a stratified sample by hand for evaluation. Encode spans with BIO or BIOES tags, fine-tune a pretrained encoder with a token-classification head (labels on the first subword of each word), optionally with a CRF layer to enforce valid tag transitions. Evaluate with entity-level exact-match precision, recall and F1 per type and per product category, never token accuracy, and look at boundary versus type errors separately. Watch for nested or discontinuous attributes, which need span-based or generative extraction, and for drift as new brands appear.

**Q18 (depth). "What did ULMFiT contribute, given that BERT exists?"** It showed that fine-tuning a whole pretrained language model works for classification with few labels if three things are done: fine-tune the language model on unlabelled target-domain text first; give lower layers smaller learning rates (discriminative fine-tuning); and use warm-up followed by decay (slanted triangular rates), with gradual unfreezing so a random head does not damage pretrained layers. Layer-wise learning-rate decay and warm-up are still standard for fine-tuning Transformers, and domain-adaptive pretraining (continued pretraining on domain text) is the modern form of its second stage.

## Exercises

**Exercise 33.1.** A model has cross-entropy 2.3 nats per token on a text that has 4.2 bytes per token. Compute perplexity and bits per byte.

*Solution.* $\mathrm{PPL}=e^{2.3}\approx9.97$. Bits per byte $=2.3/(4.2\ln2)\approx0.79$.

**Exercise 33.2.** With add-one smoothing, a bigram context seen 10 times and a vocabulary of 50,000 words: what probability does an unseen continuation get, and what is wrong?

*Solution.* $1/(10+50000)\approx2\times10^{-5}$ per unseen word, totalling about $`(50000-k)/50010\approx99.98\%`$ of the mass for the unseen words: the observed continuations receive almost nothing. Add-one smoothing is far too aggressive with large vocabularies.

**Exercise 33.3.** Show that the skip-gram negative-sampling optimum satisfies $u_w^\top v_c=\mathrm{PMI}(w,c)-\log k$ (assuming unconstrained embeddings).

*Solution.* For a pair with positive count $`\#(w,c)`$ and expected negative count $`k\thinspace \#(w)\#(c)/|D|`$, the objective in $x=u_w^\top v_c$ is $`\#(w,c)\log\sigma(x)+k\frac{\#(w)\#(c)}{|D|}\log\sigma(-x)`$. Setting the derivative to zero gives $`e^x=\frac{\#(w,c)|D|}{k\thinspace \#(w)\#(c)}`$, i.e. $x=\mathrm{PMI}-\log k$.

**Exercise 33.4.** A beam search with beam 5 consistently produces shorter translations than greedy. Why, and how is it fixed?

*Solution.* Each token adds a negative log-probability, so shorter hypotheses have higher raw scores, and wider beams find short completions that greedy misses. Length normalization (dividing by $|y|^\alpha$) or a length reward corrects it.

**Exercise 33.5.** Show that $\prod_{t\ge1}\big(1-\frac{1}{(t+1)^2}\big)=\frac12$, and conclude that the model with EOS hazard $1/(t+1)^2$ puts half its mass on infinite strings.

*Solution.* $1-\frac1{(t+1)^2}=\frac{t(t+2)}{(t+1)^2}$, so the partial product to $T$ telescopes to $\frac{1}{2}\cdot\frac{T+2}{T+1}\to\frac12$. The survival probability is the probability of never emitting EOS, so the mass on finite strings is $1-\frac12$.

**Exercise 33.6.** For the Good–Turing estimator, show that $\mathbb E[N_1/n]-\mathbb E[M_0]\ge0$ and find the largest possible bias and a distribution that attains it.

*Solution.* The difference is $\sum_ip_i^2(1-p_i)^{n-1}\ge0$. Since $u(1-u)^{n-1}$ is maximised at $u=1/n$, the difference is at most $\frac1n(1-\frac1n)^{n-1}\approx\frac1{en}$, a slightly sharper bound than $1/n$. The uniform distribution over $n$ types attains it exactly: $n\cdot\frac1{n^2}(1-\frac1n)^{n-1}=\frac1n(1-\frac1n)^{n-1}$.

**Exercise 33.7.** A tokenizer has vocabulary $\lbrace\texttt a,\texttt b,\texttt{ab}\rbrace$ with greedy longest match, and a model of canonical token sequences is exact. A prompt ends with the token `b`. Is there a prompt-boundary bias for the next character?

*Solution.* No for this vocabulary: no token begins with `b` and extends it, so the token `b` can never be absorbed into a longer token by later characters, and the next-token distribution after `b` is the correct next-character distribution. The bias arises only when the final token is a proper prefix of some other token.

**Exercise 33.8.** Under the desmoothing model $q=(1-\lambda)p+\lambda/V$, for which thresholds $\eta$ does the rule $q_i\ge\eta$ keep every token of $p$'s support and no junk token?

*Solution.* Junk tokens have $q_i=\lambda/V$; support tokens have $q_i=(1-\lambda)p_i+\lambda/V$. Any $\eta$ with $\lambda/V< \eta\le(1-\lambda)\min_{i\in\mathrm{supp}\thinspace p}p_i+\lambda/V$ works. Such an $\eta$ exists for every context, but its range depends on the smallest true probability, which is why fixed thresholds must trade the two errors and why $\eta$-sampling lowers the threshold for high-entropy contexts.

**Exercise 33.9.** Prove the factorisation $p(y_t\mid y_{< t},y\in\mathcal L)=p(y_t\mid y_{< t})\thinspace\mathrm{EFG}(y_{\le t})/\mathrm{EFG}(y_{< t})$.

*Solution.* By Bayes' rule, $p(y_t\mid y_{< t},\mathcal L)=p(y_t\mid y_{< t})P(\mathcal L\mid y_{\le t})/P(\mathcal L\mid y_{< t})$, and $P(\mathcal L\mid y_{\le t})$ is the model mass of valid completions of $y_{\le t}$, which is $\mathrm{EFG}(y_{\le t})$. Multiplying the factors over $t$ telescopes to $p(y)\mathbf 1[y\in\mathcal L]/\mathrm{EFG}(\varnothing)$, the conditional distribution.

**Exercise 33.10.** A sentiment model trained on reviews of books reaches 0.91 accuracy in validation and 0.78 on kitchen appliances. Give three causes and how you would test each.

*Solution.* (1) Domain-specific polarity words ("leaks", "dull" mean different things); test by comparing feature weights or attributions on the two domains and evaluating on a small labelled appliance set. (2) Different label distribution (more one-star appliance reviews); test by comparing class priors and per-class recall, and recalibrate the threshold or prior. (3) Vocabulary not seen in training (product terms); test by measuring the out-of-vocabulary rate or the encoder's performance on sentences with unseen terms. The fix in each case is target-domain data: continued pretraining on unlabelled appliance reviews (ULMFiT's stage 2) and a few hundred labelled examples, evaluated per category.

### Graded practice on the foundations

The next exercises go from short hand calculations to questions of the kind asked in coding and research interviews. Try each one before reading its solution.

**Exercise 33.11 (easy).** A collection has 1,000 documents. The word "gradient" appears 3 times in a document and in 10 documents overall. The word "model" appears 8 times in the same document and in 800 documents overall. Which one has the larger TF-IDF weight?

*Solution.* "Gradient" gets $3\log(1000/10)=3\cdot4.605=13.8$. "Model" gets $8\log(1000/800)=8\cdot0.223=1.79$. "Gradient" wins although it occurs less often, because it separates this document from most others.

**Exercise 33.12 (easy, common interview question).** Train BPE by hand for three merges on "hug" (10 times), "pug" (5) and "hugs" (5), starting from characters. Then encode "pugs" and "mug".

*Solution.* The pair counts are `h u` 15, `u g` 20, `p u` 5 and `g s` 5. The first merge is `u g` → `ug`. The words are now `h ug`, `p ug` and `h ug s`, and the pair counts are `h ug` 15, `p ug` 5, `ug s` 5. The second merge is `h ug` → `hug`. Now `p ug` has 5 and `hug s` has 5. This is a tie, and the algorithm needs a fixed rule to break it. Taking alphabetical order, the third merge is `hug s` → `hugs`.

"Pugs" is encoded as `p ug s`: only `u g` applies. "Mug" becomes `m ug`, but `m` was never in the training text. A character-level BPE needs an unknown token for it. A byte-level BPE keeps the byte of `m` as an ordinary token.

**Exercise 33.13 (easy).** Model A has a loss of 3.2 bits per token with a tokenizer that averages 4.0 bytes per token. Model B has 2.9 bits per token with 3.4 bytes per token, on the same text. A colleague says that B is better because its loss is lower. Is this right?

*Solution.* Per byte, A spends $3.2/4.0=0.800$ bits and B spends $2.9/3.4=0.853$ bits. A gives the text a higher probability. B's loss per token is lower only because each of its tokens covers less text. The conclusion holds if both were scored on the same bytes with the same normalization and context.

**Exercise 33.14 (medium, coding).** Write a function that samples a token from logits with temperature, top-k, top-p and min-p. State the order of the operations and the edge cases an interviewer would test.

*Solution.* Apply the temperature first, then each filter, and normalize at the end. The cases to test are: temperature zero, which must mean argmax and not a division by zero; the token that crosses the top-p threshold, which must be kept; at least one token must always survive; and large logits must not overflow. In the code below the filters are applied one after the other, and each sees the probabilities normalized after the previous one.

```python
import numpy as np

def s33_filter(logits, temperature=1.0, top_k=None, top_p=None, min_p=None):
    """Probabilities after temperature, top-k, top-p and min-p, applied in this order."""
    z = np.asarray(logits, float)
    if z.ndim != 1 or z.size == 0 or np.isnan(z).any() or np.isposinf(z).any() or np.isneginf(z).all():
        raise ValueError("logits must be a nonempty vector with a finite entry and no NaN or +inf")
    if temperature < 0 or (top_k is not None and top_k < 1):
        raise ValueError("temperature must be >= 0 and top_k >= 1")
    if (top_p is not None and not 0 < top_p <= 1) or (min_p is not None and not 0 <= min_p <= 1):
        raise ValueError("top_p must be in (0, 1] and min_p in [0, 1]")
    if temperature == 0:
        return np.eye(z.size)[z.argmax()]
    p = np.exp((z - z.max()) / temperature)          # subtracting the maximum prevents overflow
    p /= p.sum()
    if top_k is not None and top_k < p.size:
        drop = np.argsort(-p, kind="stable")[top_k:]
        p[drop] = 0; p /= p.sum()
    if top_p is not None:
        order = np.argsort(-p, kind="stable")
        mass_before = np.cumsum(p[order]) - p[order]
        p[order[mass_before >= top_p]] = 0           # keep a token if the mass before it is below top_p
        p /= p.sum()
    if min_p is not None:
        p[p < min_p * p.max()] = 0; p /= p.sum()
    return p

s33_z = np.log([.5, .2, .15, .1, .05])
assert np.allclose(s33_filter(s33_z, top_k=2), [.5 / .7, .2 / .7, 0, 0, 0])
assert (s33_filter(s33_z, top_p=.8) > 0).sum() == 3
assert (s33_filter(s33_z, temperature=.5, top_p=.8) > 0).sum() == 2
assert (s33_filter(s33_z, min_p=.15) > 0).sum() == 4
assert s33_filter(s33_z, temperature=0).argmax() == 0
assert (s33_filter(s33_z, top_p=1e-9) > 0).sum() == 1            # one token always survives
assert np.isfinite(s33_filter([1e5, 0, -np.inf])).all()
s33_draws = np.random.default_rng(3311).choice(5, size=100_000, p=s33_filter(s33_z, top_p=.8))
print("empirical frequencies", (np.bincount(s33_draws, minlength=5) / 100_000).round(3))
```

Sorting costs $O(V\log V)$ per step. When $k$ is small, a partial selection such as `np.argpartition` finds the top $k$ in $O(V)$.

**Exercise 33.15 (medium, debugging).** A team fine-tunes a model on prompt and response pairs. In training they join the two strings and tokenize the result. In serving they tokenize the prompt alone and let the model continue. The training loss is good, but the served answers often start badly. Use the merges `b c` (rank 1) and `a b` (rank 2) to show a possible cause, and give a fix.

*Solution.* Let the prompt be "ab" and the response "c". In training the joined string "abc" is encoded as `a bc`. In serving the prompt alone is encoded as `ab`. The model never saw `ab` followed by `c` in this position, so its prediction there is unreliable. There is a second problem. The boundary between prompt and response falls inside the token `bc`, so no loss mask over whole tokens can separate the two correctly.

The usual fix is to tokenize the prompt and the response separately in training as well, or to place a special token between them that no merge can cross. Chat templates do the latter. Before blaming the model, compare the exact token ids that training and serving produce for the same example. The same comparison finds other common errors: a start token added twice, a missing space after the role marker, or a different template version.

**Exercise 33.16 (medium).** A colleague trains skip-gram using only real pairs, without negatives, to save time. The loss goes to nearly zero. What do the embeddings look like, and why?

*Solution.* The objective is then only $-\log\sigma(u_w^\top v_c)$ on observed pairs. Making every dot product larger always lowers it. Setting all vectors to the same vector and multiplying it by a growing constant brings the loss as close to zero as we like. All words get the same direction, so the embeddings carry no information. This is a collapse, as in contrastive learning without negatives (Chapter 25). The negatives are what forces the vectors of unrelated words apart. In the formula for the optimum, $m=0$ gives $x=\log(\ell/m)\to\infty$.

**Exercise 33.17 (hard).** Kneser-Ney can be derived. Keep the form $p(w\mid h)=\max(c(h,w)-d,0)/c(h)+\lambda(h)\thinspace r(w)$ with $0< d\le1$ and $\lambda(h)=d\thinspace N_{1+}(h)/c(h)$. Which $r$ makes the model reproduce the observed frequency of every word, in the sense that $\sum_h c(h)\thinspace p(w\mid h)=c(w)$, where $c(w)=\sum_h c(h,w)$?

*Solution.* Multiply the model by $c(h)$ and sum over the histories. The counts are integers and $d\le1$, so the maximum equals $c(h,w)-d$ whenever the pair was seen and zero otherwise. Let $M(w)$ be the number of different histories that precede $w$. Then

```math
\sum_h c(h)\thinspace p(w\mid h)=c(w)-d\thinspace M(w)+d\thinspace r(w)\sum_hN_{1+}(h).
```

Setting this equal to $c(w)$ cancels $c(w)$ and $d$, and gives $r(w)=M(w)/\sum_hN_{1+}(h)$. The denominator counts all different bigrams. This is exactly the continuation probability. The word lost $d$ once for each different history, so it must get mass back in proportion to the number of histories and not to its frequency.

For "francisco" in the table of this chapter, $c(w)=6$, $M(w)=1$ and there are 6 different bigrams, so the total is $6-0.75+0.75\cdot6\cdot\frac16=6$, as required. With raw frequencies the total would be $6-0.75+0.75\cdot6\cdot\frac6{13}=7.33$, and the model would predict "francisco" too often.

**Exercise 33.18 (hard).** Adding a constant to all logits does not change the softmax. Show that the multiplicative repetition penalty does not have this property, and that the additive penalty does. Why does it matter in practice?

*Solution.* Take two tokens with logits $(2,1)$, where the first has already appeared, and $\theta=2$. The penalized logits are $(1,1)$, so each token has probability $0.5$. Now subtract 2 from both, giving $(0,-1)$. The original distribution is the same. The penalty leaves a logit of zero unchanged, so the first token has probability $e^0/(e^0+e^{-1})=0.731$. The effect depends on an offset that has no meaning for the model.

With the additive penalty the first logit becomes $z_1-\alpha$. After a shift by $s$ it is $z_1+s-\alpha$, and the second is $z_2+s$. The difference between them does not contain $s$, so the probabilities do not change. In practice a value of $\theta$ tuned for one model may be far too strong or too weak for another whose logits have a different typical offset. Applying the multiplicative rule to log-probabilities, which are always at most zero, removes the dependence on the offset.

**Exercise 33.19 (hard, design).** You must choose the tokenizer for a new model for source code and ten languages. What do you decide, and how do you test it before spending the training budget?

*Solution.* Start with byte-level BPE, so that every file and script can be represented. Decide the pre-tokenization rules explicitly: how runs of spaces are treated, which matters for indentation in code, and how digits are grouped, which matters for arithmetic. Train on a sample whose language mixture is chosen on purpose, since the web distribution would give most merges to English. Reserve special tokens for chat roles, tools and padding, and make sure that user text can never produce them.

Before pretraining, measure bytes per token for each language and for code, the round trip from text to tokens and back on difficult Unicode, the number of tokens that never occur in the training data (possible glitch tokens), and the encoding speed. The vocabulary size is a trade: it shortens sequences but adds $2Vd$ parameters when the embedding and the output layer are not shared. With $V=128{,}000$ and $d=4096$ this is about 1.05 billion. Then train small models with two or three candidates on the same bytes, and compare them in bits per byte and on downstream tasks for each language. Loss per token cannot be used for this comparison. The remaining uncertainty is whether the ranking of small models holds at full scale, so it helps to test at two sizes.

```python
import math
import numpy as np

# Exercises 33.11, 33.13, 33.17-33.19: numbers.
assert abs(3 * math.log(100) - 13.8) < .02 and abs(8 * math.log(1000 / 800) - 1.79) < .01
assert abs(3.2 / 4 - .8) < 1e-12 and abs(2.9 / 3.4 - .853) < 5e-4
# Exercise 33.12: three merges with an alphabetical tie-break.
s33_hw, s33_hm = {tuple("hug"): 10, tuple("pug"): 5, tuple("hugs"): 5}, []
for _ in range(3):
    c = Counter()
    for w, n in s33_hw.items():
        for pair in zip(w, w[1:]): c[pair] += n
    best = min(c, key=lambda pair: (-c[pair], pair)); s33_hm.append(best)
    s33_hw = {tuple(s33_bpe("".join(w), s33_hm)): n for w, n in s33_hw.items()}
assert s33_hm == [("u", "g"), ("h", "ug"), ("hug", "s")]
assert s33_bpe("pugs", s33_hm) == ["p", "ug", "s"] and s33_bpe("mug", s33_hm) == ["m", "ug"]
# Exercise 33.15: joint and separate tokenization disagree.
s33_m = [("b", "c"), ("a", "b")]
assert s33_bpe("abc", s33_m) == ["a", "bc"] and s33_bpe("ab", s33_m) + s33_bpe("c", s33_m) == ["ab", "c"]
# Exercise 33.17: the marginal is preserved only by the continuation distribution.
s33_hist = Counter()
for (h, _), n in s33_big.items(): s33_hist[h] += n
for w in s33_words:
    assert abs(sum(n * s33_kn(w, h) for h, n in s33_hist.items()) - s33_uni[w]) < 1e-12
s33_wrong = sum(n * s33_kn("francisco", h, low=s33_freq) for h, n in s33_hist.items())
print("marginal of 'francisco' with raw frequencies:", round(s33_wrong, 2))
assert abs(s33_wrong - 7.33) < .005
# Exercise 33.18: the multiplicative penalty depends on the offset of the logits.
def s33_pen(z, theta=2.0):
    z = np.array(z, float); z[0] = z[0] / theta if z[0] > 0 else z[0] * theta
    return np.exp(z) / np.exp(z).sum()
assert np.allclose(s33_pen([2, 1]), .5) and abs(s33_pen([0, -1])[0] - .731) < 5e-4
assert 2 * 128_000 * 4096 == 1_048_576_000
```

## Fundamentals and follow-up

### Sequence likelihood and token boundaries

**Fundamentals.** A language model assigns successive observed token probabilities $1/2$ and $1/4$, conditioning the second on the first. What is the joint probability of the two-token prefix?

**Follow-up.** Two tokenizers encode the same eight-character string as 2 and 4 tokens. Their total negative log-likelihoods in natural units are 4 and 5. Compare their per-token and per-character losses.

### Worked solutions

**Fundamentals.** The chain rule multiplies the first token probability by the conditional second probability. The product is $1/8$.

**Follow-up.** The per-token losses are 2 and $5/4=1.25$. Per character they are $4/8=0.5$ and $5/8=0.625$. A per-token comparison uses different denominators, so it favors the second model here even though its score per character on the fixed string is worse. Ensure both scores use comparable boundaries and conventions.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS229 (2026)](source:C01); [MIT Deep Learning (Fall 2026)](source:C02); [Stanford CS336 (Spring 2026)](source:C05). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

For the applied tasks: Howard and Ruder, "Universal language model fine-tuning for text classification" (ACL 2018, [arXiv:1801.06146](https://arxiv.org/abs/1801.06146)); Peters et al., "Deep contextualized word representations" (ELMo, NAACL 2018); Devlin et al., "BERT" (NAACL 2019); Mosbach, Andriushchenko and Klakow, "On the stability of fine-tuning BERT" (ICLR 2021); Sun et al., "How to fine-tune BERT for text classification?" (2019); Lample et al., "Neural architectures for named entity recognition" (NAACL 2016); Tjong Kim Sang and De Meulder, "Introduction to the CoNLL-2003 shared task" (2003); Zheng et al., "OpenTag: open attribute value extraction from product profiles" (KDD 2018); Wang and Manning, "Baselines and bigrams" (ACL 2012); Socher et al., "Recursive deep models for semantic compositionality over a sentiment treebank" (EMNLP 2013); Hutto and Gilbert, "VADER" (ICWSM 2014); Blitzer, Dredze and Pereira, "Biographies, Bollywood, boom-boxes and blenders: domain adaptation for sentiment classification" (ACL 2007); Pontiki et al., "SemEval-2014 Task 4: aspect based sentiment analysis" (2014).

Jurafsky and Martin, *Speech and Language Processing* (3rd ed. draft, freely available), covers n-grams, smoothing, embeddings, tagging, and decoding; *Foundations of Large Language Models* ([B09](source:B09)) covers tokenization, Transformer families, and decoding for modern LLMs; *Dive into Deep Learning* ([B02](source:B02)) implements word2vec, BERT, and seq2seq. Primary sources: Chen and Goodman, "An empirical study of smoothing techniques for language modeling" (1999); Bengio et al., "A neural probabilistic language model" (2003); Mikolov et al. (2013); Levy and Goldberg (2014); Pennington, Socher, and Manning, "GloVe" (2014); Sennrich, Haddow, and Birch (2016) for BPE; Kudo (2018) and Kudo and Richardson (2018) for unigram tokenization and SentencePiece; Radford et al. (2019) for byte-level BPE; Holtzman et al., "The curious case of neural text degeneration" (2020); Keskar et al., "CTRL: a conditional Transformer language model for controllable generation" (2019, arXiv:1909.05858); Raffel et al., "T5" (2020); Lee et al., "Deduplicating training data makes language models better" (2022).

For the theory sections added in November 2026: Cover and Thomas, *Elements of Information Theory* (2nd ed., 2006), for entropy rates, the Shannon–McMillan–Breiman theorem and arithmetic coding; Good, "The population frequencies of species and the estimation of population parameters" (1953), and McAllester and Schapire, "On the convergence rate of Good–Turing estimators" (2000); Du et al., "A measure-theoretic characterization of tight language models" (2022, arXiv:2212.10502); Kudo, "Subword regularization" (2018); Rajaraman, Jiao and Ramchandran, "Toward a theory of tokenization in LLMs" (2024, arXiv:2404.08335); Whittington, Bachmann and Pimentel, "Tokenisation is NP-complete" (2024, arXiv:2412.15210); Zouhar et al., "Tokenization and the noiseless channel" (2023, arXiv:2306.16842); Tao et al., "Scaling laws with vocabulary" (2024, arXiv:2407.13623); Liu et al., "SuperBPE" (2025, arXiv:2503.13423); Pagnoni et al., "Byte Latent Transformer" (2024, arXiv:2412.09871); Phan et al., "Exact byte-level probabilities from tokenized language models" (2024, arXiv:2410.09303); Delétang et al., "Language modeling is compression" (2023, arXiv:2309.10668); Kumar and Byrne, "Minimum Bayes-risk decoding for statistical machine translation" (2004); Hewitt, Manning and Liang, "Truncation sampling as language model desmoothing" (2022, arXiv:2210.15191); Meister et al., "Locally typical sampling" (2022, arXiv:2202.00666); Nguyen et al., "Min-p sampling" (2024, arXiv:2407.01082); Park et al., "Grammar-aligned decoding" (2024, arXiv:2405.21047); Nie et al., "Large language diffusion models" (2025, arXiv:2502.09992). The 2024–2025 papers were read in their abstracts and, for the formulas quoted (the $\eta$ threshold, the tightness condition, the LLaDA loss), in their HTML versions.
