# Search, query understanding, and ranking systems

A user searches for “wireless noise-cancelling headphones under 200 euros.” Some words describe a product family, and the price is a constraint that the result must satisfy. The search engine needs to preserve both when spelling, synonyms, or an incomplete catalogue make the query hard to match.

The following sections start with how to tell whether a search helped. They then trace the query through term matching, semantic retrieval, ranking, and the decision to return a result or ask for clarification.

## Objectives and metrics

The goal of search is to satisfy the information need behind the query with as little effort as possible. **Navigational** queries seek one specific target (a website, a product by name, a model number) and are satisfied by putting it first. **Informational** queries seek knowledge and may be satisfied by several documents or by an answer. **Transactional** queries seek to do something (buy, download). In product search, the objective is usually successful purchases (net of returns) per query, with relevance and the user's effort as constraints.

**Offline metrics** use graded relevance judgments: NDCG at $K$ for ranked lists with graded relevance, mean reciprocal rank when one result suffices, precision at $K$, and recall at $K$ for retrieval stages (Chapter 11). **Online metrics** capture success and effort: click-through rate, the **success rate** (a click followed by a long dwell or a purchase), **abandonment** (no click; ambiguous, since a good answer on the results page also yields no click), **query reformulation rate** (the user rephrased, usually indicating failure), time to success, the **zero-result rate**, and purchases and revenue per query in commerce. **Guardrails** include an **exact-match guardrail** (queries naming a specific item must return it at the top), latency, and the share of results from spam or low-quality sources.

A small case shows what two of these metrics reward. Raters give each result a grade from 0 (useless) to 3 (perfect). A ranker returns three results with grades 3, 0 and 2, in this order. NDCG turns a grade $g$ into a gain $2^g-1$, so the gains are 7, 0 and 3. It divides the gain at position $i$ by $\log_2(i+1)$, because people look less at lower positions. The divisors are 1, 1.585 and 2, and the sum is $7+0+3/2=8.5$. The best possible order is 3, 2, 0, with the sum $7+3/1.585\approx8.893$. NDCG is the ratio, $8.5/8.893\approx0.956$.

Now move the useless result to the top: 0, 3, 2. The sum is $7/1.585+3/2\approx5.917$ and NDCG falls to 0.665. An error at the first position costs much more than an error at the second.

The reciprocal rank looks only at the first good result. It is $1/1$ for the first list and $1/2$ for the second. Everything after that first good result is ignored. This suits a search for one specific page. It does not suit a shopper who wants to compare several headphones. Choose the metric from the way the results are used.

### Two searches with zero clicks

One search shows the closing time of a shop directly on the results page. The user reads it and leaves without clicking. A second search returns several unrelated pages. That user also leaves without clicking. In both cases the click count is zero. Only the first session succeeded.

Suppose two designs each receive 100 answerable queries and get 30 clicks. For this exercise, every click leads to a successful outcome. In design A, a review of the unclicked sessions finds 40 more successes from direct answers. In design B, the same review finds 10. The click rate is 30% for both. The measured task success rates are $`(30+40)/100=70\%`$ and $`(30+10)/100=40\%`$. In a real study, sample and judge clicked sessions as well. A click can open an irrelevant page, and a second query can indicate either failure or a productive follow-up.

For the interview follow-up, explain how you would measure success without being shown the session's eventual outcome. Start with a small labelled set where a reviewer sees the query and verifies the returned answer. Report accuracy and coverage for direct answers. Add a separate reformulation and abandonment analysis for ordinary results, stratified by query type. For example, an identifier lookup may need an exact product match even when a longer, descriptive query benefits from semantic retrieval.

## Query understanding

Before retrieval, the query is analysed. **Normalization** lowercases, normalizes Unicode and punctuation, and handles units and numbers ("200€", "200 eur"). **Tokenization and stemming** or lemmatization map "running" to "run" so that inflected forms match; stemming raises recall and occasionally conflates distinct meanings. **Stop words** are often kept for phrase matching ("the who", "to be or not to be"). **Spelling correction** fixes typos with a noisy-channel model: choose the correction $c$ that maximizes

```math
P(c\mid q)\propto P(c)\thinspace P(q\mid c),
```

where $P(c)$ is a language model of queries (how common the corrected query is) and $P(q\mid c)$ an error model (how likely this misspelling is, from edit distance and keyboard proximity, learned from logs of users correcting themselves). Whether to **auto-correct** or to show "did you mean" depends on confidence: auto-correcting a rare but valid term (a brand name, a technical term) is a costly error, so the system auto-corrects only when the original query has few results and the correction is highly probable, and searches both when uncertain.

Read the formula with one example. A user types "ipone". In a log of one million queries, "iphone" was the intended query 9,000 times, and "ipone" was really meant 3 times (it is the name of a brand of motor oil). Suppose a person who wants "iphone" makes exactly this typo with probability 0.002, and a person who wants "ipone" types it correctly with probability 0.98. For each candidate, multiply how common it is by how likely it leads to what we saw:

| Candidate | Intended, per million | Probability of typing "ipone" | Product |
|---|---|---|---|
| iphone | 9,000 | 0.002 | 18.00 |
| ipone | 3 | 0.98 | 2.94 |

The probability that the user meant "iphone" is $18/(18+2.94)\approx0.86$. This is high but far from certain, so the page can show results for "iphone" and offer "search instead for ipone".

The same formula protects rare words. Someone searches for "dynamo", a component of PyTorch. It was the intended query 40 times per million. The word "dynamic" is far more common, 3,000 times, but it takes two edits to get from one to the other, with a probability of perhaps 0.00005. The products are $40\times0.98=39.2$ and $3{,}000\times0.00005=0.15$. The rare word stays.

An **edit** is one inserted, deleted or replaced letter, and often also two swapped neighbours. The smallest number of edits between two words is their **edit distance**. Chapter 119 computes it with a table. It says how far apart two spellings are, but not which one is meant: "form" and "from" are both ordinary words. That is why the formula needs $P(c)$ as well, and why the neighbouring words of the query help.

**Query rewriting and expansion** add synonyms, abbreviations and related terms ("tv" to "television"), mined from co-click data (queries that lead to clicks on the same documents are related) or generated by models. Expansion raises recall and risks drift: "apple" expanded to "fruit" is wrong for most product searches. **Query classification** predicts the category, intent, and attributes: "running shoes for women size 38" maps to the category Shoes > Running, gender women, size 38. These predictions become filters (hard constraints) or ranking features (soft constraints). Distinguishing **hard** from **soft** constraints matters: a size or a "prime eligible" filter must be honoured exactly, while "cheap" or "comfortable" should influence ranking. **Language models** now perform query understanding well: rewriting conversational queries into keyword form, extracting attributes, generating multiple queries for different interpretations (multi-query retrieval), and handling the long tail. Their latency and cost confine them to offline precomputation for frequent queries or to a fraction of traffic, and their rewrites must be monitored for drift from the user's intent.

Whether to treat an extracted attribute as hard or soft depends on how sure the parser is. Suppose the parser reads "size 38" as a shoe size. If the reading is right and we filter by it, the user succeeds with probability 0.8. If the reading is wrong, the filter removes everything useful and the user fails. If we only raise the matching products in the ranking, the user succeeds with probability 0.7 when the reading is right and 0.6 when it is wrong. With $p$ for the probability that the reading is right, filtering is better when

```math
0.8\thinspace p>0.7\thinspace p+0.6\thinspace(1-p)\quad\Longleftrightarrow\quad p>\frac{0.6}{0.7}\approx0.857 .
```

So filter when the parser is confident, and use a ranking feature otherwise. A value the user selected with a checkbox needs no such calculation. It is certain, and it is always a filter.

A full parse of one query may look like this. The query is "waterproof running shoes women size 38 under 100 euros".

| Part of the query | Meaning | Use |
|---|---|---|
| running shoes | category | filter if confident, otherwise a feature |
| women, size 38 | attributes | filter |
| under 100 euros | price limit | filter |
| waterproof | attribute that sellers often forget to fill in | feature, plus a match in the text |

The last row shows a second reason for a soft constraint. Here the parser is right, but the catalogue is incomplete. A strict filter would remove good waterproof shoes whose seller never filled in the field.

**Autocomplete** is a separate system with a much tighter time limit, because it answers after every key press. Chapter 100 designs it in full.

## Lexical retrieval

The **inverted index** maps each term to a **posting list** of the documents containing it, with term frequencies and often positions (for phrase queries). A query retrieves documents by traversing the posting lists of its terms. Posting lists are sorted by document identifier and compressed (delta encoding of identifiers with variable-byte or bit-packed codes), so that billions of postings fit in memory or fast storage.

The name is easiest to understand on a tiny collection. Take five product titles:

| Document | Text |
|---|---|
| 1 | red gaming mouse |
| 2 | wireless gaming keyboard |
| 3 | red mechanical keyboard |
| 4 | wireless mouse with mouse pad |
| 5 | mouse pad |

The table goes from a document to its words. To answer a search we need the opposite direction, from a word to its documents. That is what "inverted" means:

| Term | Posting list (document: positions of the word) |
|---|---|
| wireless | 2: 1; 4: 1 |
| mouse | 1: 3; 4: 2 and 4; 5: 1 |
| pad | 4: 5; 5: 2 |
| keyboard | 2: 3; 3: 3 |

The other words have lists too. With this table, the word "mouse" costs one lookup and three postings. The number of documents without the word no longer matters, and that is why the method works for billions of documents.

**AND, OR and phrases.** The query "wireless AND mouse" needs the documents in both lists, the **intersection**: only document 4. The query "wireless OR mouse" needs the **union**: 1, 2, 4 and 5. Both can be found in one pass, because the lists are sorted. Put one finger on the first entry of each list. If the two entries are equal, keep the document and move both fingers. If not, move the finger on the smaller entry: that document cannot appear later in the other list, since everything there is larger. For lists of lengths $m$ and $n$ this takes at most $m+n$ steps.

When one list is very short, it is better to jump. With 100 entries against 1,000,000, one pass may read about a million entries. Looking up each of the 100 entries by binary search takes about $100\times20=2{,}000$ steps. This is why a system starts with the rarest word of a query.

A **phrase** query such as "mouse pad" also uses the positions. A document matches if "pad" stands exactly one position after "mouse". In document 4, "mouse" is at 2 and 4 and "pad" is at 5, and $4+1=5$, so it matches. Without positions, a text such as "pad for a gaming mouse" would match too. The same positions give softer evidence: words that are close together count more than words that are far apart.

This kind of retrieval, with AND, OR and phrases, is called **Boolean retrieval**. It says which documents match, but not which one is best. For that we need a score.

**From counting to BM25.** The simplest score counts how often the query words occur in the document. It has three faults, and each part of BM25 repairs one of them. First, all words count the same, so "the" matters as much as "mouse". The repair is a weight that is larger for rare words, the **inverse document frequency**. Multiplying the count by this weight gives the older score called **TF–IDF** (term frequency times inverse document frequency). Second, a text that repeats a word 100 times gets 100 times the score of a text that says it once. The repair is a factor that flattens out, called **saturation**. Third, long documents contain more words of every kind and match more often by accident. The repair is a correction for length.

**BM25** scores a document by adding a contribution for each matched query term. Let $q$ be the set of distinct tokens in the query and $d$ a document. The frequency $f(t,d)$ counts occurrences of token $t$ in $d$. For a collection of $N$ documents, let $n_t$ count the documents containing $t$, and let $\bar L$ be the average document length in tokens. Write $L_d$ for the length of $d$. Use parameters $k_1>0$ and $0\le b\le1$ and assume $\bar L>0$. This version uses the natural logarithm $\ln$ and scores each distinct query token once. A system that gives extra weight to repeated query terms must specify that separately.

```math
\begin{aligned}
A_d&=k_1(1-b+bL_d/\bar L),\\
\mathrm{IDF}(t)&=\ln\!\left(1+\frac{N-n_t+0.5}{n_t+0.5}\right),\\
\mathrm{BM25}(q,d)&=\sum_{t\in q}\mathrm{IDF}(t)
  \frac{(k_1+1)f(t,d)}{f(t,d)+A_d}.
\end{aligned}
```

The inverse document frequency $\mathrm{IDF}(t)$ gives rarer terms more weight. A term absent from $d$ contributes zero. If the term appears once in an average-length document, then $A_d=k_1$ and the frequency factor is exactly one. As the frequency grows, the factor approaches $k_1+1$. The first few matches can help considerably, but each additional repeat adds less. If $b>0$, increasing the document length while holding the count fixed increases $A_d$ and lowers the contribution. Fielded variants such as BM25F allow titles and other fields to carry different weight. [Robertson and Zaragoza, The Probabilistic Relevance Framework](https://doi.org/10.1561/1500000019).

For example, consider one query term appearing in 9 of 19 documents. Its inverse document frequency is $\ln(1+10.5/9.5)=\ln(20/9.5)\approx0.744$. Take $k_1=1.2$ and $b=0.75$. One match in an average-length document contributes about $0.744$. Two matches in a document twice as long give $A_d=1.2(0.25+1.5)=2.1$, so the score is about $0.744(4.4/4.1)=0.798$. Doubling both the count and the length barely changed the score. That is a useful hand check for a retrieval implementation.

**A complete ranking by hand.** Return to the five titles and search for "wireless mouse", with $k_1=1.2$ and $b=0.75$. The lengths are 3, 3, 3, 5 and 2, so $\bar L=16/5=3.2$. The word "wireless" is in 2 of 5 documents and "mouse" in 3 of 5:

```math
\begin{aligned}
\mathrm{IDF}(\text{wireless})&=\ln\!\left(1+\tfrac{5-2+0.5}{2+0.5}\right)=\ln2.4\approx0.875,\\
\mathrm{IDF}(\text{mouse})&=\ln\!\left(1+\tfrac{5-3+0.5}{3+0.5}\right)=\ln1.714\approx0.539 .
\end{aligned}
```

Document 4 has 5 words, so $A_4=1.2\thinspace(0.25+0.75\times5/3.2)\approx1.706$. It contains "wireless" once and "mouse" twice:

```math
0.875\cdot\frac{2.2\times1}{1+1.706}+0.539\cdot\frac{2.2\times2}{2+1.706}\approx0.712+0.640=1.352 .
```

For the documents with three words, $A\approx1.144$, and for document 5, with two words, $A\approx0.863$. The other scores are:

| Document | wireless | mouse | Score |
|---|---|---|---|
| 4: wireless mouse with mouse pad | 0.712 | 0.640 | 1.352 |
| 2: wireless gaming keyboard | 0.898 | 0 | 0.898 |
| 5: mouse pad | 0 | 0.637 | 0.637 |
| 1: red gaming mouse | 0 | 0.553 | 0.553 |
| 3: red mechanical keyboard | 0 | 0 | 0 |

Three things are worth noticing. The document with both words wins. The keyboard comes second, because "wireless" is rarer than "mouse" in this collection. And the mouse pad comes before the real mouse, because its title is shorter. BM25 counts words; it does not know that a mouse pad is not a mouse. This is the kind of error that query classification and a learned ranker must repair.

In product search, words in the title should count more than words in the description. The simplest **fielded** score computes one BM25 score per field and adds them with weights, for example $S=3S_{\text{title}}+2S_{\text{brand}}+S_{\text{description}}$. The weights are chosen on judged queries. Adding separate scores has a weakness: a word repeated in three fields is counted three times without saturation between the fields. BM25F first adds the weighted counts of the fields and applies the saturation once.

The next block builds this index and repeats the calculation.

```python
import math
from collections import defaultdict

tx_docs = {1: "red gaming mouse", 2: "wireless gaming keyboard", 3: "red mechanical keyboard",
           4: "wireless mouse with mouse pad", 5: "mouse pad"}
tx_index = defaultdict(dict)                       # term -> {document: [positions, starting at 1]}
for tx_d, tx_text in tx_docs.items():
    for tx_p, tx_w in enumerate(tx_text.split(), start=1):
        tx_index[tx_w].setdefault(tx_d, []).append(tx_p)

def tx_phrase(first, second):
    both = tx_index[first].keys() & tx_index[second].keys()
    return sorted(d for d in both if any(p + 1 in tx_index[second][d] for p in tx_index[first][d]))

def tx_bm25(query, k1=1.2, b=0.75):
    lengths = {d: len(text.split()) for d, text in tx_docs.items()}
    mean_length, scores = sum(lengths.values()) / len(lengths), defaultdict(float)
    for t in set(query.split()):
        postings = tx_index.get(t, {})
        idf = math.log(1 + (len(tx_docs) - len(postings) + 0.5) / (len(postings) + 0.5))
        for d, positions in postings.items():      # only documents that contain the term are touched
            f, a = len(positions), k1 * (1 - b + b * lengths[d] / mean_length)
            scores[d] += idf * f * (k1 + 1) / (f + a)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))

print("mouse:", dict(tx_index["mouse"]), " phrase 'mouse pad':", tx_phrase("mouse", "pad"))
print([(d, round(s, 3)) for d, s in tx_bm25("wireless mouse")])
assert [d for d, _ in tx_bm25("wireless mouse")] == [4, 2, 5, 1]
```

Lexical retrieval remains essential. It matches exact identifiers, model numbers, names and rare terms precisely, is interpretable, needs no training, generalizes to new documents immediately, and is fast. Its weakness is **vocabulary mismatch**: "laptop" does not match "notebook computer", and "how to fix a leaking tap" does not match "faucet drip repair".

### Index compression and its entropy bound

An inverted index is mostly posting lists, so its size, and with it the number of machines and how much fits in memory, is set by how few bits a posting can take. The information-theoretic answer comes from counting. A term that occurs in $n$ of $N$ documents has a posting list that is one of $\binom{N}{n}$ possible subsets, so a code with one fixed length for all possible lists needs at least $\log_2\binom{N}{n}\approx n\log_2(eN/n)$ bits for it when $n\ll N$, about $\log_2(N/n)+1.44$ bits per posting. The same bound appears from the gaps between consecutive document identifiers: if the $n$ documents are spread at random, each gap is approximately geometric with success probability $p=n/N$, whose entropy is

Start with four postings to see where the saving comes from. A word occurs in documents 3, 7, 130 and 1000. Stored as ordinary 32-bit numbers, they take 16 bytes. Now store the first number and then only the **gaps**, the differences between neighbours: 3, 4, 123 and 870. The original numbers come back by adding up. The gaps are smaller, and small numbers need fewer digits.

**Variable-byte** coding uses seven bits of each byte for the number and one bit to say whether another byte follows. One byte is enough up to 127. The first three gaps take one byte each. The gap $870=6\times128+102$ takes two. The total is 5 bytes instead of 16.

**Elias–gamma** coding works with single bits. To write 5, which is 101 in binary, first write two zeros and then 101, which gives 00101. The number of zeros tells the reader how many further digits come after the first 1. A number $g$ therefore takes $2\lfloor\log_2g\rfloor+1$ bits. For our four gaps that is $3+5+13+19=40$ bits, again 5 bytes.

How far can this go? The entropy bound in the paragraph above can be read in the same terms. With one million documents, one document number takes about $\log_2(10^6)\approx19.93$ bits. A list of $n=1{,}000$ numbers is a set: its order carries no information, and storing it sorted wastes nothing. There are $n!$ orders of the same set, so we can save $\log_2(n!)$ bits in total, about $\log_2n-1.44\approx8.52$ bits per number. What remains is $19.93-8.52=11.41$ bits per posting, and this is $\log_2(N/n)+1.44$.

```math
H(p)=\frac{-(1-p)\log_2(1-p)-p\log_2p}{p}\approx\log_2\frac1p+\log_2e\quad(p\ll1).
```

Practical codes trade closeness to this bound against decoding speed. **Variable-byte** coding writes each gap in 7-bit groups with a continuation bit; it is byte-aligned and fast, but never uses fewer than 8 bits, which wastes most of the space on dense lists. **Elias–gamma** writes a gap $g$ in $2\lfloor\log_2g\rfloor+1$ bits, close to optimal for small gaps and nearly twice the bound for large ones. **Elias–Fano** stores each identifier's low $\lfloor\log_2(N/n)\rfloor$ bits verbatim and its high bits in a unary-coded bucket array, using at most $2+\lceil\log_2(N/n)\rceil$ bits per posting, within about two bits of the bound at every density, and it supports jumping to the first identifier at least $x$ in near-constant time, which is what WAND-style skipping needs (Vigna, 2013). The laboratory encodes random posting lists in a collection of $10^6$ documents. For a rare term (100 postings) the bound is 14.73 bits per posting, Elias–Fano needs 16.00, variable-byte 17.60 and gamma 24.58; for a term in 10,000 documents the figures are 8.08, 9.00, 10.22 and 11.74; for a term in half the documents they are 2.00, 3.00, 8.00 and 2.26. No single gap code is best at all densities, which is why production indexes choose a code per list or per block.

The counting bound applies to the full family of lists. It is also an average-length lower bound for prefix-free coding when all lists are equally likely. A code can use fewer bits on particular clustered lists if it uses more on other lists. If documents are numbered so that similar ones are adjacent (by URL, so that a site's pages are consecutive, or by graph-bisection reordering), a term's occurrences cluster and its gaps shrink. In the laboratory, 8,847 postings clustered in runs within 200-document windows take 4.27 bits each with gamma coding, below the 8.26 bits that the random-placement bound gives for the same density. Document reordering is therefore one of the cheapest index-size reductions available, and it also speeds up query processing because skipped blocks become longer. The size of a whole index follows by summing $n_t\times\text{bits}(n_t)$ over terms, with positions (for phrase queries) typically several times larger than document identifiers.

```python
import numpy as np
# Posting-list compression. N documents; a term occurring in n of them has its document IDs drawn
# uniformly at random. Bits per posting for three gap codes against the entropy of the gaps.
pc_rng = np.random.default_rng(7901)
pc_N = 1_000_000
def pc_vbyte(g):   return 8 * np.maximum(1, np.ceil(np.floor(np.log2(g) + 1) / 7))
def pc_gamma(g):   return 2 * np.floor(np.log2(g)) + 1
def pc_ef(n, N):   return 2 + np.ceil(np.log2(N / n))           # Elias-Fano, bits per element
def pc_entropy(n, N):                                           # entropy of a geometric gap, p = n/N
    p = n / N; return (-(1 - p) * np.log2(1 - p) - p * np.log2(p)) / p
for n in [100, 1_000, 10_000, 100_000, 500_000]:
    ids = np.sort(pc_rng.choice(pc_N, n, replace=False)) + 1
    g = np.diff(np.r_[0, ids])
    print(f"df={n:7d}: entropy {pc_entropy(n, pc_N):5.2f}  Elias-Fano {pc_ef(n, pc_N):5.2f}  "
          f"gamma {pc_gamma(g).mean():5.2f}  varbyte {pc_vbyte(g).mean():5.2f} bits per posting")
# Clustered IDs (documents of a site numbered together, as after URL ordering): same df, smaller gaps.
n = 10_000
starts = pc_rng.choice(pc_N - 50, n // 50, replace=False)
ids = np.unique((starts[:, None] + pc_rng.choice(200, (n // 50, 50))).ravel()) + 1
g = np.diff(np.r_[0, ids])
print(f"clustered df={len(ids)}: gamma {pc_gamma(g).mean():.2f}  varbyte {pc_vbyte(g).mean():.2f} bits per posting "
      f"(random IDs at this df: entropy {pc_entropy(len(ids), pc_N):.2f})")
```

## Dense and learned sparse retrieval

**Dense retrieval** encodes queries and documents into vectors with neural encoders and retrieves by approximate nearest-neighbour search (Chapters 34 and 82). It matches meaning across vocabulary differences and handles natural-language queries well. It is weaker at exact matching of rare tokens (identifiers, codes, rare names), can retrieve topically similar but wrong items, needs training data from the domain (zero-shot dense retrievers often underperform BM25 out of domain), and requires re-encoding the corpus whenever the document encoder changes. Training uses query–document pairs from clicks or labels with in-batch negatives and hard negatives mined from BM25 or an earlier dense model, taking care to exclude false negatives (unlabelled relevant documents).

**Learned sparse retrieval** (SPLADE and similar) uses a transformer to predict a weight for each vocabulary term for a document (including terms not present in it, a form of learned expansion), stored in an inverted index. It keeps the efficiency and exact-matching behaviour of inverted indexes while capturing some semantics.

**One query, three methods.** The query is "laptop", and a good document says "notebook computer, 16 GB".

BM25 gives the document the score 0. The two texts share no word, so the document is never found, however good it is.

A dense model turns both texts into vectors and compares their directions. Suppose the query becomes $(0.8,0.6)$, the document $(0.6,0.8)$ and a page about notebooks made of paper $(-0.6,0.8)$. The dot products are $0.96$ and $0$. The meaning was matched without a common word. Real vectors have hundreds of numbers, but the calculation is the same.

A learned sparse model stays with words. It reads the document and writes a list of weights such as notebook 2.1, computer 1.4, laptop 1.6. The word "laptop" was not in the text. The model added it, because it has learned that these words go together. With a query weight of 1.5 for "laptop", the score is $1.5\times1.6=2.4$, found through an ordinary posting list. The price is a longer list for "laptop", since more documents are now in it.

Now change the query to the product code "B0DGF5R4N8". BM25 finds the one document that contains it. The dense model has to press the text of the whole document into one vector, and one rare code leaves almost no trace. It returns products that look similar, perhaps with a code that differs in one digit. Neither method wins on both queries. This is the argument for running both.

**What the dense model should see in training.** If the wrong answers in training are random documents, the task is too easy: a cooking page is not a good answer to "RTX 5090 power supply". The model learns the topic and stops there. A **hard negative** is wrong but looks right, for example the power supply requirements of the RTX 4090. BM25 is a good source of such examples, because it returns documents with the same words. Remove the documents known to be right, and check a sample of the rest: some will be good answers that nobody has labelled, and the model should not be punished for finding them.

## Hybrid retrieval and fusion

Lexical and dense retrievers make different errors, so **hybrid retrieval** runs both and merges the results; it is usually better than either alone. Scores from different retrievers are not comparable (BM25 scores are unbounded, cosine similarities are bounded), so naive score addition requires normalization. **Reciprocal rank fusion** sidesteps the problem by using ranks:

```math
\text{RRF}(d)=\sum_{r}\frac{1}{k+\text{rank}_r(d)},
```

with $k$ around 60, which rewards documents ranked high by any retriever and, above all, documents found by several. That emphasis on agreement is usually helpful, because relevant documents tend to be retrieved by both methods, and RRF performs well on standard benchmarks. It has a failure mode worth knowing: when the relevant document is found by only one retriever (an identifier only lexical search can match, a paraphrase only the semantic model can match) while other documents are ranked moderately well by both, RRF ranks the agreed-upon documents above it, as the laboratory demonstrates. Guaranteeing each source a few slots (quotas) protects such queries, and query classification can route identifier-like queries to lexical retrieval first. A learned fusion, in which the ranker sees each candidate's scores and ranks from every source as features, is better still when training data exists. Additional sources in product search include **behavioural retrieval** (products purchased after similar queries, from the query–product click graph) and **structured retrieval** (attribute filters over a catalogue database).

**The failure by hand.** The right document is first in the lexical list and missing from the dense list. It gets $1/61\approx0.0164$. A mediocre document is ranked 40th by both methods. It gets $2/100=0.02$ and moves ahead. In general, a document at rank $r$ in both lists wins when $2/(60+r)>1/61$, that is, for every $r$ below 62. Up to 61 mediocre documents could stand above the right one.

The constant decides how much the top ranks are worth. With $k=1$ the right document gets $1/2$, and a document ranked $r$ in both lists wins only when $2/(1+r)>1/2$, that is, for $r$ below 3. A small $k$ trusts the first place of a single method, and a large $k$ trusts agreement. The value 60 comes from one set of experiments. Check it on your own judged queries, separately for product codes and for descriptions.

**Why not add the scores?** Suppose BM25 gives 12.0, 11.8 and 4.0 to three documents, and cosine similarity gives 0.71, 0.83 and 0.80. In the sum, BM25 decides everything, only because its numbers are larger. One can rescale the scores of each list to run from 0 to 1. But this scale depends on the lowest and the highest result of the query: one unusual document changes the weight of all the others. Ranks avoid the problem and lose information in exchange. A clear winner and a narrow one both have rank 1.

## Ranking

**Learning to rank** trains a model to order candidates using features of the query, the document and their relationship: lexical match scores (BM25 per field, phrase matches, exact match of the query with the title), dense similarities, document quality and popularity (smoothed click-through and conversion rates, reviews, authority, freshness), query features (length, frequency, predicted category, specificity), personalization features, and context. **LambdaMART**, gradient-boosted trees trained with LambdaRank gradients, which weight each pairwise swap by the change in NDCG it causes, has long been the standard; neural rankers now dominate where data is plentiful (Chapter 54).

**What LambdaRank changes.** Sorting is a jump: a small change in the scores either changes nothing in the order or swaps two documents. NDCG therefore has no useful gradient. RankNet avoids this by training on pairs. For each pair with a better and a worse document, it pushes the better score up and the worse one down. But it treats all pairs as equally important. LambdaRank multiplies the push by the change in the metric if the two documents were swapped.

Take a document of grade 3 (gain 7) and one of grade 0. If they are at positions 1 and 2, swapping them changes the discounted gain by $7\thinspace(1-1/\log_23)=7\times0.369\approx2.58$. At positions 9 and 10 the change is $7\thinspace(1/\log_210-1/\log_211)\approx0.084$. The pair at the top gets a push about 31 times stronger. LambdaMART trains boosted trees on these pushes.

**Three kinds of features.** Features of the query and the document together, such as BM25 or an exact match with the title, can only be computed after the query arrives. That is affordable for a few thousand candidates, not for the whole catalogue. Features of the document alone, such as reviews, sales and spam score, are computed in advance. They say whether a document is good, but not whether it answers this query. Features of the query alone, such as its length or its frequency, cannot change the order by themselves, because they are the same for all candidates. They matter in combination: they tell the model when to trust the others. For a long and specific query the text match should decide, and for "laptop" sales and personal taste may.

**Cross-encoders** read the query and the document together in one transformer and produce a relevance score, capturing interactions that feature-based rankers miss. They are the most accurate rankers and the most expensive: one forward pass per candidate, nothing precomputable. They are therefore applied only to the top tens of candidates, used offline as **teachers** to label data for cheaper students, or **distilled** into bi-encoders and smaller cross-encoders. A teacher's errors and biases transfer to the student, so distillation targets should be audited against human labels. **Late-interaction** models (ColBERT) sit between bi-encoders and cross-encoders in cost and accuracy (Chapter 74).

**Adaptive computation** allocates effort by query. Head queries (frequent ones) can have their results precomputed and cached, and their rankings tuned with abundant clicks; tail queries, most of the distinct queries but a minority of traffic, rely more on semantic matching and generalization. Query difficulty predictors (based on score distributions or query clarity) can trigger more retrieval sources, deeper ANN search, or the cross-encoder only when needed.

## Labels for search

**Human relevance judgments** on graded scales (for example perfect, excellent, good, fair, bad) are the gold standard for evaluation, produced by trained raters following guidelines, with agreement monitored (Chapter 72). They are expensive and cover a sample of queries, so they are used mainly for evaluation and for training data on hard queries. **Clicks** are abundant and biased: by position (Chapter 72), by presentation (titles, images, prices), and by the previous ranker (only shown documents can be clicked). Click models such as the cascade model (users scan down and click the first attractive result) and the position-based model separate attractiveness from examination. **Dwell time** after a click and **purchases** are stronger signals; **skips** above a clicked result are informative negatives. Randomized experiments (swapping adjacent results for a small fraction of traffic) estimate position propensities for unbiased learning to rank. Language-model judges now label relevance at scale, with calibration against human raters (Chapter 95).

**Attractive or merely visible?** Product X was shown at position 1 and clicked 100 times in 1,000 views. Product Y was shown at position 3 and clicked 60 times in 1,000 views. X looks better. Now suppose that an experiment has shown that position 3 is looked at half as often as position 1. Y was then really seen about 500 times, and its rate among those who saw it is $60/500=0.12$, against $0.10$ for X.

Where does "half as often" come from? Take pairs of results at positions 1 and 3 and swap them at random for a small share of the traffic. On average the same products now appear in both places. If they are clicked at rates 0.2 and 0.1, the difference can only come from the position, and the ratio of the two rates, 0.5, is the relative chance of being looked at. Without the random swap we could not tell a bad position from a bad product.

**A click is not success either.** The label should describe what the user came for. In a shop that may be a purchase that is not returned. In technical documentation it may be a long visit without a new search soon after. In customer support it may be a problem solved without calling an agent. The model and the infrastructure are the same in the three cases. Only the label changes, and it changes what the system learns to do.

**What to record for training.** For each result shown, store the query, the document, the position, what the user did, the time, the context, which retrieval route found it, and the versions of the models. The position is needed for the correction above. Results that were shown and not clicked must also be stored. Otherwise nobody can later distinguish "seen and refused" from "never shown".

## Evaluation in practice

Offline, rankers are compared on human-judged query sets stratified by query frequency and type, with NDCG and success metrics, and on held-out click logs with counterfactual corrections. Leakage is a risk: queries in the evaluation set must not have been used in training or for tuning synonyms. Online, **interleaving** merges the rankings of two systems into one list (team-draft interleaving alternately lets each system contribute its next best document) and credits clicks to the system that contributed the clicked document; it detects preference differences with far fewer queries than A/B tests, because each user compares both systems directly. Chapelle et al. (2012) report savings of one to two orders of magnitude on web-search traffic; the size of the saving depends on the traffic and the metric, and the section below derives where it comes from. A/B tests then measure business outcomes. Quality is segmented by query frequency, category, language and device, since aggregate metrics are dominated by head queries.

**Documents that nobody judged.** Raters see only a sample of documents, usually the top results of the systems that existed at the time. A new retriever finds documents that are not in that sample. The usual code gives them the grade 0.

Suppose a new system returns results with grades 3, unknown and 2. With 0 for the unknown one, the discounted gain is $7+0+1.5=8.5$. If a rater would have given it a 3, the true value is $7+4.416+1.5=12.916$. The new system is punished for finding something new. This often happens when dense retrieval is compared on judgments collected from BM25. Report the share of unjudged documents in the top 10 next to every NDCG. If the systems differ in it, have the missing documents judged before drawing a conclusion.

**Averages hide segments.** If 90% of the traffic is easy, a change can ruin the other 10% and hardly move the average. Keep one test set that looks like the traffic, and small additional sets for product codes, typos, long descriptions, rare queries and each language. To learn what each part of the system brings, also compare lexical retrieval alone, dense retrieval alone, both together, and both with and without the cross-encoder. Report quality, 99th-percentile latency and cost for each. A part that brings nothing on any set should go.

### Why interleaving is more sensitive, and what a click model identifies

**Team-draft by hand.** Ranker A orders the documents a, b, c and ranker B orders them b, d, a. A coin decides who picks first in each round. In round 1 it falls on A. A picks its best document, a, and B picks b. In round 2 it falls on B. B's best document that is still free is d, and A then picks c. The user sees a, b, d, c. If the user clicks d, B gets one point. The user does not know that two systems were at work.

After many searches, count how often each side got more points. The coin makes the comparison fair, because each side holds the first position half of the time.

The formulas below explain why this needs fewer searches than an ordinary A/B test. Here is their content with two queries. On an easy query both rankers succeed 90% of the time, and on a hard one 10%. In an A/B test each user sees one ranker and brings one query. If A happens to receive more easy queries, it looks better without being better. The variance has two parts. The success rates 0.9 and 0.1 lie 0.4 away from their mean 0.5, which gives $0.4^2=0.16$ between the queries. Within a query, the outcome is a coin with probability 0.9 or 0.1, which gives $0.9\times0.1=0.09$. The sum is $0.25$, and 0.16 of it only says that some queries are harder than others. If both rankers answer the same query, that part disappears.

The sensitivity of an online comparison is the ratio of its effect to its noise, and the two designs differ in the noise. In an A/B test, each query is served by one ranker and yields an outcome $Y$ (say, a click in the top three). Write $p_q^A$ for the probability of success on query $q$ under ranker $A$. The variance of one query's outcome decomposes as

```math
\mathrm{Var}(Y)=\underbrace{\mathrm{Var}_q\big(p_q^A\big)}_{\text{between queries}}+\underbrace{\mathbb E_q\big[p_q^A(1-p_q^A)\big]}_{\text{within a query}},
```

Now count the queries. Each arm of the test has $n/2$ queries, so the mean of one arm has variance $\mathrm{Var}(Y)/(n/2)$, and the difference of the two means has twice that, $4\thinspace\mathrm{Var}(Y)/n$. To detect a difference $\delta$ reliably, $\delta$ must be at least $z_{1-\alpha/2}+z_{1-\beta}$ standard errors, where the two $z$ values are quantiles of the normal distribution (1.96 and 0.84 for a 5% test with 80% power, so 2.8 together). Setting $\delta^2=2.8^2\times4\thinspace\mathrm{Var}(Y)/n$ and solving for $n$ gives

```math
n=\frac{4\thinspace(z_{1-\alpha/2}+z_{1-\beta})^2\thinspace\mathrm{Var}(Y)}{\delta^2} .
```

For a variance of 0.25 and a difference of 0.02 this is $4\times7.84\times0.25/0.0004=19{,}600$ queries.

Queries differ enormously in difficulty, so the between-query term is large, and it is pure noise for the comparison: it says which queries are hard, not which ranker is better. Showing both rankers on the same query removes it, and interleaving does this inside a single result page. Team-draft interleaving merges the two rankings by alternating picks, with a coin flip deciding which ranker picks first in each round, and credits each click to the ranker that contributed the clicked document; the per-query statistic is a preference in $\lbrace-1,0,1\rbrace$, whose mean is zero when the rankers are equally good, because the coin flips give each ranker the same chance of every position. The laboratory separates the effects on 4,000 synthetic queries with a cascade user model: the A/B success metric has a per-query variance of 0.2274, of which 0.0735 is between queries and 0.1539 within, and an effect of 0.0220; a 5% test with 80% power needs 14,697 queries as an A/B test, 5,245 if both rankers could be shown on the same queries (removing the between-query term), and 3,123 with team-draft interleaving, which also cancels much of the within-query noise because both rankers compete for the same click. The factor of 4.7 here is smaller than the published one or two orders of magnitude, which come from real traffic with larger between-query variance; the mechanism is the same. Interleaving measures preference, not purchases or revenue, so it ranks candidates quickly and A/B tests confirm the business effect of the winner.

Click logs train rankers only through a model of how users click. The **cascade model** assumes that users scan from the top, click document $d$ with probability $a_d$ (its attractiveness) when they examine it, and stop at the first click. The probability of a session whose first click is at rank $r$ is

```math
a_{d_r}\prod_{i< r}\big(1-a_{d_i}\big),
```

so every document above the click was examined and rejected and nothing below it was examined. Under this model the maximum-likelihood attractiveness of a document is simply its clicks divided by the number of sessions in which it appeared at or above the first click, which shows what the model identifies and what it assumes: skipped documents above a click are evidence against relevance, while documents below the click carry no evidence. The **position-based model** of Chapters 34 and 54 assumes instead that examination depends only on position, and the **dynamic Bayesian network** model adds a probability that a click satisfies the user. The choice matters because each model turns the same log into different relevance labels, and a model that does not fit the users (multiple clicks per session contradict the pure cascade) biases the ranker trained on its labels.

**Four sessions by hand.** The list is always A, B, C. The first clicks are on B, on A, on nothing, and on B. In the session without a click, all three were looked at.

| Document | Looked at | Clicked | Estimate |
|---|---|---|---|
| A | 4 sessions | 1 | 0.25 |
| B | sessions 1, 3 and 4 | 2 | 0.67 |
| C | session 3 only | 0 | 0 |

Why is clicks divided by looks the best estimate? A document that was looked at $n$ times and clicked $c$ times contributes the factor $a^c(1-a)^{n-c}$ to the probability of the log. Its logarithm $c\ln a+(n-c)\ln(1-a)$ has the derivative $c/a-(n-c)/(1-a)$, which is zero at $a=c/n$.

A simple count would give B $2/4=0.5$, because it includes session 2, in which the user stopped before reaching B. The estimate for C rests on a single look and means very little. A practical system adds a few imaginary looks, as in the smoothing of click rates in Chapter 78.

```python
import numpy as np
# Why interleaving needs fewer queries: variance components. Each query q has relevance grades for 20
# documents; rankers A and B order them with noise (B slightly better). Users follow a cascade model:
# scan from the top, click a document with probability given by its grade, stop after a click.
# A/B metric: click in the top 3 (per query, one ranker). Interleaving: team-draft, credit = clicked team.
iv_rng = np.random.default_rng(7903)
iv_Q, iv_n = 4_000, 20
iv_grade = iv_rng.beta(0.6, 2.5, (iv_Q, iv_n)) * iv_rng.uniform(0.3, 1.5, (iv_Q, 1))   # query difficulty
iv_grade = np.clip(iv_grade, 0, 0.95)
def iv_rank(noise):
    return np.argsort(-(iv_grade + noise * iv_rng.standard_normal(iv_grade.shape)), axis=1)
iv_A, iv_B = iv_rank(0.30), iv_rank(0.25)
def iv_cascade(order, q, depth=10):
    for pos, d in enumerate(order[:depth]):
        if iv_rng.random() < iv_grade[q, d]:
            return pos, d
    return None, None
def iv_team_draft(a, b):
    out, team, used, ia, ib = [], [], set(), 0, 0
    while len(out) < 10:
        first = 'A' if iv_rng.random() < 0.5 else 'B'
        for t in (first, 'B' if first == 'A' else 'A'):
            src, i = (a, ia) if t == 'A' else (b, ib)
            while src[i] in used: i += 1
            out.append(src[i]); team.append(t); used.add(src[i])
            if t == 'A': ia = i + 1
            else: ib = i + 1
    return np.array(out[:10]), team[:10]
# Exact per-query click-in-top-3 probabilities for each ranker (to separate variance components).
def iv_p_top3(order, q):
    g = iv_grade[q, order[:3]]; return 1 - np.prod(1 - g)
pA = np.array([iv_p_top3(iv_A[q], q) for q in range(iv_Q)])
pB = np.array([iv_p_top3(iv_B[q], q) for q in range(iv_Q)])
delta = (pB - pA).mean()
between, within = pA.var(), np.mean(pA * (1 - pA))
pref = []
for q in range(iv_Q):
    for _ in range(5):
        lst, team = iv_team_draft(iv_A[q], iv_B[q])
        pos, _ = iv_cascade(lst, q)
        pref.append(0 if pos is None else (1 if team[pos] == 'B' else -1))
pref = np.array(pref)
z = 2.8                                    # 5% two-sided test with 80% power
n_ab = 2 * 2 * (between + within) * z**2 / delta**2      # total queries, two arms
n_paired = (pB - pA).var() + np.mean(pA*(1-pA) + pB*(1-pB))
n_paired = n_paired * z**2 / delta**2
n_il = pref.var() * z**2 / pref.mean()**2
print(f"A/B: effect {delta:.4f}; per-query variance {between + within:.4f} = between-query {between:.4f} + within {within:.4f}")
print(f"queries needed: A/B {n_ab:,.0f}; same-query pairing of both rankers {n_paired:,.0f}; "
      f"team-draft interleaving {n_il:,.0f} (preference {pref.mean():.4f}, sd {pref.std():.3f})")
```

### Practice when two retrieval routes return the same document

A lexical route and an embedding route each retrieve 500 documents and share 150. The union has $500+500-150=850$ distinct documents. Deduplicate before spending reranker work, but retain the ranks from both routes as signals. For reciprocal rank fusion with constant $c=60$ and ranks starting at one, a document receives $1/(60+r)$ from each route where it appears at rank $r$. A missing document contributes zero on that route. A document ranked second by both routes gets $2/62\approx0.0323$, above a document ranked first by only one route at $1/61\approx0.0164$. Agreement across routes can help, but on a rare part-number query the first lexical result may be the only correct item. Evaluate those queries separately from broad semantic searches.

If both routes run in parallel and each needs 20 ms, their critical path is about 20 ms before coordination or shared-resource contention. A 5 ms query parser, 20 ms of feature work, 20 ms of reranking and 15 ms of response assembly then give $5+20+20+20+15=80$ ms in this simplified trace. This is a timing estimate for a stated execution order. It does not result from adding separately measured stage p99 values.

## Indexing

The **index build pipeline** reads the corpus (crawled pages, the product catalogue, documents), processes each document (parsing, language detection, tokenization, field extraction, embedding computation, quality scoring, spam classification), and writes index segments. Indexes are built as **snapshots**, large optimized indexes rebuilt periodically, plus **delta indexes** for recent additions and updates, merged at query time and compacted into the next snapshot. **Deletions** are recorded as **tombstones** that suppress documents at query time until compaction removes them; deletions that matter for legal or safety reasons must take effect immediately, which tombstones provide. **Index version rollout** builds a new index alongside the old, validates it (document counts, recall probes, query-level comparisons), and switches traffic atomically, with the query encoder versioned together with a dense index.

**One update by hand.** The snapshot holds the five titles from the beginning of the chapter. During the day, document 4 is deleted, and a new document 6, "wireless ergonomic mouse", arrives. The snapshot is not touched. Document 6 goes into the small delta index, and 4 goes into the list of tombstones.

Now somebody searches for the best two results for "wireless mouse". The snapshot returns 4 and 2, and the delta returns 6. After the tombstone check, 6 and 2 remain, which is right. But suppose document 2 had been deleted as well. The snapshot's two results would both disappear, and document 5, the next one, would never be seen. Remove deleted documents while the lists are being read, or ask each index for more results than you need.

A changed document is a deletion and an addition: the old version gets a tombstone and the new version goes into the delta. Without the tombstone, a product would appear twice, once with its old price. Databases use the same pattern under the name LSM tree (Chapter 70). It gives fast writes without rebuilding a large structure.

**Sharding.** With **document sharding**, each shard holds a full inverted index for a subset of documents; every query goes to every shard (scatter–gather), each shard returns its local top $K$, and an aggregator merges them. With **term sharding**, each shard holds the posting lists for a subset of terms; a query touches only the shards of its terms, but multi-term queries must combine long posting lists across shards. Document sharding is standard because it balances load, tolerates shard failures gracefully (partial results), and parallelizes per-query work. Each shard is **replicated** for throughput and availability.

**Why asking every shard is the better deal.** Take 100 shards and a query with two common words, whose lists have one and two million entries. With document sharding, 100 machines each read about 30,000 entries, and each sends back 10 results of 12 bytes. The network carries 12 KB. With term sharding, only two machines are asked, but one must send its list to the other. One million entries of 4 bytes are 4 MB, more than 300 times as much, and one machine does all the work. A machine that holds a very popular word is also busier than the others.

## Serving

A query's latency budget, perhaps 100–200 ms, covers query understanding, parallel retrieval from lexical, dense and other sources, merging, feature fetching, ranking, and result rendering. The scatter–gather to hundreds of shards suffers from tail amplification (Chapter 69), mitigated by replication, hedged requests, and **partial results**: returning the merged results of shards that answered within a deadline. **Early termination** stops traversing posting lists once enough high-scoring documents are found; algorithms such as WAND and block-max WAND skip documents whose upper-bound score cannot enter the current top $K$, which makes exact top-$`K`$ retrieval with BM25 far cheaper than scoring every matching document. Documents can also be ordered within posting lists by a static quality score, so that the best documents are scored first. **Expensive queries**, those with very common terms and long posting lists, can be bounded by limits on the number of postings processed.

**Check the size before the details.** The peak is 50,000 queries per second and the index has 100 shards. Every query goes to every shard, so the shards receive 5 million requests per second in total. If one machine answers 2,000 per second for its shard, each shard needs 25 copies, and the whole index 2,500 machines. A result cache that answers 40% of the queries reduces the load to 30,000 per second and the index to 1,500 machines, before any reserve for failures.

The cross-encoder needs a separate calculation. Scoring 50 candidates per query makes 2.5 million query–document pairs per second. At 10,000 pairs per second on one GPU this takes 250 GPUs. With 20 candidates it takes 100. Measure how much quality is lost between 50 and 20 before paying for the difference.

**Caching.** Query-result caches serve head queries, which account for a large fraction of traffic, and must be invalidated when the index changes (versioned keys) and bypassed or scoped for personalized results. Caches of posting lists and of query embeddings for frequent queries reduce work further. Personalization reduces cache effectiveness, so systems often cache the non-personalized candidate set and personalize the final ranking.

**WAND by hand.** Search the five titles for "wireless mouse" again, and ask for the single best document. For each word we know in advance the largest score it gives to any document: 0.898 for "wireless" (in document 2) and 0.640 for "mouse" (in document 4). Read the documents in the order of their numbers.

Document 1 contains only "mouse" and scores 0.553. This is the score to beat. Document 2 contains "wireless". It could reach 0.898, so it is scored, and it does reach it. The score to beat is now 0.898. Document 4 contains both words and could reach $0.898+0.640=1.538$. It is scored, with 1.352. Only document 5 is left, with "mouse" alone. At best it could reach 0.640. That is less than 1.352, so it is skipped without computing its score.

One of four candidates was skipped here. In a long list almost all of them are, once a few good documents have raised the score to beat. The answer is still exact, because a document is skipped only when even its best possible score is too low. The bounds must be true upper bounds. If the index changes and the bounds are not updated, the method can silently lose good results. Chapter 34 describes the full algorithm.

**Graceful degradation.** If the dense retriever fails, lexical results remain; if the cross-encoder fails, the feature-based ranker's order is served; if a shard is down, its replica serves, or results are returned without it. Each source should have a timeout, and the system should know which sources are critical (lexical, for exact matches) and which are optional.

### How deep each shard must search, and what caching buys

Begin with the smallest case. Two shards hold the documents, each document was placed by a coin flip, and we want the best two. If each shard returns only its best one, the answer is wrong when both of the best two are on the same shard, and that happens half of the time. If each returns two, the answer is always right. The question is what lies between these extremes when there are many shards.

With document sharding over $S$ shards, the aggregator needs the global top $k$, but each shard need not return $k$ results. If documents are assigned to shards at random, each of the global top $k$ lands on a given shard independently with probability $1/S$, so the number $X_s$ on shard $s$ is binomial with parameters $k$ and $1/S$. Asking every shard for its local top $k'$ returns the exact global top $k$ if and only if no shard holds more than $k'$ of them, and the union bound gives

```math
P(\text{incomplete})=P\Big(\max_sX_s>k'\Big)\le S\thinspace P\big(\mathrm{Bin}(k,1/S)>k'\big),
```

The **union bound** says that the probability that at least one of several bad events happens is at most the sum of their probabilities. Here there are $S$ bad events, one per shard, all equally likely, which gives the factor $S$. In the case of two shards it gives $2\times P(\text{both on shard 1})=2\times\tfrac14=\tfrac12$, which here is exact.

The expected number of missing items is $S\thinspace\mathbb E[(X_s-k')^+]$, where $(x)^+$ means $x$ if it is positive and 0 otherwise. Because the binomial tail falls off faster than geometrically beyond its mean $k/S$, a modest margin above $k/S$ suffices. For $S=100$ shards and $k=100$, the laboratory finds that $k'=3$ leaves the merged list incomplete in 87% of queries (2.24 items missing on average), $k'=5$ in 5.2% (union bound 5.4%, 0.061 items missing), $k'=7$ in 0.09% (bound 0.08%, which agrees within the simulation error), and $k'=10$ never in $10^5$ trials. Asking each shard for 7 results instead of 100 cuts the merged candidate set from 10,000 to 700 and the per-shard work and network traffic proportionally. The argument requires random placement: if shards are organized by topic, time or site, the top results concentrate on a few shards and $k'$ must be larger, or the aggregator must run a second round asking shards whose last returned score is above the current $k$-th best for more. The same reasoning bounds the loss from **partial results**: a shard that misses the deadline loses on average $k/S$ of the top $k$, With 100 shards and $k=100$ this is one result of the top 100. If one query in a hundred loses a shard in this way, the total loss is about one top-100 result per hundred queries, which hardly anybody notices.

**Result caching** has a similarly simple model. If query frequencies follow a Zipf law with exponent $a$ over $Q$ distinct queries, a static cache of the $C$ most frequent queries has hit rate $H_{C,a}/H_{Q,a}$, where $H_{m,a}=\sum_{r\le m}r^{-a}$. For $Q=10^7$ distinct queries the laboratory gives a hit rate of 0.376 for a cache of 1% of them when $a=0.8$, and 0.224 for 0.1%; with $a=1$ the rates are 0.724 and 0.586. The exponent, measured from the logs, therefore decides whether caching is a large or a modest saving, and the hit rate of a dynamic LRU cache follows from Che's approximation (Chapter 44 of the ML book). Two system effects reduce these numbers: a new index version must not serve results cached from the old one, so versioned keys make the cache cold after every swap, and personalization makes keys user-specific, which is why systems cache the non-personalized candidate set rather than the final page.

The law is easy to see with four queries. Suppose the most frequent query comes 12 times, the second half as often, the third a third as often and the fourth a quarter: 12, 6, 4 and 3, together 25. This is a Zipf law with exponent 1. A cache with only the first query answers $12/25=0.48$ of the traffic, and with two queries $18/25=0.72$. Half of the distinct queries give almost three quarters of the hits. The remaining rare queries are many, and a cache hardly helps them.

```python
import numpy as np
from scipy.stats import binom
# Scatter-gather depth: the corpus is randomly sharded over S shards; each shard returns its local top k'.
# The merged list contains the exact global top k unless some shard holds more than k' of them.
sg_rng = np.random.default_rng(7902)
sg_S, sg_k = 100, 100
for kp in [3, 5, 7, 10]:
    counts = sg_rng.multinomial(sg_k, np.full(sg_S, 1 / sg_S), size=100_000)
    sim = np.mean(counts.max(axis=1) > kp)
    missing = np.maximum(counts - kp, 0).sum(axis=1).mean()
    bound = sg_S * binom.sf(kp, sg_k, 1 / sg_S)
    print(f"k'={kp:2d}: P(incomplete top-{sg_k}) simulated {sim:.4f}, union bound {min(bound, 1):.4f}; "
          f"mean items missing {missing:.4f}; merged candidates {sg_S * kp}")
# Static result cache: queries follow a Zipf law with exponent a over Q distinct queries; caching the
# C most frequent gives hit rate H(C, a) / H(Q, a).
def sg_hit(C, Q, a):
    r = np.arange(1, Q + 1, dtype=float) ** -a
    return r[:C].sum() / r.sum()
for a in [0.8, 1.0]:
    print(f"Zipf exponent {a}: cache 1% of 10^7 queries -> hit rate {sg_hit(100_000, 10_000_000, a):.3f}; "
          f"0.1% -> {sg_hit(10_000, 10_000_000, a):.3f}")
```

## Freshness, personalization, and diversity

**Freshness** matters for news, social content and changing catalogues. Real-time indexing writes new documents to an in-memory delta index within seconds. Ranking must balance **authority** (established, high-quality documents) against **freshness** (new documents without engagement history), using query classification to detect time-sensitive queries ("election results") where freshness dominates.

A simple way to give new documents an advantage is a factor that halves at a fixed interval. With age $a$ and half-life $h$, the factor is $2^{-a/h}$. For news with a half-life of 6 hours, an article that is 12 hours old keeps $2^{-2}=0.25$ of the bonus. For a proof of the theorem of Pythagoras the bonus should be zero, because a newer page is not a better one. The half-life, or the weight of the bonus, must therefore depend on the query.

**Personalization** in search is constrained by the query: the query dominates relevance, and personalization should break ties among relevant results (preferred brands, sizes, price ranges, location) rather than override intent. Personalized retrieval adds candidates from the user's history matching the query. The tension between the query and the user is resolved by letting the ranker learn how much personalization helps per query type, and by guardrails that protect exact-match and navigational queries.

**Diversification** handles ambiguous queries ("jaguar": the animal, the car, the operating system): if the query has several plausible intents, the results should cover them in proportion to their probability, so that most users find something relevant on the first page. **Deduplication** removes near-identical documents and product variants that would fill the page.

### Intent-aware diversification

For an ambiguous query the objective of Chapter 78's slate section applies with the query's intents in place of the user's: if $P(j\mid q)$ is the probability of intent $j$ and $V(d\mid q,j)$ the probability that document $d$ satisfies it, the probability that the page satisfies the user is $\sum_jP(j\mid q)\big(1-\prod_{d\in S}(1-V(d\mid q,j))\big)$. This is the IA-Select objective of Agrawal et al. (2009); it is monotone and submodular, so greedy selection carries the $1-1/e$ guarantee derived in Chapter 78, and the xQuAD re-ranker of Santos et al. (2010) is a greedy algorithm of the same form mixed with plain relevance. The evaluation metrics follow the same logic: α-NDCG (Clarke et al., 2008) discounts a document's gain for an intent by $(1-\alpha)$ for every earlier document that already covered it, and intent-aware precision averages per-intent precision weighted by $P(j\mid q)$. The intent probabilities come from query logs (the share of clicks for "jaguar" that go to car pages) or from a query classifier, and their estimation error is the main practical limit: a diversification that spends slots on an intent nobody has wastes them.

**Three slots for "jaguar".** Suppose 60% of the people mean the car, 30% the animal and 10% the operating system. A good car page satisfies someone who means the car with probability 0.8. The page about the animal and the page about the system each satisfy their readers with probability 0.9.

Choose one page at a time, always the one that adds most. The first car page adds $0.6\times0.8=0.48$, the animal page $0.3\times0.9=0.27$ and the system page $0.1\times0.9=0.09$. Take the car page. A second car page now helps only those who meant the car and were not satisfied by the first one: $0.6\times0.2\times0.8=0.096$. The animal page still adds 0.27, so take it. For the third slot, the second car page adds 0.096 and the system page 0.09, so the second car page wins narrowly.

The three slots satisfy $0.48+0.27+0.096=0.846$ of the users. Ranking by the most likely meaning alone would show three car pages and satisfy $0.6\thinspace(1-0.2^3)=0.595$. Note that the rare meaning did not get a slot. Diversification does not mean one slot for everybody. It follows from the probabilities.

## Spam, quality, and safety

Search is adversarial. **Keyword stuffing**, hidden text, link farms, and doorway pages manipulate lexical and link-based signals; in commerce, sellers stuff product titles with unrelated popular terms and create duplicate listings. Spam classifiers trained on labelled examples, link-graph analysis, and penalties for unnatural text distributions protect ranking quality. **Popularity features** create rich-get-richer effects, since highly ranked results get more clicks, which raises their ranking; smoothing and exploration for new documents counter this. **Safety** requires filtering illegal content, protecting users from harmful results for sensitive queries (self-harm, medical misinformation), and applying stricter rules for minors.

## Multilingual and cross-lingual search

Global search serves many languages. Options are per-language indexes and models, which are strong for large languages and weak for small ones; **multilingual embeddings**, which map all languages into one space and enable cross-lingual retrieval; and **query translation**, which translates the query into the document language and is effective when one language dominates the corpus. Tokenization differs fundamentally across languages (Chinese and Japanese lack spaces; agglutinative languages form long compounds), and evaluation must be per language.

## No results, low confidence, and clarification

A search system should know when it has no good answer. The **zero-result rate** is monitored per query class; when it occurs, the system relaxes constraints (drop the least important term or filter), corrects spelling, or suggests related queries rather than showing nothing. Query-level confidence, estimated from the score distribution of the top results, can trigger such fallbacks or, in conversational search, a **clarifying question**. In retrieval-augmented generation, low retrieval confidence should lead the generator to say it does not know rather than answer from unsupported context (Chapter 88).

### Practice with an ambiguous query

Two queries have zero clicks. One asks for the current time in Rome and gets the answer on the page. The other asks whether a particular charger works with a laptop and sees irrelevant accessories. Click-through rate reports the same outcome, even though the first user got an answer and the second still has a question. Check answer correctness and follow-up behavior separately for direct-answer queries and shopping queries. Use human judgments or direct feedback to validate those signals. A session ending without a click can also mean the user gave up.

Suppose a query has two likely intents. A direct answer succeeds with probability 0.65. A clarification is answered by 80% of users, and the result is successful for 95% of those who answer. Assume people who abandon after the question get no answer. Then asking yields a success probability of $0.80\cdot0.95=0.76$. That is an 11 percentage point improvement before charging for the extra turn. If that friction costs the equivalent of 0.15 units of success for every user asked, the net value is $0.76-0.15=0.61$ and the direct answer wins. In a real experiment, estimate the abandonment and success probabilities separately for queries where ambiguity matters.

## Product search

Product search adds structure that general web search lacks. The catalogue distinguishes **products** (a specific model, with its variants of size and colour) from **offers** (a particular seller's listing of that product at a price with a delivery promise). Search should retrieve and rank products and then select the best offer for each, considering price, delivery time, seller quality and fulfilment mode, rather than ranking thousands of offers of the same product. The cheapest offer is not always best: a slightly more expensive offer delivered tomorrow by a reliable seller may convert better and generate fewer returns.

**Choosing the offer.** Seller A asks 95 euros, delivers in seven days and gets 12% of the items back. Seller B asks 99 euros, delivers tomorrow and gets 4% back. Suppose shoppers who see offer A buy with probability 0.06, and with B 0.08, because of the delivery. A sale that is kept earns 10 euros, and a return costs 8. The expected value of showing A is $0.06\thinspace(0.88\times10-0.12\times8)\approx0.47$ euros and of B $0.08\thinspace(0.96\times10-0.04\times8)\approx0.74$. The more expensive offer is better for the shop, and probably for the shopper as well. The probabilities must come from a model or an experiment. The structure of the calculation does not depend on them.

**What "in stock" means.** A warehouse has 10 pieces, 7 are reserved by orders that have not left yet, and 2 are kept as a safety margin against counting errors. Only one can be promised to a new customer. The search page needs this number and not the 10. Even so, it may be a few seconds old. So the search removes products that are clearly not available, and the checkout tests the stock again and reserves the piece. The checkout is the only place where the answer must be exact.

**One review with five stars.** A new product has a single review with 5 stars. Another has 200 reviews with an average of 4.6. Sorting by the average puts the new product first, on very little evidence. Mix the average with the average of all products, here 4.2, as if 20 reviews with this value had been given before: $(1\times5+20\times4.2)/21\approx4.24$ against $(200\times4.6+20\times4.2)/220\approx4.56$. The number 20 says how much evidence is needed before a product's own reviews dominate.

**Structured attributes** (brand, size, colour, material, compatibility) extracted from catalogues and normalized are matched against attributes parsed from the query, as hard filters when explicit and as features otherwise. **Inventory and price** change constantly; per-candidate calls to inventory services would be too slow, so availability is maintained as a fast-updating indexed attribute (with a short staleness tolerance), and exact available-to-promise checks are made only for the final page. **Delivery promises** come from the fulfilment system (Chapter 84). **Returns, reviews and seller quality** are ranking features and guardrails. **Sponsored products** are interleaved into results by an ad auction with a relevance threshold (Chapter 80). Training data must be point-in-time correct, with prices and availability as they were when the search happened; using today's price for last month's impressions leaks.

## Research state, 2023–2026

Large language models have entered search in three places, and the evidence about each is mixed. As **re-rankers**, instructed models such as GPT-4 were reported by Sun et al. (2023) to match or exceed supervised re-rankers on standard benchmarks when ranking passages listwise, and their ranking behaviour could be distilled into a 440-million-parameter model that outperformed a 3-billion-parameter supervised one on BEIR; their cost per query restricts them to the top few candidates or to offline teaching. As **relevance assessors**, Thomas et al. (2023) reported, from Bing, that a carefully prompted model predicted searcher preferences about as well as third-party human labellers, and Upadhyay et al. (2024, UMBRELA) reproduced the approach with open software. The counter-argument is circularity: Soboroff (2024) argues that evaluating systems with labels produced by the same kind of model they are built from can no longer detect the errors that model makes, and Clarke and Dietz (2024) submitted a system crafted to exploit an automatic assessor, which scored highly without retrieving better, and simulated how system rankings distort once systems use the assessor's model as their own re-ranker. A defensible practice is to use model labels for training data and for triage of evaluation sets, and to keep human judgments, or at least human audits of the model's labels, for the final comparison. As **generative retrievers**, sequence models that map a query directly to a document identifier (the differentiable search index of Tay et al., 2022) remove the index but must be retrained to add documents, which is a poor fit for the minute-level freshness most search systems need; they are closer in spirit to the semantic-ID recommenders of Chapter 78. These claims are taken from the papers' abstracts (checked 17 November 2026).

## Worked design: product search for a large online store

*Framing.* The decision is a ranked page of products (with the chosen offer for each) for a query. The objective is purchases net of returns per query, with success rate, reformulation and zero-result rates, exact-match accuracy, and latency as guardrails.

*Scale.* 500 million products with billions of offers; 50,000 queries per second at peak; 150 ms p99 budget; catalogue updates of millions of products per hour, with price and inventory changing every second.

*Architecture.* Query understanding normalizes, corrects spelling with a noisy-channel model trained on reformulation logs, predicts category and attributes, and rewrites (precomputed for head queries by a language model, online for the tail by a small model). Retrieval runs in parallel: a sharded BM25F index over titles, brands, attributes and descriptions; a dense two-tower index trained on query–purchase pairs; behavioural retrieval from the query–product graph; and attribute filters. Results are fused (about 2,000 candidates), filtered for availability and eligibility, and pre-ranked to 300. A multi-task neural ranker predicts click, add-to-cart, purchase and return, using lexical and dense match features, product quality and popularity (smoothed), price relative to the query's typical price, delivery promise, and personalization features. A cross-encoder, distilled from a larger teacher, re-scores the top 50 for relevance. Offer selection chooses the best offer per product. The page is composed with deduplication of variants, diversity for ambiguous queries, sponsored slots from the ad auction, and the exact-match guardrail.

*Learning and evaluation.* Training data from search impressions with positions, randomized swaps for propensities, and matured purchase and return labels; human-judged query sets stratified by frequency and category for offline evaluation; interleaving for fast ranker comparisons; A/B tests with purchases per query.

*Indexing and serving.* Nightly snapshot indexes with minute-level delta indexes; inventory and price as fast-updated fields; atomic encoder–index releases; document-sharded indexes with replicas, hedging and partial results; head-query caches keyed by index version.

*Failures.* "Highly relevant products disappear suddenly": an index build dropped a category or an availability feed marked them out of stock; detect with recall probes and per-category result counts. "Exact SKU search returns similar items above the exact one": dense retrieval dominates fusion; enforce the exact-match guardrail and give exact-match features weight. "Zero results for a new product line": catalogue ingestion lag; monitor freshness.

## Implementation laboratory

The laboratory implements BM25 and reciprocal rank fusion, a noisy-channel spelling corrector, and compares the sensitivity of interleaving and A/B testing.

```python
import numpy as np, math, re
from collections import Counter
rng = np.random.default_rng(11)

# 1. BM25 on a synthetic corpus, and reciprocal rank fusion with a "semantic" retriever that
# matches synonyms but has no representation of exact identifiers.
vocab = [f"w{i}" for i in range(3000)]
partner = {f"w{i}": f"w{(i + 1500) % 3000}" for i in range(3000)}   # w_i and w_{i+1500} are synonyms
docs = []
for d in range(5000):
    words = list(rng.choice(vocab, rng.integers(20, 200)))
    if d % 10 == 0:
        words.append(f"sku{d}")                                   # some documents carry an identifier
    docs.append(words)
N, avgdl = len(docs), np.mean([len(d) for d in docs])

def make_bm25(tokenized, k1=1.5, b=0.75):
    df = Counter(t for d in tokenized for t in set(d)); tfs = [Counter(d) for d in tokenized]
    lengths = np.array([len(d) for d in tokenized]); avg = lengths.mean()
    def score(query):
        s = np.zeros(len(tokenized))
        for t in query:
            if t not in df: continue
            idf = math.log(1 + (len(tokenized) - df[t] + 0.5) / (df[t] + 0.5))
            f = np.array([tf.get(t, 0) for tf in tfs])
            s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * lengths / avg))
        return s
    return score

def canon(t):                     # the semantic model maps synonyms together and drops identifiers
    if t.startswith("sku"): return None
    i = int(t[1:]); return f"c{i % 1500}"
bm25 = make_bm25(docs)
semantic_bm25 = make_bm25([[c for c in map(canon, d) if c] for d in docs])
def semantic(query):
    return semantic_bm25([c for c in map(canon, query) if c])

def rrf(*rankings, k=60, depth=None):
    # Reciprocal rank fusion; with depth, each retriever contributes only its top `depth` results.
    s = np.zeros(N)
    for r in rankings:
        r = r[:depth] if depth else r
        s[r] += 1 / (k + np.arange(1, len(r) + 1))
    return np.argsort(-s, kind="stable")

def quota_merge(*rankings, per_source=5):
    # Take the top results of each source in turn (deduplicated): no source can be crowded out.
    out = []
    for i in range(per_source):
        for r in rankings:
            if r[i] not in out: out.append(r[i])
    return np.array(out)

hits = {k: [0, 0] for k in ["bm25", "semantic", "rrf full", "rrf top-100", "quota 5+5"]}; trials = 80
for trial in range(trials):
    target = int(rng.integers(0, N // 10)) * 10                    # a document with an identifier
    content = list(rng.choice(docs[target], 4, replace=False))
    kind = trial % 2
    q = [f"sku{target}", content[0]] if kind == 0 else [partner[w] for w in content if not w.startswith("sku")]
    r_lex = np.argsort(-bm25(q)); r_sem = np.argsort(-semantic(q))
    for name, r in [("bm25", r_lex), ("semantic", r_sem), ("rrf full", rrf(r_lex, r_sem)),
                    ("rrf top-100", rrf(r_lex, r_sem, depth=100)), ("quota 5+5", quota_merge(r_lex, r_sem))]:
        hits[name][kind] += target in r[:10]
for name, (ident, para) in hits.items():
    print(f"{name:12s} recall@10: identifier queries {ident / (trials / 2):.2f}, paraphrases {para / (trials / 2):.2f}, "
          f"overall {(ident + para) / trials:.2f}")
```

```python
# 2. Noisy-channel spelling correction: argmax_c P(c) P(q|c) with an edit-distance error model.
query_log = Counter({"headphones": 5000, "headphone stand": 300, "iphone": 9000, "ipad": 4000,
                     "bluetooth speaker": 2500, "bluetooth": 800, "speaker": 1200, "phone case": 3000})
def edits1(w):
    letters = "abcdefghijklmnopqrstuvwxyz "
    splits = [(w[:i], w[i:]) for i in range(len(w) + 1)]
    return set([a + b[1:] for a, b in splits if b] + [a + b[1] + b[0] + b[2:] for a, b in splits if len(b) > 1]
               + [a + c + b[1:] for a, b in splits if b for c in letters] + [a + c + b for a, b in splits for c in letters])
def correct(q, p_typo=0.01):
    total = sum(query_log.values())
    candidates = {q: 1 - p_typo} if q in query_log else {}
    for c in edits1(q):
        if c in query_log: candidates[c] = p_typo / 100
    for c in {e2 for e1 in edits1(q) for e2 in edits1(e1)}:
        if c in query_log and c not in candidates: candidates[c] = p_typo / 10_000
    if not candidates: return q
    return max(candidates, key=lambda c: candidates[c] * query_log[c] / total)
for q in ["headphnes", "iphnoe", "blutooth speaker", "ipad", "phone cse", "zzqx"]:
    print(f"{q!r:20s} -> {correct(q)!r}")
```

```python
# 3. Interleaving vs A/B test: how many queries are needed to detect that ranker B is better?
# Each query has 20 documents with relevance; users click via a cascade model. Interleaving
# counts per-query preferences; the A/B test compares the mean relevance of clicked results.
def make_query():
    rel = rng.random(20) ** 3
    noise_a = rel + rng.normal(0, 0.30, 20)          # ranker A: noisier estimate of relevance
    noise_b = rel + rng.normal(0, 0.24, 20)          # ranker B: slightly better
    return rel, list(np.argsort(-noise_a)), list(np.argsort(-noise_b))
def cascade_clicks(rel, ranking, k=10):
    clicks = []
    for d in ranking[:k]:
        if rng.random() < 0.7 * rel[d]:
            clicks.append(d)
            if rng.random() < 0.6: break             # satisfied
    return clicks
def team_draft(a, b, k=10):
    out, team, ia, ib = [], {}, 0, 0
    while len(out) < k:
        first = "A" if rng.random() < 0.5 else "B"
        for who in (first, "B" if first == "A" else "A"):
            src = a if who == "A" else b
            while src[ia if who == "A" else ib] in out:
                if who == "A": ia += 1
                else: ib += 1
            d = src[ia if who == "A" else ib]; out.append(d); team[d] = who
            if len(out) == k: break
    return out, team
def experiment(n_queries):
    wins = 0; ab_a, ab_b = [], []
    for _ in range(n_queries):
        rel, a, b = make_query()
        lst, team = team_draft(a, b)
        c = cascade_clicks(rel, lst)
        credit_b = sum(team[d] == "B" for d in c); credit_a = len(c) - credit_b
        wins += np.sign(credit_b - credit_a)
        # A/B: this query's user is randomly assigned to one ranker; outcome = relevance of clicked results
        if rng.random() < 0.5:
            ab_a.append(sum(rel[d] for d in cascade_clicks(rel, a)))
        else:
            ab_b.append(sum(rel[d] for d in cascade_clicks(rel, b)))
    return wins, ab_a, ab_b
def power(n, reps=200):
    il = ab = 0
    for _ in range(reps):
        wins, A, B = experiment(n)
        il += wins > 1.645 * np.sqrt(n * 0.5)         # rough one-sided sign test on per-query preferences
        diff = np.mean(B) - np.mean(A); se = np.sqrt(np.var(A) / len(A) + np.var(B) / len(B))
        ab += diff / se > 1.645
    return il / reps, ab / reps
for n in [200, 800]:
    print(f"{n} queries: power interleaving {power(n)[0]:.2f}, A/B {power(n)[1]:.2f}")
```

The fusion experiment is built so that the two retrievers fail on disjoint query types: BM25 finds every identifier query and no paraphrase, the synonym-aware semantic retriever the reverse. Reciprocal rank fusion, with full or top-100 lists, then does worse than either (recall 0.09), because for each query some decoy documents are ranked moderately well by both retrievers and outscore the target that only one of them finds. A quota merge that takes the top five of each source recovers every target. The construction is adversarial on purpose; it shows the mechanism by which agreement-based fusion fails, not how often it fails in practice. The noisy-channel corrector fixes common typos toward frequent queries and leaves unknown strings alone rather than forcing a bad correction. The interleaving comparison shows its sensitivity: with the same number of queries, interleaving detects the better ranker far more often than an A/B comparison of click counts, because each query compares both rankers on the same user and intent.

## Interview questions with model answers

**"Why keep BM25 when you have dense retrieval?"** For exact matches of identifiers, names and rare terms, robustness out of domain, immediate coverage of new documents, interpretability and cost. Hybrid retrieval with fusion is usually better than either alone.

**"How do you combine scores from lexical and dense retrievers?"** Reciprocal rank fusion when no training data exists, since it uses ranks and needs no score calibration, with per-source quotas so that a document only one retriever can find is not crowded out; a learned ranker with each source's score and rank as features when training data exists.

**"Should you auto-correct a misspelled query?"** Only when the correction is very probable and the original has few results; otherwise show "did you mean" or search both. Auto-correcting a rare valid term is a costly error.

**"How do you train a search ranker without human labels?"** From clicks, purchases and dwell with position-bias correction (propensities from randomized swaps), skips above clicks as negatives, and click models; validate on a smaller human-judged set.

**"How do you handle a product that appears from twenty sellers?"** Retrieve and rank the product once, then select the best offer per product using price, delivery, seller quality and fulfilment; deduplicate variants.

**"Why is interleaving more sensitive than an A/B test?"** Each query compares both rankers in one list, removing the variance between users and queries that dominates A/B comparisons; it measures preference, so A/B tests still confirm business impact.

## Hard interview questions with worked answers

**Q1 (exact match). "After adding dense retrieval, searches for exact model numbers sometimes return similar models above the exact one. Fix it without losing semantic gains."** The dense retriever maps model numbers to similar embeddings and fusion lets its semantically close candidates outrank the exact one. Detect identifier-like queries with query classification (pattern matching for codes and SKUs, entity linking to the catalogue); for them, add a structured exact-lookup source with priority; give the ranker exact-match features (query equals title identifier, attribute matches); and enforce an exact-match guardrail in page composition. Evaluate on an identifier-query test set, since aggregate NDCG barely registers this failure.

**Q2 (index freshness). "News articles take 20 minutes to become searchable. Reduce it to under a minute."** The snapshot pipeline is too slow for fresh content. Add a real-time path: new documents are processed by a streaming indexer into an in-memory delta index (lexical postings and dense vectors) within seconds, queried alongside the snapshot and merged; deletions apply as tombstones immediately; the delta is compacted into the next snapshot. Dense embeddings for new documents come from the current encoder through the same streaming path. Freshness is monitored with synthetic documents inserted and queried continuously (Chapter 77), and ranking gives time-sensitive queries a freshness feature because new documents lack engagement signals.

**Q3 (ranking signals). "Clicks on result 1 dropped 10% after a change, but purchases per query were flat. Is the new ranking worse?"** Not necessarily. Possibilities: the result page changed (images, prices shown), so users decide without clicking; the new top result is more often the right one but users click lower-positioned alternatives to compare; position-bias propensities changed. Look at success metrics (purchase or long-dwell click per query), reformulation and abandonment, and run an interleaving test. Clicks at position 1 alone are not a quality metric.

**Q4 (tail queries). "Most distinct queries are seen fewer than five times a year and the ranker performs poorly on them. What do you do?"** Tail queries lack click data, so behaviour-based features are missing and the ranker relies on them too much. Improve generalization: query rewriting and attribute extraction (a language model is well suited, with offline precomputation for queries as they appear), dense retrieval and semantic features, cross-encoder re-ranking for tail queries where its cost is justified, training data from human or language-model judgments of tail queries, and features that tell the ranker how much behavioural evidence exists. Evaluate on a tail-query set separately.

**Q5 (shard fan-out). "Our 100-shard index asks every shard for its top 100, and the aggregator's merge and the network are now the bottleneck. Can we ask for fewer without losing results?"** Yes, if documents are assigned to shards at random. Each of the global top 100 lands on a given shard with probability 1/100, so a shard's share is binomial with mean 1; asking each shard for 7 leaves the merged list incomplete in about one query in a thousand (the union bound $100\thinspace P(\mathrm{Bin}(100,0.01)>7)\approx0.0008$), and the merged set falls from 10,000 to 700 candidates. If shards are organized by site, topic or time, that calculation does not hold; then use a two-round protocol in which shards whose last returned score still exceeds the current 100th-best score are asked for more. Monitor the fraction of queries that needed a second round, since it detects a drift of the corpus toward unbalanced shards.

**Q6 (sensitivity). "An A/B test of a new ranker needs three weeks to reach significance. How can we decide faster, and what do we give up?"** Most of the A/B variance is between queries (some queries are easy, some hard), and it says nothing about which ranker is better. Interleaving shows both rankers' results in one page and credits clicks to the contributing ranker, which removes that term and much of the within-query noise; in this chapter's simulation it needs about a fifth of the queries, and reports from web search show larger savings. What is given up is the business metric: interleaving measures user preference between the two lists, not purchases, revenue or long-term retention, and it cannot evaluate changes to the page layout or to the number of results. Use interleaving to screen candidates and an A/B test, with its full metrics and guardrails, for the final launch decision.

## Exercises

**Exercise 79.1.** In a corpus of one million documents, term A appears in 100 documents and term B in 100,000. Compute their BM25 IDF values.

*Solution.* $\ln(1+(10^6-100+0.5)/(100.5))\approx\ln(9{,}951)\approx9.21$; $\ln(1+(900{,}000.5)/(100{,}000.5))=\ln(10)\approx2.30$. A rare term carries four times the weight.

**Exercise 79.2.** With $k_1=1.2$ and $b=0$, what is the term-frequency factor for $f=1$, $f=5$ and $f=50$? What does it approach?

*Solution.* $f(k_1+1)/(f+k_1)$: 1.0, about 1.77, about 2.15; it approaches $k_1+1=2.2$, so repetition saturates.

**Exercise 79.3.** A document is ranked 1st by BM25 and 30th by dense retrieval; another is 5th by both. Which has the higher RRF score with $k=60$?

*Solution.* $1/61+1/90\approx0.0275$ against $2/65\approx0.0308$. The document both retrievers like scores higher.

**Exercise 79.4.** A query is sent to 200 document shards, each returning its local top 10. How many candidates does the aggregator merge, and how can this be reduced?

*Solution.* 2,000. Each shard can return fewer when its top scores are below the current global threshold (a two-round protocol), or shards can be grouped hierarchically with intermediate merges.

**Exercise 79.5.** Why must the price used as a training feature be the price at impression time?

*Solution.* Prices change; users' behaviour responded to the price they saw. Using today's price for old impressions creates leakage (for example, a price that dropped because the product sold poorly) and teaches the model a relationship that serving cannot reproduce.

**Exercise 79.6.** A collection has $10^8$ documents and a term occurs in $10^4$ of them at random positions. Estimate the minimum bits per posting and the Elias–Fano size of its list.

*Solution.* $p=10^{-4}$, so the bound is about $\log_2(10^4)+1.44\approx14.7$ bits per posting; Elias–Fano needs at most $2+\lceil\log_2 10^4\rceil=16$ bits, about 20 KB for the list.

**Exercise 79.7.** An index has 200 randomly assigned shards and the aggregator needs the top 1,000. Using the union bound, how deep must each shard search for an incomplete merge to occur in under 1% of queries?

*Solution.* Each shard's share is binomial with $k=1{,}000$ and $p=1/200$ (mean 5). The bound $200\thinspace P(\mathrm{Bin}(1000,1/200)>k')$ first falls below 0.01 at $k'=16$ (about 0.0037), so 16 results per shard, 3,200 merged candidates instead of 200,000.

## Supplementary cases from the first-edition handbook

This section collects short answers to questions that interviewers often add. The figures are assumptions made for the example.

**"Why not only dense retrieval?"** Because names, product codes, error messages, chemical names and legal citations must match exactly, and one vector for a whole document loses such details. Lexical search also needs no training, costs little to run, and can find a new document as soon as it is indexed. Remove it only if tests show that dense retrieval alone is good enough on every important group of queries, including the codes.

**"Why not only BM25?"** Because people and documents use different words. The query "how to stop my model from overfitting" should find a page called "regularization techniques for neural networks", and the two share no important word. Dense retrieval helps most with long, rare and descriptive queries. For these there are also few clicks to learn from.

**"Why not run the cross-encoder on every document?"** It reads the query and the document together, so nothing can be computed before the query arrives. With one billion documents, even an unrealistic 1 microsecond per pair would take 1,000 seconds on one processor. It is affordable only after a cheaper step has left a few dozen candidates.

**Put numbers on the funnel.** Suppose a query goes through $10{,}000$, $1{,}000$ and $100$ documents, and the cost per document is 1, 20 and 1,000 microseconds of computing. The three stages cost 10, 20 and 100 milliseconds of computing time. The last one handles 1% of the documents and takes 77% of the time. Running it on all 10,000 would cost 10 seconds. In general the cost is $\sum_iN_ic_i$, with $N_i$ documents at cost $c_i$ in stage $i$. The design works because $N_i$ falls when $c_i$ rises.

**"HNSW or IVF for the vector index?"** Decide by the number of vectors, the memory, the rate of updates, and the recall needed at a given latency. HNSW, a graph of neighbours, usually gives high recall at low latency, but it needs additional memory for its links. IVF divides the vectors into cells and combines well with compressed vectors when memory is short. Test both on your own vectors. Chapter 82 explains the two methods.

**"Should the search engine correct typing errors by itself?"** Only if it is sure. A search for "PyTorch torch.compile dynamo guard" contains rare but correct words, and an eager corrector would destroy it. If the correction is very likely, search for the corrected query and say so on the page. If it is only possible, ask "Did you mean …?".

**"Add synonyms, then."** Synonyms depend on the context. In a shop for electronics, "apple" can be expanded with "iPhone". In a grocery shop this would be an error. Expand with the predicted category in view, and give added words a lower weight than the words the user typed.

**Learning synonyms from clicks.** Draw the log as a graph with queries on one side, documents on the other, and a line for each click. Two queries are similar if they lead to the same documents. Suppose the clicks on three products are 8, 4 and 0 for "gpu laptop", 6, 5 and 1 for "laptop with nvidia graphics", and 0, 1 and 20 for "laptop sleeve". The cosine between the first two rows is $68/\sqrt{80\times62}\approx0.966$, and between the first and the third $4/\sqrt{80\times401}\approx0.022$. The first two mean nearly the same in this shop, although they share only one word. This works for queries with many clicks. The same pairs can train an embedding model, if the bias of clicks towards high positions is corrected. Human judgments and hard negatives should be mixed in.

**A language model for understanding queries.** From "need something cheap to run llama locally and carry to university" a language model can extract: category laptop, low budget, a GPU is required, low weight is important. Calling a large model for every search is slow and expensive. Precompute the answers for frequent queries, and train a small model on the large one's answers for the rest. Always search with the original query as well, so that a wrong rewrite cannot destroy the result, and store both versions in the log.

**"Can the right answer be no result?"** Yes. For a very specific query, unrelated products are worse than an empty page with a good suggestion. The system then needs an absolute threshold, for example "show nothing below a probability of relevance of 0.2". Ordinary ranking needs only the right order. A threshold needs scores that mean the same for every query, so they have to be calibrated (Chapter 11). Useful signals are the best score, its distance to the second, and whether the two retrieval methods agree.

**"How do new products become visible?"** Check and index the text at once in the lexical delta index. Compute the vector with the encoder that is in use, and add it to the vector delta index. Until there are clicks, rank by the content, the brand and the seller. Give new products a small share of good positions for suitable queries, so that evidence can grow. Merge the delta into the main index at regular intervals.

**"Why not personalize everything?"** The query says what the person wants now. Somebody who always buys cheap products and today searches for "premium noise cancelling headphones" should see premium ones. Personal taste may decide a great deal for "books", and almost nothing for the exact title of one book. Give the ranker features of both the query and the person, and it can learn this difference.

**"Clicks went up and purchases went down."** Follow the chain from impression to click, cart and purchase, and find the first step that got worse. Often the new ranker prefers curious pictures, very low prices or misleading titles. It was trained to earn clicks, and it does. Train on purchases net of returns, or on several outcomes together.

**"The 99th percentile of latency rose, but the mean did not."** A small group of requests has become much slower. Look at traces of slow requests and ask what they have in common: the same shard, very common words with long lists, no hit in the cache, very long documents in the cross-encoder, or a full queue. Exercise 79.29 works through a case.

**"Quality fell after we changed the dense encoder."** Check first that the new query encoder searches an index made with the new document encoder. Then compare the approximate search with exact search on a sample. Then compare the candidates by group: codes, rare queries, other languages. Finally ask whether the ranker still fits, since its input has changed. Do not start by training the ranker again.

**The cost of rebuilding an index.** A new document encoder means new vectors for all documents. At 10,000 documents per second, one billion documents take 100,000 seconds, or 27.8 hours. If every experiment needs this, research becomes slow. Test ideas first on a smaller collection, keep the document encoder fixed and train only the query encoder, or spread the job over more machines. The smaller collection needs care: with fewer wrong documents, every method looks better than it is.

**A procedure for bad results.** Take one bad query and ask four questions in order. Was the query understood correctly? Was the right document among the candidates? If so, did the ranker place it too low? If not, did a filter or a page rule remove it at the end? Each question can be answered from the log. It makes no sense to improve the ranker when the right document never reached it.

**The one idea to keep.** Relevance is not one thing. One query needs an exact match, another needs meaning, others need the newest page, a trusted source, a personal choice or several interpretations. A single similarity score cannot serve all of them. This is why search systems first collect candidates in several ways and then let a model with many signals decide.

## Graded practice: from an index to a result page

The first exercises need only the definitions and a pencil. The later ones are at interview level. Their themes are common in published question collections, but no company is named because we have not confirmed where a given question was asked. For the design questions, say your answer aloud before reading the solution.

### Warm-up

**Exercise 79.8.** For three queries, the first good result is at positions 1, 4 and nowhere in the list. What is the mean reciprocal rank? A fourth list has grades 1, 3 and 0. What is its NDCG at 3?

*Solution.* A query without a good result counts as 0: $(1+1/4+0)/3\approx0.417$. For the list, the gains are 1, 7 and 0, and the sum is $1+7/1.585\approx5.416$. The best order gives $7+1/1.585\approx7.631$. The NDCG is about 0.710.

**Exercise 79.9.** The posting list of "red" is 1, 4, 9, 12, 20 and that of "shoe" is 4, 5, 12, 13, 14, 20, 31. Find the documents for "red AND shoe" with two fingers. After which step can you stop?

*Solution.* Compare 1 and 4: move the first finger. 4 and 4: keep 4, move both. 9 and 5: move the second. 9 and 12: move the first. 12 and 12: keep 12, move both. 20 and 13, 20 and 14: move the second twice. 20 and 20: keep 20. The first list is now finished, so stop: 31 cannot match anything. The answer is 4, 12, 20 after 8 comparisons.

**Exercise 79.10.** Store the documents 100, 101, 105 and 400 as gaps with variable-byte codes. How many bytes are needed? What would be lost?

*Solution.* The gaps are 100, 1, 4 and 295. The first three are below 128 and take one byte each, and 295 takes two. The total is 5 bytes instead of 16. What is lost is direct access: to know the fourth document, one must add up all the gaps before it. Real indexes store the lists in blocks of, for example, 128 postings and keep the last document number of every block without compression, so that whole blocks can be skipped.

**Exercise 79.11.** Two documents have average length and contain the only query word 1 and 3 times. With $k_1=1.2$, how much more does the second one score? What happens with $k_1=0$?

*Solution.* The factors are $2.2/2.2=1$ and $6.6/4.2\approx1.571$. The second scores 57% more, not 200% more. With $k_1=0$ both factors are 1: only the presence of the word counts.

**Exercise 79.12.** List 1 is P, Q, R and list 2 is Q, S, P. Compute the reciprocal rank fusion with the constant 60. Who wins?

*Solution.* P: $1/61+1/63\approx0.03227$. Q: $1/62+1/61\approx0.03252$. R: $1/63\approx0.01587$. S: $1/62\approx0.01613$. The order is Q, P, S, R.

**Exercise 79.13.** Ranker A returns a, b, c, d and ranker B returns c, a, e, f. In team-draft interleaving, B picks first in round 1 and A in round 2. Which four results are shown, and who gets the point for a click on b?

*Solution.* Round 1: B picks c, A picks a. Round 2: A's next free document is b, and B's is e, because a is already on the page. The page is c, a, b, e. A click on b is a point for A.

**Exercise 79.14.** An A/B test should detect an increase of the success rate from 50% to 51%, with the usual 5% and 80%. How many queries does it need, if each query is independent?

*Solution.* The variance is about 0.25 and the difference 0.01. With $n=4\times7.84\times0.25/0.0001$ this gives 78,400 queries in total. Half the difference needs four times as many. Queries of the same user are not independent, so a real test needs more, or an analysis per user.

### Interview level

**Exercise 79.15 (coding).** Build an inverted index with positions. Support "all these words" and an exact phrase of any length.

*Solution.* For every word, store a dictionary from the document to the sorted positions. For AND, intersect the document sets, starting with the shortest list. For a phrase, first find the documents with all words. In each of them, a start position $p$ is right if word number $i$ of the phrase occurs at $p+i$ for every $i$. Sets of positions make each test a single lookup. The usual mistake is to test only that the words occur in the right order. That would also accept words with others between them. The check compares both functions with a direct scan of random texts.

```python
import bisect, heapq, math, random
from collections import defaultdict
from itertools import combinations, permutations, product

class g79_Index:
    def __init__(self, docs):
        self.docs, self.post = docs, defaultdict(dict)
        for d, words in enumerate(docs):
            for p, w in enumerate(words):
                self.post[w].setdefault(d, []).append(p)

    def all_words(self, words):
        lists = sorted((self.post.get(w, {}) for w in set(words)), key=len)
        if not lists:
            return []
        return sorted(d for d in lists[0] if all(d in other for other in lists[1:]))

    def phrase(self, words):
        found = []
        for d in self.all_words(words):
            places = [set(self.post[w][d]) for w in words]
            if any(all(p + i in s for i, s in enumerate(places)) for p in places[0]):
                found.append(d)
        return found

_g79rng = random.Random(79)
for _ in range(200):
    docs = [[_g79rng.choice("abcd") for _ in range(_g79rng.randint(0, 8))] for _ in range(12)]
    ix, q = g79_Index(docs), [_g79rng.choice("abcde") for _ in range(_g79rng.randint(1, 3))]
    assert ix.all_words(q) == [d for d, t in enumerate(docs) if set(q) <= set(t)]
    assert ix.phrase(q) == [d for d, t in enumerate(docs)
                            if any(t[i:i + len(q)] == q for i in range(len(t) - len(q) + 1))]
print("index confirmed")
```

**Exercise 79.16 (coding).** Intersect a short and a very long sorted list faster than by reading both.

*Solution.* Take the entries of the short list in order. For each one, search the long list from the last position onwards with steps of 1, 2, 4, 8 and so on, until the value there is not smaller. Then finish with a binary search in the last interval. This is called **galloping**. If the answer is $g$ places away, it costs about $2\log_2g$ comparisons. So it is quick when the next match is near, and never much slower than a binary search over the whole list. The work is $O(m\log(n/m))$ for lengths $m\le n$. With 100 and 1,000,000 entries this is a few thousand steps.

```python
def g79_gallop(short, long):
    out, lo, probes = [], 0, 0
    for x in short:
        step, hi = 1, lo
        while hi < len(long) and long[hi] < x:
            probes += 1
            lo = hi + 1                         # everything up to hi is smaller than x
            hi += step
            step *= 2
        end = min(hi, len(long))
        probes += max(end - lo, 0).bit_length()
        lo = bisect.bisect_left(long, x, lo, end)
        if lo < len(long) and long[lo] == x:
            out.append(x)
            lo += 1
    return out, probes

for _ in range(500):
    a = sorted(_g79rng.sample(range(300), _g79rng.randint(0, 12)))
    b = sorted(_g79rng.sample(range(300), _g79rng.randint(0, 200)))
    assert g79_gallop(a, b)[0] == sorted(set(a) & set(b))
g79_long = list(range(0, 3_000_000, 3))
g79_short = sorted(_g79rng.sample(range(3_000_000), 100))
g79_found, g79_probes = g79_gallop(g79_short, g79_long)
assert g79_found == [x for x in g79_short if x % 3 == 0] and g79_probes < 5000
print("comparisons:", g79_probes, "instead of about", len(g79_long))
```

**Exercise 79.17 (coding).** Return the best $k$ documents by BM25 without giving a score to documents that contain no query word.

*Solution.* Go through the posting lists of the query words and add the contributions in a dictionary. Then take the best $k$ with a heap, which costs $O(c\log k)$ for $c$ documents with a score, instead of $O(c\log c)$ for full sorting. Break ties by the document number, so that the same search always gives the same page. Compute the document lengths and the inverse document frequencies when the index is built, not for each query. The check compares with the formula applied to every document.

```python
class g79_BM25(g79_Index):
    def __init__(self, docs, k1=1.2, b=0.75):
        super().__init__(docs)
        mean = sum(map(len, docs)) / len(docs) or 1.0
        self.k1 = k1
        self.norm = [k1 * (1 - b + b * len(t) / mean) for t in docs]
        self.idf = {w: math.log(1 + (len(docs) - len(p) + 0.5) / (len(p) + 0.5)) for w, p in self.post.items()}

    def term_scores(self, w):                   # sorted list of (document, contribution)
        return [(d, self.idf[w] * len(ps) * (self.k1 + 1) / (len(ps) + self.norm[d]))
                for d, ps in sorted(self.post.get(w, {}).items())]

    def top(self, query, k):
        score = defaultdict(float)
        for w in sorted(set(query)):
            for d, s in self.term_scores(w):
                score[d] += s
        return heapq.nsmallest(k, ((-s, d) for d, s in score.items()))

for _ in range(200):
    docs = [[_g79rng.choice("abcdefg") for _ in range(_g79rng.randint(1, 9))] for _ in range(15)]
    ix, q, mean = g79_BM25(docs), sorted(_g79rng.sample("abcdefg", 2)), sum(map(len, docs)) / 15
    direct = []
    for d, t in enumerate(docs):
        s = 0.0
        for w in q:
            n = sum(w in u for u in docs)
            s += math.log(1 + (15 - n + .5) / (n + .5)) * t.count(w) * 2.2 / (
                t.count(w) + 1.2 * (.25 + .75 * len(t) / mean))
        if s:
            direct.append((-round(s, 9), d))
    assert [d for _, d in sorted(direct)[:4]] == [d for _, d in sorted((round(s, 9), d) for s, d in ix.top(q, 99))[:4]]
print("BM25 confirmed")
```

**Exercise 79.18 (coding).** Implement WAND: find the exact top $k$, but skip documents that cannot reach it. Count how many documents get a score.

*Solution.* Each query word has a sorted list of (document, contribution) and the largest contribution in that list. Keep one finger per list. Sort the lists by the document under the finger, and add up the maxima until the sum is larger than the score to beat. The document at this place is called the **pivot**. No document before it can qualify, because only lists with a sum that is too small contain it. If the first finger already stands on the pivot, score it. Otherwise move the fingers before the pivot forward to it.

A new document must score strictly more than the present number $k$. An equal score loses, because its document number is larger and ties are broken by the smaller number. The test uses whole numbers as scores, so that rounding cannot hide an error.

```python
def g79_wand(lists, k):
    lists = [l for l in lists if l]
    best = [max(s for _, s in l) for l in lists]
    at, heap, scored = [0] * len(lists), [], 0   # heap holds (score, -document)
    while True:
        live = sorted((lists[i][at[i]][0], i) for i in range(len(lists)) if at[i] < len(lists[i]))
        bar = heap[0][0] if len(heap) == k else 0
        total, pivot = 0, None
        for d, i in live:
            total += best[i]
            if total > bar:
                pivot = d
                break
        if pivot is None:
            return sorted(((s, -m) for s, m in heap), key=lambda x: (-x[0], x[1])), scored
        if live[0][0] == pivot:
            score = 0
            for d, i in live:
                if d == pivot:
                    score += lists[i][at[i]][1]
                    at[i] += 1
            scored += 1
            if len(heap) < k:
                heapq.heappush(heap, (score, -pivot))
            elif score > bar:
                heapq.heapreplace(heap, (score, -pivot))
        else:
            for d, i in live:
                if d < pivot:
                    at[i] = bisect.bisect_left(lists[i], (pivot,), at[i])

g79_seen = g79_all = 0
for _ in range(300):
    lists = [[(d, _g79rng.choice([1, 1, 1, 2, 3, 9])) for d in sorted(_g79rng.sample(range(200), n))]
             for n in (_g79rng.randint(0, 8), 40, 120)]
    full = defaultdict(int)
    for l in lists:
        for d, s in l:
            full[d] += s
    got, scored = g79_wand(lists, 3)
    assert got == sorted(((s, d) for d, s in full.items()), key=lambda x: (-x[0], x[1]))[:3]
    g79_seen, g79_all = g79_seen + scored, g79_all + len(full)
print(f"scored {g79_seen / g79_all:.0%} of the candidates, same top 3")
```

**Exercise 79.19 (coding).** Write the variable-byte code for a posting list and its inverse.

*Solution.* Take the gaps. Of each gap, write the lowest seven bits first. Set the highest bit of the byte if more bytes follow. The reader collects seven bits at a time until a byte without this mark, and then adds the gap to the previous document number. The first number is stored as its distance from 0.

```python
def g79_encode(ids):
    out, last = bytearray(), 0
    for d in ids:
        gap, last = d - last, d
        while gap >= 128:
            out.append(gap % 128 + 128)
            gap //= 128
        out.append(gap)
    return bytes(out)

def g79_decode(data):
    ids, last, value, shift = [], 0, 0, 0
    for byte in data:
        value += (byte % 128) << shift
        shift += 7
        if byte < 128:
            last += value
            ids.append(last)
            value = shift = 0
    return ids

assert len(g79_encode([3, 7, 130, 1000])) == 5
for _ in range(300):
    ids = sorted(_g79rng.sample(range(10 ** _g79rng.randint(2, 9)), _g79rng.randint(0, 50)))
    assert g79_decode(g79_encode(ids)) == ids
print("codes confirmed")
```

**Exercise 79.20 (coding).** Every shard holds its results sorted by score. Return the exact global top $k$, but ask each shard for only $k'$ results at first.

*Solution.* Merge the first answers and look at the score in place $k$. A shard whose last returned result is worse than this can hold nothing useful below it. A shard whose last result is not worse might, and is asked for more. This gives the exact answer in at most two rounds, whatever the distribution of the documents. The first $k'$ decides only how often the second round is needed. A shard that returned fewer than $k'$ results is empty and need not be asked again.

```python
def g79_two_rounds(shards, k, first):
    # each shard: list of (-score, document), sorted; smaller is better
    got = [s[:first] for s in shards]
    merged = sorted(x for g in got for x in g)
    limit = merged[k - 1] if len(merged) >= k else None
    again = [i for i, g in enumerate(got) if len(g) == first and (limit is None or g[-1] <= limit)]
    for i in again:
        got[i] = shards[i][:k]
    return list(heapq.merge(*got))[:k], len(again)

g79_second = 0
for t in range(400):
    shards = [[] for _ in range(20)]
    for d in range(400):
        shards[_g79rng.randrange(20)].append((-_g79rng.randint(0, 150), d))
    shards = [sorted(s) for s in shards]
    answer, again = g79_two_rounds(shards, 20, 5)
    assert answer == sorted(x for s in shards for x in s)[:20]
    g79_second += again > 0
print(f"second round needed in {g79_second / 400:.0%} of the queries")
```

**Exercise 79.21 (coding).** A dictionary has a million words. For a typed word, find all dictionary words at most one edit away, without comparing with each of them. An edit is an insertion, a deletion, a replacement or a swap of two neighbours.

*Solution.* Prepare an index: for every dictionary word, store the word itself and every form with one letter removed. For the typed word, produce the same forms and look them up. If the two words differ by one replaced letter, removing that letter from both gives the same form. If a letter was inserted or left out, one word is a form of the other. If two neighbours were swapped, removing one of them from each word gives the same form.

The lookup can also return words that are two edits away, so every candidate must be checked. "cat" and "act" share the form "at", for example, and here one swap is enough. But "abc" and "bcd" share the form "bc" and are two edits apart. A word of length $L$ has only $L+1$ forms, whereas producing all possible edits needs about $54L$ strings for 26 letters.

```python
def g79_forms(w):
    return {w} | {w[:i] + w[i + 1:] for i in range(len(w))}

def g79_distance(a, b):                          # edit distance with swaps of neighbours
    D = [[i + j if i * j == 0 else 0 for j in range(len(b) + 1)] for i in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                D[i][j] = min(D[i][j], D[i - 2][j - 2] + 1)
    return D[-1][-1]

def g79_near(word, table):
    found = set().union(*(table.get(f, set()) for f in g79_forms(word)))
    return sorted(w for w in found if g79_distance(word, w) <= 1)

g79_words = {"".join(_g79rng.choice("abc") for _ in range(_g79rng.randint(1, 6))) for _ in range(300)}
g79_table = defaultdict(set)
for w in g79_words:
    for f in g79_forms(w):
        g79_table[f].add(w)
for _ in range(300):
    q = "".join(_g79rng.choice("abc") for _ in range(_g79rng.randint(1, 6)))
    assert g79_near(q, g79_table) == sorted(w for w in g79_words if g79_distance(q, w) <= 1)
assert g79_distance("abc", "bcd") == 2 and g79_forms("abc") & g79_forms("bcd") == {"bc"}
print("spelling index confirmed")
```

**Exercise 79.22 (coding and probability).** Show by complete enumeration that team-draft interleaving is fair: every position belongs to each ranker with probability one half. Then find a case in which one ranker is better but the method sees no difference.

*Solution.* Enumerate the coin flips instead of simulating them. In each round one coin decides who takes the upper of two positions, so each position belongs to A with probability exactly 1/2. A user who clicks at random positions therefore gives both sides the same number of points on average.

For the second part, let A return a, b, c and B return b, c, a, and let only c be useful. B is better, because it has c at position 2 and A only at position 3. The first round always places a and b, one for each side. In the second round c is the best free document of both, and the coin decides who gets it. Each side gets the point half of the time. The method compares what the rankers contribute to a common list, not their positions directly, so it can miss some differences.

```python
def g79_team_draft(a, b, flips):
    page, team = [], []
    for a_first in flips:
        for who in ("AB" if a_first else "BA"):
            free = [d for d in (a if who == "A" else b) if d not in page]
            if free:
                page.append(free[0])
                team.append(who)
    return page, team

assert g79_team_draft("abc", "bda", [True, False])[0] == list("abdc")
for a in permutations("abcd"):
    owners = [g79_team_draft("abcd", a, f)[1] for f in product([True, False], repeat=2)]
    assert all(sum(o[p] == "A" for o in owners) == 2 for p in range(4))
g79_credit = []
for f in product([True, False], repeat=2):
    page, team = g79_team_draft("abc", "bca", f)
    g79_credit.append(team[page.index("c")])
assert g79_credit.count("A") == g79_credit.count("B") == 2
print("fair at every position; blind to the better place of c")
```

**Exercise 79.23 (coding).** Estimate the attractiveness of each document from a click log with the cascade model. Each session has a list and the position of the first click, or none.

*Solution.* A document counts as looked at if its position is not below the first click. Without a click, all shown documents count. Divide clicks by looks. The test creates sessions from known values and recovers them, and shows that the simple rate, clicks divided by appearances, is too low for documents far down the list.

This is a test with data made by the model itself. It shows that the code is right, not that real users behave like this. Real users also stop without a click, and then the model counts documents as refused that nobody saw.

```python
def g79_cascade(sessions):
    looks, clicks = defaultdict(int), defaultdict(int)
    for page, first in sessions:
        last = len(page) - 1 if first is None else first
        for d in page[:last + 1]:
            looks[d] += 1
        if first is not None:
            clicks[page[first]] += 1
    return {d: clicks[d] / looks[d] for d in looks}

g79_four = g79_cascade([("ABC", 1), ("ABC", 0), ("ABC", None), ("ABC", 1)])
assert g79_four == {"A": 1 / 4, "B": 2 / 3, "C": 0.0}
g79_true, g79_log = {"A": 0.5, "B": 0.3, "C": 0.4}, []
for _ in range(40_000):
    page = "ABC" if _g79rng.random() < 0.8 else "CBA"
    g79_log.append((page, next((i for i, d in enumerate(page) if _g79rng.random() < g79_true[d]), None)))
g79_est = g79_cascade(g79_log)
g79_raw_c = sum(f is not None and p[f] == "C" for p, f in g79_log) / len(g79_log)
assert all(abs(g79_est[d] - g79_true[d]) < 0.02 for d in g79_true) and g79_raw_c < 0.25
print({d: round(v, 2) for d, v in sorted(g79_est.items())}, " simple rate of C:", round(g79_raw_c, 2))
```

**Exercise 79.24 (coding).** Choose $k$ pages for an ambiguous query so that as many users as possible find a good one. Compare the greedy method with trying all choices.

*Solution.* Keep for each meaning the share of users who are not yet satisfied. At the start this is the probability of the meaning. In each step, take the page with the largest sum of (unsatisfied share) times (probability of satisfying), and then reduce the shares. This objective has the property of diminishing returns: a page never adds more to a larger selection than to a smaller one. For such objectives, if no page can do harm, greedy selection reaches at least a share $1-1/e\approx0.63$ of the best value (Chapter 78 gives the argument). In the random tests it is much closer than that.

```python
def g79_value(chosen, intents, sat):
    return sum(p * (1 - math.prod(1 - sat[d].get(i, 0) for d in chosen)) for i, p in intents.items())

def g79_diversify(intents, sat, k):
    left, chosen = dict(intents), []
    for _ in range(k):
        d = max((d for d in sat if d not in chosen), key=lambda d: sum(left[i] * s for i, s in sat[d].items()))
        chosen.append(d)
        for i, s in sat[d].items():
            left[i] *= 1 - s
    return chosen

g79_int = {"car": .6, "animal": .3, "system": .1}
g79_sat = {"C1": {"car": .8}, "C2": {"car": .8}, "C3": {"car": .8}, "A": {"animal": .9}, "S": {"system": .9}}
assert g79_diversify(g79_int, g79_sat, 3) == ["C1", "A", "C2"]
g79_worst = 1.0
for _ in range(300):
    sat = {d: {i: _g79rng.random() for i in _g79rng.sample(list(g79_int), 2)} for d in range(8)}
    best = max(g79_value(c, g79_int, sat) for c in combinations(sat, 3))
    g79_worst = min(g79_worst, g79_value(g79_diversify(g79_int, sat, 3), g79_int, sat) / best)
assert g79_worst >= 1 - 1 / math.e
print(f"worst greedy result in 300 cases: {g79_worst:.1%} of the best")
```

**Exercise 79.25 (coding).** Products have several offers with price, stock and an expected value. A user searches with a price limit. Return the best $k$ products, each once, with its best offer. Where is the trap?

*Solution.* The trap is the order of the steps. If the best offer of each product is chosen first and the limit applied afterwards, a product disappears when its best offer is too expensive, even if another seller is below the limit. First remove the offers that are not allowed, then choose the best offer for each product, and then rank the products. The final check at the checkout is still needed, because stock and price can change after the search.

```python
def g79_offers(offers, limit, k):
    best = {}
    for product_id, offer_id, price, stock, value in offers:
        if stock > 0 and price <= limit:
            best[product_id] = max(best.get(product_id, (-math.inf, "")), (value, offer_id))
    ranked = sorted(best.items(), key=lambda x: (-x[1][0], x[0]))
    return [(p, offer) for p, (_, offer) in ranked[:k]]

g79_list = [("tv", "t1", 520, 3, 9.0), ("tv", "t2", 480, 1, 7.0), ("radio", "r1", 90, 5, 2.0),
            ("radio", "r2", 80, 0, 4.0), ("lamp", "l1", 600, 2, 8.0)]
assert g79_offers(g79_list, 500, 3) == [("tv", "t2"), ("radio", "r1")]
print("offers confirmed")
```

**Exercise 79.26 (debugging).** After a release, some users see prices of another country, and others see products that were deleted yesterday. Find the cause.

```python
# fragment
def search(query, user):
    key = query.strip().lower()
    if key in cache:
        return cache[key]
    page = rank(retrieve(query, user.country, user.filters), user)
    cache[key] = page
    return page
```

*Solution.* The key contains only the query, but the page depends on much more. The first user of a query decides what everybody sees. The key needs everything that changes the answer: country, language, filters, page number, and the versions of the index and the ranker. For the deleted products, the entries also need a time limit, or must be removed when the index changes.

If the ranking is personal, adding the user to the key makes the cache nearly useless. Store instead the candidates before the personal ranking, and apply personal features, price and stock to them for each request. The rule is to cache the last result that is still the same for many users. If access rights are involved, a wrong key is a data leak and not only a bad page.

**Exercise 79.27 (debugging).** A new ranker reaches an NDCG of 0.97 offline and is worse than the old one online. The evaluation contains this code. Find two errors.

```python
# fragment
rows = shuffle(all_rows)                       # one row: query, document, grade
train, test = rows[:900_000], rows[900_000:]

def ndcg(returned_grades):
    ideal = sorted(returned_grades, reverse=True)
    return dcg(returned_grades) / dcg(ideal)
```

*Solution.* First, the rows are split at random, so the same query is in both parts with different documents. The model can learn which products are good for this exact query and use it in the test. Split by query. If the system will be used on future traffic, split by time as well, and compute the behaviour features only from data before the test period.

Second, the ideal order is made only from the documents the system returned. A system that finds one mediocre document and misses the perfect ones gets the value 1. The ideal must come from all judged documents of the query. The next block shows the difference: the correct value is 0.11.

```python
def g79_dcg(grades, k):
    return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(grades[:k]))

def g79_ndcg(returned, judged, k):               # judged: document -> grade, for this query
    ideal = g79_dcg(sorted(judged.values(), reverse=True), k)
    return g79_dcg([judged.get(d, 0) for d in returned], k) / ideal if ideal else None

g79_judged = {"a": 3, "b": 1, "c": 2}
g79_wrong = g79_dcg([1], 3) / g79_dcg(sorted([1], reverse=True), 3)
g79_right = g79_ndcg(["b"], g79_judged, 3)
print("wrong:", g79_wrong, " right:", round(g79_right, 2))
assert g79_wrong == 1 and abs(g79_right - 0.106) < 0.001
```

A query without any good judged document has no NDCG, since the ideal is 0. The function returns `None` for it. Count such queries separately, and do not give them the value 0 or 1 without saying so.

**Exercise 79.28 (case).** "We released a language model that reads attributes from queries and turns them into filters. The share of searches with no result went from 4% to 7%. Purchases per search did not change. Do we keep it?"

*Solution.* Do not decide from the average. The filters may help many searches a little and ruin a few completely, and the two can cancel. First divide the searches into those where the model added a filter and those where it did not, and compare each group with the control group. The three additional percentage points should come from the first group. If 20% of the searches received a filter, about 15% of them lost all results ($3/20$).

Then read a sample of a hundred new empty searches. Typical causes are a wrong reading ("apple juice" becomes the brand Apple), a right reading with an incomplete catalogue (the seller did not fill in "waterproof"), and a combination of several filters that no product satisfies. Each has its own repair: a threshold on confidence, a feature instead of a filter, and removing the least certain filter first when there are few results.

I would keep the model but turn uncertain filters into ranking features, add the step that relaxes filters, and test again. The rate of empty searches is a guardrail and not the goal: some searches should be empty, for example for a product the shop does not sell.

**Exercise 79.29 (case).** "Since yesterday the 99th percentile of search latency is 400 ms instead of 120 ms. The mean went from 60 to about 66 ms. What do you do?"

*Solution.* Begin with what the numbers say. If 2% of the searches became 280 ms slower and the others did not change, the mean rises by $0.02\times280=5.6$ ms, and the 99th percentile jumps, because the slowest 1% now lies inside this group. So look for a small group of searches and not for a general slowdown.

Decide first whether users are being harmed now. If a release happened yesterday, roll it back and investigate afterwards. Then take traces of slow and of normal searches and compare them: which step takes the time, and what do the slow ones share?

Suppose the additional time is in lexical retrieval, on all shards, and the slow searches contain words such as "for" and "with". Very common words have posting lists with hundreds of millions of entries. Yesterday's release stopped updating the maximum scores used by WAND and set them to a very large number. The results are still right, but nothing is skipped any more. The repair is to compute the bounds when the index is built, and to test in every release how many postings are read for a fixed set of expensive queries.

Other patterns point elsewhere. Slow searches that share one machine suggest a faulty copy: remove it from service. Slow searches with long text in the cross-encoder suggest a missing limit on length. Slow searches of all kinds during a peak suggest a queue. A time limit per shard, with a page from the shards that answered, protects the user in all cases, but it hides the problem if nobody counts how often it is used.

**Exercise 79.30 (design).** "Design the search of an online shop with 10 million products and 5,000 searches per second at the peak. The page should be ready in 200 ms." Answer in about fifteen minutes.

*Solution.* **Goal.** Users should find and buy a suitable product. I would measure purchases per search net of returns, searches that are repeated with other words, and searches without a result. Limits are 200 ms at the 99th percentile, new products visible within minutes, and prices that are correct at the time of display.

**Size.** With 100 words per product there are at most $10^9$ postings. At about 5 bytes each with positions, that is 5 GB. The vectors take 3.84 GB with 384 numbers of one byte. The whole index fits into the memory of one machine. I would still use a few shards, to read long lists in parallel, and several copies of each for the traffic and for failures. A design with a hundred shards would be the wrong answer here.

**Understanding the query.** Normalize the text, correct typing errors if this is very likely, predict the category and extract brand, size and price limit. Only confident attributes become filters. Answers for frequent queries are computed in advance.

**Retrieval.** Run BM25 over title, brand and description and a dense search in parallel, a few hundred products each, both with the filters for country, stock and safety. Product codes go to a direct lookup, whose result is always placed first. The lists are combined with a minimum number of places for each source.

**Ranking.** A model of boosted trees orders about 500 products by text scores, predicted probability of purchase, price and reviews. A cross-encoder reorders the best 30. That is 150,000 pairs per second, or 15 GPUs at 10,000 pairs per second each. Then choose the best offer for each product, remove near duplicates and mix the page.

**Time.** Understanding 15 ms, retrieval 40, features 15, trees 20, cross-encoder 40, offers and page 20, network 20. This makes 170 ms and leaves 30 ms. If the cross-encoder is late, show the order of the trees. If the dense search is late, show the lexical results.

**Learning.** Train on graded judgments and on clicks and purchases with a correction for position. Record features at the time of the search. Split by query and by time.

**Freshness.** Product changes arrive as a stream and go into a small delta index. Price and stock are read from a fast store at display time. The checkout has the last word.

**Testing.** Offline: NDCG and recall on judged queries, also separately for codes, typing errors, long descriptions and rare queries. Then interleaving, then an A/B test on purchases with guardrails for latency, returns and empty searches.

**First version.** BM25 with fields, filters, a small ranker, good logs and a set of judged queries. Dense search comes next, and it must prove its use on descriptions and rare queries.

Common weaknesses in answers to this question are starting with a language model, forgetting product codes, leaving out how the relevance labels are obtained, and ignoring stock and price.

**Exercise 79.31 (changed constraints).** "Now design search over 500,000 internal documents of a company. There are 20 searches per second, and people may see only the documents they have rights to." What changes?

*Solution.* **Size.** Everything fits on one machine, with a second one for failures. The vectors, one per document with 768 numbers of 4 bytes, take about 1.5 GB. Comparing a query with all of them needs $3.84\times10^8$ multiplications and additions. If a processor really does $2\times10^{10}$ per second, this takes about 19 ms. No approximate index is needed, and there is no recall to tune. If the documents are cut into passages, there are perhaps ten times as many vectors, and an approximate index may be worth it.

**Rights.** Each document carries the groups that may read it, and the filter is applied during retrieval. Filtering at the end has two faults. If a user may see 1% of the documents, then of the best 100 results only about one remains when rights and relevance are unrelated. Also, a counter such as "250 results found" would reveal that secret documents exist. A withdrawn right must take effect quickly, so check the rights again just before the page is shown. Caches must not mix users with different rights. If a language model writes an answer from the results, it may receive only documents this user can read.

**Learning.** With 20 searches per second at the peak there are far fewer clicks than in a shop, and most queries are rare. Use BM25, a dense model trained elsewhere and a cross-encoder, all of which work without local clicks. A few hundred judged queries, collected from employees, serve as the test set. A complicated ranker trained on clicks is not justified at the beginning.

**Relevance.** Old versions and copies are the main problem in such collections. Date, official status and owner are important features, and near duplicates should be grouped. Success is a document that is opened and not followed by another search, and not a purchase.

What stays the same is the order of the steps: understand the query, retrieve in more than one way, rank, check the rules, and measure.

The next block recomputes the small examples of this chapter, so that a wrong digit in the text would stop it.

```python
def g79_check_examples():
    near = lambda a, b, e=6e-4: abs(a - b) < e
    C, log2, ln = math.comb, math.log2, math.log
    # metrics
    assert near(g79_dcg([3, 0, 2], 3), 8.5) and near(g79_dcg([3, 2, 0], 3), 8.893) and near(8.5 / 8.893, .956)
    assert near(g79_dcg([0, 3, 2], 3), 5.917) and near(5.917 / 8.893, .665) and near(g79_dcg([3, 3, 2], 3), 12.916)
    # spelling, hard filters
    assert near(18 / 20.94, .86) and near(40 * .98, 39.2) and near(3000 * .00005, .15) and near(.6 / .7, .857)
    assert g79_distance("dynamo", "dynamic") == 2 and g79_distance("ipone", "iphone") == 1
    # the five titles
    titles = ["red gaming mouse", "wireless gaming keyboard", "red mechanical keyboard",
              "wireless mouse with mouse pad", "mouse pad"]
    ix = g79_BM25([t.split() for t in titles])
    assert near(ix.idf["wireless"], .875) and near(ix.idf["mouse"], .539) and near(ix.norm[3], 1.706)
    assert near(ix.norm[0], 1.144) and near(ix.norm[4], .863)
    top = ix.top(["wireless", "mouse"], 5)
    assert [d + 1 for _, d in top] == [4, 2, 5, 1]
    assert all(near(-s, v) for (s, _), v in zip(top, [1.352, .898, .637, .553]))
    assert [d + 1 for d in ix.phrase(["mouse", "pad"])] == [4, 5] and [d + 1 for d in ix.all_words(["wireless", "mouse"])] == [4]
    lists = [ix.term_scores(w) for w in ("wireless", "mouse")]
    best, scored = g79_wand(lists, 1)
    assert best[0][1] == 3 and scored == 3 and near(max(s for _, s in lists[0]) + max(s for _, s in lists[1]), 1.538)
    # compression
    assert sum(2 * int(log2(g)) + 1 for g in (3, 4, 123, 870)) == 40 and 870 == 6 * 128 + 102
    assert near(log2(1e6), 19.93, .005) and near(log2(1000) - 1 / ln(2), 8.52, .005) and near(log2(1000) + 1 / ln(2), 11.41, .005)
    # vectors and fusion
    assert near(.8 * .6 + .6 * .8, .96) and near(-.8 * .6 + .6 * .8, 0) and near(1.5 * 1.6, 2.4)
    assert near(1 / 61, .0164, 6e-5) and 2 / (60 + 61) > 1 / 61 and near(2 / 122, 1 / 61, 1e-12)
    assert 2 / (1 + 2) > .5 and 2 / (1 + 3) == .5
    # LambdaRank
    up, low = 7 * (1 - 1 / log2(3)), 7 * (1 / log2(10) - 1 / log2(11))
    assert near(up, 2.58, .006) and near(low, .084) and near(up / low, 31, .6)
    # clicks, interleaving, sample size
    assert near(60 / 500, .12) and near(.4 ** 2 + .9 * .1, .25) and near(4 * 7.84 * .25 / .02 ** 2, 19_600)
    # sharding and capacity
    assert 100 * 10 * 12 == 12_000 and 4e6 / 12_000 > 300 and 50_000 * 100 // 2000 == 2500 and 30_000 * 100 // 2000 == 1500
    assert 50_000 * 50 // 10_000 == 250 and 50_000 * 20 // 10_000 == 100
    # caching, freshness, diversity
    assert near(12 / 25, .48) and near(18 / 25, .72) and near(.48 + .27 + .096, .846) and near(.6 * (1 - .2 ** 3), .595)
    # offers and reviews
    assert near(.06 * (8.8 - .96), .4704) and near(.08 * (9.6 - .32), .7424)
    assert near(89 / 21, 4.24, .003) and near((920 + 84) / 220, 4.56, .005)
    # supplementary cases
    assert near(68 / math.sqrt(80 * 62), .966) and near(4 / math.sqrt(80 * 401), .022)
    assert near(100 / 130, .77, .001) and 10_000 * 1000 == 10_000_000 and near(1e9 / 1e4 / 3600, 27.8, .03)
    # exercises
    assert near(1.25 / 3, .417) and near(g79_dcg([1, 3, 0], 3), 5.416) and near(g79_dcg([3, 1, 0], 3), 7.631)
    assert near(5.416 / 7.631, .710) and near(6.6 / 4.2, 1.571) and len(g79_encode([100, 101, 105, 400])) == 5
    assert near(1 / 61 + 1 / 63, .03227, 6e-6) and near(1 / 62 + 1 / 61, .03252, 6e-6)
    assert g79_team_draft("abcd", "caef", [False, True]) == (list("cabe"), list("BAAB"))
    assert near(4 * 7.84 * .25 / 1e-4, 78_400, 1e-3) and near(.02 * 280, 5.6) and near(3 / 20, .15)
    assert 15 + 40 + 15 + 20 + 40 + 20 + 20 == 170 and near(500_000 * 768 * 4 / 1e9, 1.5, .04)
    assert near(500_000 * 768 / 2e10 * 1000, 19, .3)
    return "small examples confirmed"

print(g79_check_examples())
```

## Fundamentals and follow-up

### Search metrics by query

**Fundamentals.** A search engine returns a correct answer first for one query and fourth for another. Compute the mean reciprocal rank for the two queries.

**Follow-up.** A candidate raises head-query relevance but lowers tail-query relevance. Define a measurement plan for the rollout decision.

### Worked solutions

**Fundamentals.** The reciprocal ranks are 1 and $1/4$. The arithmetic mean is $(1+1/4)/2=0.625$.

**Follow-up.** Define head and tail strata using pre-experiment frequency. Report relevance and latency for each stratum along with traffic-weighted and equal-query aggregates. Keep the query set and judgements fixed across offline variants. Online, compare randomized assignment and specify a minimum acceptable outcome for the tail if the product depends on rare queries.

## Further reading

Christopher Manning, Prabhakar Raghavan and Hinrich Schütze, *Introduction to Information Retrieval* (Cambridge, 2008, free online), covers inverted indexes, BM25 and evaluation. Stephen Robertson and Hugo Zaragoza, "The probabilistic relevance framework: BM25 and beyond" (2009). Vladimir Karpukhin et al., "Dense passage retrieval" (EMNLP 2020); Thibault Formal et al., "SPLADE" (SIGIR 2021); Gordon Cormack et al., "Reciprocal rank fusion outperforms Condorcet and individual rank learning methods" (SIGIR 2009). Christopher Burges, "From RankNet to LambdaRank to LambdaMART: an overview" (2010). Sebastiano Vigna, "Quasi-succinct indices" (WSDM 2013), on Elias–Fano posting lists; Rakesh Agrawal et al., "Diversifying search results" (WSDM 2009); Charles Clarke et al., "Novelty and diversity in information retrieval evaluation" (SIGIR 2008). Weiwei Sun et al., "Is ChatGPT good at search?" (EMNLP 2023); Paul Thomas et al., "Large language models can accurately predict searcher preferences" (SIGIR 2024); Ian Soboroff, "Don't use LLMs to make relevance judgments" (2024); Charles Clarke and Laura Dietz, "LLM-based relevance assessment still can't replace human relevance assessment" (2024); Yi Tay et al., "Transformer memory as a differentiable search index" (NeurIPS 2022). Thorsten Joachims et al., "Accurately interpreting clickthrough data as implicit feedback" (SIGIR 2005), and Olivier Chapelle et al. on interleaving (2012). Andrei Broder et al., "Efficient query evaluation using a two-level retrieval process" (CIKM 2003), introduces WAND. Daria Sorokina and Erick Cantú-Paz, "Amazon search: the joy of ranking products" (SIGIR 2016), describes product search. Chapters 34 and 82 develop retrieval models and indexes.

**Primary course material (Appendix E).** [D08: Recommendation and ranking systems papers](source:D08).
