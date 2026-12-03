# Search, query understanding, and ranking systems

Search differs from recommendation in one decisive way: the user states an intent. The query "wireless noise-cancelling headphones under 200 euros" constrains what is relevant far more than any user profile, and failing to honour it (returning wired headphones, or an exact product the user named ranked below semantically similar ones) is a visible failure in a way that a mediocre recommendation is not. Search systems must therefore combine exact matching of terms, identifiers and attributes with semantic understanding of meaning; rank by relevance first and personalize second; handle a long tail of queries seen once; and keep billions of documents or products indexed with minute-level freshness. Search also underlies retrieval-augmented generation (Chapter 88), and many of its techniques reappear there.

This chapter covers the objectives and metrics of search, query understanding (normalization, spelling correction, rewriting, classification), retrieval (inverted indexes and BM25, dense and learned sparse retrieval, hybrid fusion), ranking (learning to rank, cross-encoders, distillation), the labels that train and evaluate rankers (human judgments and clicks), indexing (build pipelines, sharding, freshness, deletion), serving (scatter–gather, early termination, caching, latency budgets), freshness, personalization, spam, multilingual search, and the particular structure of product search. Theory sections derive the entropy bound for posting lists and how close practical codes come to it, how deep each shard must search for an exact merged top $k$ and what result caching buys under a Zipf query law, why interleaving needs fewer queries than an A/B test and what a click model identifies, and intent-aware diversification, each with a laboratory where one applies. It ends with a worked design of product search for a large online store. Chapter 34 derives the retrieval models and Chapter 82 the approximate nearest-neighbour indexes.

![Organic utility and sponsored decisions meet at an explicit blending policy; they are evaluated through the delivered exposures.](../diagrams/architecture-search-and-sponsored.pdf)

Arrows show the flow of decisions or evidence; dashed arrows show a later feedback or recovery path.

## Objectives and metrics

The goal of search is to satisfy the information need behind the query with as little effort as possible. **Navigational** queries seek one specific target (a website, a product by name, a model number) and are satisfied by putting it first. **Informational** queries seek knowledge and may be satisfied by several documents or by an answer. **Transactional** queries seek to do something (buy, download). In product search, the objective is usually successful purchases (net of returns) per query, with relevance and the user's effort as constraints.

**Offline metrics** use graded relevance judgments: NDCG at $K$ for ranked lists with graded relevance, mean reciprocal rank when one result suffices, precision at $K$, and recall at $K$ for retrieval stages (Chapter 11). **Online metrics** capture success and effort: click-through rate, the **success rate** (a click followed by a long dwell or a purchase), **abandonment** (no click; ambiguous, since a good answer on the results page also yields no click), **query reformulation rate** (the user rephrased, usually indicating failure), time to success, the **zero-result rate**, and purchases and revenue per query in commerce. **Guardrails** include an **exact-match guardrail** (queries naming a specific item must return it at the top), latency, and the share of results from spam or low-quality sources.

## Query understanding

Before retrieval, the query is analysed. **Normalization** lowercases, normalizes Unicode and punctuation, and handles units and numbers ("200€", "200 eur"). **Tokenization and stemming** or lemmatization map "running" to "run" so that inflected forms match; stemming raises recall and occasionally conflates distinct meanings. **Stop words** are often kept for phrase matching ("the who", "to be or not to be"). **Spelling correction** fixes typos with a noisy-channel model: choose the correction $c$ that maximizes

$$
P(c\mid q)\propto P(c)\thinspace P(q\mid c),
$$

where $P(c)$ is a language model of queries (how common the corrected query is) and $P(q\mid c)$ an error model (how likely this misspelling is, from edit distance and keyboard proximity, learned from logs of users correcting themselves). Whether to **auto-correct** or to show "did you mean" depends on confidence: auto-correcting a rare but valid term (a brand name, a technical term) is a costly error, so the system auto-corrects only when the original query has few results and the correction is highly probable, and searches both when uncertain.

**Query rewriting and expansion** add synonyms, abbreviations and related terms ("tv" to "television"), mined from co-click data (queries that lead to clicks on the same documents are related) or generated by models. Expansion raises recall and risks drift: "apple" expanded to "fruit" is wrong for most product searches. **Query classification** predicts the category, intent, and attributes: "running shoes for women size 38" maps to the category Shoes > Running, gender women, size 38. These predictions become filters (hard constraints) or ranking features (soft constraints). Distinguishing **hard** from **soft** constraints matters: a size or a "prime eligible" filter must be honoured exactly, while "cheap" or "comfortable" should influence ranking. **Language models** now perform query understanding well: rewriting conversational queries into keyword form, extracting attributes, generating multiple queries for different interpretations (multi-query retrieval), and handling the long tail. Their latency and cost confine them to offline precomputation for frequent queries or to a fraction of traffic, and their rewrites must be monitored for drift from the user's intent.

## Lexical retrieval

The **inverted index** maps each term to a **posting list** of the documents containing it, with term frequencies and often positions (for phrase queries). A query retrieves documents by traversing the posting lists of its terms. Posting lists are sorted by document identifier and compressed (delta encoding of identifiers with variable-byte or bit-packed codes), so that billions of postings fit in memory or fast storage.

**BM25** is the standard lexical scoring function. For a query $q$ and document $d$,

$$
\text{BM25}(q,d)=\sum_{t\in q}\text{IDF}(t)\thinspace\frac{f(t,d)\thinspace(k_1+1)}{f(t,d)+k_1\big(1-b+b\thinspace|d|/\overline{|d|}\big)},
\qquad
\text{IDF}(t)=\ln\negthinspace\Big(1+\frac{N-n_t+0.5}{n_t+0.5}\Big),
$$

where $f(t,d)$ is the term's frequency in the document, $|d|$ the document length, $\overline{|d|}$ the average length, $N$ the number of documents and $n_t$ the number containing $t$. The term-frequency part saturates (controlled by $k_1$, typically 1.2–2), so a term repeated fifty times is not fifty times as relevant; $b$ (typically 0.75) normalizes for document length; IDF weights rare terms more. **Fielded** variants (BM25F) weight matches in titles above matches in bodies.

Lexical retrieval remains essential. It matches exact identifiers, model numbers, names and rare terms precisely, is interpretable, needs no training, generalizes to new documents immediately, and is fast. Its weakness is **vocabulary mismatch**: "laptop" does not match "notebook computer", and "how to fix a leaking tap" does not match "faucet drip repair".

### Index compression and its entropy bound

An inverted index is mostly posting lists, so its size, and with it the number of machines and how much fits in memory, is set by how few bits a posting can take. The information-theoretic answer comes from counting. A term that occurs in $n$ of $N$ documents has a posting list that is one of $\binom{N}{n}$ possible subsets, so any code needs at least $\log_2\binom{N}{n}\approx n\log_2(eN/n)$ bits for it when $n\ll N$, about $\log_2(N/n)+1.44$ bits per posting. The same bound appears from the gaps between consecutive document identifiers: if the $n$ documents are spread at random, each gap is approximately geometric with success probability $p=n/N$, whose entropy is

$$
H(p)=\frac{-(1-p)\log_2(1-p)-p\log_2p}{p}\approx\log_2\frac1p+\log_2e\quad(p\ll1).
$$

Practical codes trade closeness to this bound against decoding speed. **Variable-byte** coding writes each gap in 7-bit groups with a continuation bit; it is byte-aligned and fast, but never uses fewer than 8 bits, which wastes most of the space on dense lists. **Elias–gamma** writes a gap $g$ in $2\lfloor\log_2g\rfloor+1$ bits, close to optimal for small gaps and nearly twice the bound for large ones. **Elias–Fano** stores each identifier's low $\lfloor\log_2(N/n)\rfloor$ bits verbatim and its high bits in a unary-coded bucket array, using at most $2+\lceil\log_2(N/n)\rceil$ bits per posting, within about two bits of the bound at every density, and it supports jumping to the first identifier at least $x$ in near-constant time, which is what WAND-style skipping needs (Vigna, 2013). The laboratory encodes random posting lists in a collection of $10^6$ documents. For a rare term (100 postings) the bound is 14.73 bits per posting, Elias–Fano needs 16.00, variable-byte 17.60 and gamma 24.58; for a term in 10,000 documents the figures are 8.08, 9.00, 10.22 and 11.74; for a term in half the documents they are 2.00, 3.00, 8.00 and 2.26. No single gap code is best at all densities, which is why production indexes choose a code per list or per block.

The bound assumes random placement, and real collections are not random. If documents are numbered so that similar ones are adjacent (by URL, so that a site's pages are consecutive, or by graph-bisection reordering), a term's occurrences cluster and its gaps shrink. In the laboratory, 8,847 postings clustered in runs within 200-document windows take 4.27 bits each with gamma coding, below the 8.26 bits that the random-placement bound gives for the same density. Document reordering is therefore one of the cheapest index-size reductions available, and it also speeds up query processing because skipped blocks become longer. The size of a whole index follows by summing $n_t\times\text{bits}(n_t)$ over terms, with positions (for phrase queries) typically several times larger than document identifiers.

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

## Hybrid retrieval and fusion

Lexical and dense retrievers make different errors, so **hybrid retrieval** runs both and merges the results; it is usually better than either alone. Scores from different retrievers are not comparable (BM25 scores are unbounded, cosine similarities are bounded), so naive score addition requires normalization. **Reciprocal rank fusion** sidesteps the problem by using ranks:

$$
\text{RRF}(d)=\sum_{r}\frac{1}{k+\text{rank}_r(d)},
$$

with $k$ around 60, which rewards documents ranked high by any retriever and, above all, documents found by several. That emphasis on agreement is usually helpful, because relevant documents tend to be retrieved by both methods, and RRF performs well on standard benchmarks. It has a failure mode worth knowing: when the relevant document is found by only one retriever (an identifier only lexical search can match, a paraphrase only the semantic model can match) while other documents are ranked moderately well by both, RRF ranks the agreed-upon documents above it, as the laboratory demonstrates. Guaranteeing each source a few slots (quotas) protects such queries, and query classification can route identifier-like queries to lexical retrieval first. A learned fusion, in which the ranker sees each candidate's scores and ranks from every source as features, is better still when training data exists. Additional sources in product search include **behavioural retrieval** (products purchased after similar queries, from the query–product click graph) and **structured retrieval** (attribute filters over a catalogue database).

## Ranking

**Learning to rank** trains a model to order candidates using features of the query, the document and their relationship: lexical match scores (BM25 per field, phrase matches, exact match of the query with the title), dense similarities, document quality and popularity (smoothed click-through and conversion rates, reviews, authority, freshness), query features (length, frequency, predicted category, specificity), personalization features, and context. **LambdaMART**, gradient-boosted trees trained with LambdaRank gradients, which weight each pairwise swap by the change in NDCG it causes, has long been the standard; neural rankers now dominate where data is plentiful (Chapter 54).

**Cross-encoders** read the query and the document together in one transformer and produce a relevance score, capturing interactions that feature-based rankers miss. They are the most accurate rankers and the most expensive: one forward pass per candidate, nothing precomputable. They are therefore applied only to the top tens of candidates, used offline as **teachers** to label data for cheaper students, or **distilled** into bi-encoders and smaller cross-encoders. A teacher's errors and biases transfer to the student, so distillation targets should be audited against human labels. **Late-interaction** models (ColBERT) sit between bi-encoders and cross-encoders in cost and accuracy (Chapter 74).

**Adaptive computation** allocates effort by query. Head queries (frequent ones) can have their results precomputed and cached, and their rankings tuned with abundant clicks; tail queries, most of the distinct queries but a minority of traffic, rely more on semantic matching and generalization. Query difficulty predictors (based on score distributions or query clarity) can trigger more retrieval sources, deeper ANN search, or the cross-encoder only when needed.

## Labels for search

**Human relevance judgments** on graded scales (for example perfect, excellent, good, fair, bad) are the gold standard for evaluation, produced by trained raters following guidelines, with agreement monitored (Chapter 72). They are expensive and cover a sample of queries, so they are used mainly for evaluation and for training data on hard queries. **Clicks** are abundant and biased: by position (Chapter 72), by presentation (titles, images, prices), and by the previous ranker (only shown documents can be clicked). Click models such as the cascade model (users scan down and click the first attractive result) and the position-based model separate attractiveness from examination. **Dwell time** after a click and **purchases** are stronger signals; **skips** above a clicked result are informative negatives. Randomized experiments (swapping adjacent results for a small fraction of traffic) estimate position propensities for unbiased learning to rank. Language-model judges now label relevance at scale, with calibration against human raters (Chapter 95).

## Evaluation in practice

Offline, rankers are compared on human-judged query sets stratified by query frequency and type, with NDCG and success metrics, and on held-out click logs with counterfactual corrections. Leakage is a risk: queries in the evaluation set must not have been used in training or for tuning synonyms. Online, **interleaving** merges the rankings of two systems into one list (team-draft interleaving alternately lets each system contribute its next best document) and credits clicks to the system that contributed the clicked document; it detects preference differences with far fewer queries than A/B tests, because each user compares both systems directly. Chapelle et al. (2012) report savings of one to two orders of magnitude on web-search traffic; the size of the saving depends on the traffic and the metric, and the section below derives where it comes from. A/B tests then measure business outcomes. Quality is segmented by query frequency, category, language and device, since aggregate metrics are dominated by head queries.

### Why interleaving is more sensitive, and what a click model identifies

The sensitivity of an online comparison is the ratio of its effect to its noise, and the two designs differ in the noise. In an A/B test, each query is served by one ranker and yields an outcome $Y$ (say, a click in the top three). Write $p_q^A$ for the probability of success on query $q$ under ranker $A$. The variance of one query's outcome decomposes as

$$
\mathrm{Var}(Y)=\underbrace{\mathrm{Var}_q\big(p_q^A\big)}_{\text{between queries}}+\underbrace{\mathbb E_q\big[p_q^A(1-p_q^A)\big]}_{\text{within a query}},
$$

and comparing two arms of $n/2$ queries each needs about $n=4(z_{1-\alpha/2}+z_{1-\beta})^2\mathrm{Var}(Y)/\delta^2$ queries in total to detect a difference $\delta$. Queries differ enormously in difficulty, so the between-query term is large, and it is pure noise for the comparison: it says which queries are hard, not which ranker is better. Showing both rankers on the same query removes it, and interleaving does this inside a single result page. Team-draft interleaving merges the two rankings by alternating picks, with a coin flip deciding which ranker picks first in each round, and credits each click to the ranker that contributed the clicked document; the per-query statistic is a preference in $\lbrace-1,0,1\rbrace$, whose mean is zero when the rankers are equally good, because the coin flips give each ranker the same chance of every position. The laboratory separates the effects on 4,000 synthetic queries with a cascade user model: the A/B success metric has a per-query variance of 0.2274, of which 0.0735 is between queries and 0.1539 within, and an effect of 0.0220; a 5% test with 80% power needs 14,697 queries as an A/B test, 5,245 if both rankers could be shown on the same queries (removing the between-query term), and 3,123 with team-draft interleaving, which also cancels much of the within-query noise because both rankers compete for the same click. The factor of 4.7 here is smaller than the published one or two orders of magnitude, which come from real traffic with larger between-query variance; the mechanism is the same. Interleaving measures preference, not purchases or revenue, so it ranks candidates quickly and A/B tests confirm the business effect of the winner.

Click logs train rankers only through a model of how users click. The **cascade model** assumes that users scan from the top, click document $d$ with probability $a_d$ (its attractiveness) when they examine it, and stop at the first click. The probability of a session whose first click is at rank $r$ is

$$
a_{d_r}\prod_{i<r}\big(1-a_{d_i}\big),
$$

so every document above the click was examined and rejected and nothing below it was examined. Under this model the maximum-likelihood attractiveness of a document is simply its clicks divided by the number of sessions in which it appeared at or above the first click, which shows what the model identifies and what it assumes: skipped documents above a click are evidence against relevance, while documents below the click carry no evidence. The **position-based model** of Chapters 34 and 54 assumes instead that examination depends only on position, and the **dynamic Bayesian network** model adds a probability that a click satisfies the user. The choice matters because each model turns the same log into different relevance labels, and a model that does not fit the users (multiple clicks per session contradict the pure cascade) biases the ranker trained on its labels.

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

## Indexing

The **index build pipeline** reads the corpus (crawled pages, the product catalogue, documents), processes each document (parsing, language detection, tokenization, field extraction, embedding computation, quality scoring, spam classification), and writes index segments. Indexes are built as **snapshots**, large optimized indexes rebuilt periodically, plus **delta indexes** for recent additions and updates, merged at query time and compacted into the next snapshot. **Deletions** are recorded as **tombstones** that suppress documents at query time until compaction removes them; deletions that matter for legal or safety reasons must take effect immediately, which tombstones provide. **Index version rollout** builds a new index alongside the old, validates it (document counts, recall probes, query-level comparisons), and switches traffic atomically, with the query encoder versioned together with a dense index.

**Sharding.** With **document sharding**, each shard holds a full inverted index for a subset of documents; every query goes to every shard (scatter–gather), each shard returns its local top $K$, and an aggregator merges them. With **term sharding**, each shard holds the posting lists for a subset of terms; a query touches only the shards of its terms, but multi-term queries must combine long posting lists across shards. Document sharding is standard because it balances load, tolerates shard failures gracefully (partial results), and parallelizes per-query work. Each shard is **replicated** for throughput and availability.

## Serving

A query's latency budget, perhaps 100–200 ms, covers query understanding, parallel retrieval from lexical, dense and other sources, merging, feature fetching, ranking, and result rendering. The scatter–gather to hundreds of shards suffers from tail amplification (Chapter 69), mitigated by replication, hedged requests, and **partial results**: returning the merged results of shards that answered within a deadline. **Early termination** stops traversing posting lists once enough high-scoring documents are found; algorithms such as WAND and block-max WAND skip documents whose upper-bound score cannot enter the current top $K$, which makes exact top-$K$ retrieval with BM25 far cheaper than scoring every matching document. Documents can also be ordered within posting lists by a static quality score, so that the best documents are scored first. **Expensive queries**, those with very common terms and long posting lists, can be bounded by limits on the number of postings processed.

**Caching.** Query-result caches serve head queries, which account for a large fraction of traffic, and must be invalidated when the index changes (versioned keys) and bypassed or scoped for personalized results. Caches of posting lists and of query embeddings for frequent queries reduce work further. Personalization reduces cache effectiveness, so systems often cache the non-personalized candidate set and personalize the final ranking.

**Graceful degradation.** If the dense retriever fails, lexical results remain; if the cross-encoder fails, the feature-based ranker's order is served; if a shard is down, its replica serves, or results are returned without it. Each source should have a timeout, and the system should know which sources are critical (lexical, for exact matches) and which are optional.

### How deep each shard must search, and what caching buys

With document sharding over $S$ shards, the aggregator needs the global top $k$, but each shard need not return $k$ results. If documents are assigned to shards at random, each of the global top $k$ lands on a given shard independently with probability $1/S$, so the number $X_s$ on shard $s$ is binomial with parameters $k$ and $1/S$. Asking every shard for its local top $k'$ returns the exact global top $k$ if and only if no shard holds more than $k'$ of them, and the union bound gives

$$
P(\text{incomplete})=P\Big(\max_sX_s>k'\Big)\le S\thinspace P\big(\mathrm{Bin}(k,1/S)>k'\big),
$$

with an expected $S\thinspace\mathbb E[(X_s-k')^+]$ missing items. Because the binomial tail falls off faster than geometrically beyond its mean $k/S$, a modest margin above $k/S$ suffices. For $S=100$ shards and $k=100$, the laboratory finds that $k'=3$ leaves the merged list incomplete in 87% of queries (2.24 items missing on average), $k'=5$ in 5.2% (union bound 5.4%, 0.061 items missing), $k'=7$ in 0.09% (bound 0.08%, which agrees within the simulation error), and $k'=10$ never in $10^5$ trials. Asking each shard for 7 results instead of 100 cuts the merged candidate set from 10,000 to 700 and the per-shard work and network traffic proportionally. The argument requires random placement: if shards are organized by topic, time or site, the top results concentrate on a few shards and $k'$ must be larger, or the aggregator must run a second round asking shards whose last returned score is above the current $k$-th best for more. The same reasoning bounds the loss from **partial results**: a shard that misses the deadline loses on average $k/S$ of the top $k$, which is why a deadline that drops one shard in a hundred costs about one top-100 result per hundred queries rather than a visible failure.

**Result caching** has a similarly simple model. If query frequencies follow a Zipf law with exponent $a$ over $Q$ distinct queries, a static cache of the $C$ most frequent queries has hit rate $H_{C,a}/H_{Q,a}$, where $H_{m,a}=\sum_{r\le m}r^{-a}$. For $Q=10^7$ distinct queries the laboratory gives a hit rate of 0.376 for a cache of 1% of them when $a=0.8$, and 0.224 for 0.1%; with $a=1$ the rates are 0.724 and 0.586. The exponent, measured from the logs, therefore decides whether caching is a large or a modest saving, and the hit rate of a dynamic LRU cache follows from Che's approximation (Chapter 44 of the ML book). Two system effects reduce these numbers: a new index version must not serve results cached from the old one, so versioned keys make the cache cold after every swap, and personalization makes keys user-specific, which is why systems cache the non-personalized candidate set rather than the final page.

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

**Personalization** in search is constrained by the query: the query dominates relevance, and personalization should break ties among relevant results (preferred brands, sizes, price ranges, location) rather than override intent. Personalized retrieval adds candidates from the user's history matching the query. The tension between the query and the user is resolved by letting the ranker learn how much personalization helps per query type, and by guardrails that protect exact-match and navigational queries.

**Diversification** handles ambiguous queries ("jaguar": the animal, the car, the operating system): if the query has several plausible intents, the results should cover them in proportion to their probability, so that most users find something relevant on the first page. **Deduplication** removes near-identical documents and product variants that would fill the page.

### Intent-aware diversification

For an ambiguous query the objective of Chapter 78's slate section applies with the query's intents in place of the user's: if $P(j\mid q)$ is the probability of intent $j$ and $V(d\mid q,j)$ the probability that document $d$ satisfies it, the probability that the page satisfies the user is $\sum_jP(j\mid q)\big(1-\prod_{d\in S}(1-V(d\mid q,j))\big)$. This is the IA-Select objective of Agrawal et al. (2009); it is monotone and submodular, so greedy selection carries the $1-1/e$ guarantee derived in Chapter 78, and the xQuAD re-ranker of Santos et al. (2010) is a greedy algorithm of the same form mixed with plain relevance. The evaluation metrics follow the same logic: α-NDCG (Clarke et al., 2008) discounts a document's gain for an intent by $(1-\alpha)$ for every earlier document that already covered it, and intent-aware precision averages per-intent precision weighted by $P(j\mid q)$. The intent probabilities come from query logs (the share of clicks for "jaguar" that go to car pages) or from a query classifier, and their estimation error is the main practical limit: a diversification that spends slots on an intent nobody has wastes them.

## Spam, quality, and safety

Search is adversarial. **Keyword stuffing**, hidden text, link farms, and doorway pages manipulate lexical and link-based signals; in commerce, sellers stuff product titles with unrelated popular terms and create duplicate listings. Spam classifiers trained on labelled examples, link-graph analysis, and penalties for unnatural text distributions protect ranking quality. **Popularity features** create rich-get-richer effects, since highly ranked results get more clicks, which raises their ranking; smoothing and exploration for new documents counter this. **Safety** requires filtering illegal content, protecting users from harmful results for sensitive queries (self-harm, medical misinformation), and applying stricter rules for minors.

## Multilingual and cross-lingual search

Global search serves many languages. Options are per-language indexes and models, which are strong for large languages and weak for small ones; **multilingual embeddings**, which map all languages into one space and enable cross-lingual retrieval; and **query translation**, which translates the query into the document language and is effective when one language dominates the corpus. Tokenization differs fundamentally across languages (Chinese and Japanese lack spaces; agglutinative languages form long compounds), and evaluation must be per language.

## No results, low confidence, and clarification

A search system should know when it has no good answer. The **zero-result rate** is monitored per query class; when it occurs, the system relaxes constraints (drop the least important term or filter), corrects spelling, or suggests related queries rather than showing nothing. Query-level confidence, estimated from the score distribution of the top results, can trigger such fallbacks or, in conversational search, a **clarifying question**. In retrieval-augmented generation, low retrieval confidence should lead the generator to say it does not know rather than answer from unsupported context (Chapter 88).

## Product search

Product search adds structure that general web search lacks. The catalogue distinguishes **products** (a specific model, with its variants of size and colour) from **offers** (a particular seller's listing of that product at a price with a delivery promise). Search should retrieve and rank products and then select the best offer for each, considering price, delivery time, seller quality and fulfilment mode, rather than ranking thousands of offers of the same product. The cheapest offer is not always best: a slightly more expensive offer delivered tomorrow by a reliable seller may convert better and generate fewer returns.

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

The first-edition handbook's chapter "Search, Retrieval, and Ranking Systems" contained 30 further points, follow-up questions and failure cases whose key terms do not occur together elsewhere in this book. They are kept here in the handbook's wording, converted from its source by `tools/build_handbook_supplements.py`, as compact notes and drills; some restate ideas developed above in other words. Figures are illustrative assumptions, as everywhere in Parts XII to XVI.

**Boolean Retrieval.** The simplest lexical retrieval uses logical operators. For: “wireless AND mouse” retrieve:

$$
P_{\text{wireless}}\cap P_{\text{mouse}}
$$

For: “laptop OR notebook” retrieve:

$$
P_{\text{laptop}}\cup P_{\text{notebook}}
$$

Boolean retrieval is efficient, but it does not naturally produce a relevance ordering. Modern search needs ranking. This leads to TF-IDF and BM25-like scoring.

**Why BM25 Is Still Important.** Consider query: “B0DGF5R4N8” where the query is an exact product identifier. A semantic embedding may not encode that identifier reliably. Lexical retrieval can match it exactly. Similarly, queries containing model numbers, chemical names, legal citations, error codes, names, SKUs, or rare technical terminology often strongly benefit from exact token matching. Dense search solves a different problem. This is why hybrid retrieval is common.

**Lexical Retrieval Strengths.** Lexical retrieval is extremely efficient for exact matching. It is easy to understand. It naturally handles rare terms. It does not require expensive embedding inference for documents. Index updates can be efficient. It works surprisingly well with enormous corpora. Its primary weakness is lexical mismatch.

**Fielded Search.** A product contains multiple textual fields: title, brand, description, category, seller. A query match in title may matter much more than in a long description. Score might be:

$$
S = w_tS_{\text{title}} + w_bS_{\text{brand}} + w_dS_{\text{description}} +\dots
$$

Field-aware BM25 variants can use different boosts. This is a powerful baseline for structured product search.

**Should Search Automatically Correct the Query?** Not always. Suppose user searches: “PyTorch torch.compile dynamo guard” An aggressive spell checker may incorrectly rewrite rare technical terms. Search systems often distinguish high-confidence corrections from uncertain suggestions. High confidence: automatically retrieve corrected form. Lower confidence: “Did you mean...?” This avoids damaging precise queries.

**Synonym Ambiguity.** Query: “apple” could mean fruit or company. Blindly adding: “iPhone” is wrong for grocery intent. Query expansion should therefore be contextual. This is another reason learned query understanding has become important.

**Dense Retriever's Main Advantage.** Dense retrieval reduces lexical mismatch. Query: “how to prevent model from overfitting” can retrieve: “regularization techniques for neural networks” even without exact term overlap. This is particularly valuable for natural-language queries and semantic search.

**Dense Retriever's Main Weakness.** Fixed-dimensional embeddings compress all query-document information. Rare identifiers and exact terms can be lost. A 768-dimensional vector must represent all aspects of a long document. Fine token-level interactions are unavailable during retrieval. Therefore dense retrieval should often complement lexical search rather than completely replace it.

**Search Success Modeling.** Instead of optimizing clicks, one can model a richer success event. For commerce: $Y=\text{purchase after search}$. For technical documentation:

$$
Y=\text{no immediate reformulation + sufficient dwell}
$$

For customer support:

$$
Y=\text{issue resolved without escalation}
$$

This is a product-specific label. The architecture is generic; the supervision is not.

**Query Understanding With LLMs.** LLMs can improve query parsing, intent extraction, expansion, rewriting, and structured constraint extraction. For query: “need something cheap to run llama locally and carry to university” an LLM could extract: category=laptop budget=low GPU required portability important.
But putting a large LLM on every search request can be expensive. A smaller distilled query model or cached interpretation may be more practical.

**Snapshot Versus Incremental Index.** A full snapshot provides consistency. Incremental updates provide freshness. A mature system may use both. Recent updates go into a mutable delta index. Periodically merge with stable base index. Query searches both:

$$
I_{\text{base}} \cup I_{\text{delta}}
$$

This is similar to LSM-tree thinking. It provides fast writes without constantly rebuilding the entire index.

**Query-Document Training Data.** A training row should include query, document, impression position, click/purchase outcome, serving model version, candidate source, timestamp, and relevant context. Again, training labels are conditioned on the previous search policy. Without impression logs, unclicked documents cannot even be distinguished from unshown documents. This is the same exposure problem as recommendation.

**Retrieval Source Ablations.** Evaluate lexical only. Dense only. Hybrid. Hybrid without cross-encoder. Hybrid with cross-encoder. Measure quality, p99, and cost. This reveals whether each stage justifies itself. Architecture should be evidence-driven.

**Retrieval Index Rebuild Cost as a Research Constraint.** Suppose retriever encoder changes every experiment. You must regenerate: 1B document embeddings. If encoding rate is 10K docs/s, time: $100,000s \approx27.8h$. That slows experimentation dramatically. This can motivate frozen document encoders, asymmetric updates, smaller proxy corpora, or efficient distributed embedding jobs. Model iteration speed is a systems property.

**Query-Document Graphs.** Search logs form bipartite graphs: $\mathrm{query}\leftrightarrow \mathrm{document}$. Queries clicking similar documents can be considered related. Documents clicked by similar queries can be semantically connected. Graph-based representations can improve query expansion and retrieval. This is especially useful for head queries with rich logs.

**Click Graph Query Expansion.** If users searching: “gpu laptop” often click the same products as users searching: “laptop with nvidia graphics”, the system can learn that queries are related. This provides domain-specific synonymy that generic language models may miss. Behavioral and semantic signals are complementary.

**Query Embeddings From Click Data.** Instead of training only from text similarity, use query-document interaction pairs. Relevant clicked pairs pull embeddings together. This aligns representation with product behavior. But click bias must be handled. The ideal training source often combines human relevance judgments, clicks, and synthetic/hard-negative supervision.

**No-Result Decision.** Sometimes the right answer is no result. For highly specific search, returning unrelated documents can be worse than empty results. You may train an absolute relevance threshold. This requires calibrated-ish confidence or a dedicated query-level model. The problem changes from pure ranking to ranking plus abstention.

**Follow-Up: “Why Not Dense Search Only?”.** Because exact identifiers, rare terms, product model numbers, names, and spelling-specific queries are often handled more reliably by lexical search. Dense embeddings can also compress away rare information. Hybrid retrieval gives complementary error profiles. I would only remove lexical search if empirical evaluation demonstrated that dense retrieval meets all important query segments with acceptable latency and operational simplicity.

**Follow-Up: “Why Not BM25 Only?”.** Because lexical mismatch causes semantic failures. Queries and relevant documents may use different vocabulary. Dense retrieval can recover paraphrases and natural-language intent. For a modern natural-language search surface, semantic retrieval often provides substantial gains, especially for tail and exploratory queries. Again, hybrid is often stronger.

**Follow-Up: “Why Not Cross-Encoder Every Document?”.** Because document representation depends on query, so you cannot precompute scores. At 1B documents, even 1 microsecond per pair would take: 1000s sequentially. Cross-encoder belongs after retrieval has reduced candidate space. This is a fundamental scalability argument.

**Follow-Up: “HNSW or IVF?”.** I would decide based on corpus scale, memory budget, update pattern, and recall-latency target. HNSW often provides strong recall and latency when memory is available, but graph overhead is high. IVF partitions the space and can combine well with PQ for very large memory-constrained indexes. I would benchmark both on the real vector distribution rather than choose by reputation. That is the correct interview stance.

**Follow-Up: “Search Quality Dropped After New Dense Encoder”.** Check whether new query encoder is paired with the correct document index. Check ANN recall against exact search. Check embedding norm/distribution. Check candidate overlap by query segment. Check whether tail, lexical, or multilingual queries changed disproportionately. Check ranker compatibility because candidate distribution changed. Do not jump immediately to retraining the ranker. Diagnose the stage.

**Follow-Up: “p99 Latency Increased but Mean Did Not”.** That suggests tail-specific issues such as one slow shard, cache misses, large queries, long posting lists, ANN search breadth variability, cross-encoder input-length outliers, or queue saturation. Inspect distributed traces for slow requests and correlate with query characteristics and shard IDs. Mean latency can stay stable while a small subset deteriorates badly.

**Follow-Up: “How Do You Handle New Products?”.** Process metadata immediately. Add terms to lexical delta index. Compute dense embedding using existing item/document encoder. Insert into vector delta index. Use content-based relevance before behavioral features mature. Apply exploration if product visibility is needed for behavioral signal. Periodically compact indexes. This is a complete cold-start answer.

**Follow-Up: “Clicks Improved but Purchases Fell”.** Search ranker is over-optimizing click attractiveness rather than purchase relevance. Inspect funnel:

$$
\mathrm{impression} \rightarrow \mathrm{click} \rightarrow \mathrm{cart} \rightarrow \mathrm{purchase}
$$

Use purchase or multi-task supervision. Check whether low-price curiosity items or misleading titles are dominating. CTR is a proxy, not the product objective.

**Follow-Up: “Why Not Personalize Everything?”.** Because explicit query is strong user intent. Excessive personalization can distort precise searches. I would allow stronger personalization for broad/ambiguous queries and weaker personalization for highly specific/navigational ones. The ranker can learn that interaction or use query-intent routing. This is a more nuanced answer than simply “personalization improves relevance.”

**Search System Debugging Framework.** When search quality degrades, separate four layers: query understanding retrieval ranking presentation/policy.
If correct result never reaches candidate set, ranking is irrelevant. If candidate recall is healthy but ordering is wrong, investigate ranker. If ranking is correct but result removed by policy, investigate filters. This stage decomposition is fundamental.

**Search Architecture as a Cost Funnel.** Suppose:

$$
1B \rightarrow 10K \rightarrow 1K \rightarrow 100 \rightarrow 20
$$

Let per-candidate cost grow: $c_1<c_2<c_3<c_4$. Then total cost is roughly $N_1c_1+N_2c_2+N_3c_3+N_4c_4$. The architecture is designed so expensive $c_4$ applies only to small $N_4$. This is the same fundamental economic logic behind recommendation cascades.

**The Most Important Search Insight.** The strongest search architecture generally recognizes that relevance is heterogeneous. Some queries require exact lexical identity. Some require semantic inference. Some require freshness. Some require personalization. Some require authority. Some require diversity. The architecture therefore separates candidate recall from precision ranking and gives downstream models enough signals to arbitrate among these relevance notions. That is why mature search engines are cascades rather than one similarity function.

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
