# Search, query understanding, and ranking systems

A user searches for “wireless noise-cancelling headphones under 200 euros.” Some words describe a product family, and the price is a constraint that the result must satisfy. The search engine needs to preserve both when spelling, synonyms, or an incomplete catalogue make the query hard to match.

The following sections start with how to tell whether a search helped. They then trace the query through term matching, semantic retrieval, ranking, and the decision to return a result or ask for clarification.

## Objectives and metrics

People search for different reasons, and the reason decides what a good answer looks like.

| Kind of query | What the person wants | Example | A good result |
|---|---|---|---|
| **Navigational** | One specific target | "city library opening page", a model number | That target in first place |
| **Informational** | To learn something | "why does bread rise" | One or several good explanations, or a direct answer |
| **Transactional** | To do something | "buy running shoes" | A place where it can be done |

The common goal is to satisfy the need behind the query with as little effort as possible. In a shop, this usually becomes the number of successful purchases per query, where returned items do not count. Relevance and the user's effort are then watched as side conditions.

Two families of metrics measure this. **Offline metrics** need no users. People called raters have graded a set of query–document pairs in advance, and the metric compares a ranking with those grades.

| Offline metric | Question it answers |
|---|---|
| **NDCG at $K$** | Are the best documents near the top of the first $K$ places? |
| **Mean reciprocal rank** | How far down is the first good result? |
| **Precision at $K$** | What share of the first $K$ results is relevant? |
| **Recall at $K$** | What share of all relevant documents is among the first $K$? |

Recall is the natural metric for a retrieval stage, because a document that is lost there cannot be recovered later. The other three describe the final page. Chapter 11 derives them all.

**Online metrics** are measured on real users.

| Online metric | Meaning | Be careful |
|---|---|---|
| Click-through rate | Share of searches with a click | A click can lead to a useless page |
| **Success rate** | Share of searches with a click and a long visit, or with a purchase | "Long" must be defined |
| **Abandonment** | Share of searches without a click | The answer may have stood on the results page |
| **Reformulation rate** | Share of searches followed by a rephrased one | Usually a failure, sometimes just curiosity |
| Time to success | Time from the query to the useful result | Only defined when there is a success |
| **Zero-result rate** | Share of searches that return nothing | A bad result is not counted |

**Guardrails** are quantities that must not get worse while another one improves. Search needs latency, the share of results from spam or low-quality sources, and an **exact-match guardrail**: a query that names one specific item must return it at the top.

A small case shows what two of these metrics reward. Raters give each result a grade from 0 (useless) to 3 (perfect). A ranker returns three results with grades 3, 0 and 2, in this order. NDCG turns a grade $g$ into a gain $2^g-1$, so the gains are 7, 0 and 3. It divides the gain at position $i$ by $\log_2(i+1)$, because people look less at lower positions. The divisors are 1, 1.585 and 2, and the sum is $7+0+3/2=8.5$. The best possible order is 3, 2, 0, with the sum $7+3/1.585\approx8.893$. NDCG is the ratio, $8.5/8.893\approx0.956$.

Now move the useless result to the top: 0, 3, 2. The sum is $7/1.585+3/2\approx5.917$ and NDCG falls to 0.665. An error at the first position costs much more than an error at the second.

The reciprocal rank looks only at the first good result. It is $1/1$ for the first list and $1/2$ for the second. Everything after that first good result is ignored. This suits a search for one specific page. It does not suit a shopper who wants to compare several headphones. Choose the metric from the way the results are used.

### Two searches with zero clicks

One search shows the closing time of a shop directly on the results page. The user reads it and leaves without clicking. A second search returns several unrelated pages. That user also leaves without clicking. In both cases the click count is zero. Only the first session succeeded.

Suppose two designs each receive 100 answerable queries and get 30 clicks. For this exercise, every click leads to a successful outcome. In design A, a review of the unclicked sessions finds 40 more successes from direct answers. In design B, the same review finds 10. The click rate is 30% for both. The measured task success rates are $`(30+40)/100=70\%`$ and $`(30+10)/100=40\%`$. In a real study, sample and judge clicked sessions as well. A click can open an irrelevant page, and a second query can indicate either failure or a productive follow-up.

An interviewer may ask how to measure success when nobody tells you how the session ended. Work in three steps. First, collect a small sample of sessions, and let a reviewer read the query and check the answer that was given. Second, for direct answers, report two numbers: how often such an answer is shown (**coverage**) and how often it is right (**accuracy**). Third, for ordinary results, look at reformulation and abandonment separately for each type of query. A search for a product number and a long description fail for different reasons, and one average hides both.

## Query understanding

The text a user types is not yet a good input for retrieval. Several small steps prepare it.

**Normalization** writes equal things in the same way. Capital letters become small, different forms of the same accent or punctuation mark become one, and "200€" and "200 eur" become the same amount.

**Tokenization** cuts the text into words or pieces, called **tokens**. **Stemming** cuts a word down to a common beginning, so that "running" and "runs" both become "run". **Lemmatization** does the same with a dictionary, so that it also maps "ran" to "run". More documents can then match. The price is an occasional mistake: a simple stemmer turns both "university" and "universe" into "univers".

**Stop words** are very common words such as "the" and "of". Older systems deleted them. Modern ones often keep them, because "the who" and "to be or not to be" consist of nothing else.

**Spelling correction** repairs typing errors. The classical method is the **noisy channel**. It imagines that the user had a correct query $c$ in mind, and that a noisy channel, the keyboard and the fingers, turned it into the query $q$ that we see. We want the most probable $c$ given $q$. Bayes' rule says $P(c\mid q)=P(c)\thinspace P(q\mid c)/P(q)$. The denominator is the same for every candidate $c$, so it cannot change which one is best, and we can leave it out:

```math
P(c\mid q)\propto P(c)\thinspace P(q\mid c).
```

The sign $\propto$ means "proportional to". The first factor, $P(c)$, says how common the query $c$ is in general. The second, $P(q\mid c)$, says how probable this particular typing error is when somebody means $c$. Neighbouring keys and doubled letters are likely errors, and a word with three wrong letters is an unlikely one. Both factors can be learned from logs, the second from users who corrected themselves.

Read the formula with one example. A user types "ipone". In a log of one million queries, "iphone" was the intended query 9,000 times, and "ipone" was really meant 3 times (it is the name of a brand of motor oil). Suppose a person who wants "iphone" makes exactly this typo with probability 0.002, and a person who wants "ipone" types it correctly with probability 0.98. For each candidate, multiply how common it is by how likely it leads to what we saw:

| Candidate | Intended, per million | Probability of typing "ipone" | Product |
|---|---|---|---|
| iphone | 9,000 | 0.002 | 18.00 |
| ipone | 3 | 0.98 | 2.94 |

The probability that the user meant "iphone" is $18/(18+2.94)\approx0.86$. This is high but far from certain, so the page can show results for "iphone" and offer "search instead for ipone".

The same formula protects rare words. Someone searches for "dynamo", a component of PyTorch. It was the intended query 40 times per million. The word "dynamic" is far more common, 3,000 times, but it takes two edits to get from one to the other, with a probability of perhaps 0.00005. The products are $40\times0.98=39.2$ and $3{,}000\times0.00005=0.15$. The rare word stays.

An **edit** is one inserted, deleted or replaced letter, and often also two swapped neighbours. The smallest number of edits between two words is their **edit distance**. Chapter 119 computes it with a table. It says how far apart two spellings are, but not which one is meant: "form" and "from" are both ordinary words. That is why the formula needs $P(c)$ as well, and why the neighbouring words of the query help.

**When to correct without asking.** A page can search for the corrected query at once, search for both, or only show "did you mean". Replacing a rare but correct word, such as a brand name, is a costly error: the user cannot find the product at all. So correct silently only when the original query finds almost nothing and the correction is very probable. When in doubt, search for both.

**Query expansion** adds related words, such as "television" to "tv". The pairs can be found in the click logs: if two queries lead to clicks on the same documents, they probably mean the same. More documents are found, but the meaning can move away. "Apple" expanded with "fruit" is wrong for most searches in an electronics shop. This is called **drift**.

**Query classification** predicts what the query is about. "Running shoes for women size 38" belongs to the category Shoes > Running, and it contains two attributes, women and size 38. Such a prediction can be used in two ways. A **hard** constraint is a filter: products that violate it disappear. A **soft** constraint is a feature of the ranking: products that satisfy it move up. A size is a hard constraint, because a shoe in the wrong size is useless. "Cheap" and "comfortable" are soft.

**Language models** can do all of this: turn a spoken question into keywords, extract attributes, or write several queries for several possible meanings. They are slow and expensive compared with the other steps. One solution is to compute the rewrites of frequent queries in advance and to call the model live only for a small part of the traffic. A rewrite can also change what the user meant, so compare samples of rewrites with the original queries regularly.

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

Reading every document for every query is impossible when there are billions of documents. The **inverted index** avoids it. For each word, called a **term**, it stores the list of the documents that contain it. This list is the **posting list** of the term, and one entry in it is a **posting**. A posting holds the number of the document, usually how often the term occurs in it, and often the positions of the occurrences.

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

**BM25** contains all three repairs. The score of a document is a sum with one contribution for each query word that it contains. The formula uses these symbols:

| Symbol | Meaning |
|---|---|
| $q$, $d$ | The set of different words in the query, and one document |
| $f(t,d)$ | How often the word $t$ occurs in $d$ |
| $N$, $n_t$ | The number of documents, and the number of those that contain $t$ |
| $L_d$, $\bar L$ | The length of $d$ in words, and the average length of all documents |
| $k_1>0$ | How slowly repeated words lose their effect; often between 1.2 and 2 |
| $b$, from 0 to 1 | How strongly the length is corrected; often 0.75 |

The logarithm $\ln$ is the natural one. Each different query word counts once, even if the user typed it twice.

```math
\begin{aligned}
A_d&=k_1(1-b+bL_d/\bar L),\\
\mathrm{IDF}(t)&=\ln\!\left(1+\frac{N-n_t+0.5}{n_t+0.5}\right),\\
\mathrm{BM25}(q,d)&=\sum_{t\in q}\mathrm{IDF}(t)
  \frac{(k_1+1)f(t,d)}{f(t,d)+A_d}.
\end{aligned}
```

Read the three lines one after the other.

*The length.* If the document has average length, then $L_d/\bar L=1$ and $A_d=k_1(1-b+b)=k_1$. A longer document has a larger $A_d$. With $b=0$ the length plays no role.

*The rarity.* The fraction in $\mathrm{IDF}(t)$ is the number of documents without the word divided by the number of documents with it. The two halves only prevent a division by zero. A rare word gives a large fraction and a large weight. A word that is in every document gives a weight close to zero. The added 1 keeps the logarithm positive.

*The saturation.* Take a document of average length and $k_1=1.2$. The last factor is $2.2f/(f+1.2)$:

| Occurrences $f$ | 0 | 1 | 2 | 5 | 50 | very many |
|---|---:|---:|---:|---:|---:|---:|
| Factor | 0 | 1 | 1.375 | 1.774 | 2.148 | towards 2.2 |

The first occurrence brings a whole point. The next 49 together bring little more than one. A larger $A_d$, from a longer document, stands in the denominator and makes the factor smaller. [Robertson and Zaragoza, The Probabilistic Relevance Framework](https://doi.org/10.1561/1500000019), explain where the formula comes from.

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

An inverted index consists mostly of posting lists. The number of bits per posting therefore decides how much memory it needs and how many machines. This section asks how small a posting can be, first with four numbers and then in general.

Start with four postings to see where the saving comes from. A word occurs in documents 3, 7, 130 and 1000. Stored as ordinary 32-bit numbers, they take 16 bytes. Now store the first number and then only the **gaps**, the differences between neighbours: 3, 4, 123 and 870. The original numbers come back by adding up. The gaps are smaller, and small numbers need fewer digits.

**Variable-byte** coding uses seven bits of each byte for the number and one bit to say whether another byte follows. One byte is enough up to 127. The first three gaps take one byte each. The gap $870=6\times128+102$ takes two. The total is 5 bytes instead of 16. A computer reads whole bytes quickly, so this code is fast. But it never uses fewer than 8 bits for a gap, not even for the gap 1.

**Elias–gamma** coding works with single bits. To write 5, which is 101 in binary, first write two zeros and then 101, which gives 00101. The number of zeros tells the reader how many further digits come after the first 1. A number $g$ therefore takes $2\lfloor\log_2g\rfloor+1$ bits. For our four gaps that is $3+5+13+19=40$ bits, again 5 bytes.

**Elias–Fano** coding does not use gaps. Take the same four numbers and suppose that the collection has $N=1{,}024$ documents. Each document number has 10 binary digits. Cut it into the upper 2 and the lower 8. The lower 8 digits are stored as they are, which takes $4\times8=32$ bits. The upper 2 digits say in which of four blocks of 256 numbers the document lies. Three of our documents are in the first block, none in the second and third, and one in the last. Write a 1 for each document and a 0 at the end of each block: 1110, 0, 0, 10. That is one bit per document and one per block, together 8 bits. The total is 40 bits, or 10 per posting. In general the code needs at most $2+\lceil\log_2(N/n)\rceil$ bits per posting, where $n$ is the length of the list and $\lceil x\rceil$ rounds up. It has a second advantage. To find the first document after a given number, one can jump to the right block and need not add up all the gaps before it. Vigna (2013) describes this use in search engines.

**How far can this go?** Count the possible lists. A word that occurs in $n$ of $N$ documents has one of $\binom Nn$ possible lists, the number of ways to choose $n$ documents. With $B$ bits one can write only $2^B$ different messages. If every possible list is to have its own message of $B$ bits, then $2^B\ge\binom Nn$, that is, $B\ge\log_2\binom Nn$.

To see how large this is, suppose that $n$ is much smaller than $N$. Choosing $n$ documents one after the other can be done in about $N^n$ ways. Each set is counted once for each order of its members, and there are $n!=1\cdot2\cdots n$ orders. So

```math
\log_2\binom Nn\approx\log_2\frac{N^n}{n!}=n\log_2N-\log_2(n!) .
```

**Stirling's approximation** says that $\ln(n!)\approx n\ln n-n$ for large $n$. Dividing by $\ln2$ turns it into $\log_2(n!)\approx n\log_2n-n\log_2e$, with $\log_2e\approx1.44$. Put this in and divide by $n$:

```math
\text{bits per posting}\approx\log_2N-\log_2n+\log_2e=\log_2\frac Nn+1.44 .
```

In words: a document number costs $\log_2N$ bits, and we save $\log_2n-1.44$ of them because the order of the list carries no information. For $N=10^6$ and $n=1{,}000$ this is $19.93-8.52=11.41$ bits per posting.

**The same answer from the gaps.** Suppose that each document contains the word with probability $p=n/N$, independently of the others. A gap of $g$ means that $g-1$ documents without the word are followed by one with it. Its probability is $(1-p)^{g-1}p$, the **geometric distribution**. The average information in a gap is the average of $-\log_2$ of its probability, the **entropy**:

```math
-\log_2\big((1-p)^{g-1}p\big)=-(g-1)\log_2(1-p)-\log_2p .
```

A gap has the mean $1/p$, so $g-1$ has the mean $1/p-1=(1-p)/p$. Replace $g-1$ by this mean and write both terms over $p$. The result, valid for every $p$, is on the left. The approximation on the right is for rare words, where $p$ is small:

```math
H(p)=\frac{-(1-p)\log_2(1-p)-p\log_2p}{p}\approx\log_2\frac1p+\log_2e\quad(p\ll1).
```

The right side is $\log_2(N/n)+1.44$ again. The laboratory writes random lists in a collection of one million documents and counts the bits per posting:

| Word occurs in | Bound | Elias–Fano | Variable-byte | Gamma |
|---:|---:|---:|---:|---:|
| 100 documents | 14.73 | 16.00 | 17.60 | 24.58 |
| 10,000 | 8.08 | 9.00 | 10.22 | 11.74 |
| 500,000 | 2.00 | 3.00 | 8.00 | 2.26 |

Gamma coding is almost perfect for the very common word, where most gaps are 1 or 2, and poor for the rare one, where it spends nearly twice the bound. Variable-byte wastes most of its 8 bits on the common word. Elias–Fano stays close to the bound in every row. No code is the best everywhere and also the fastest to read, so real indexes choose the code for each list or for each block of a list.

**Below the bound.** The bound speaks about an average over all possible lists. A particular list can be shorter if it has a pattern. Such patterns can be created. Number the documents so that similar ones are neighbours, for example all pages of one website in a row. A word that is typical of the site then occurs in many neighbouring documents, and the gaps are small.

In the laboratory, a list of 8,847 documents is clustered in this way. Gamma coding takes 4.27 bits per posting. The bound for a random list of this length is 8.26. Renumbering the documents thus halves the size without a new code. It also makes queries faster, because larger parts of a list can be skipped at once.

To estimate a whole index, multiply the length of each list by its bits per posting and add up over all words. If the positions are stored too, for phrase queries, they usually take several times more space than the document numbers.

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

Lexical retrieval fails when the query and the document use different words. **Dense retrieval** compares meanings. A neural network, the **encoder**, turns every document into a vector, a list of a few hundred numbers. The documents are encoded in advance. When a query arrives, it is encoded too, and the system looks for the document vectors that are closest to it. An approximate nearest-neighbour index makes this fast (Chapters 34 and 82).

The method finds "notebook computer" for "laptop" and understands whole sentences. It has four weaknesses. Rare exact strings, such as product codes, are represented badly. It can return texts on the right topic that do not answer the question. It needs training examples from its own field, and without them it is often worse than BM25. And when the document encoder changes, all documents must be encoded again.

The training examples are pairs of a query and a document that was clicked or judged relevant. The model is taught to bring the two vectors of a pair together and to push wrong documents away. The cheapest wrong documents are the other documents in the same training batch, the **in-batch negatives**. The paragraphs below show why these are not enough.

**Learned sparse retrieval** stands between the two. A neural network reads a document and gives a weight to words of the vocabulary, including words that do not occur in the text. Most weights are zero, which is what "sparse" means. The remaining ones are stored in an ordinary inverted index. The system thus keeps exact matching and fast lookup, and gains some knowledge of meaning. SPLADE is a well-known model of this kind.

**One query, three methods.** The query is "laptop", and a good document says "notebook computer, 16 GB".

BM25 gives the document the score 0. The two texts share no word, so the document is never found, however good it is.

A dense model turns both texts into vectors and compares their directions. Suppose the query becomes $(0.8,0.6)$, the document $(0.6,0.8)$ and a page about notebooks made of paper $(-0.6,0.8)$. The dot products are $0.96$ and $0$. The meaning was matched without a common word. Real vectors have hundreds of numbers, but the calculation is the same.

A learned sparse model stays with words. It reads the document and writes a list of weights such as notebook 2.1, computer 1.4, laptop 1.6. The word "laptop" was not in the text. The model added it, because it has learned that these words go together. With a query weight of 1.5 for "laptop", the score is $1.5\times1.6=2.4$, found through an ordinary posting list. The price is a longer list for "laptop", since more documents are now in it.

Now change the query to the product code "B0DGF5R4N8". BM25 finds the one document that contains it. The dense model has to press the text of the whole document into one vector, and one rare code leaves almost no trace. It returns products that look similar, perhaps with a code that differs in one digit. Neither method wins on both queries. This is the argument for running both.

**What the dense model should see in training.** If the wrong answers in training are random documents, the task is too easy: a cooking page is not a good answer to "RTX 5090 power supply". The model learns the topic and stops there. A **hard negative** is wrong but looks right, for example the power supply requirements of the RTX 4090. BM25 is a good source of such examples, because it returns documents with the same words. Remove the documents known to be right, and check a sample of the rest: some will be good answers that nobody has labelled, and the model should not be punished for finding them.

## Hybrid retrieval and fusion

Lexical and dense retrievers make different errors. **Hybrid retrieval** runs both and merges their lists, and it is usually better than either alone. The difficulty is the merging, because a BM25 score of 12 and a cosine similarity of 0.8 are not on the same scale. **Reciprocal rank fusion**, or RRF, ignores the scores and uses only the places in the lists. If the document $d$ has rank $`\text{rank}_r(d)`$ in the list of retriever $r$, its new score is

```math
\text{RRF}(d)=\sum_{r}\frac{1}{k+\text{rank}_r(d)},
```

The sum runs over the retrievers that found $d$, and $k$ is a constant, usually 60. First place in one list is worth $1/61$. A document that several retrievers found gets several terms, so agreement is rewarded strongly.

This usually helps, because a relevant document tends to be found by both methods. But it fails when only one method can find the right document, for example a product code that the dense model does not understand. Documents that both methods rank in the middle can then win.

There are three ways to protect such queries. **Quotas** reserve a few places for each source. **Query classification** recognizes a product code and asks the lexical index first. A **learned fusion** gives the ranks and scores of all sources to the ranking model as features. The last is the best when there is enough training data.

A shop can add further sources. **Behavioural retrieval** returns the products that people bought after similar queries. **Structured retrieval** filters the catalogue by attributes such as brand and size.

**The failure by hand.** The right document is first in the lexical list and missing from the dense list. It gets $1/61\approx0.0164$. A mediocre document is ranked 40th by both methods. It gets $2/100=0.02$ and moves ahead. In general, a document at rank $r$ in both lists wins when $2/(60+r)>1/61$, that is, for every $r$ below 62. Up to 61 mediocre documents could stand above the right one.

The constant decides how much the top ranks are worth. With $k=1$ the right document gets $1/2$, and a document ranked $r$ in both lists wins only when $2/(1+r)>1/2$, that is, for $r$ below 3. A small $k$ trusts the first place of a single method, and a large $k$ trusts agreement. The value 60 comes from one set of experiments. Check it on your own judged queries, separately for product codes and for descriptions.

**Why not add the scores?** Suppose BM25 gives 12.0, 11.8 and 4.0 to three documents, and cosine similarity gives 0.71, 0.83 and 0.80. In the sum, BM25 decides everything, only because its numbers are larger. One can rescale the scores of each list to run from 0 to 1. But this scale depends on the lowest and the highest result of the query: one unusual document changes the weight of all the others. Ranks avoid the problem and lose information in exchange. A clear winner and a narrow one both have rank 1.

## Ranking

Retrieval has produced perhaps two thousand candidates. The ranker must now put them in order. **Learning to rank** means training a model for this purpose. For each pair of a query and a document, the model receives a list of features and returns a score. The page shows the candidates by decreasing score.

For a long time the standard model has been **LambdaMART**. It consists of boosted decision trees (Chapter 9), trained with a special rule called LambdaRank. Neural networks now replace it where there is a lot of data. Chapter 54 treats both.

**What LambdaRank changes.** Sorting is a jump: a small change in the scores either changes nothing in the order or swaps two documents. NDCG therefore has no useful gradient. RankNet avoids this by training on pairs. For each pair with a better and a worse document, it pushes the better score up and the worse one down. But it treats all pairs as equally important. LambdaRank multiplies the push by the change in the metric if the two documents were swapped.

Take a document of grade 3 (gain 7) and one of grade 0. If they are at positions 1 and 2, swapping them changes the discounted gain by $7\thinspace(1-1/\log_23)=7\times0.369\approx2.58$. At positions 9 and 10 the change is $7\thinspace(1/\log_210-1/\log_211)\approx0.084$. The pair at the top gets a push about 31 times stronger. LambdaMART trains boosted trees on these pushes.

**Kinds of features.**

| Kind | Examples | What to know |
|---|---|---|
| Query and document together | BM25 for each field, exact match with the title, similarity of the vectors | Computed after the query arrives, so only for some thousand candidates |
| Document alone | Reviews, sales, spam score, age | Computed in advance; says whether a document is good, not whether it answers this query |
| Query alone | Length, frequency, predicted category | The same for all candidates |
| User and situation | Preferred size, country, device | Must not outweigh the query |

Features of the query alone cannot change the order by themselves, because every candidate gets the same value. They matter in combination: they tell the model when to trust the others. For a long and specific query the text match should decide, and for "laptop" sales and personal taste may.

**Cross-encoders.** The encoders of dense retrieval read the query and the document separately. They are called **bi-encoders**. A **cross-encoder** reads both together in one network and returns one score. It can see, for example, that the word "without" in the query changes what the document must say. It is usually the most accurate ranker, and the most expensive. Nothing can be computed in advance, because the query is part of the input. With 50 candidates the network must run 50 times.

It is therefore used in two ways. It can re-order only the best few tens of candidates. Or it can work offline as a **teacher**: it scores many query–document pairs, and a small, fast model learns to reproduce these scores (**distillation**). The small model also learns the teacher's mistakes, so compare a sample of the teacher's scores with human judgments.

**Late interaction**, as in the model ColBERT, lies in between. It stores one vector for each word of a document and compares the words of the query with them (Chapter 74).

**Different effort for different queries.** A few queries are very frequent. They are called **head** queries. Their results can be computed in advance, and there are enough clicks to learn from. **Tail** queries are rare. Each comes only a few times, but together they are most of the different queries. For them there are no clicks, and the system must rely on the text and its meaning. A system can also spend more on queries that look difficult. If the scores of the first results are low or almost equal, it can ask further sources, search the vector index more thoroughly, or call the cross-encoder only then.

## Labels for search

A ranker learns from examples of good and bad results. There are three sources of such labels.

**Human judgments.** Trained raters read a query and a document and choose a grade, for example from "bad" to "perfect". They follow written guidelines, and several raters judge the same pair to see how well they agree (Chapter 72). These are the most trustworthy labels, and they are slow and expensive. They are used mainly for evaluation and for difficult queries.

**Behaviour.** Clicks are free and come in huge numbers, but they are biased in three ways. People look at the top of the page more often. An attractive picture is clicked even when the product does not fit. And a document that the old ranker never showed cannot be clicked at all. Some signals are stronger than a click: a long visit, or a purchase. A result that was **skipped**, which means that the user clicked something below it, is a useful negative example. To separate the position from the quality, one can swap neighbouring results at random for a small share of the traffic, as the next paragraphs show.

**Language models** can also judge relevance, at large scale. Their judgments must be compared with those of human raters first (Chapter 95).

**Attractive or merely visible?** Product X was shown at position 1 and clicked 100 times in 1,000 views. Product Y was shown at position 3 and clicked 60 times in 1,000 views. X looks better. Now suppose that an experiment has shown that position 3 is looked at half as often as position 1. Y was then really seen about 500 times, and its rate among those who saw it is $60/500=0.12$, against $0.10$ for X.

Where does "half as often" come from? Take pairs of results at positions 1 and 3 and swap them at random for a small share of the traffic. On average the same products now appear in both places. If they are clicked at rates 0.2 and 0.1, the difference can only come from the position, and the ratio of the two rates, 0.5, is the relative chance of being looked at. Without the random swap we could not tell a bad position from a bad product.

**A click is not success either.** The label should describe what the user came for. In a shop that may be a purchase that is not returned. In technical documentation it may be a long visit without a new search soon after. In customer support it may be a problem solved without calling an agent. The model and the infrastructure are the same in the three cases. Only the label changes, and it changes what the system learns to do.

**What to record for training.** For each result shown, store the query, the document, the position, what the user did, the time, the context, which retrieval route found it, and the versions of the models. The position is needed for the correction above. Results that were shown and not clicked must also be stored. Otherwise nobody can later distinguish "seen and refused" from "never shown".

## Evaluation in practice

**Offline first.** Compare the new ranker with the old one on queries that humans have judged, using NDCG and similar metrics. Choose the queries from different groups: frequent and rare, short and long, each category and language. Recorded clicks can be used as a second test, if they are corrected for the position. None of the test queries may have been used for training, and also not for choosing synonyms. That would be **leakage**: the system would be tested on what it has already seen.

**Then online.** The usual method is an A/B test. Half of the users see ranker A, the other half ranker B, and one compares the success rates. **Interleaving** is a more sensitive method. It mixes the results of both rankers into one page and counts whose results are clicked. Every user then compares both systems directly. Chapelle et al. (2012) report that it needed one to two orders of magnitude less data than A/B tests on web-search traffic. How much is saved depends on the traffic and the metric, and a section below shows where the saving comes from.

Interleaving says which ranking users prefer. It does not measure sales. So a common order is offline tests for many ideas, interleaving for the promising ones, and an A/B test for the final decision.

**Documents that nobody judged.** Raters see only a sample of documents, usually the top results of the systems that existed at the time. A new retriever finds documents that are not in that sample. The usual code gives them the grade 0.

Suppose a new system returns results with grades 3, unknown and 2. With 0 for the unknown one, the discounted gain is $7+0+1.5=8.5$. If a rater would have given it a 3, the true value is $7+4.416+1.5=12.916$. The new system is punished for finding something new. This often happens when dense retrieval is compared on judgments collected from BM25. Report the share of unjudged documents in the top 10 next to every NDCG. If the systems differ in it, have the missing documents judged before drawing a conclusion.

**Averages hide segments.** If 90% of the traffic is easy, a change can ruin the other 10% and hardly move the average. Keep one test set that looks like the traffic, and small additional sets for product codes, typos, long descriptions, rare queries and each language. To learn what each part of the system brings, also compare lexical retrieval alone, dense retrieval alone, both together, and both with and without the cross-encoder. Report quality, 99th-percentile latency and cost for each. A part that brings nothing on any set should go.

### Why interleaving is more sensitive, and what a click model identifies

**Team-draft by hand.** Ranker A orders the documents a, b, c and ranker B orders them b, d, a. A coin decides who picks first in each round. In round 1 it falls on A. A picks its best document, a, and B picks b. In round 2 it falls on B. B's best document that is still free is d, and A then picks c. The user sees a, b, d, c. If the user clicks d, B gets one point. The user does not know that two systems were at work.

After many searches, count how often each side got more points. The coin makes the comparison fair, because each side holds the first position half of the time.

The formulas below explain why this needs fewer searches than an ordinary A/B test. Here is their content with two queries. On an easy query both rankers succeed 90% of the time, and on a hard one 10%. In an A/B test each user sees one ranker and brings one query. If A happens to receive more easy queries, it looks better without being better. The variance has two parts. The success rates 0.9 and 0.1 lie 0.4 away from their mean 0.5, which gives $0.4^2=0.16$ between the queries. Within a query, the outcome is a coin with probability 0.9 or 0.1, which gives $0.9\times0.1=0.09$. The sum is $0.25$, and 0.16 of it only says that some queries are harder than others. If both rankers answer the same query, that part disappears.

Now the same in general. In an A/B test each query is served by one ranker and gives an outcome $Y$, which is 1 for success, for example a click in the top three, and 0 for failure. Let $p_q^A$ be the probability of success on query $q$ under ranker A. For a fixed query, a 0–1 outcome with probability $p$ has variance $p(1-p)$. The **law of total variance** adds the two sources of variation: the average variance within a query, and the variance of the averages between queries,

```math
\mathrm{Var}(Y)=\underbrace{\mathrm{Var}_q\big(p_q^A\big)}_{\text{between queries}}+\underbrace{\mathbb E_q\big[p_q^A(1-p_q^A)\big]}_{\text{within a query}},
```

Now count the queries. Each arm of the test has $n/2$ queries, so the mean of one arm has variance $\mathrm{Var}(Y)/(n/2)$, and the difference of the two means has twice that, $4\thinspace\mathrm{Var}(Y)/n$. To detect a difference $\delta$ reliably, $\delta$ must be at least $z_{1-\alpha/2}+z_{1-\beta}$ standard errors, where the two $z$ values are quantiles of the normal distribution (1.96 and 0.84 for a 5% test with 80% power, so 2.8 together). Setting $\delta^2=2.8^2\times4\thinspace\mathrm{Var}(Y)/n$ and solving for $n$ gives

```math
n=\frac{4\thinspace(z_{1-\alpha/2}+z_{1-\beta})^2\thinspace\mathrm{Var}(Y)}{\delta^2} .
```

For a variance of 0.25 and a difference of 0.02 this is $4\times7.84\times0.25/0.0004=19{,}600$ queries.

The first of the two terms, the difference between queries, is pure noise for our question. It says which queries are hard, not which ranker is better. If both rankers answer the same query, it disappears from the comparison. Interleaving does this inside one page. It also removes a part of the second term, because the two rankers compete for the same click of the same person.

For each query, the result of interleaving is $1$ if B gets more clicks, $-1$ if A does, and $0$ for a tie. If the rankers are equally good, the average is zero, because the coin gives both the same chance at every position.

The laboratory simulates 4,000 queries. Ranker B is slightly better: its success rate in the A/B test is higher by 0.0220. The variance of one outcome is 0.2274, and 0.0735 of it lies between the queries and 0.1539 within them. The number of queries needed to detect the difference, at the 5% level and with 80% power, is:

| Method | Queries needed |
|---|---:|
| A/B test | 14,697 |
| Both rankers answer each query, on separate pages | 5,245 |
| Team-draft interleaving | 3,123 |

The second row is a thought experiment, since one cannot show a person the same search twice as if it were new. Interleaving needs 4.7 times fewer queries than the A/B test. This is less than the savings published for web search. Our simulated users and queries are simple, and the factor should not be carried over to a real system.

**What a click says about relevance.** To learn from clicks one needs an assumption about how people read a page. This is a **click model**. The simplest is the **cascade model**. The user starts at the top and looks at one result after the other. When the user looks at document $d$, a click follows with probability $a_d$, the **attractiveness** of $d$. After the first click the user stops.

For the first click to be at rank $r$, the user must reject every document above it and then click. If $d_i$ is the document at rank $i$, the probabilities are multiplied. The sign $\prod$ stands for a product, here over all ranks $i$ above $r$:

```math
a_{d_r}\prod_{i< r}\big(1-a_{d_i}\big),
```

With attractiveness 0.2, 0.5 and 0.3 for the first three documents, a first click at rank 3 has the probability $0.3\times0.8\times0.5=0.12$.

The model tells us what the log shows. Documents above the click were seen and rejected. Nothing is known about the documents below the click, because the user never got there. The best estimate of $a_d$ is therefore simple: the number of clicks on $d$ divided by the number of sessions in which $d$ stood at or above the first click.

Other models make other assumptions:

| Model | Assumption |
|---|---|
| Cascade | The user reads from the top and stops at the first click |
| **Position-based** (Chapters 34 and 54) | Whether a result is looked at depends only on its position |
| **Dynamic Bayesian network** | Like the cascade, but the user goes on if the clicked page did not satisfy |

The choice matters, because each model turns the same log into different labels. If users often click several results, the pure cascade is wrong, and a ranker trained on its labels learns the wrong thing.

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

The index is built by a **pipeline**, a fixed sequence of steps. It reads each document, separates it into fields such as title and description, recognizes the language and cuts the text into tokens. It computes a vector, a quality score and a spam score. Then it writes the posting lists.

Building a large index takes hours, but new documents should be found within minutes. So there are two indexes. The **snapshot** is large, well compressed and rebuilt from time to time, for example every night. The **delta index** is small and holds everything that is newer. A query asks both and merges the answers. At the next rebuild the delta becomes part of the snapshot, which is called **compaction**.

A deleted document cannot easily be cut out of a compressed list. Instead its number is put on a list of deletions, a **tombstone**, and the document is hidden from every answer until the next compaction. The effect is immediate, as is necessary for illegal or dangerous content.

A new version of the whole index is built beside the old one. Before the traffic is switched, compare the number of documents and the answers to a fixed set of test queries. A dense index must be switched together with the query encoder that belongs to it, because vectors from different encoders cannot be compared.

**One update by hand.** The snapshot holds the five titles from the beginning of the chapter. During the day, document 4 is deleted, and a new document 6, "wireless ergonomic mouse", arrives. The snapshot is not touched. Document 6 goes into the small delta index, and 4 goes into the list of tombstones.

Now somebody searches for the best two results for "wireless mouse". The snapshot returns 4 and 2, and the delta returns 6. After the tombstone check, 6 and 2 remain, which is right. But suppose document 2 had been deleted as well. The snapshot's two results would both disappear, and document 5, the next one, would never be seen. Remove deleted documents while the lists are being read, or ask each index for more results than you need.

A changed document is a deletion and an addition: the old version gets a tombstone and the new version goes into the delta. Without the tombstone, a product would appear twice, once with its old price. Databases use the same pattern under the name LSM tree (Chapter 70). It gives fast writes without rebuilding a large structure.

**Sharding.** An index that is too large for one machine is cut into pieces, called **shards**. There are two ways to cut.

| | Document sharding | Term sharding |
|---|---|---|
| One shard holds | All words of some documents | Some words of all documents |
| A query goes to | Every shard | Only the shards of its words |
| Combining several words | Inside each shard | Long lists travel between shards |
| One shard is missing | A small part of the documents is missing | A whole word is missing |

Document sharding is the standard. Sending a query to all shards and collecting the answers is called **scatter–gather**. Each shard returns its own best $K$ documents, and a machine called the **aggregator** merges them. Every shard also exists in several copies, the **replicas**. They share the traffic, and one can take over when another fails.

**Why asking every shard is the better deal.** Take 100 shards and a query with two common words, whose lists have one and two million entries. With document sharding, 100 machines each read about 30,000 entries, and each sends back 10 results of 12 bytes. The network carries 12 KB. With term sharding, only two machines are asked, but one must send its list to the other. One million entries of 4 bytes are 4 MB, more than 300 times as much, and one machine does all the work. A machine that holds a very popular word is also busier than the others.

## Serving

A search page often has 100 to 200 ms for everything: understanding the query, asking the sources in parallel, merging, fetching features, ranking and building the page.

**The slowest shard decides.** The aggregator must wait for all shards. Suppose that each shard is slow in 1% of the cases, independently of the others. With 100 shards, all are fast with probability only $0.99^{100}\approx0.37$, so 63% of the queries meet at least one slow shard. This is **tail amplification** (Chapter 69). Three remedies are common. Several replicas share the load. A **hedged request** asks a second replica when the first takes too long. And with **partial results** the aggregator stops waiting at a deadline and answers with what it has.

**Do not score everything.** A common word has millions of postings, but the page needs only a few results. The algorithm **WAND** knows in advance the largest score that each word can give. It skips every document whose best possible score is below the $K$-th best score found so far. The result is exact. **Block-max WAND** keeps such a limit for each small block of a list, so its limits are tighter and it skips more. A cruder method orders each list by the general quality of the documents and stops after a fixed number of postings. This limits the time of very expensive queries, but it can lose a good result.

**Check the size before the details.** The peak is 50,000 queries per second and the index has 100 shards. Every query goes to every shard, so the shards receive 5 million requests per second in total. If one machine answers 2,000 per second for its shard, each shard needs 25 copies, and the whole index 2,500 machines. A result cache that answers 40% of the queries reduces the load to 30,000 per second and the index to 1,500 machines, before any reserve for failures.

The cross-encoder needs a separate calculation. Scoring 50 candidates per query makes 2.5 million query–document pairs per second. At 10,000 pairs per second on one GPU this takes 250 GPUs. With 20 candidates it takes 100. Measure how much quality is lost between 50 and 20 before paying for the difference.

**Caching.** Frequent queries come again and again, so their results can be stored. When the index changes, the stored results are out of date. The usual solution is to make the version of the index part of the key under which a result is stored; results of the old version are then simply never found. Posting lists and query vectors can be stored too.

Personal results are different for each user and can hardly be reused. A good compromise is to store the list of candidates, which is the same for everybody, and to compute only the final order for each person.

**WAND by hand.** Search the five titles for "wireless mouse" again, and ask for the single best document. For each word we know in advance the largest score it gives to any document: 0.898 for "wireless" (in document 2) and 0.640 for "mouse" (in document 4). Read the documents in the order of their numbers.

Document 1 contains only "mouse" and scores 0.553. This is the score to beat. Document 2 contains "wireless". It could reach 0.898, so it is scored, and it does reach it. The score to beat is now 0.898. Document 4 contains both words and could reach $0.898+0.640=1.538$. It is scored, with 1.352. Only document 5 is left, with "mouse" alone. At best it could reach 0.640. That is less than 1.352, so it is skipped without computing its score.

One of four candidates was skipped here. In a long list almost all of them are, once a few good documents have raised the score to beat. The answer is still exact, because a document is skipped only when even its best possible score is too low. The bounds must be true upper bounds. If the index changes and the bounds are not updated, the method can silently lose good results. Chapter 34 describes the full algorithm.

**When a part fails.** The page should become a little worse, not disappear. This is **graceful degradation**.

| What fails | What the user still gets |
|---|---|
| Dense retriever | The lexical results |
| Cross-encoder | The order of the simpler ranker |
| One copy of a shard | The answer of another copy |
| All copies of a shard | Results without its documents |

Each source needs its own time limit. Decide in advance which sources are indispensable. For exact product names this is the lexical index.

### How deep each shard must search, and what caching buys

Begin with the smallest case. Two shards hold the documents, each document was placed by a coin flip, and we want the best two. If each shard returns only its best one, the answer is wrong when both of the best two are on the same shard, and that happens half of the time. If each returns two, the answer is always right. The question is what lies between these extremes when there are many shards.

Now take $S$ shards and ask for the best $k$ documents overall. Suppose that every document was put on a shard at random. The best $k$ documents are then like $k$ balls thrown at random into $S$ boxes. Look at one shard $s$, and let $X_s$ be the number of the best $k$ that landed on it. Each ball hits this box with probability $1/S$, independently of the other balls. The number of hits in $k$ independent trials follows the **binomial distribution**:

```math
P(X_s=x)=\binom kx\Big(\frac1S\Big)^x\Big(1-\frac1S\Big)^{k-x}.
```

The mean is $k/S$. With $k=100$ and $S=100$, a shard holds on average one of the best hundred. It holds none with probability 0.366, one with 0.370, two with 0.185 and three with 0.061. Large numbers are very rare.

Let each shard return its best $k'$ documents. The merged list is right exactly when no shard holds more than $k'$ of the best $k$. So the list is incomplete when the largest of the numbers $X_s$ is above $k'$, and

```math
P(\text{incomplete})=P\Big(\max_sX_s>k'\Big)\le S\thinspace P\big(\mathrm{Bin}(k,1/S)>k'\big),
```

The **union bound** says that the probability that at least one of several bad events happens is at most the sum of their probabilities. Here there are $S$ bad events, one per shard, all equally likely, which gives the factor $S$. In the case of two shards it gives $2\times P(\text{both on shard 1})=2\times\tfrac14=\tfrac12$, which here is exact.

Note that the counts of different shards are not independent: a ball in one box is not in another. The union bound does not need independence.

The average number of missing documents is $S\thinspace\mathbb E[(X_s-k')^+]$. The expression $(x)^+$ means $x$ if it is positive and 0 otherwise. It is the number of good documents that a shard holds but does not return. The laboratory computes everything for $S=100$ and $k=100$ and simulates 100,000 queries:

| Each shard returns | Incomplete lists | Union bound | Missing documents, on average |
|---:|---:|---:|---:|
| 3 | 87% | above 100%, says nothing | 2.24 |
| 5 | 5.2% | 5.3% | 0.061 |
| 7 | 0.09% | 0.08% | 0.001 |
| 10 | none seen | below 0.01% | none seen |

In the third row the simulated value lies slightly above the bound. That is chance: only about ninety of the 100,000 simulated queries were incomplete.

Asking each shard for 7 results instead of 100 is thus almost free of errors. The aggregator receives 700 candidates instead of 10,000.

**When this fails.** The calculation needs random placement. If one shard holds all sports pages, a query about football finds all its best results there. Then ask in two rounds. First take a few results from every shard and merge them. Look at the last result that each shard returned. If its score is above the $k$-th best score of the merged list, this shard may hold more good documents, and it is asked again.

**A missing shard.** The same model tells what partial results cost. A shard that misses the deadline takes on average $k/S$ of the best $k$ documents with it. With 100 shards and $k=100$ this is one document. If one query in a hundred loses a shard in this way, that is one lost document in a hundred queries, which hardly anybody notices.

**How much a result cache saves.** Sort the different queries by frequency, the most frequent first. In many logs the query at place $r$ comes about $1/r^a$ times as often as the first one. This is a **Zipf law**, and $a$ is its exponent. A larger $a$ means that the traffic is concentrated on fewer queries. Suppose there are $Q$ different queries and the cache holds the $C$ most frequent ones. The share of the traffic that it answers, its **hit rate**, is the sum of their frequencies divided by the sum of all:

```math
\text{hit rate}=\frac{\sum_{r=1}^{C}r^{-a}}{\sum_{r=1}^{Q}r^{-a}} .
```

Try it with four queries and $a=1$. The most frequent query comes 12 times, the second half as often, the third a third as often and the fourth a quarter as often: 12, 6, 4 and 3, together 25. A cache with only the first query answers $12/25=0.48$ of the traffic, and with two queries $18/25=0.72$. Half of the different queries give almost three quarters of the hits.

For ten million different queries the laboratory gives:

| Exponent $a$ | Cache holds 0.1% of the queries | Cache holds 1% |
|---:|---:|---:|
| 0.8 | 22% of the traffic | 38% |
| 1.0 | 59% | 72% |

So measure the exponent in the logs before planning the cache. It decides whether the saving is large or modest. The formula is for a fixed cache with the most frequent queries. For a cache that throws out what was not used for the longest time, Chapter 44 gives Che's approximation. Two effects make the real hit rate lower. After each change of the index the cache starts empty, and personal results cannot be shared.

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

**Freshness.** For news and for changing catalogues, a new document should be found within seconds or minutes. The delta index makes this possible. The ranking has a second problem. A new document has no clicks and no links yet, so the features that show **authority**, the trust earned over time, are all empty. The ranker must therefore learn when newness matters more. The query tells it: "election results" needs today's page, and "how to boil an egg" does not.

A simple way to give new documents an advantage is a factor that halves at a fixed interval. With age $a$ and half-life $h$, the factor is $2^{-a/h}$. For news with a half-life of 6 hours, an article that is 12 hours old keeps $2^{-2}=0.25$ of the bonus. For a proof of the theorem of Pythagoras the bonus should be zero, because a newer page is not a better one. The half-life, or the weight of the bonus, must therefore depend on the query.

**Personalization.** In a feed the user's taste decides. In search the query decides, because the user has said what is wanted. Taste should only choose among results that all fit the query: the preferred brand, the usual size, shops nearby. How much this helps differs between types of query. It helps for "shoes" and not for a product number. Give the ranker the type of the query as a feature so that it can learn this, and protect exact names with the guardrail.

**Diversity.** A query can have several meanings. "Jaguar" is an animal, a car and an old operating system. If the page shows only the most likely meaning, everybody else is disappointed. **Diversification** gives places to several meanings, so that most people find something useful on the first page. A simpler problem is repetition: ten sellers of the same product can fill the page. **Deduplication** shows such copies only once.

### Intent-aware diversification

How many places should each meaning get? Write down the probability that the user finds something useful, and choose the page that makes it largest. A meaning is called an **intent** and gets the number $j$. Let $P(j\mid q)$ be the probability that somebody who types $q$ means $j$. Let $V(d\mid q,j)$ be the probability that document $d$ satisfies a person with this intent. Let $S$ be the set of documents on the page.

Take one intent. Document $d$ fails with probability $1-V(d\mid q,j)$. If the documents succeed or fail independently, all of them fail with the product of these probabilities. One minus this product is the probability that at least one succeeds. Average over the intents:

```math
F(S)=\sum_jP(j\mid q)\Big(1-\prod_{d\in S}\big(1-V(d\mid q,j)\big)\Big).
```

This is the objective of Agrawal et al. (2009). It has the form of the page value in Chapter 78, with the intents of the query in place of the interests of the user. Each further document for the same intent adds less, a property called **submodularity**. For such functions the greedy method, which always adds the document that helps most, reaches at least $1-1/e\approx0.63$ of the best possible value. Chapter 78 proves it. The method xQuAD of Santos et al. (2010) is a similar greedy algorithm that also adds the ordinary relevance.

**Three slots for "jaguar".** Suppose 60% of the people mean the car, 30% the animal and 10% the operating system. A good car page satisfies someone who means the car with probability 0.8. The page about the animal and the page about the system each satisfy their readers with probability 0.9.

Choose one page at a time, always the one that adds most. The first car page adds $0.6\times0.8=0.48$, the animal page $0.3\times0.9=0.27$ and the system page $0.1\times0.9=0.09$. Take the car page. A second car page now helps only those who meant the car and were not satisfied by the first one: $0.6\times0.2\times0.8=0.096$. The animal page still adds 0.27, so take it. For the third slot, the second car page adds 0.096 and the system page 0.09, so the second car page wins narrowly.

The three slots satisfy $0.48+0.27+0.096=0.846$ of the users. Ranking by the most likely meaning alone would show three car pages and satisfy $0.6\thinspace(1-0.2^3)=0.595$. Note that the rare meaning did not get a slot. Diversification does not mean one slot for everybody. It follows from the probabilities.

**Measuring diversity.** Ordinary NDCG gives a second and a third car page their full gain. **α-NDCG** (Clarke et al., 2008) reduces it. If earlier results have already covered an intent $m$ times, the gain for this intent is multiplied by $(1-\alpha)^m$. With $\alpha=0.5$, three car pages of gain 1 count $1+0.5+0.25$, before the usual discount for the position.

**Where the probabilities come from.** One source is the log: what share of the clicks for "jaguar" goes to car pages? Another is a classifier. These estimates are the weak point of the method. A place given to a meaning that nobody has is a wasted place.

## Spam, quality, and safety

Being at the top of a result page is worth money, so some people try to get there by deceiving the ranker. Typical tricks are:

| Trick | What it exploits |
|---|---|
| **Keyword stuffing**: popular words that have nothing to do with the page or product | Lexical matching |
| Hidden text, invisible to people | Lexical matching |
| **Link farms**: many worthless pages that link to each other | Links as a sign of quality |
| **Doorway pages**: made for the search engine only, they send the visitor elsewhere | Retrieval |
| Many listings of the same product | The number of places on the page |

The defences are classifiers trained on known spam, an analysis of the link network, and a lower score for texts whose word counts look unnatural.

**The rich get richer.** Popularity creates a similar problem without any bad intention. A result at the top gets more clicks, and the clicks keep it at the top. The remedies are those of Chapter 78: smooth the click rates of documents with little data, correct for the position, and give new documents a chance to be seen.

**Safety.** Illegal content must be removed. Some queries need special care, for example those about self-harm or about medical treatment, and minors need stricter rules.

## Multilingual and cross-lingual search

A global service receives queries in many languages. There are three ways to deal with them.

| Method | Strength | Weakness |
|---|---|---|
| One index and one model for each language | Very good for languages with much data | Poor for small languages, and much maintenance |
| **Multilingual embeddings**: one encoder maps all languages into the same space | A query in one language finds documents in another | Quality differs between languages |
| **Query translation** into the language of the documents | Simple when most documents are in one language | Short queries are easily translated wrongly |

Even cutting the text into words is different. Chinese and Japanese are written without spaces between words. Finnish and Turkish build very long words from many parts. Always evaluate each language separately, because the average is dominated by the largest one.

## No results, low confidence, and clarification

A system should know when it has no good answer. The simplest sign is an empty page. Do not leave it empty: drop the least important word or filter and say so, correct the spelling, or suggest related queries. Watch the **zero-result rate** for each type of query, because a sudden rise in one category often means that a part of the index is missing.

A page can also be full and useless. The scores of the first results give a hint. If all of them are low, the system can try another source. In a conversation it can ask a **clarifying question**. If a language model writes an answer from the results, weak results should lead it to say that it does not know (Chapter 88).

### Practice with an ambiguous query

Two queries have zero clicks. One asks for the current time in Rome and gets the answer on the page. The other asks whether a particular charger works with a laptop and sees irrelevant accessories. Click-through rate reports the same outcome, even though the first user got an answer and the second still has a question. Check answer correctness and follow-up behavior separately for direct-answer queries and shopping queries. Use human judgments or direct feedback to validate those signals. A session ending without a click can also mean the user gave up.

Suppose a query has two likely intents. A direct answer succeeds with probability 0.65. A clarification is answered by 80% of users, and the result is successful for 95% of those who answer. Assume people who abandon after the question get no answer. Then asking yields a success probability of $0.80\cdot0.95=0.76$. That is an 11 percentage point improvement before charging for the extra turn. If that friction costs the equivalent of 0.15 units of success for every user asked, the net value is $0.76-0.15=0.61$ and the direct answer wins. In a real experiment, estimate the abandonment and success probabilities separately for queries where ambiguity matters.

## Product search

A shop knows more about its documents than a web search engine does. It distinguishes a **product**, for example one model of headphones with its colours and sizes, from an **offer**: one seller, one price and one promise of delivery. Twenty sellers can offer the same product. If each offer were a separate result, one product would fill the page. So rank the products first, and then choose the best offer for each.

**Choosing the offer.** Seller A asks 95 euros, delivers in seven days and gets 12% of the items back. Seller B asks 99 euros, delivers tomorrow and gets 4% back. Suppose shoppers who see offer A buy with probability 0.06, and with B 0.08, because of the delivery. A sale that is kept earns 10 euros, and a return costs 8. The expected value of showing A is $0.06\thinspace(0.88\times10-0.12\times8)\approx0.47$ euros and of B $0.08\thinspace(0.96\times10-0.04\times8)\approx0.74$. The more expensive offer is better for the shop, and probably for the shopper as well. The probabilities must come from a model or an experiment. The structure of the calculation does not depend on them.

**What "in stock" means.** A warehouse has 10 pieces, 7 are reserved by orders that have not left yet, and 2 are kept as a safety margin against counting errors. Only one can be promised to a new customer. The search page needs this number and not the 10. Even so, it may be a few seconds old. So the search removes products that are clearly not available, and the checkout tests the stock again and reserves the piece. The checkout is the only place where the answer must be exact.

**One review with five stars.** A new product has a single review with 5 stars. Another has 200 reviews with an average of 4.6. Sorting by the average puts the new product first, on very little evidence. Mix the average with the average of all products, here 4.2, as if 20 reviews with this value had been given before: $(1\times5+20\times4.2)/21\approx4.24$ against $(200\times4.6+20\times4.2)/220\approx4.56$. The number 20 says how much evidence is needed before a product's own reviews dominate.

**Attributes.** Brand, size, colour and material are extracted from the catalogue and written in a common form, so that "navy" and "dark blue" can match. What the user states clearly becomes a filter, and everything else a feature.

**Price and stock** change every second. Asking the warehouse about each of two thousand candidates would be too slow. A copy of these values is kept in the index and updated quickly, and it may be some seconds old. The exact stock is checked only for the few products on the final page.

**Other signals.** Delivery times come from the delivery system (Chapter 84). Return rates, reviews and the reliability of the seller are features. **Sponsored products** are chosen by an auction, but only if they fit the query well enough (Chapter 80).

**Training data.** A training example must contain the price and the stock at the moment of the search. Suppose a product cost 100 euros in May and costs 60 today. If the May searches are stored with today's price, the model learns that people refused it at 60 euros, which never happened.

## Research state, 2023–2026

Large language models are used in search in three roles. The evidence differs from role to role. The statements below are taken from the abstracts of the papers (checked 17 November 2026).

**As re-rankers.** The model receives the query with a list of passages and returns them in a better order. Sun et al. (2023) reported that GPT-4, used in this way, matched or exceeded rankers trained for the task on standard benchmarks. They also taught its behaviour to a model with 440 million parameters, which beat a trained ranker with 3 billion on the benchmark collection BEIR. The price per query is high, so such models rank only the top few candidates, or work offline as teachers.

**As raters.** Thomas et al. (2023) reported from the search engine Bing that a model with a carefully written prompt predicted the preferences of real searchers about as well as human labellers from outside companies. Upadhyay et al. (2024) reproduced the approach with open software called UMBRELA.

The objection is that the test becomes circular. If the same kind of model builds the ranking and judges it, it cannot see its own mistakes. Soboroff (2024) makes this argument. Clarke and Dietz (2024) gave an example: a system designed to please the automatic rater received high scores without better retrieval. A careful practice is to use the model's labels for training and for a first selection, and to base the final comparison on human judgments, or at least to check a sample of the labels by hand.

**As the index itself.** In **generative retrieval**, a model reads the query and writes the identifier of a document directly. Tay et al. (2022) call this a differentiable search index. There is no posting list and no vector index. But a new document can only be found after further training, and most search systems need new documents within minutes. The semantic identifiers of Chapter 78 are a related idea.

## Worked design: product search for a large online store

*Framing.* The system must decide which products to show for a query, in which order, and with which offer for each. The goal is the number of purchases per query, without the returned ones. The guardrails are the success rate, the reformulation rate, the zero-result rate, exact matches and latency.

*Scale.* The catalogue has 500 million products and billions of offers. At the peak there are 50,000 queries per second, and 99% of them must be answered within 150 ms. Millions of products change per hour, and prices and stock change every second.

*Architecture.* A query passes through these steps:

| Step | What happens | Results left |
|---|---|---:|
| Understand | Normalize, correct the spelling, predict category and attributes, rewrite | – |
| Retrieve | In parallel: BM25F over titles, brands and descriptions; a dense two-tower index trained on query–purchase pairs; products bought after similar queries | – |
| Merge | Fuse the lists, then remove what is not available or not allowed | 2,000 |
| Pre-rank | A small, fast model | 300 |
| Rank | A neural network predicts click, add-to-cart, purchase and return | 300 |
| Re-rank | A distilled cross-encoder checks the relevance of the best ones | 50 |
| Compose | Choose the offer for each product, remove duplicates, mix the meanings, add sponsored places, check exact matches | One page |

The rewrites of frequent queries are computed in advance by a large language model, and rare queries get a small model at once. The main ranker sees how well the text and the vectors match, the quality and popularity of the product, its price compared with the usual price for this query, the delivery time, and what the user prefers.

*Learning and evaluation.* The training examples are products shown, with their positions, and a few random swaps to estimate the effect of the position. A label is used only when it is final: a purchase from yesterday may still be returned. Offline tests use human-judged queries from all frequency groups and categories. Interleaving then compares rankers quickly, and an A/B test on purchases per query decides.

*Indexing and serving.* A snapshot is built every night, and a delta index is updated every minute. Price and stock are fields that can be changed without rebuilding. The query encoder and the vector index are always switched together. The index is sharded by documents, with replicas, hedged requests and partial results. The results of frequent queries are cached under a key that contains the index version.

*Failures.*

| What people see | Likely cause | How to find or prevent it |
|---|---|---|
| Good products disappear suddenly | The index build lost a category, or a wrong stock feed marked it as sold out | Test queries with known answers, and a count of results for each category |
| An exact product code returns similar items first | The dense results win in the fusion | The exact-match guardrail and exact-match features |
| No results for a new product line | The catalogue has not reached the index yet | Measure the time from the catalogue to the index |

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

**Fusion.** The experiment contains two kinds of queries. One kind has a product code, which the semantic retriever cannot read. The other kind uses only synonyms, which BM25 cannot match. The table shows how often the right document is among the first ten:

| Method | Product codes | Synonyms | Together |
|---|---:|---:|---:|
| BM25 | 1.00 | 0.00 | 0.50 |
| Semantic | 0.10 | 1.00 | 0.55 |
| Reciprocal rank fusion | 0.17 | 0.00 | 0.09 |
| First five of each | 1.00 | 1.00 | 1.00 |

Fusion by rank is worse than either method alone. For each query, some wrong documents are found by both retrievers at middle ranks, and two middle ranks beat one first place. Taking the first five of each list avoids this. The data were made on purpose to show the failure. They do not say how often it happens in a real system.

**Spelling.** The corrector repairs common errors, such as "iphnoe", and leaves the unknown string "zzqx" alone.

**Interleaving.** With 200 queries, interleaving detects the better ranker in 32% of the repetitions and the A/B test in 10%. With 800 queries the numbers are 65% and 14%.

## Interview questions with model answers

**"Why keep BM25 when you have dense retrieval?"** Because it matches product codes, names and rare words exactly. It needs no training data, so it also works in a new field. It finds a new document as soon as it is indexed, its scores can be explained, and it is cheap. The two methods fail on different queries, so using both is usually better than either alone.

**"How do you combine scores from lexical and dense retrievers?"** Reciprocal rank fusion when no training data exists, since it uses ranks and needs no score calibration, with per-source quotas so that a document only one retriever can find is not crowded out; a learned ranker with each source's score and rank as features when training data exists.

**"Should you auto-correct a misspelled query?"** Only when the correction is very probable and the original has few results; otherwise show "did you mean" or search both. Auto-correcting a rare valid term is a costly error.

**"How do you train a search ranker without human labels?"** From clicks, purchases and dwell with position-bias correction (propensities from randomized swaps), skips above clicks as negatives, and click models; validate on a smaller human-judged set.

**"How do you handle a product that appears from twenty sellers?"** Retrieve and rank the product once, then select the best offer per product using price, delivery, seller quality and fulfilment; deduplicate variants.

**"Why is interleaving more sensitive than an A/B test?"** Both rankers answer the same query for the same person. Differences between easy and hard queries, which are a large part of the noise in an A/B test, cancel out. Interleaving measures which results people prefer. It does not measure sales, so an A/B test still makes the final decision.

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
    # repaired passages
    sat = lambda f: 2.2 * f / (f + 1.2)
    assert sat(1) == 1 and near(sat(2), 1.375) and near(sat(5), 1.774) and near(sat(50), 2.148)
    assert 1000 - 768 == 232 < 256 and 4 * 8 + 4 + 4 == 40 and 2 + math.ceil(log2(1024 / 4)) == 10
    assert near(log2(math.e), 1.44, .003) and near(.99 ** 100, .37, .005) and near(.3 * .8 * .5, .12)
    exact = log2(C(10 ** 6, 1000)) / 1000
    assert near(exact, 11.41, .02)
    share = lambda x: C(100, x) * .01 ** x * .99 ** (100 - x)
    assert near(share(0), .366) and near(share(1), .370) and near(share(2), .185) and near(share(3), .061)
    tail = lambda c: 100 * (1 - sum(share(x) for x in range(c + 1)))
    assert tail(3) > 1 and near(tail(5), .053) and near(tail(7), .0008, 5e-5) and tail(10) < 1e-4
    assert near(14_697 / 3_123, 4.7, .01) and near(8.26 / 4.27, 1.93, .01) and near(1 - 1 / math.e, .63, .003)
    for p in (.3, .01):
        mean = sum(-((g - 1) * log2(1 - p) + log2(p)) * (1 - p) ** (g - 1) * p for g in range(1, 5000))
        assert near(mean, (-(1 - p) * log2(1 - p) - p * log2(p)) / p, 1e-6)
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
