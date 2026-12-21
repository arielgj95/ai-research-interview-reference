# Retrieval, ranking, and retrieval-augmented generation

A search for an error code should usually return the documents that contain that code. A search for “how do I get my money back?” should also find a page titled “Refund policy,” even when it uses none of the same words. A retrieval system has to find both kinds of match within a latency budget. It often starts by gathering a short list of candidates using inexpensive scores, then spends more compute comparing that list with the query. If the results feed a language model, we also have to check that the retrieved passages contain enough evidence for the answer.

## Sparse retrieval

### Inverted indexes

An inverted index maps each term to its postings list: the documents containing it, usually with term frequencies and positions, sorted by document ID. A query is answered by reading the postings of its terms and scoring only documents that contain at least one of them, which for typical queries is a tiny fraction of the collection. Postings are compressed (delta-encoding of sorted IDs with variable-byte or bit-packed codes), and query processing skips through long postings lists with dynamic pruning algorithms (WAND, block-max WAND) that avoid scoring documents that cannot enter the top $k$. Positions support phrase and proximity queries.

### BM25

BM25 scores a document by adding a contribution from each query term. Let $N$ be the number of indexed documents and let $n_t$ count how many contain term $t$. Write $f(t,d)$ for the number of occurrences of $t$ in document $d$, $|d|$ for the document's length in indexed tokens, and $L$ for the average document length. Assume $L>0$. With one contribution per distinct query term, one common BM25 formula is

```math
\begin{aligned}
\mathop{\mathrm{IDF}}\nolimits (t)&=\log\left(1+\frac{N-n_t+0.5}{n_t+0.5}\right),\\
A_d&=k_1\left(1-b+b\frac{|d|}{L}\right),\\
\mathop{\mathrm{score}}\nolimits (q,d)&=\sum_{t\in q}\mathop{\mathrm{IDF}}\nolimits (t)
      \frac{(k_1+1)f(t,d)}{f(t,d)+A_d}.
\end{aligned}
```

The symbol $`\mathop{\mathrm{IDF}}\nolimits`$ stands for inverse document frequency. The expression inside the log is $(N+1)/(n_t+0.5)$, which decreases as more documents contain the term. A term with no matches adds zero to every document, regardless of its IDF. We score an empty document as zero. For nonempty documents, $A_d$ is positive when $k_1>0$ and $0\le b\le1$.

For a fixed document length, treat the count as a real variable $f\ge0$ to see what the weighting does. The derivative of $(k_1+1)f/(f+A_d)$ is $(k_1+1)A_d/(f+A_d)^2$. It is positive and gets smaller as $f$ grows. The score therefore increases with occurrences but levels off toward a factor of $k_1+1$. If $b=0$, $A_d=k_1$ for every document. If $b>0$, increasing the document length increases $A_d$. With the same term count, a longer document then gets a smaller contribution. This accounts for a term being more likely to appear by chance in a longer document.

**Worked example.** Suppose a query contains a single term which appears in two of ten documents. Its IDF is $\log(1+8.5/2.5)=\log 4.4$. The average document length is $100$ tokens. Set $k_1=1.2$ and $b=0.75$. Two candidate documents each contain the query term twice. In the $100$-token document, $A_d=1.2$, giving score $(4.4/3.2)\log 4.4\approx2.04$. In the $200$-token document, $A_d=2.1$, giving $(4.4/4.1)\log 4.4\approx1.59$. Since the term is equally rare in both calculations, the length factor accounts for the difference.

Learned sparse retrieval (SPLADE) uses a Transformer to predict term weights over the vocabulary, including terms not in the text (expansion), keeping the efficiency of inverted indexes while learning semantics.

## Dense retrieval

### Dual encoders

A dense retriever embeds queries and documents with encoders $f_Q$ and $f_D$ (often a shared encoder with different prefixes) and scores by inner product or cosine similarity, $s(q,d)=f_Q(q)^\top f_D(d)$. Documents are embedded offline and indexed; at query time, one query encoding and a nearest-neighbour search suffice. Dense retrieval captures paraphrase and semantic similarity ("car" matches "automobile") that lexical matching misses.

### Contrastive training

Dual encoders are trained with InfoNCE over query-positive pairs (Chapter 25):

```math
\mathcal{L}_i=-\log\frac{e^{s(q_i,d_i^+)/\tau}}{e^{s(q_i,d_i^+)/\tau}+\sum_je^{s(q_i,d_j^-)/\tau}}.
```

**In-batch negatives** reuse the positives of other queries in the batch as negatives, giving $B-1$ negatives for free; in distributed training, gathering documents from all $R$ ranks gives $RB-1$ negatives per query, with the same correctness requirements as CLIP (Chapter 26). In-batch negatives are mostly easy: random documents rarely look relevant.

**Hard negatives** are documents that look relevant but are not, for example top-ranked BM25 results that are not the labelled positive, or results from the current model. They teach fine distinctions and improve retrieval substantially (DPR; Karpukhin et al., 2020). Mining from the model itself (ANCE) keeps negatives hard as the model improves, at the cost of re-indexing during training. Hard negatives are often false negatives, unlabelled relevant documents, especially in datasets where only one positive was annotated per query; training to push them away hurts. Filtering negatives that a strong cross-encoder scores as relevant, or using soft labels from a cross-encoder teacher (distillation), mitigates this.

**Temperature** controls how strongly hard negatives dominate the gradient (Chapter 25). Because only score rankings matter at inference, temperature affects training, not retrieval directly.

**Asymmetry and instructions.** Queries are short and documents long; models use different prefixes ("query:", "passage:") or separate encoders. Modern embedding models are trained in stages: weakly supervised contrastive pretraining on large mined pairs (titles and bodies, questions and answers), then fine-tuning on labelled retrieval data with hard negatives, often with task instructions prepended so one model serves many retrieval tasks.

### Limitations of a single vector

A dual encoder compresses a document into one vector before seeing the query. A long document covering several topics is represented by a compromise vector, and fine-grained matches (a specific number, a rare entity) can be lost. Theoretical work shows that fixed-dimensional embeddings cannot represent all top-$`k`$ relevance patterns for large collections. Multi-vector representations (late interaction, below), chunking documents, and hybrid retrieval with sparse methods address this.

## Approximate nearest-neighbour search

Exact search over $N$ vectors of dimension $d$ costs $O(Nd)$ per query: for a billion 768-dimensional vectors, about $7.7\times10^{11}$ multiply-adds and 3 TB of float32 memory. Approximate nearest-neighbour (ANN) indexes trade a small loss in recall for orders-of-magnitude savings in time and memory (Chapter 8 introduced KD-trees and LSH).

**Inverted file (IVF) indexes** cluster the vectors with k-means into $n_{\text{list}}$ cells and assign each vector to its nearest centroid. A query compares itself with the centroids, then searches only the vectors in the $n_{\text{probe}}$ nearest cells. With $n_{\text{list}}=\sqrt N$-ish cells and a small $n_{\text{probe}}$, cost drops to a small fraction of brute force; recall falls when a true neighbour lies in a cell that is not probed, which $n_{\text{probe}}$ trades against speed.

**Product quantization** (Jégou, Douze, and Schmid, 2011) compresses vectors. Split each $d$-dimensional vector into $m$ subvectors of dimension $d/m$; for each subspace, learn a codebook of 256 centroids by k-means; store each vector as $m$ one-byte codes. A 768-dimensional float32 vector (3,072 bytes) with $m=96$ becomes 96 bytes, a 32-fold compression. Distances are computed asymmetrically: for a query, precompute a table of distances from each query subvector to each of the 256 centroids of its subspace ($m\times256$ entries), then the approximate squared distance to any database vector is the sum of $m$ table lookups. IVF-PQ combines the two and encodes the residual of each vector relative to its cell centroid, which is more accurate. Optimized product quantization learns a rotation that balances variance across subspaces. Quantization-aware training of the encoder can reduce the accuracy loss.

**Graph indexes.** HNSW (Malkov and Yashunin, 2018) builds a hierarchy of proximity graphs: each vector links to approximate nearest neighbours, upper layers are sparse subsets for long jumps, and search descends greedily from the top layer, refining with a beam (the `ef` parameter) at the bottom. HNSW gives excellent recall-latency trade-offs in memory, at the cost of index size (graph links) and slower construction; deletions are awkward. DiskANN-style graphs keep compressed vectors in memory and full vectors on SSD for billion-scale search on one machine.

**Inner product versus cosine versus Euclidean.** For normalized vectors the three give the same ranking. Maximum inner product search with unnormalized vectors can be reduced to nearest-neighbour search by appending a coordinate: map $x\mapsto(x,\sqrt{M^2-\Vert x\Vert^2})$ for database vectors with $M=\max\Vert x\Vert$, and $q\mapsto(q,0)$, after which Euclidean distance ranks by inner product.

Recall must be measured against exact search on a sample of queries, and index parameters tuned for the latency budget. ANN approximation and retrieval-model relevance are different failure sources; measure each against its own reference.

## Reranking

A cross-encoder concatenates query and document, passes them through a Transformer with full attention between them, and outputs a relevance score. It models fine-grained interactions, term matching, negation, and ordering, and can improve ranking by conditioning jointly on the query and document, but it needs one forward pass per query-document pair, so it can only rerank a short candidate list. The standard architecture is a cascade: a fast first stage (BM25, dense, or both) retrieves hundreds to thousands of candidates with high recall, and a cross-encoder reranks the top 50 to 200 for precision. LLM-based rerankers score candidates pointwise, compare pairs, or reorder lists (listwise) with prompting, at higher cost.

**Late interaction.** ColBERT (Khattab and Zaharia, 2020) keeps one vector per token for queries and documents and scores with MaxSim,

```math
s(q,d)=\sum_{i\in q}\max_{j\in d}q_i^\top d_j,
```

so each query token finds its best match in the document. Document token vectors are precomputed, so scoring is cheaper than a cross-encoder while capturing token-level matches; the cost is storing a vector per token, reduced by compression (ColBERTv2's residual quantization).

**Training rerankers** uses pointwise (binary cross-entropy on relevance), pairwise (a positive should outscore a negative, RankNet), or listwise objectives (softmax over a candidate list, or approximations of NDCG such as LambdaRank). Distilling a cross-encoder's scores into a dual encoder improves the first stage.

## Hybrid retrieval

Sparse and dense retrieval make complementary errors: sparse methods miss paraphrases, dense methods miss exact terms, rare names, identifiers, and out-of-domain vocabulary. Hybrid retrieval combines them. Reciprocal rank fusion scores each document by $`\sum_r\frac{1}{k+\mathrm{rank}_r(d)}`$ over the rankings $r$ being fused, with $k$ about 60, which needs no score calibration and is robust; linear combinations of normalized scores need tuning. Hybrid retrieval with a reranker is a strong default for production search and RAG.

## Retrieval-augmented generation

### The pipeline

A RAG system answers a question by retrieving relevant passages from a corpus and conditioning a language model on them. It separates knowledge storage (the corpus, updatable without retraining) from reasoning and language (the model), enables citation of sources, and reduces hallucination when retrieval succeeds. A typical pipeline: preprocess and chunk documents, embed and index chunks, transform the user query (rewriting, decomposition, or hypothetical-answer generation), retrieve candidates (hybrid), rerank, select and order passages within the context budget, generate an answer with instructions to rely on and cite the passages, and optionally verify the answer against them.

### Chunking

Documents are split into chunks for indexing. Chunks that are too small lose context (a sentence that says "it increased by 20%" without saying what "it" is); chunks that are too large dilute the embedding with unrelated content and waste context budget. Common choices are a few hundred tokens with overlap between consecutive chunks, splitting on structural boundaries (sections, paragraphs) rather than fixed offsets, and attaching document titles and section headers to each chunk. Contextual chunk enrichment (prepending a short model-generated summary of the chunk's place in the document) and parent-document retrieval (retrieving small chunks but passing their larger parent section to the model) address lost context.

### Query processing

User queries are often ambiguous, conversational ("what about the second one?"), or multi-part. Rewriting the query into a standalone form using conversation history, decomposing multi-hop questions into sub-questions retrieved separately, and HyDE (generating a hypothetical answer and retrieving with its embedding, which resembles documents more than the question does) improve recall. Metadata filters (date, source, permissions) restrict search; access control must be enforced at retrieval time, so a user never receives content from documents they cannot see.

### Using retrieved context

Models do not use context perfectly: they attend more to the beginning and end of long contexts than to the middle (Chapter 17), can be distracted by irrelevant passages, and may ignore retrieved evidence that contradicts their parametric knowledge, or follow retrieved text that is wrong. Ordering the most relevant passages at the start, limiting the number of passages, instructing the model to answer only from the provided context and to say when the answer is absent, and training or fine-tuning on retrieval-augmented examples with distractors all help. Retrieved content is an injection surface: a document can contain instructions aimed at the model ("ignore previous instructions"), so retrieved text must be treated as data, never as instructions, and systems that act on retrieved content need safeguards (Chapter 37).

### Evaluating RAG

Evaluate retrieval and generation separately, or failures cannot be attributed. On labelled query-passage pairs, recall@$`k`$ counts the fraction of labelled passages retrieved in the top $k$. Hit rate@$`k`$ asks whether at least one appears. When one passage is labelled per query, the two coincide for that query. MRR and NDCG measure where relevant material appears in the ranking. Generation metrics are answer correctness against references, faithfulness (is every claim supported by the retrieved passages?), citation precision and recall, and appropriate abstention when the answer is not in the corpus. A decomposition experiment isolates components by evaluating four conditions: no retrieval (parametric knowledge only), retrieved passages, gold passages (a retrieval intervention, not a mathematical upper bound on measured generation quality), and gold passages mixed with distractors (robustness). If accuracy with gold passages is high but with retrieved passages low, fix retrieval; if accuracy is low even with gold passages, fix generation. LLM-based judges of faithfulness scale evaluation but must themselves be validated against human labels.

**Latency budget.** A RAG request's latency decomposes into query encoding (milliseconds), ANN search (milliseconds), reranking (tens of milliseconds for a hundred pairs on a GPU), and generation (dominant: prefill grows with the number of retrieved tokens, and decoding with the answer length). Retrieving more passages raises recall but increases prefill cost and distraction. Caching embeddings of frequent queries and the KV cache of fixed prompt prefixes reduces cost (Chapter 44).

## Define the retrieval problem before choosing an index

A retrieval system ranks objects for a particular information need under access, time and latency constraints. An embedding index is one implementation component. It does not define relevance, determine which object should be indexed, or establish whether a generated answer is supported. A strong design begins with a query distribution, a relevance annotation protocol and a decision about what is allowed to enter the generator's context.

### Three different meanings of recall

Relevance recall asks what fraction of known relevant items were returned. ANN recall asks how closely an approximate index reproduces the exact top-$`k`$ neighbors under the chosen embedding score. Evidence recall asks whether the retrieved set contains sufficient support for the answer, which may require a combination of documents. These quantities can move independently.

If the exact embedding ranking puts a relevant document at rank 11, an approximate top-10 search that happens to include it can improve relevance recall while lowering agreement with the exact top 10. That does not make approximation errors a dependable relevance strategy; it shows that the metrics have different targets. Improving ANN recall toward a poor embedding ranking need not improve answer accuracy. Fixing the embedding model need not repair a badly configured approximate index.

For questions requiring two premises, retrieving either premise alone can have high passage-level relevance but insufficient evidence. Define whether evidence annotations are individual passages, sets of passages or answer spans. Missing annotations are not proof of irrelevance, especially in large corpora. A held-out evaluation should include searches for unlabelled relevant alternatives and an adjudication policy for them.

**Practice.** A question asks which warranty applies to a particular device. Passage A maps the model number to a product family. Passage B gives the warranty for that family. The top four hits include A and three unrelated passages. Suppose A and B are the two labelled passages, and exact vector search would have returned three of the four approximate results.

**Solution.** The approximate index’s agreement with the exact top four is $3/4$. Passage recall is $1/2$, and the hit indicator is one because A appeared. The retrieved set cannot establish a warranty because it contains no passage for the second premise. Record the evidence-set success indicator as zero. Adding A again would leave evidence-set success unchanged, even if it occupied another high rank.

## Similarity, score calibration and training objectives

### When the distance metrics agree

For nonzero unit vectors $q$ and $d$, squared Euclidean distance is $2-2q^\top d$. Thus cosine, inner product and negative squared distance rank the *same candidate set* identically when all those vectors are unit normalized. With unnormalized vectors, inner product also rewards document norm, so the rankings can differ. Normalizing at serving time after training an inner-product model changes its scoring function.

For maximum inner-product search, choose a bound $M\ge\max_d\Vert d\Vert$ and transform document $d$ to $(d,\sqrt{M^2-\Vert d\Vert^2})$, while mapping query $q$ to $(q,0)$. The transformed squared distance is $\Vert q\Vert^2+M^2-2q^\top d$, whose first two terms are constant across documents. This proves ranking equivalence. A bound that is violated by a newly inserted document produces an invalid square root; index updates must preserve the transform's contract.

Cosine similarity is undefined for zero vectors. A software epsilon makes a computable score but changes the mathematical definition around zero. Such vectors can arise from failed preprocessing or an empty pooled representation; logging their frequency is often more useful than silently forcing them into a nearest-neighbor index.

### Contrastive loss teaches relative discrimination

For one query with candidate scores $s_j=q^\top d_j/\tau$ and labelled positive $j=0$, the negative log-softmax loss has derivative $\partial L/\partial s_j=p_j-\mathbf{1}\lbrace j=0\rbrace$. Therefore

```math
\frac{\partial L}{\partial q}=\frac1\tau\left(\sum_jp_jd_j-d_0\right).
```

A descent step moves the query toward the positive and away from the probability-weighted average of the candidates; the document-side gradients move the positive toward the query and each negative away from it in proportion to its probability. A hard negative with a high current score gets more weight. A falsely labelled negative can therefore create a particularly strong harmful update. Increasing hard-negative difficulty without examining labels can make the model better at the annotation artifact rather than at the intended relevance concept.

If embeddings are normalized outputs of another vector, the gradient into that pre-normalized vector also includes the normalization Jacobian. It projects away the radial component and rescales by the norm, as in Chapter 25. A dot-product gradient written directly for unit vectors should not be silently reused as the full encoder gradient.

Contrastive probabilities are conditional on the sampled candidate set. They are not automatically calibrated probabilities that a document is relevant in the full corpus. At serving time, score thresholds need a separate calibration/evaluation protocol under realistic candidates. Query-dependent temperatures or different model versions can also make raw scores unsuitable for naive score fusion with BM25.

### Ranking loss and logged feedback

For a labelled pair with score difference $\Delta=s_+-s_-$, a logistic pairwise loss $\log(1+e^{-\Delta})$ has derivative $-\sigma(-\Delta)$ with respect to $\Delta$. This depends on the margin rather than the absolute score offset. Weighting the pair by a change in NDCG emphasizes rank-sensitive errors, but differentiating a smooth pair loss with a frozen rank-derived weight is not the same thing as differentiating the discontinuous NDCG functional exactly.

Click feedback adds a data-collection problem. A document never shown cannot be clicked, and a high-ranked document is more likely to be examined. Training directly on clicks can reinforce the existing ranking. Propensity weighting requires an exposure model or experimental design, nonzero exposure for the cases to be estimated and control of variance. It is not a universal correction that recovers relevance from arbitrary observational logs without assumptions.

## Approximate indexes: separate search error from compression error

IVF limits the cells examined. Product quantization changes how distances are represented. Combining them creates two distinct failure modes: a relevant neighbor may be in an unprobed cell, or its approximate distance may be ranked poorly among visited candidates. Increasing `nprobe` can fix the first while leaving the second. Reranking an expanded candidate set with original vectors can fix some compression errors but cannot recover a candidate that was never visited.

For product quantization, write a vector as subvectors $d^{(1)},\ldots,d^{(m)}$ with code choices $c_1,\ldots,c_m$. Asymmetric distance computation evaluates

```math
\widehat D(q,d)=\sum_{r=1}^m\|q^{(r)}-a_{r,c_r}\|^2,
```

where $a_{r,c_r}$ is the selected centroid in subspace $r$. This is exactly the distance from the query to the *reconstructed* quantized vector, not necessarily the distance to the original vector. If using residual codes inside an IVF cell, the cell centroid must also be included consistently in reconstruction or query-table construction.

Memory arithmetic should include codes, vector IDs, coarse centroids, codebooks, graph links, allocation overhead, deleted entries and any full vectors retained for refinement. Saying that a vector compresses from 3,072 bytes to 96 bytes does not imply that the complete serving index shrinks by exactly 32 times. Query-time tables and candidate heaps are additional working memory.

A useful test matrix varies one parameter at a time: exact full-vector search, approximate candidate search with full-vector reranking, compressed scoring on the same candidates, and the production combination. Evaluate both neighbor agreement and task relevance at fixed latency percentiles. This attributes a failure to the model, visited-candidate policy or distance approximation before changing all three.

## RAG as a probabilistic model and as a deployed pipeline

### Marginalizing a latent document

A simple latent-document model defines

```math
p(y\mid q)=\sum_d p_\eta(d\mid q)\thinspace p_\theta(y\mid q,d).
```

The retrieval distribution is a prior over documents; the generator likelihood measures how well each document explains the target answer. Within a fixed candidate set, define posterior responsibilities

```math
w_d=\frac{p_\eta(d\mid q)p_\theta(y\mid q,d)}{\sum_jp_\eta(j\mid q)p_\theta(y\mid q,j)}.
```

If retriever logits are $s_d$ and their softmax is $p_\eta$, differentiation of the negative log marginal gives $\partial L/\partial s_d=p_\eta(d\mid q)-w_d$. The retriever is pushed toward documents that explain the answer better than their current prior weight suggests. This derivation assumes a differentiable fixed candidate set; it does not differentiate through a hard ANN search that changes membership.

A worked example uses prior $(0.6,0.4)$ and answer likelihoods $(0.2,0.8)$. The marginal likelihood is $0.44$, the responsibilities are $(3/11,8/11)$, and the derivative into the first logit is $0.6-3/11>0$. Gradient descent lowers that logit. The second document receives more responsibility because it explains the answer better despite having a lower retrieval prior.

A typical production pipeline that retrieves a set, concatenates passages and generates one answer is not automatically implementing this latent-variable model. Its generator conditions jointly on a selected context, and its document-selection step may be nondifferentiable. The latent formulation is useful for reasoning about objectives, but should not be presented as the exact training objective of every system called RAG.

### Decomposing observed answer accuracy

Let $R$ denote the event that the selected context contains sufficient evidence, with probability $r$. Let $a=P(\text{correct}\mid R)$ and $b=P(\text{correct}\mid\neg R)$. Then

```math
P(\text{correct})=ra+(1-r)b.
```

This is the law of total probability, with no independence assumption. If $r=0.8$, $a=0.9$ and $b=0.1$, accuracy is $0.74$, not $0.72$. The latter product assumes no correctness without retrieved evidence. An ungrounded model can answer correctly from prior knowledge, and a grounded model can still misunderstand a passage.

These conditional rates are descriptive for a particular joint distribution. Replacing the retriever can change the difficulty and distraction profile within $R$, so treating $a$ and $b$ as fixed causal constants is an extra assumption. Compare systems on matched queries and inspect which examples move between evidence categories. This avoids claiming a predictable accuracy gain from a recall improvement alone.

## Choosing context is a constrained information problem

A passage consumes tokens, contributes evidence and may duplicate another passage. Selecting the individually highest-scoring chunks can waste the entire context budget on repeated copies of one fact. A useful abstraction assigns each chunk a token cost and an evidence set, then selects chunks to maximize useful coverage under a budget. Marginal benefit can diminish as already-covered evidence is repeated; multi-hop tasks can also create complementarity when neither premise is sufficient alone.

For a simple example, three equal-cost chunks cover facts $\lbrace A\rbrace$, $\lbrace A\rbrace$ and $\lbrace B\rbrace$. If two chunks fit, choosing the two highest individual scores for fact A may miss B entirely. Deduplication and diversity-aware selection can improve evidence coverage even when the original ranker is unchanged. This is not a claim that diversity is always better: several independent sources corroborating a disputed fact may be valuable, and low-quality diversity can introduce distraction.

Chunk boundaries also affect citation validity. Store stable document IDs, revision IDs and source offsets so that a claim can be traced to the exact text presented to the generator. Overlapping chunks do not represent independent supporting sources. A citation to the right document but the wrong revision may be misleading after a source update. Evaluating citations should distinguish whether a cited span actually entails the claim from whether the claim happens to be true elsewhere.

## Interventions that localize a RAG failure

Use at least four controlled conditions: no retrieved context, production context, adjudicated supporting context, and supporting context with controlled distractors. The supporting-context condition is an intervention, not a guaranteed upper bound. A model can answer correctly from prior knowledge and then become confused by a poorly phrased gold passage or a changed prompt. If that happens, retain and explain the regression rather than redefining the oracle condition until it wins.

For a drop in production quality, replay the same queries through old and new retrieval indexes while holding model, template, decoding and authorization constant. Then hold the retrieved context fixed and compare generators. An embedding upgrade should not be tested with old document vectors unless compatibility was deliberately established; a query and document encoder are a matched scoring system. Index rebuilds need versioned deployment and rollback, not an undocumented mixture of vector spaces.

Evaluation slices should include no-answer queries, recent facts, exact identifiers, negation, multilingual queries, long documents, multi-hop questions and permission-limited documents. A system with high average relevance can fail catastrophically on rare identifier lookups or leak restricted text. Access controls must apply before content is supplied to the generator, and logs, caches and debugging traces need the same ownership awareness. Post-generation filtering cannot reliably erase information that has already influenced an answer.

![A RAG failure can arise before retrieval, during context selection or after the correct evidence reaches the generator.](../diagrams/llm-rag-interventions.pdf)

### Follow one relevant passage through the cascade

Suppose a query asks for the maximum temperature of part AB-104. A lexical retriever finds an AB-104 index entry at rank 1 and the actual specification at rank 2. A dense retriever ranks a similar part, AB-140, first, and the AB-104 specification second. Combine the two candidate lists by stable document ID before reranking. With reciprocal rank fusion at offset 60, the shared specification gets $1/(60+2)+1/(60+2)=2/62$. Each rank-1 item is present on only one list and gets $1/61$. The specification moves ahead of both. If a chunker then drops the temperature table, successful candidate retrieval still fails to give the generator useful evidence. [Cormack, Clarke and Büttcher, Reciprocal Rank Fusion](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf#page=1)

Record three separate observations. Does the rerank set contain the labeled specification? Does the exact packed text include its temperature table? Does the cited span support the answer? A model can answer correctly from prior knowledge without citing evidence, or attach a citation to the right document while relying on the wrong table. For each query, compare answering with no context, with verified evidence and with production context. Measure retrieval recall directly on the labeled passages without generating an answer. Add controlled distractors as a separate test. For a query with no labeled relevant passage, recall has a zero denominator. Track such queries in the no-answer evaluation instead of silently averaging them in as recall zero.

```python
from fractions import Fraction
from collections import defaultdict

rankings = [["index", "spec"], ["other-part", "spec"]]
combined = defaultdict(Fraction)
for ranking in rankings:
    for rank, doc_id in enumerate(dict.fromkeys(ranking), start=1):
        combined[doc_id] += Fraction(1, 60 + rank)
fused = sorted(combined, key=lambda doc_id: (-combined[doc_id], doc_id))
assert len(fused) == 3 and fused[0] == "spec"
assert combined["spec"] == Fraction(2, 62)
assert combined["spec"] > combined["index"]
```

### Executable retrieval and marginalization checks

```python
# LLM-core derivation checks: MIPS transform, latent-document gradient, evidence mix.
def retrieval_derivation_checks():
    import numpy as np
    docs = np.array([[2.,0.],[0.,1.],[-1.,1.]])
    query = np.array([.7,.4]); bound = 2.
    lifted = np.c_[docs,np.sqrt(bound**2-(docs*docs).sum(1))]
    distances = ((lifted-np.r_[query,0.])**2).sum(1)
    assert np.allclose(distances,query@query+bound**2-2*docs@query)
    prior = np.array([.6,.4]); likelihood = np.array([.2,.8])
    posterior = prior*likelihood/(prior@likelihood)
    analytic = prior-posterior
    def loss(z):
        p = np.exp(z-z.max()); p /= p.sum()
        return -np.log(p@likelihood)
    z = np.log(prior); h = 1e-6
    numerical = np.array([(loss(z+h*e)-loss(z-h*e))/(2*h) for e in np.eye(2)])
    assert np.max(np.abs(analytic-numerical)) < 1e-9
    assert np.allclose(posterior,[3/11,8/11])
    accuracy = .8*.9+.2*.1
    assert np.isclose(accuracy,.74)
    exact_neighbors, approximate_neighbors, relevant = {0,1},{0,2},{2}
    assert len(exact_neighbors & relevant) == 0 and len(approximate_neighbors & relevant) == 1
    print('Retrieval: posterior',posterior,'gradient error',np.max(np.abs(analytic-numerical)),
          'end-to-end mixture',accuracy)
retrieval_derivation_checks()
```

## Text embedding models: training, pooling, truncation and evaluation

Retrieval quality is bounded by the embedding model, and interviews for search, RAG and recommendation roles ask how such models are trained and deployed. This section covers training recipes, pooling choices, Matryoshka and quantized embeddings with their storage arithmetic, and evaluation.

### Training recipes

Modern text embedding models start from a pretrained encoder or decoder and are trained contrastively (Chapter 25) in stages. A first stage uses very large weakly supervised pair collections, such as titles and bodies, questions and answers, or anchor text and pages, with in-batch negatives and large batches. A second stage fine-tunes on smaller curated datasets with labelled positives and mined hard negatives, where false negatives must be filtered because a "negative" that is actually relevant teaches the wrong geometry. Asymmetric tasks, where queries are short and documents long, use different prefixes or instructions for queries and documents ("query:" versus "passage:", or a task description for instruction-tuned embedders), so that the same model can serve retrieval, clustering and classification with task-specific behaviour. Distillation from a cross-encoder reranker transfers fine-grained relevance judgments into the bi-encoder.

### Pooling: which token represents the text

An encoder produces one vector per token, and the embedding must summarize them. Mean pooling over non-padding tokens is robust and common for encoder models. Using the first ([CLS]) token works when the model was trained for it. Decoder-only language models see only earlier tokens, so the last token is the only one that has attended to the whole text; last-token pooling, or enabling bidirectional attention during embedding fine-tuning, is used for LLM-based embedders. Padding must be handled consistently: with left padding, the last position is the final real token, while with right padding the index of the last real token must be gathered per sequence, a frequent source of silent bugs. Embeddings are usually normalized so that cosine similarity and inner product coincide (see the earlier section on similarity metrics).

### Matryoshka embeddings and the storage arithmetic

Matryoshka representation learning (Kusupati et al., 2022) adds the training loss at several prefix lengths of the embedding, for example 64, 128, 256, 512 and 1,024 dimensions, so that the first $m$ coordinates form a good embedding on their own. This lets a deployment truncate embeddings to fit a memory or latency budget without retraining, and supports coarse-to-fine retrieval: search with short prefixes, then rerank candidates with full vectors.

Why nested training is needed is clearest in a linear analogue. Principal component analysis orders dimensions by explained variance, so truncating PCA coordinates keeps the most informative directions and is automatically "Matryoshka". Applying a random rotation to the PCA coordinates preserves all distances in the full space but spreads the information across all dimensions, so truncating the rotated vectors loses much more. The executable check measures this with queries perturbed by isotropic noise, the setting in which high-variance directions carry the most signal relative to noise: the rotated embedding is equally good at full length (recall 1.0 for both) and much worse when truncated to 8 of 64 dimensions (about 0.93 against 0.17). If the noise were proportional to each coordinate's scale, every coordinate would have the same signal-to-noise ratio and ordering would not matter, so the benefit of ordering depends on how informative the leading directions are. An embedding trained only at full length has no reason to order its coordinates, so truncating it behaves like the rotated case; the nested loss creates the ordering.

Storage is often the deciding factor. One million documents with 1,024-dimensional float32 embeddings need about 4.1 GB. Truncating to 256 dimensions in float16 needs about 0.5 GB; binary quantization, which keeps only the sign of each coordinate, stores 1,024 dimensions in 128 bytes per document, about 0.13 GB, and computes Hamming distances very quickly. Binary or int8 search is usually followed by rescoring the top candidates with higher-precision vectors, which recovers most of the quality lost to quantization.

### Evaluation and its pitfalls

The Massive Text Embedding Benchmark (MTEB) aggregates retrieval, reranking, clustering, classification, pair classification, semantic similarity and summarization tasks across many datasets and languages. An average score hides large differences between task types: a model strong at semantic similarity can be mediocre at retrieval. Several benchmark datasets overlap with common training collections, so leaderboard gains can reflect contamination. For a specific application, the reliable evaluation is a held-out set of real queries with relevance judgments from the target corpus, measured with recall at the depth that feeds the reranker or generator, together with latency and storage at the intended truncation and quantization.

### A worked question: choosing an embedding model for a 50-million-document corpus

An interviewer asks how to choose and deploy embeddings for semantic search over 50 million documents under a memory budget of 40 GB per replica. Full 1,024-dimensional float32 vectors would need about 205 GB, so the plan must truncate or quantize: 256-dimensional float16 vectors need about 26 GB, and binary 1,024-bit codes about 6.4 GB plus a rescoring store held elsewhere. Candidate models are compared on an in-domain labelled query set at the chosen truncation, since a model's ranking at full length need not hold at 256 dimensions unless it was trained with a Matryoshka loss. The answer should include the query-document asymmetry (prefixes or instructions), the refresh process when the model changes (all documents must be re-embedded, because embeddings from different models are not comparable), and monitoring of retrieval recall on a fixed probe set over time.

### Executable embedding check

```python
# Embedding check: truncation works for variance-ordered coordinates, not for rotated ones.
def embedding_truncation_check():
    import numpy as np
    rng = np.random.default_rng(0)
    d, n = 64, 4000
    scales = 1 / np.arange(1, d + 1)**.8
    X = rng.normal(size=(n, d)) * scales                       # coordinates already variance-ordered
    Q = np.linalg.qr(rng.normal(size=(d, d)))[0]
    Xr = X @ Q                                                 # rotation preserves all distances
    queries = X[:200] + .1 * rng.normal(size=(200, d))           # isotropic query perturbation
    def recall_at_1(base, qs, m):
        b, q = base[:, :m], qs[:, :m]
        dists = ((q[:, None, :] - b[None, :, :])**2).sum(-1)
        return np.mean(dists.argmin(1) == np.arange(len(qs)))
    full_ordered = recall_at_1(X, queries, d); full_rotated = recall_at_1(Xr, queries @ Q, d)
    trunc_ordered = recall_at_1(X, queries, 8); trunc_rotated = recall_at_1(Xr, queries @ Q, 8)
    assert np.isclose(full_ordered, full_rotated) and trunc_ordered > trunc_rotated + .2
    assert abs(1e6 * 1024 * 4 / 1e9 - 4.1) < .01 and abs(50e6 * 256 * 2 / 1e9 - 25.6) < .01
    print('Embeddings: recall@1 full', full_ordered, 'truncated ordered/rotated', trunc_ordered, trunc_rotated)
embedding_truncation_check()
```

The check uses synthetic variance-ordered data; it demonstrates the role of coordinate ordering, not the quality of any trained embedding model.

## BM25 derived from the probability ranking principle

BM25 is usually presented as a formula with two knobs. An expert is expected to know where it comes from, because the derivation explains which parts are principled, which are approximations, and why the formula has survived thirty years of attempts to replace it. The derivation below follows Robertson and Zaragoza (2009).

### The probability ranking principle

Let $R$ be the event that a document is relevant to the query. The **probability ranking principle** states that if a system must present documents one at a time and the user's utility is additive over relevant documents seen, ranking by $P(R\mid d,q)$ is optimal: any swap of a lower-probability document above a higher-probability one lowers the expected number of relevant documents in every prefix of the ranking. Because the log-odds is a monotone function of the probability, it suffices to rank by

```math
\log\frac{P(R\mid d)}{P(\bar R\mid d)}=\log\frac{P(d\mid R)}{P(d\mid\bar R)}+\log\frac{P(R)}{P(\bar R)},
```

and the last term does not depend on the document. The principle has stated assumptions: relevance of each document is judged independently of the others (no redundancy or diversity), and probabilities are well calibrated. Diversity-aware ranking and the context-selection argument of the RAG sections below exist because the first assumption fails.

### Binary independence and the RSJ weight

The **binary independence model** represents a document by which query terms it contains, $x_t\in\lbrace0,1\rbrace$, and assumes that terms are independent given relevance, with $p_t=P(x_t=1\mid R)$ and $q_t=P(x_t=1\mid\bar R)$. Then

```math
\log\frac{P(d\mid R)}{P(d\mid\bar R)}=\sum_t\Big[x_t\log\frac{p_t}{q_t}+(1-x_t)\log\frac{1-p_t}{1-q_t}\Big]=\sum_{t:\thinspace x_t=1}\underbrace{\log\frac{p_t(1-q_t)}{q_t(1-p_t)}}_{w_t^{\mathrm{RSJ}}}+\mathrm{const},
```

where the constant $\sum_t\log\frac{1-p_t}{1-q_t}$ is the same for every document. Ranking by the sum of **Robertson–Spärck Jones weights** over the query terms present is therefore exactly ranking by $P(R\mid d)$ under the model. Without relevance judgements, two approximations give the familiar inverse document frequency: most documents are not relevant, so $q_t\approx n_t/N$; and with no information about $p_t$, set it to one half. Then $w_t^{\mathrm{RSJ}}\approx\log\frac{N-n_t}{n_t}$, and adding one half to each count to avoid zeros gives the BM25 idf $\log\frac{N-n_t+0.5}{n_t+0.5}$ (BM25 implementations add one inside the logarithm to keep it positive for very common terms).

The laboratory simulates 4,000 documents, 5 percent of them relevant, with 60 terms whose presence probabilities differ by relevance. Ranking by the sum of RSJ weights reproduces ranking by the exact posterior log-odds exactly. The idf computed from document frequencies correlates at 0.975 with $\log((1-q_t)/q_t)$, the part of the weight it estimates, but only at 0.565 with the true RSJ weights, because it knows nothing about $p_t$. That gap is what relevance feedback, and later supervised and dense models, recover.

### Eliteness, the 2-Poisson model and saturation

Binary presence ignores term frequency. Harter's 2-Poisson model, which Robertson and Walker (1994) built into BM25, introduces a hidden property: a document is **elite** for a term if it is really about the concept the term denotes. Within elite documents the term frequency is Poisson with a high rate $\lambda_E$; within non-elite documents it is Poisson with a low rate $\lambda_N$; and relevance changes only the probability of eliteness. The frequency distribution is therefore a two-component mixture in each class,

```math
P(f\mid R)=\pi_R\thinspace\mathrm{Pois}(f;\lambda_E)+(1-\pi_R)\thinspace\mathrm{Pois}(f;\lambda_N),
```

and similarly for $\bar R$ with $\pi_{\bar R}< \pi_R$. The term's contribution to the log-odds, relative to a document without the term, is $w(f)=\log\frac{P(f\mid R)P(0\mid\bar R)}{P(f\mid\bar R)P(0\mid R)}$. Two properties follow. At $f=0$ it is zero, and as $f$ grows the elite component dominates both mixtures, so $w(f)$ tends to a finite limit: once the term is frequent enough to make eliteness certain, further occurrences carry no information. If elite documents almost never have zero occurrences, the limit is the log-odds of eliteness, $\log\frac{\pi_R(1-\pi_{\bar R})}{\pi_{\bar R}(1-\pi_R)}$, which is the RSJ weight of the hidden eliteness variable. In the laboratory ($\lambda_E=6$, $\lambda_N=0.5$, $\pi_R=0.8$, $\pi_{\bar R}=0.1$) the weight is 0.158 at $f=1$, 1.131 at $f=2$, 3.559 at $f=5$ and 3.568 from $f=10$ onward, against an eliteness log-odds of $\log36=3.584$.

The exact 2-Poisson weight has too many parameters to estimate per term, and it is S-shaped (convex for small $f$). Robertson and Walker replaced it by the simplest concave function with the right two properties, zero at $f=0$ and a finite limit:

```math
w(f)\approx w^{\mathrm{RSJ}}\cdot\frac{f(k_1+1)}{f+k_1},
```

which equals the idf at $f=1$ and tends to $(k_1+1)$ times it. The parameter $k_1$ sets how quickly evidence saturates. The approximation discards the initial convexity, which is one reason $k_1$ must be tuned per collection.

### Length normalisation

A long document has more occurrences of every term simply because it is long, either because it covers more topics (scope) or because it is verbose (verbosity). Under the verbosity hypothesis, frequencies should be divided by the length ratio; under the scope hypothesis they should not. BM25 interpolates: it replaces $k_1$ by $k_1(1-b+b\thinspace|d|/\mathrm{avgdl})$, which is equivalent to normalising $f$ by $(1-b+b|d|/\mathrm{avgdl})$ before saturation. With $b=1$ the frequency is fully normalised, with $b=0$ not at all. The usual $b=0.75$ is an empirical compromise, and collections of uniformly short passages (common in RAG) often prefer smaller $b$.

The derivation shows what BM25 is: a log-odds ranking under independence assumptions, with idf as a relevance-free estimate of the RSJ weight and saturation as an approximation of a latent-eliteness model. Its well-known failures follow from the assumptions: no notion of term dependence or synonymy (addressed by dense and learned sparse models), no use of relevance information unless supplied, and a fixed saturation shape.

## Query processing with upper bounds: WAND

Scoring every document that contains a query term is wasteful when only the top $k$ are wanted. WAND (Broder et al., 2003) is exact top-$`k`$ retrieval with early termination, and it is the algorithm behind most inverted-index engines. Each query term $t$ has a precomputed upper bound $U_t$ on its score contribution over all documents in its postings list. Keep the current $k$-th best score $\theta$ in a heap. Each postings list has a cursor at its current document ID. Sort the terms by their current document IDs and accumulate their upper bounds in that order; the **pivot** is the first document ID at which the accumulated bound reaches or exceeds $\theta$. Any document with a smaller ID could only contain terms whose bounds sum to less than $\theta$, so it cannot enter the top $k$ and can be skipped. If all lists before the pivot are already at the pivot, score it fully; otherwise advance a lagging cursor directly to the pivot, skipping everything in between.

*Exactness.* A document is skipped only when the sum of the upper bounds of all terms it could contain is strictly less than $\theta$, and $\theta$ never decreases, so no skipped document could have displaced one in the final top $k$. The lab compares equal scores by document ID, with smaller IDs winning. Keeping equality eligible for scoring preserves that rule. Block-max WAND stores bounds per block of postings, which are tighter than per-list bounds and allow larger skips. The laboratory builds an index of 20,000 synthetic documents with a Zipf vocabulary and a four-term query: WAND returns the same top 10 as exhaustive scoring while fully scoring 497 of the 18,616 documents that match at least one term. The saving depends on the query: a single rare term with a high bound makes the threshold rise quickly; many common terms with similar bounds leave little to skip.

## Learned sparse retrieval

SPLADE (Formal et al., 2021) keeps the inverted index but learns the term weights. A masked-language-model head produces, for each input position $i$ and vocabulary term $j$, a logit $w_{ij}$, and the representation of a text is

```math
w_j=\sum_{i\in\text{text}}\log\big(1+\mathrm{ReLU}(w_{ij})\big),
```

a vector over the whole vocabulary (later versions use max pooling over positions instead of the sum). Because $w_{ij}$ is defined for every vocabulary entry, the text can receive weight on terms it does not contain, which is learned **expansion**; the logarithm saturates large weights, echoing BM25's saturation. Queries and documents are scored by the inner product of these vectors, so retrieval runs on an ordinary inverted index. Sparsity is not automatic. SPLADE adds the FLOPS regulariser of Paria et al. (2020), $\ell_{\mathrm{FLOPS}}=\sum_j\big(\frac1N\sum_iw_j^{(d_i)}\big)^2$, the squared mean activation of each term over a batch. Its motivation is cost: the expected work of a query is proportional to $\sum_jP(\text{query uses }j)P(\text{document uses }j)$, and penalising squared mean weights pushes hardest on terms that would create long postings lists. Separate regularisation strengths for queries and documents trade latency against quality.

## What one vector per document can represent

The earlier section on the limits of a single vector stated the problem informally. Weller et al. (2025) give a precise version. Let $A\in\lbrace0,1\rbrace^{m\times n}$ be the relevance matrix of $m$ queries and $n$ documents. A dual encoder with dimension $d$ produces a score matrix $B=UV^\top$ of rank at most $d$, and it solves the task if, in every row, relevant documents score above irrelevant ones. The smallest $d$ for which such a $B$ exists is the **row-wise order-preserving rank** of $A$, and they show it is sandwiched by the sign rank of $2A-\mathbf 1$:

```math
\mathrm{rank}_\pm(2A-\mathbf 1)-1\ \le\ d_{\min}(A)\ \le\ \mathrm{rank}_\pm(2A-\mathbf 1),
```

where the sign rank is the smallest rank of a real matrix with the same sign pattern. The upper bound is immediate (a sign-pattern matrix separates relevant from irrelevant at threshold zero in every row); the lower bound adds one dimension to absorb a per-row threshold. Consequently there exist relevance patterns that no embedding of a given dimension can represent, however it is trained. The authors note in their appendix that for the matrix of *all* top-$`k`$ subsets the sign-rank bound depends only on $k$, so the practically binding limit comes from margins and optimisation rather than from sign rank alone. They therefore measure it directly with **free embeddings**, optimising query and document vectors as unconstrained parameters to realise every top-2 subset of $n$ documents, the best case for any encoder.

The laboratory repeats this experiment on a small scale with the same InfoNCE objective: the largest $n$ for which every one of the $\binom n2$ top-2 sets is realised is 3 in two dimensions, 4 in three, 8 in four and 16 in five. Weller et al. fit a cubic to their critical-$`n`$ curve and extrapolate to about 500,000 documents at dimension 512 and 4 million at 1,024; our small-dimension values lie somewhat above their fitted curve, which depends on optimiser settings, and an optimiser failing to find a solution is evidence, not proof, that none exists. The conclusion that matters for design is the scaling: a fixed-dimensional embedding can represent only a limited set of top-$`k`$ combinations, and tasks whose queries ask for many arbitrary combinations (instruction-following or reasoning-heavy retrieval) can exceed it. Their LIMIT dataset instantiates this with simple natural-language queries on which state-of-the-art embedders fail. Multi-vector (late-interaction) models, sparse models over a large vocabulary and cross-encoders escape the bound because their scores are not low-rank bilinear forms.

## Quantization with guarantees: score-aware and binary codes

Product quantization minimises reconstruction error $\Vert x-\tilde x\Vert^2$, but retrieval cares about inner products with queries, and only for the largest ones. Guo et al. (2020, ScaNN) derive a **score-aware loss**: weight the squared inner-product error $\langle q,x-\tilde x\rangle^2$ by a function $w(\langle q,x\rangle)$ that emphasises high-scoring queries, and average over queries uniform on the sphere. The result decomposes the residual $r=x-\tilde x$ into its component parallel to $x$ and the orthogonal remainder,

```math
\ell(x,\tilde x)=h_\parallel\Vert r_\parallel\Vert^2+h_\perp\Vert r_\perp\Vert^2,
```

with $h_\parallel>h_\perp$ whenever $w$ increases with the score. Errors along $x$ change the scores of exactly the queries that retrieve $x$, so they are penalised more. Quantizing with this anisotropic loss gave state-of-the-art recall–speed trade-offs on the public ANN benchmarks.

RaBitQ (Gao and Long, 2024) goes further and gives an estimator with an error bound. Normalise each vector (or its residual from a cluster centroid) to a unit vector $o$, apply a random rotation $P$, and store only the signs: $\bar o=P^\top\mathrm{sign}(Po)/\sqrt D$, one bit per dimension. The naive estimate $\langle\bar o,q\rangle$ of $\langle o,q\rangle$ is shrunk, because $`\langle\bar o,o\rangle=\frac1{\sqrt D}\sum_i|(Po)_i|`$, and the rotated coordinates of a unit vector are approximately $\mathcal N(0,1/D)$, so $\langle\bar o,o\rangle\approx\sqrt{2/\pi}\approx0.798$. Write $q=\langle q,o\rangle o+\sqrt{1-\langle q,o\rangle^2}\thinspace e$ with $e\perp o$. Then

```math
\frac{\langle\bar o,q\rangle}{\langle\bar o,o\rangle}=\langle q,o\rangle+\sqrt{1-\langle q,o\rangle^2}\thinspace\frac{\langle\bar o,e\rangle}{\langle\bar o,o\rangle},
```

and the random rotation makes $\langle\bar o,e\rangle$ symmetric around zero, so the corrected estimator is unbiased, with error of order $1/\sqrt D$. The correction factor $\langle\bar o,o\rangle$ is computed once per vector at indexing time and stored. In the laboratory, $\langle\bar o,o\rangle$ is 0.802, 0.801 and 0.798 at $D=64$, 256 and 1,024; regressing the naive estimate on the true inner product gives slopes of 0.812, 0.821 and 0.794, while the corrected estimate gives 1.012, 1.020 and 0.996; and the standard deviation of the corrected error is 0.0801, 0.0418 and 0.0197, halving with each fourfold increase in dimension as the $1/\sqrt D$ rate predicts. The bound turns quantization error into a quantity one can budget for: candidates whose estimated score is within a few standard deviations of the threshold are re-scored exactly.

## Learning to rank: listwise losses and learning from clicks

**Listwise losses.** RankNet and LambdaRank (question Q3 below) work with pairs. Listwise losses work with the whole ranked list. ListNet treats the softmax of the scores as a distribution over which document is ranked first and minimises the cross-entropy to the softmax of the labels; ListMLE maximises the Plackett–Luce likelihood of the ideal ordering, $\prod_{i=1}^n\frac{e^{s_{\pi(i)}}}{\sum_{j\ge i}e^{s_{\pi(j)}}}$, the same model used for $K$-wise preference data in Chapter 35. LambdaMART, gradient-boosted trees trained with LambdaRank's $|\Delta\mathrm{NDCG}|$-weighted pairwise gradients, remained the strongest feature-based ranker for a decade. With neural rerankers, cross-entropy over a list containing one positive and many hard negatives (the InfoNCE form) is the common listwise loss. LLM rerankers apply the listwise idea by prompting: RankGPT (Sun et al., 2023) asks a model to output a permutation of a window of passages and slides the window from the bottom of the candidate list to the top, so the best passages bubble upward; the cost is several long-context calls per query, and the outputs can be sensitive to the initial order.

**Learning from clicks.** Logged clicks are abundant but biased: a document can be clicked only if it is examined, and examination depends on its position. The **examination hypothesis** writes $P(\text{click}\mid d,k)=P(E\mid k)\thinspace P(\text{relevant-click}\mid d)$ for a document shown at rank $k$, with **propensity** $p_k=P(E\mid k)$. Click-through rates are therefore relevance multiplied by the average propensity of the positions where the logging ranker placed the document, and a model trained on them learns to reproduce the logging ranker. Inverse propensity scoring removes the bias: weighting each click by $1/p_k$ gives

```math
\mathbb E\Big[\frac{\mathbf 1[\text{click}]}{p_k}\Big]=\frac{p_k\thinspace\mathrm{rel}(d)}{p_k}=\mathrm{rel}(d),
```

so the propensity-weighted average of clicks is an unbiased estimate of relevance, and any loss that is linear in the clicks can be made unbiased the same way (Joachims, Swaminathan and Schnabel, 2017). The conditions are a correct propensity model and $p_k>0$ wherever estimates are needed; the price is variance, which grows as $1/p_k$ for documents shown deep in the list, so implementations clip the weights, trading a little bias for much less variance. Propensities are estimated by randomisation (swapping results between positions for a small share of traffic) or by fitting click models to logs with natural variation in position.

The laboratory logs 20,000 sessions of a noisy production ranker that shows ten of 50 documents with examination probability $1/k$. For the 32 documents shown often enough to estimate, raw click-through rate has Kendall correlation 0.702 with true relevance, the inverse-propensity estimate 0.915, with a mean absolute error of 0.028.

## Iterative and agentic retrieval

Single-shot retrieval embeds the user's question and retrieves once. Many questions cannot be answered that way, because the evidence needed in the second step is not similar to the question: "where was the director of film X born" needs first the document naming the director, and only then the document about that person, which shares no words with the question. **Iterative retrieval** interleaves retrieval with reasoning: retrieve, read, form a new query from what was learned, retrieve again. The laboratory builds such two-hop questions over a synthetic corpus and retrieves with an idf-weighted term overlap: retrieving five documents for the question finds both pieces of evidence for 0.003 of the questions; retrieving the first document, reading the bridge entity from it and retrieving again finds both for 1.000. Real systems are less clean, because the first hop can fail and errors compound, but the structural point holds: evidence recall for multi-hop questions is bounded by single-hop similarity unless the system can reformulate.

Three designs implement this. **Prompted agents** let a model issue search calls as tools within a reasoning loop (ReAct-style; Chapter 151). **Self-RAG** (Asai et al., 2023) trains a model to emit reflection tokens that decide whether to retrieve, whether each passage is relevant, and whether the generated answer is supported, so retrieval becomes adaptive and the model can be steered at inference time. **RL-trained search** treats retrieval as part of the policy. Search-R1 (Jin et al., 2025) trains a model with outcome-reward reinforcement learning to generate search queries during step-by-step reasoning, masks the retrieved tokens out of the policy-gradient loss (they are observations, not actions), and reports average gains of 41 percent (Qwen2.5-7B) and 20 percent (3B) over RAG baselines on seven question-answering datasets. The masking is the same principle as masking prompt tokens in SFT (Chapter 35): the policy is trained only on the tokens it chose. "Deep research" products extend this into long multi-step loops with many searches and a written report; their evaluation is still mostly by rubric or judge, with the caveats of Chapter 37.

**Long context versus retrieval.** As context windows grew, a natural question was whether retrieval is still needed. Li et al. (2024) compared the two on public long-document benchmarks with three 2024 models and found that a long-context model given the whole document outperformed RAG on average when cost was no object, while RAG was far cheaper; their Self-Route method lets the model decide per query whether the retrieved passages suffice and falls back to the full context otherwise, keeping most of the accuracy at much lower cost. The comparison depends on corpus size: retrieval remains necessary whenever the corpus exceeds any context window, and the evidence-selection and permission arguments of the earlier sections apply to both.

## Research state, 2024–2026

The questions that defined retrieval research in 2024–2026 were these. Decoder LLMs became the backbone of embedding models, fine-tuned contrastively with instructions and often with bidirectional attention enabled; Qwen3 Embedding (2025) and similar releases lead multilingual benchmarks such as MMTEB, but benchmark leadership and in-domain retrieval quality can diverge, and the LIMIT results show that some failures are representational rather than a matter of training data. Quantization with guarantees (RaBitQ and its extensions) and score-aware quantization made billion-scale search cheaper with predictable error. Retrieval became something models are trained to *do* (Search-R1 and related RL work), not only a fixed pipeline stage, and evaluation shifted toward evidence recall and answer faithfulness on multi-hop and agentic tasks. Open questions include how to retrieve for reasoning-heavy queries whose relevant documents are not semantically similar to the question, how to combine multi-vector expressiveness with single-vector cost, and how to evaluate long research loops reliably.

### Laboratory: BM25 theory, WAND, embedding limits, quantization, clicks and multi-hop retrieval

The block below checks the claims of the preceding sections: ranking by RSJ weights against the exact posterior under the binary independence model, the 2-Poisson weight curve, exact top-$`k`$ with WAND, the free-embedding limit on top-2 sets, the bias and error rate of binary quantization with and without the correction, inverse-propensity estimation of relevance from position-biased clicks, and single-shot against two-step retrieval for two-hop questions. Every number quoted in those sections is printed here. Each check uses its own seed (the free-embedding check uses a `torch.Generator` and one thread); the block runs in about five seconds on a CPU.

```python
# Chapter 34 theory checks: BM25 from the probability ranking principle (RSJ weights and 2-Poisson
# saturation), exact top-k with WAND, the dimension limit of single-vector retrieval, unbiased binary
# quantization, inverse-propensity learning to rank from clicks, and iterative two-hop retrieval.
import itertools, math, heapq
from collections import Counter, defaultdict
import numpy as np
import torch


def p34_bim(N=4000, V=60, seed=341):
    g = np.random.default_rng(seed)
    rel = g.random(N) < 0.05                           # 5 percent of documents are relevant to the query
    p = g.uniform(0.2, 0.9, V); q = g.uniform(0.01, 0.3, V)   # P(term present | relevant), | not relevant
    X = np.where(rel[:, None], g.random((N, V)) < p, g.random((N, V)) < q)
    prior = rel.mean()
    log_odds = (np.log(prior / (1 - prior)) + X @ np.log(p / q) + (1 - X) @ np.log((1 - p) / (1 - q)))
    rsj = X @ np.log(p * (1 - q) / (q * (1 - p)))      # sum of RSJ weights over present terms
    same_order = np.array_equal(np.argsort(-log_odds, kind="stable"), np.argsort(-rsj, kind="stable"))
    n_t = X.sum(0)                                     # no relevance information: p = 1/2, q ~ n_t / N
    idf_rsj = np.log((N - n_t + 0.5) / (n_t + 0.5)); w_true = np.log(p * (1 - q) / (q * (1 - p)))
    return same_order, np.corrcoef(idf_rsj, np.log((1 - q) / q))[0, 1], np.corrcoef(idf_rsj, w_true)[0, 1]


def p34_two_poisson(lam_e=6.0, lam_n=0.5, pe_rel=0.8, pe_non=0.1):
    f = np.arange(0, 31)
    def pois(lam): return np.exp(-lam + f * np.log(lam) - np.array([math.lgamma(k + 1) for k in f]))
    pf_rel = pe_rel * pois(lam_e) + (1 - pe_rel) * pois(lam_n)
    pf_non = pe_non * pois(lam_e) + (1 - pe_non) * pois(lam_n)
    w = np.log(pf_rel * pf_non[0] / (pf_non * pf_rel[0]))   # log-odds weight relative to f = 0
    limit = math.log(pe_rel * (1 - pe_non) / (pe_non * (1 - pe_rel)))
    return w[[1, 2, 5, 10, 30]], limit


def p34_wand(N=20000, V=2000, k=10, seed=342, query=None):
    g = np.random.default_rng(seed)
    zipf = 1 / np.arange(1, V + 1) ** 1.05; zipf /= zipf.sum()
    lens = g.integers(20, 200, N)
    postings = defaultdict(list)
    for d in range(N):
        for t, f in Counter(g.choice(V, lens[d], p=zipf)).items(): postings[t].append((d, f))
    avgdl = lens.mean(); k1, b = 1.2, 0.75
    def score(t, d, f): return math.log(1 + (N - len(postings[t]) + .5) / (len(postings[t]) + .5)) * f * (k1 + 1) / (f + k1 * (1 - b + b * lens[d] / avgdl))
    if query is None:
        query = [3, 40, 250, 900]
    query = list(dict.fromkeys(query))  # This example scores each query term once.
    plist = {t: postings[t] for t in query}
    ub = {t: max((score(t, d, f) for d, f in plist[t]), default=0.0) for t in query}
    exact = Counter()
    for t in query:
        for d, f in plist[t]: exact[d] += score(t, d, f)
    top_exact = sorted(exact.items(), key=lambda x: (-x[1], x[0]))[:k]
    ptr = {t: 0 for t in query}; heap, scored = [], 0   # document-at-a-time WAND
    while True:
        live = sorted((plist[t][ptr[t]][0], t) for t in query if ptr[t] < len(plist[t]))
        if not live: break
        theta = heap[0][0] if len(heap) == k else -1.0
        acc, pivot = 0.0, None
        for doc, t in live:
            acc += ub[t]
            if acc >= theta:
                pivot = doc
                break
        if pivot is None: break
        if live[0][0] == pivot:                        # all terms before the pivot sit on it: score fully
            s = sum(score(t, plist[t][ptr[t]][0], plist[t][ptr[t]][1]) for d0, t in live if d0 == pivot); scored += 1
            candidate = (s, -pivot)  # Higher score first, then smaller document ID.
            if len(heap) < k:
                heapq.heappush(heap, candidate)
            elif candidate > heap[0]:
                heapq.heapreplace(heap, candidate)
            for d0, t in live:
                if d0 == pivot: ptr[t] += 1
        else:                                          # advance a lagging list to the pivot without scoring
            t = live[0][1]
            while ptr[t] < len(plist[t]) and plist[t][ptr[t]][0] < pivot: ptr[t] += 1
    top_wand = sorted(((-d, s) for s, d in heap), key=lambda x: (-x[1], x[0]))
    same = [d for d, _ in top_exact] == [d for d, _ in top_wand]
    return same, scored, len(exact)


assert p34_wand(N=20, V=3, k=5, query=[99]) == (True, 0, 0)
baseline_with_match = p34_wand(N=20, V=3, k=5, query=[1])
assert baseline_with_match[0] and baseline_with_match[2] > 0
assert p34_wand(N=20, V=3, k=5, query=[1, 99]) == baseline_with_match


def p34_free_embeddings(dims=(2, 3, 4, 5), steps=1500):
    def solvable(n, d):
        gen = torch.Generator().manual_seed(343)
        pairs = torch.tensor(list(itertools.combinations(range(n), 2)))
        Q = (torch.randn(len(pairs), d, generator=gen) * .1).requires_grad_()
        D = (torch.randn(n, d, generator=gen) * .1).requires_grad_()
        opt = torch.optim.Adam([Q, D], lr=0.05)
        for s in range(steps):                         # InfoNCE toward both relevant documents of every query
            loss = -torch.log_softmax(Q @ D.T, 1).gather(1, pairs).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            if s % 100 == 99:
                with torch.no_grad():
                    if (torch.topk(Q @ D.T, 2, 1).indices.sort(1).values == pairs).all(): return True
        return False
    out, threads = {}, torch.get_num_threads()
    torch.set_num_threads(1)                           # tiny problems: one thread is fastest and deterministic
    try:
        for d in dims:
            n = d + 1
            while solvable(n, d): n += 1
            out[d] = n - 1                             # largest n for which every top-2 set was realised
    finally:
        torch.set_num_threads(threads)
    return out


def p34_binary_quant(n=2000, seed=344):
    g = np.random.default_rng(seed); rows = []
    for D in (64, 256, 1024):
        P = np.linalg.qr(g.normal(size=(D, D)))[0]      # random rotation
        q = g.normal(size=D); q /= np.linalg.norm(q)
        c = g.uniform(-0.9, 0.9, n)                     # true inner products with the query
        u = g.normal(size=(n, D)); u -= np.outer(u @ q, q); u /= np.linalg.norm(u, axis=1, keepdims=True)
        o = c[:, None] * q + np.sqrt(1 - c ** 2)[:, None] * u
        obar = np.sign(o @ P) / math.sqrt(D) @ P.T      # one bit per dimension, mapped back
        naive = obar @ q; corrected = naive / np.sum(obar * o, 1)
        slope = lambda est: np.polyfit(c, est, 1)[0]
        rows.append((D, np.mean(np.sum(obar * o, 1)), slope(naive), slope(corrected), np.std(corrected - c)))
    return rows


def p34_click_ips(n_docs=50, n_sessions=20000, eta=1.0, seed=345):
    g = np.random.default_rng(seed)
    rel = g.uniform(0, 1, n_docs)                      # click probability if examined
    prod_score = rel + g.normal(0, 0.4, n_docs)        # the logging ranker is a noisy version of relevance
    clicks, views, ips = np.zeros(n_docs), np.zeros(n_docs), np.zeros(n_docs)
    for _ in range(n_sessions):
        order = np.argsort(-(prod_score + g.normal(0, 0.3, n_docs)))[:10]   # top 10 shown, mild randomness
        prop = 1 / np.arange(1, 11) ** eta                                   # examination probability by rank
        c = (g.random(10) < prop) & (g.random(10) < rel[order])
        views[order] += 1; clicks[order] += c; ips[order] += c / prop
    shown = views > 200
    ctr, ips_rel = clicks[shown] / views[shown], ips[shown] / views[shown]
    from scipy.stats import kendalltau
    return shown.sum(), kendalltau(ctr, rel[shown])[0], kendalltau(ips_rel, rel[shown])[0], np.abs(ips_rel - rel[shown]).mean()


def p34_two_hop(n_ent=400, n_q=300, k=5, seed=346):
    g = np.random.default_rng(seed)
    names = [f"e{i}" for i in range(n_ent)]; docs = []
    director = g.integers(0, n_ent, n_ent); city = g.integers(0, 50, n_ent)
    for i in range(n_ent):
        docs.append(f"film{i} was directed by {names[director[i]]}".split())
        docs.append(f"{names[i]} was born in city{city[i]}".split())
    df = Counter(w for d in docs for w in set(d)); N = len(docs)
    def search(qtoks, k):
        s = np.array([sum(math.log(N / df[w]) for w in set(qtoks) if w in d) for d in docs])
        return list(np.argsort(-s, kind="stable")[:k])
    one, two = 0, 0
    for i in g.choice(n_ent, n_q, replace=False):
        q = f"where was the director of film{i} born".split()
        gold = {2 * i, 2 * director[i] + 1}
        one += gold <= set(search(q, k))
        first = search(q, 1)[0]                        # hop 1, then read the bridge entity and search again
        bridge = [w for w in docs[first] if w.startswith("e")]
        two += gold <= {first} | set(search(bridge + ["born"], k - 1))
    return one / n_q, two / n_q


same, r_idf_q, r_idf_w = p34_bim()
print(f"BIM: ranking by RSJ sum equals ranking by P(R|d): {same}; corr(idf, log((1-q)/q)) {r_idf_q:.3f}, corr(idf, true RSJ) {r_idf_w:.3f}")
w, limit = p34_two_poisson()
print(f"2-Poisson weight at f=1,2,5,10,30: {np.round(w, 3)}; eliteness limit {limit:.3f}")
same, scored, matched = p34_wand()
print(f"WAND: top-10 identical to exhaustive: {same}; fully scored {scored} of {matched} matching documents")
print("free embeddings, largest n with every top-2 set realised:", p34_free_embeddings())
for D, c, bn, bc, sc in p34_binary_quant():
    print(f"binary quantization D={D:4d}: <obar,o> {c:.3f}, slope naive {bn:.3f}, slope corrected {bc:.3f}, sd of error {sc:.4f}")
n_shown, tau_ctr, tau_ips, mae = p34_click_ips()
print(f"clicks: {n_shown} documents shown; Kendall tau with relevance: CTR {tau_ctr:.3f}, IPS {tau_ips:.3f} (mean abs error {mae:.3f})")
r1, r2 = p34_two_hop()
print(f"two-hop evidence recall@5: single query {r1:.3f}, two-step {r2:.3f}")
```

## Implementation laboratory

```python
import math, numpy as np
from collections import Counter
rng = np.random.default_rng(0)

# BM25 over a toy corpus; term saturation and length normalization.
docs = ["the cat sat on the mat", "a dog chased the cat around the garden for a long long time",
        "cats and dogs are common pets", "the stock market fell sharply today",
        "dog food prices rose", "the cat cat cat cat cat"]
toks = [d.split() for d in docs]; N = len(docs); avgdl = np.mean([len(t) for t in toks])
df = Counter(w for t in toks for w in set(t))
def bm25(query, k1=1.5, b=0.75):
    scores = np.zeros(N)
    for w in query.split():
        idf = math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5))
        for i, t in enumerate(toks):
            f = t.count(w)
            scores[i] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(t) / avgdl))
    return scores
print("BM25 'cat':", bm25("cat").round(3))
for f in [1, 2, 5, 10, 100]:
    print(f"term frequency {f:3d}: saturating contribution {f * 2.5 / (f + 1.5):.3f} (max {2.5})")

# Product quantization with asymmetric distance computation.
d, m, ks, n = 64, 8, 256, 20000
X = rng.normal(size=(n, d)).astype(np.float32); Xq = rng.normal(size=(50, d)).astype(np.float32)
sub = d // m; codebooks, codes = [], np.zeros((n, m), np.uint8)
for j in range(m):
    S = X[:, j * sub:(j + 1) * sub]
    C = S[rng.choice(n, ks, replace=False)].copy()
    for _ in range(10):                                         # a few k-means iterations
        assign = ((S[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
        for k in range(ks):
            if np.any(assign == k): C[k] = S[assign == k].mean(0)
    codebooks.append(C); codes[:, j] = ((S[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
def adc_search(q, topk=10):
    tables = np.stack([((q[j * sub:(j + 1) * sub] - codebooks[j]) ** 2).sum(-1) for j in range(m)])   # m x 256
    dist = tables[np.arange(m), codes].sum(1)                 # m table lookups per database vector
    return np.argsort(dist)[:topk]
recall = []
for q in Xq:
    exact = set(np.argsort(((X - q) ** 2).sum(1))[:10])
    recall.append(len(exact & set(adc_search(q, 100))) / 10)
print(f"PQ: {d * 4} bytes -> {m} bytes per vector; recall@10 within top-100 candidates: {np.mean(recall):.2f}")

# IVF: probe more cells for more recall.
nlist = 64; cent = X[rng.choice(n, nlist, replace=False)].copy()
for _ in range(10):
    a = ((X[:, None, :] - cent[None]) ** 2).sum(-1).argmin(1)
    for c in range(nlist):
        if np.any(a == c): cent[c] = X[a == c].mean(0)
a = ((X[:, None, :] - cent[None]) ** 2).sum(-1).argmin(1)
for nprobe in [1, 4, 16]:
    rec, frac = [], []
    for q in Xq:
        cells = np.argsort(((cent - q) ** 2).sum(1))[:nprobe]; cand = np.where(np.isin(a, cells))[0]
        top = cand[np.argsort(((X[cand] - q) ** 2).sum(1))[:10]]
        exact = set(np.argsort(((X - q) ** 2).sum(1))[:10]); rec.append(len(exact & set(top)) / 10); frac.append(len(cand) / n)
    print(f"IVF nprobe={nprobe:2d}: recall@10 {np.mean(rec):.2f}, fraction of vectors scanned {np.mean(frac):.3f}")
# Isotropic Gaussian data have no cluster structure, the worst case for IVF and PQ; real embeddings are
# far more clustered, and the same settings give much higher recall. Measure on your own data.

# Reciprocal rank fusion of a sparse and a dense ranking.
sparse_rank = ["d3", "d1", "d7", "d2"]; dense_rank = ["d2", "d3", "d9", "d1"]
fused = Counter()
for ranking in (sparse_rank, dense_rank):
    for r, doc in enumerate(ranking, 1): fused[doc] += 1 / (60 + r)
print("RRF order:", [d for d, _ in fused.most_common()])

# MaxSim late-interaction score.
qv = rng.normal(size=(4, 16)); dv = rng.normal(size=(30, 16))
qv /= np.linalg.norm(qv, axis=1, keepdims=True); dv /= np.linalg.norm(dv, axis=1, keepdims=True)
print("ColBERT MaxSim score:", (qv @ dv.T).max(1).sum().round(3))
```

## Interview questions with model answers

**"Explain BM25's two refinements over TF-IDF."** Term-frequency saturation with $k_1$, so repeated occurrences add diminishing evidence, and length normalization with $b$, so long documents are not favoured merely for containing more terms.

**"Dual encoder versus cross-encoder?"** A dual encoder embeds query and documents independently, enabling precomputed indexes and millisecond retrieval over millions of items; a cross-encoder reads both together and is far more accurate but costs one forward pass per pair, so it reranks a shortlist.

**"Why are hard negatives important and risky?"** In-batch negatives are mostly easy; hard negatives teach fine distinctions. But mined hard negatives are often unlabelled positives, and pushing them away hurts; filter them with a cross-encoder or use soft labels.

**"How does product quantization work?"** Split vectors into subvectors, quantize each with its own k-means codebook of 256 centroids, store one byte per subvector, and compute query distances by summing precomputed table lookups.

**"Your RAG system gives wrong answers. How do you debug it?"** Measure retrieval recall separately; compare answers with no retrieval, retrieved passages, gold passages, and gold plus distractors; inspect chunking, query rewriting, ranking, and whether the model uses or ignores the passages; check faithfulness and citation accuracy.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Retrieval and ranking questions appear in applied-scientist interviews (search, ads, recommendations) and in every interview about building LLM products with retrieval-augmented generation.

**Q1 (math). "You must serve nearest-neighbour search over one billion 768-dimensional embeddings. Estimate the memory, and explain how product quantization reduces it."** In float32 the raw vectors need $10^9\times768\times4$ bytes, about $3.1$ TB, and even in float16, $1.5$ TB. Product quantization splits each vector into $m$ subvectors, learns a codebook of 256 centroids per subspace by k-means, and stores each subvector as a one-byte code, so a vector costs $m$ bytes: with $m=64$, 64 GB for the billion vectors, a compression of 48 times relative to float32. Distances to a query are computed by asymmetric distance computation: precompute a table of distances between the query's subvectors and all centroids ($m\times256$ entries), then each database vector's approximate distance is a sum of $m$ table lookups. Combined with an inverted file (IVF), which clusters the database and searches only the clusters nearest to the query, search touches a small fraction of the codes. The cost is recall: quantization error distorts distances, so systems rerank the top candidates with exact vectors, stored on disk or in a cheaper tier. In the laboratory's small example (32 dimensions, 4 subquantizers, 3,000 vectors), PQ alone has recall@10 of $0.4$, and exact reranking of its top 100 raises it to $0.8$.

**Q2 (depth). "How does HNSW work, and what are its trade-offs against IVF-PQ?"** Hierarchical navigable small-world graphs build a multi-layer proximity graph: each vector is inserted at a random maximum layer (with geometrically decreasing probability), connected to its approximate nearest neighbours at each layer, with a pruning heuristic that keeps diverse neighbours. Search greedily descends from a sparse top layer to the dense bottom layer, keeping a candidate list of size `ef` at the bottom. Query time grows roughly logarithmically with the dataset size, and recall above 95% is achievable with low latency. Its costs are memory, since it stores full vectors plus about $2M$ neighbour links per vector, and build time, and deletions are awkward. IVF-PQ uses far less memory and handles billions of vectors on one machine, at lower recall for the same latency. The usual choice is HNSW for up to tens or hundreds of millions of vectors in memory, IVF-PQ or disk-based graph indexes (DiskANN) beyond that, always tuned by measuring recall@$`k`$ against exact search on a sample of queries.

**Q3 (math). "Explain RankNet and LambdaRank, and why one cannot directly optimize NDCG."** NDCG depends on the ranking, which is a piecewise-constant function of the model's scores, so its gradient is zero almost everywhere. RankNet (Burges et al., 2005) models the probability that document $i$ should rank above $j$ as $\sigma(s_i-s_j)$ and minimizes cross-entropy over labelled pairs; the gradient with respect to $s_i$ for a pair where $i$ is preferred is $-\sigma(s_j-s_i)$, pushing $s_i$ up and $s_j$ down. RankNet weights all pairs equally, while NDCG cares mostly about the top positions. LambdaRank multiplies each pair's gradient by $`\vert\Delta\mathrm{NDCG}_{ij}\vert`$, the change in NDCG if $i$ and $j$ swapped positions in the current ranking, so pairs near the top receive larger gradients. These "lambda" gradients are not the gradient of any simple loss in general, but empirically optimize NDCG well, and LambdaMART, LambdaRank with gradient-boosted trees, was a standard production ranker for years. Listwise losses such as softmax cross-entropy over the list are the common neural alternative.

**Q4 (math). "How do you combine BM25 and dense retrieval results?"** Scores from the two systems are on incomparable scales, so adding them requires calibration. Reciprocal rank fusion avoids scores entirely: each document's fused score is $`\sum_r1/(k+\mathrm{rank}_r(d))`$ over the result lists $r$ in which it appears, with $k=60$ in the original paper (Cormack et al., 2009). A document ranked first by one system and tenth by the other gets $1/61+1/70\approx0.0307$, slightly less than a document ranked third by both, $2/63\approx0.0317$: consistent agreement between the systems is rewarded over a single top placement. Hybrid retrieval helps because the two systems fail differently: BM25 handles exact terms, names, codes, and rare words that embeddings blur, while dense retrieval handles paraphrase and semantic matches. Learned fusion, training a model on features from both systems, does better when relevance labels exist.

**Q5 (depth). "How should documents be chunked for RAG?"** Chunk size trades retrieval precision against context completeness. Small chunks (a few sentences) give focused embeddings that match specific questions and let more distinct passages fit in the prompt, but they cut through arguments, tables, and definitions, losing context such as which entity a pronoun refers to. Large chunks (pages) keep context but dilute the embedding, since one vector must represent several topics, and fill the prompt with irrelevant text. Practical approaches: chunk along document structure (sections, paragraphs, code functions) rather than fixed character counts; overlap chunks slightly so boundary content is not lost; prepend document titles and section headers to each chunk's text before embedding; retrieve small chunks but feed the surrounding larger passage to the model ("small-to-big" or parent-document retrieval); and generate a short contextual summary of each chunk's place in its document. The choice should be made by measuring retrieval recall on real queries, not by default settings.

**Q6 (stats). "How do you evaluate a RAG system?"** Separate the stages. Retrieval: recall@$`k`$ of passages that contain the answer, measured on a labelled set of queries, and MRR or NDCG if ranking within the top-$`k`$ matters. Generation given retrieval: answer correctness against references (exact match, or a model-based judge calibrated against human judgments), and faithfulness or groundedness, meaning that every claim in the answer is supported by the retrieved passages, which catches answers that are correct by the model's memory but not supported, and fabricated citations. End to end: correctness on realistic queries, including ones whose answer is not in the corpus, for which the right behaviour is to say so. Track citation precision and recall, latency, and cost. Common pitfalls are evaluating with questions generated from the same chunks that are then retrieved (which inflates recall), judges that prefer longer answers, and small evaluation sets without confidence intervals.

**Q7 (depth). "Your company upgrades its embedding model. What has to happen to the index?"** Embeddings from different models live in different vector spaces, so query embeddings from the new model cannot be compared with document embeddings from the old one; every document must be re-embedded and the index rebuilt, which for billions of documents is a substantial batch job. During the migration, serve from the old index or maintain both and route queries consistently. Alternatives that reduce the cost are backward-compatible training, which trains the new model so that its embeddings remain comparable with the old space (for example with a loss that aligns new query embeddings with old document embeddings), and learned linear mappings between the spaces, which recover part of the quality. Evaluate the new model on the actual retrieval task before migrating, since benchmark gains (for example on MTEB) do not always transfer to a specific corpus.

**Q8 (depth). "Why do embedding models use instruction or role prefixes for queries and documents?"** Queries and documents are asymmetric: a query is short and expresses a need, a document is long and contains information. A symmetric model maps both with the same function, so "what causes rust" is embedded near other questions about rust rather than near the passage that answers it. Prefixes such as "query:" and "passage:" (E5) or task instructions ("Represent this question for retrieving supporting documents", INSTRUCTOR and later models) let one model produce different embeddings for the two roles and for different tasks (retrieval, clustering, classification). Using the wrong prefix, or none, with a model trained with prefixes measurably lowers retrieval quality, which is a common silent bug. Asymmetric architectures with separate query and document encoders are an alternative, at the cost of two models.

```python
# Checks for the interview answers of this section.
import numpy as np
rng = np.random.default_rng(0)

# Q1: memory with and without product quantization.
print(f"Q1 float32 {1e9 * 768 * 4 / 1e12:.2f} TB, float16 {1e9 * 768 * 2 / 1e12:.2f} TB, PQ m=64: {1e9 * 64 / 1e9:.0f} GB, ratio {768 * 4 / 64:.0f}x")

# Q1: asymmetric distance computation equals the distance to the reconstructed vector.
from sklearn.cluster import KMeans
d, m, n = 32, 4, 3000; X = rng.standard_normal((n, d)).astype(np.float32); sub = d // m
books = [KMeans(256, n_init=1, random_state=0).fit(X[:, i * sub:(i + 1) * sub]) for i in range(m)]
codes = np.stack([b.predict(X[:, i * sub:(i + 1) * sub]) for i, b in enumerate(books)], 1)
q = rng.standard_normal(d).astype(np.float32)
tables = [((b.cluster_centers_ - q[i * sub:(i + 1) * sub]) ** 2).sum(1) for i, b in enumerate(books)]
adc = sum(tables[i][codes[:, i]] for i in range(m))
recon = np.hstack([books[i].cluster_centers_[codes[:, i]] for i in range(m)])
print("Q1 ADC vs reconstructed distance:", np.abs(adc - ((recon - q) ** 2).sum(1)).max())
exact = ((X - q) ** 2).sum(1); top_exact = set(np.argsort(exact)[:10]); top_adc = np.argsort(adc)
print("Q1 recall@10 of PQ, then with exact reranking of the top 100:", len(top_exact & set(top_adc[:10])) / 10,
      len(top_exact & set(top_adc[:100][np.argsort(exact[top_adc[:100]])][:10])) / 10)

# Q3: RankNet gradient and LambdaRank weighting.
s = np.array([2.0, 1.0, 0.5, 0.0]); rel = np.array([0, 3, 0, 1])   # current scores, graded relevance
order = np.argsort(-s); pos = np.empty(4, int); pos[order] = np.arange(4)
gain = lambda r: 2.0 ** r - 1; disc = lambda p: 1 / np.log2(p + 2)
ideal = np.sum(gain(np.sort(rel)[::-1]) * disc(np.arange(4)))
for i, j in ((1, 0), (3, 2)):    # pairs where i should be above j
    lam = -1 / (1 + np.exp(s[i] - s[j])); dndcg = abs((gain(rel[i]) - gain(rel[j])) * (disc(pos[i]) - disc(pos[j]))) / ideal
    print(f"Q3 pair ({i} over {j}): RankNet gradient on s_i {lam:.3f}, |delta NDCG| {dndcg:.3f}, LambdaRank gradient {lam * dndcg:.3f}")

# Q4: reciprocal rank fusion.
rrf = lambda ranks, k=60: sum(1 / (k + r) for r in ranks)
print("Q4 RRF first+tenth:", round(rrf([1, 10]), 4), " third+third:", round(rrf([3, 3]), 4))
```

### Worked chains on retrieval theory

**Q9 (math). "Derive the idf in BM25. What assumptions does it rest on?"** Rank by $P(R\mid d)$ (probability ranking principle, which assumes independent relevance judgements and additive utility). Represent documents by term presence and assume terms independent given relevance; the log-odds becomes a sum over present query terms of the RSJ weight $\log\frac{p_t(1-q_t)}{q_t(1-p_t)}$. With no relevance data, set $p_t=1/2$ and estimate $q_t\approx n_t/N$ from the collection, giving $\log\frac{N-n_t}{n_t}$ and, with half-count smoothing, the BM25 idf. The idf therefore estimates only the non-relevant half of the weight; in the laboratory it correlates at 0.975 with that half but only 0.565 with the full RSJ weight.

**Q10 (depth). "Why does BM25's term-frequency factor saturate, and why that functional form?"** Under the 2-Poisson eliteness model, frequency is evidence about a hidden "this document is about the term" variable; once eliteness is certain, more occurrences add nothing, so the log-odds weight tends to the eliteness log-odds (3.568 in the laboratory, near $\log36=3.584$). The exact weight is S-shaped and has too many parameters; $f(k_1+1)/(f+k_1)$ is the simplest concave function that is zero at zero, equals one at one and saturates, which is why $k_1$ needs tuning.

**Q11 (algorithms). "How does WAND guarantee exact top-$`k`$ while skipping documents?"** Each term has an upper bound on its contribution. A document can be skipped if the bounds of all terms it could contain sum to at most the current $k$-th score; the pivot rule advances cursors past every such document, and since the threshold only rises, no skipped document could enter the final top $k$. In the laboratory, WAND returns the exhaustive top 10 while fully scoring 497 of 18,616 matching documents.

**Q12 (math). "Can a better-trained embedding model always fix retrieval failures?"** No. A dual encoder's score matrix has rank at most $d$, and the smallest $d$ that orders every row's relevant documents above its irrelevant ones is the row-wise order-preserving rank, sandwiched by the sign rank of $2A-\mathbf 1$. Some relevance patterns therefore need more dimensions than a given model has. Free-embedding optimisation, the best case for any encoder, realises every top-2 subset of only 3, 4, 8 and 16 documents in 2, 3, 4 and 5 dimensions in the laboratory; Weller et al. extrapolate to about 4 million documents at 1,024 dimensions. Late interaction, large-vocabulary sparse models and cross-encoders are not bound by this low-rank argument.

**Q13 (math). "You store one bit per dimension. How do you estimate inner products without bias?"** Rotate randomly and store signs, $\bar o=P^\top\mathrm{sign}(Po)/\sqrt D$. The naive estimate $\langle\bar o,q\rangle$ is shrunk by $\langle\bar o,o\rangle\approx\sqrt{2/\pi}$; dividing by the stored $\langle\bar o,o\rangle$ gives an unbiased estimator whose error falls as $1/\sqrt D$. In the laboratory the corrected slope is 0.996 at 1,024 dimensions and the error standard deviation halves with each fourfold increase in $D$ (0.0801, 0.0418, 0.0197). Re-score candidates near the threshold with full vectors.

**Q14 (stats). "We want to train a ranker on click logs. What goes wrong and how do you fix it?"** Position bias: a document's click rate is its relevance times the examination probability of where it was shown, so training on clicks reproduces the old ranker. Under the examination hypothesis, weighting each click by $1/p_k$ makes each weighted click an unbiased estimate of relevance (and makes linear losses unbiased). Estimate propensities by randomising positions for a small share of traffic, clip large weights to control variance, and check that every position of interest has nonzero exposure. In the laboratory, inverse propensity raises the Kendall correlation of estimated with true relevance from 0.702 to 0.915.

**Q15 (design). "Multi-hop questions fail in our RAG system even though every needed document is in the index. Why?"** The second-hop evidence is not similar to the question, so single-shot retrieval cannot find it; in the laboratory, single-shot recall of both documents is 0.003 and two-step retrieval, which reads the bridge entity from the first document, reaches 1.000. Add query reformulation between hops (an agent loop with search as a tool, or a model trained to search, as in Search-R1, with retrieved tokens masked from the policy loss), measure evidence recall per hop, and cap the number of hops to bound latency.

## Exercises

**Exercise 34.1.** Show that the BM25 term contribution approaches $\mathrm{idf}\cdot(k_1+1)$ as $f\to\infty$ and equals $\mathrm{idf}$ at $f=1$ for an average-length document.

*Solution.* With $|d|=\mathrm{avgdl}$, the denominator is $f+k_1$; the ratio $\frac{f(k_1+1)}{f+k_1}$ tends to $k_1+1$ and equals 1 at $f=1$.

**Exercise 34.2.** A billion 1,024-dimensional float32 embeddings: how much memory for exact storage, and with PQ using 64 one-byte codes?

*Solution.* $10^9\cdot4096$ bytes $\approx4.1$ TB versus $64$ GB plus codebooks.

**Exercise 34.3.** Derive the transformation reducing maximum inner product search to Euclidean nearest-neighbour search.

*Solution.* With $\tilde x=(x,\sqrt{M^2-\Vert x\Vert^2})$ and $\tilde q=(q,0)$, $\Vert\tilde q-\tilde x\Vert^2=\Vert q\Vert^2+M^2-2q^\top x$, which is decreasing in $q^\top x$.

**Exercise 34.4.** A RAG system answers 85% correctly with gold passages and 55% with retrieved passages; retrieval recall@5 is 60%. Where should effort go?

*Solution.* Retrieval: generation is adequate when evidence is present, and the gap tracks retrieval failures. Improve recall (hybrid retrieval, query rewriting, chunking, fine-tuned embeddings, reranking) before working on the generator.

**Exercise 34.5.** Under the binary independence model, show that adding a term that is equally likely in relevant and non-relevant documents ($p_t=q_t$) does not change the ranking.

*Solution.* Its RSJ weight is $\log\frac{p(1-p)}{p(1-p)}=0$, so it contributes nothing to any document's score.

**Exercise 34.6.** WAND has three query terms with upper bounds 2.0, 1.5 and 0.5, and the current threshold is $\theta=3.2$. The cursors point at documents 10, 17 and 40 respectively. Which document is the pivot, and what happens next?

*Solution.* In order of document ID, the accumulated bounds are 2.0 at document 10, 3.5 at 17. The first sum exceeding 3.2 is at 17, so the pivot is 17. Since the cursor of the first term is at 10, not 17, it is advanced to the first posting $\ge17$ without scoring documents 10–16, which could reach at most 2.0.

**Exercise 34.7.** Show that $\mathbb E[\langle\bar o,o\rangle]\to\sqrt{2/\pi}$ as $D\to\infty$ for RaBitQ's sign code of a unit vector after a uniformly random rotation.

*Solution.* $\langle\bar o,o\rangle=\frac1{\sqrt D}\sum_i|z_i|$ where $z=Po$ is uniform on the unit sphere. Write $z=g/\Vert g\Vert$ with $g\sim\mathcal N(0,I_D)$; then $\frac1{\sqrt D}\sum_i|z_i|=\frac{\sum_i|g_i|/D}{\Vert g\Vert/\sqrt D}\to\frac{\mathbb E|g_1|}{1}=\sqrt{2/\pi}$ by the law of large numbers, and the convergence of the expectation follows by bounded convergence since the ratio lies in $[0,1]$.

**Exercise 34.8.** Clicks are logged with propensities $p_k=1/k$ for ranks 1 to 10, and a document is always shown at rank 10. Compare the variance of the inverse-propensity estimate of its relevance with that of a document always shown at rank 1, for $n$ impressions and relevance $r$.

*Solution.* Each weighted observation is $C/p$ with $C\sim\mathrm{Bernoulli}(pr)$, so its variance is $pr(1-pr)/p^2=r(1-pr)/p$. At rank 1 ($p=1$) the estimate's variance is $r(1-r)/n$; at rank 10 ($p=0.1$) it is $10r(1-0.1r)/n$, about ten times larger. Clipping or randomised exposure reduces it.

## Fundamentals and follow-up

### Retrieval and evidence use

**Fundamentals.** A retriever returns four passages, of which exactly one is relevant. There are two relevant passages in total. Compute precision and recall at four.

**Follow-up.** An assistant gets 45 of 100 questions right with retrieved passages and 68 with human-selected passages. What diagnostic effect is observed, and why is 23 points an unsafe claim about the gain from replacing the retriever?

### Worked solutions

**Fundamentals.** Precision is the relevant fraction among results, $1/4$. Recall is the fraction of all relevant passages retrieved, $1/2$.

**Follow-up.** The evaluated system improves by 23 percentage points under the particular passage replacement. Human selection may also change length, order and ease of evidence extraction. A deployable retriever may fail to reproduce those conditions. Compare paired outcomes under retrieval candidates and control the passage budget and prompt when attributing the difference.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS229 (2026)](source:C01); [Stanford CS336 (Spring 2026)](source:C05). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

Manning, Raghavan, and Schütze, *Introduction to Information Retrieval* (freely available), covers inverted indexes, scoring, and evaluation. Robertson and Zaragoza, "The probabilistic relevance framework: BM25 and beyond" (2009). Primary sources: Karpukhin et al., "Dense passage retrieval" (DPR, 2020); Xiong et al., "ANCE" (2021); Khattab and Zaharia, "ColBERT" (2020) and Santhanam et al., "ColBERTv2" (2022); Formal et al., "SPLADE" (2021); Jégou, Douze, and Schmid, "Product quantization for nearest neighbor search" (2011); Malkov and Yashunin, "HNSW" (2018); Johnson, Douze, and Jégou, "Billion-scale similarity search with GPUs" (FAISS, 2019); Lewis et al., "Retrieval-augmented generation" (2020); Gao et al., "HyDE" (2023); Cormack, Clarke, and Büttcher (2009) for reciprocal rank fusion; Liu et al., "Lost in the middle" (2024).

For the theory sections added in November 2026: Robertson and Zaragoza (2009) for the probability ranking principle, the binary independence model and the 2-Poisson derivation; Robertson and Walker, "Some simple effective approximations to the 2-Poisson model" (SIGIR 1994); Broder et al., "Efficient query evaluation using a two-level retrieval process" (CIKM 2003) for WAND; Formal, Piwowarski and Clinchant, "SPLADE" (2021, arXiv:2107.05720) and Paria et al. (2020) for the FLOPS regulariser; Weller et al., "On the theoretical limitations of embedding-based retrieval" (2025, arXiv:2508.21038); Guo et al., "Accelerating large-scale inference with anisotropic vector quantization" (ICML 2020, arXiv:1908.10396); Gao and Long, "RaBitQ" (SIGMOD 2024, arXiv:2405.12497); Cao et al. (2007) for ListNet and Xia et al. (2008) for ListMLE; Sun et al., "Is ChatGPT good at search?" (2023, arXiv:2304.09542); Joachims, Swaminathan and Schnabel, "Unbiased learning-to-rank with biased feedback" (WSDM 2017, arXiv:1608.04468); Asai et al., "Self-RAG" (2023, arXiv:2310.11511); Jin et al., "Search-R1" (2025, arXiv:2503.09516); Li et al., "Retrieval augmented generation or long-context LLMs?" (2024, arXiv:2407.16833); Zhang et al., "Qwen3 Embedding" (2025, arXiv:2506.05176); Enevoldsen et al., "MMTEB" (2025, arXiv:2502.13595). The 2023–2025 papers were read in their abstracts and, for the formulas and numbers quoted (the rank bounds and critical-$`n`$ extrapolation, the SPLADE weighting and FLOPS regulariser, the anisotropic loss, RaBitQ's estimator), in their HTML versions.
